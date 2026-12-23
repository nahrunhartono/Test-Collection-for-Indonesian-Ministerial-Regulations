# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------------------------------
# English summary (comments, settings and messages below are in Indonesian; see GLOSSARY.md)
# Purpose: replace round-1 queries with no relevant unit by reserve queries (round 2), merge judgments and
#   adjudications into the final qrels, compute kappa, and evaluate the 35 frozen runs with significance tests.
# Modes, in order: PUTARAN2 (round-2 pool and sheets) -> QRELS (final qrels; may first create an adjudication sheet and
#   stop) -> EVAL (metrics, paired randomization tests with Holm correction). CPU.
# Input: parquet_v5/, query_kandidat.csv, hasil_pool_v2/ (frozen runs, judged sheets), round-2 sheets.
# Output: hasil_tahap7/{putaran2/, qrels/qrels_unit.txt, qrels_pasal.txt, daftar_kueri_final.csv, eval/*.csv}.
# ----------------------------------------------------------------------------------------------------
"""
tahap7_evaluasi.py — TAHAP 7: pool putaran 2 (kueri cadangan), qrels final, dan evaluasi 35 run.
Artikel: "Does Document Structure Matter? Zero-Shot Structure-Aware Retrieval and Shapley Attribution for
Indonesian Ministerial Regulations". Satu file, satu sel Kaggle (CPU cukup).

MODE (jalankan berurutan)
  "PUTARAN2" -> kueri pool putaran 1 yang TIDAK punya unit relevan (nilai akhir >= 1) diganti dengan kueri cadangan
                dari topik yang sama. SEMUA cadangan dari topik-topik itu di-pool sekaligus (satu putaran saja),
                dari run BEKU hasil_pool_v2 (POOL_RUN & kedalaman sama dengan putaran 1) -> lembar penilaian
                penilaian2_P1.xlsx & penilaian2_P2.xlsx (KEDUA penilai menilai SEMUA pasangan, mandiri).
  "QRELS"    -> nilai akhir putaran 1 (P1 + adjudikasi) + putaran 2 (P1/P2 + adjudikasi2) -> aturan penggantian
                -> daftar kueri final, qrels_unit.txt, qrels_pasal.txt, kappa kedua putaran.
                Bila nilai P1/P2 putaran 2 berbeda dan adjudikasi2 belum ada: dibuat adjudikasi2_P1_P2.xlsx, berhenti.
  "EVAL"     -> (membangun qrels seperti QRELS) + metrik 35 run pada kueri final, tingkat unit & pasal:
                nDCG@10, nDCG'@10 (condensed, Sakai 2007), MRR@10, AP@100, Recall@100, judged@10;
                uji acak berpasangan S2..S5 vs S1 per sistem (koreksi Holm); rekap per strata.

INPUT (Add Input di Kaggle)
  1. dataset parquet_v5 (korpus.parquet, dokumen.parquet)             -> teks unit untuk lembar putaran 2
  2. hasil TAHAP 4 v2 (penuh_qtopik_v3/qwen3-14b/query_kandidat.csv)   -> teks kueri, topik, status, strata
  3. hasil_pool_v2 (BEKU): runs/*.trec (35), meta_pool.json, pool/pool_putaran1.csv, pool/kunci_penilai.csv,
     pool/penilaian_P1.xlsx & pool/penilaian_P2.xlsx (SUDAH dinilai), pool/adjudikasi_P1_P2_P3_final.xlsx
  4. (QRELS/EVAL) penilaian2_P1*.xlsx & penilaian2_P2*.xlsx yang sudah dinilai (+ adjudikasi2*.xlsx bila diminta)

ATURAN PENGGANTIAN (ditetapkan 30 Nov 2026, SEBELUM melihat penilaian putaran 2):
  Untuk tiap topik, kueri gagal (urut query_id) diganti oleh kueri cadangan topik itu menurut urutan keluaran model
  (urutan_lolos) yang punya >= 1 unit bernilai akhir >= 1. Cadangan lain tidak dipakai (paling banyak 2 kueri per
  topik). Bila cadangan habis, slot dibiarkan kosong dan dilaporkan.

Run TIDAK dihitung ulang: semua mode membaca runs/*.trec beku (pembulatan fp16 GPU dapat menggeser peringkat
skor yang hampir seri). Pool putaran 1 disusun ulang dari run beku dan WAJIB identik dengan pool_putaran1.csv.
"""
import os, re, sys, glob, json, time, hashlib, platform, datetime
import numpy as np
import pandas as pd

# ============================================================
# KONFIGURASI
# ============================================================
MODE = "PUTARAN2"                     # "PUTARAN2" | "QRELS" | "EVAL"
SEED = 42
DIR_INPUT, DIR_KERJA = "/kaggle/input", "/kaggle/working"
if not os.path.isdir(DIR_INPUT):      # uji lokal
    DIR_INPUT, DIR_KERJA = "input", "working"
OUT = os.path.join(DIR_KERJA, "hasil_tahap7")

SHA_BERKAS_KORPUS = "686950bca341e8d5a87ff3abab4e1c6ef181f3fcca25ea3607b9d12a5801eaf4"
SHA_ISI_KORPUS = "e17d3b63d1c7869db7d2afe441f92db9682817e77b68e1c6b383414a2bd77649"
HARAPAN_UNIT = 198_815
HASH_PROMPT_QTOPIK = "4d5c00f2546598a84a74faa936a732b9103d7ae9ee09d7cc13660a753a356e0a"   # qtopik_v3
N_RUN = 35
TOP_K = 100
SKENARIO = ["S1", "S2", "S3", "S4", "S5"]
SISTEM = ["bm25", "bge_m3", "jina_v3", "indogovbert_c2", "indogovbert_c1", "cahya_bert", "mbert_uncased"]
K_EVAL, K_RECALL = 10, 100
N_PERMUTASI = 10_000
CATATAN_BAKU = ["lembaga lain", "aturan umum", "sebagian", "rujukan", "ragu"]

P = lambda *a: os.path.join(OUT, *a)
WAKTU = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def log(*a):
    print(f"[{datetime.datetime.now():%H:%M:%S}]", *a, flush=True)


def henti(pesan):
    sys.exit("BERHENTI: " + pesan)


def sha256_berkas(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cari(pola, wajib=True, ket=""):
    k = sorted(p for p in glob.glob(os.path.join(DIR_INPUT, "**", pola), recursive=True))
    if not k and wajib:
        henti(f"{pola} tidak ditemukan di {DIR_INPUT}. {ket}")
    return k


# ============================================================
# [0] MUAT MASUKAN
# ============================================================
def muat_kueri():
    pilih = []
    for p in cari("query_kandidat.csv", ket="Tambahkan hasil TAHAP 4 v2 (penuh_qtopik_v3/qwen3-14b/)."):
        q = pd.read_csv(p, encoding="utf-8-sig")
        if "hash_prompt" in q.columns and (q["hash_prompt"] == HASH_PROMPT_QTOPIK).all() and len(q) >= 300:
            pilih.append((p, q))
    if len(pilih) != 1:
        henti(f"harus tepat satu query_kandidat.csv PENUH qtopik_v3, ditemukan {len(pilih)}")
    p, q = pilih[0]
    if not (q["indeks_sha256_isi"] == SHA_ISI_KORPUS).all():
        henti("query_kandidat.csv dibuat dari indeks lain.")
    q = q[q["lolos_saringan"].astype(bool)].copy()
    q["status_pool"] = q["status_pool"].fillna("")
    return q.sort_values("query_id").reset_index(drop=True), p


def muat_hasil_pool_v2():
    """Folder hasil_pool_v2 beku: meta_pool.json + runs/*.trec (35) + pool/."""
    kand = [os.path.dirname(m) for m in cari("meta_pool.json", ket="Tambahkan dataset hasil_pool_v2.")
            if len(glob.glob(os.path.join(os.path.dirname(m), "runs", "*.trec"))) >= N_RUN]
    if len(kand) != 1:
        henti(f"harus tepat satu folder hasil_pool_v2 (meta_pool.json + runs/ {N_RUN} berkas), ditemukan {kand}")
    d = kand[0]
    meta = json.load(open(os.path.join(d, "meta_pool.json"), encoding="utf-8"))
    if meta.get("hash_prompt") != HASH_PROMPT_QTOPIK:
        henti("meta_pool.json bukan dari kueri qtopik_v3.")
    runs = {}
    for f in sorted(glob.glob(os.path.join(d, "runs", "*.trec"))):
        r = pd.read_csv(f, sep=" ", header=None, names=["q", "x", "u", "rank", "s", "tag"],
                        dtype={"q": str, "u": str})
        r = r.sort_values(["q", "rank"])
        runs[os.path.basename(f)[:-5]] = {qq: g["u"].tolist() for qq, g in r.groupby("q", sort=False)}
    if len(runs) != N_RUN:
        henti(f"jumlah run {len(runs)} != {N_RUN}")
    for rn, rr in runs.items():
        if len(rr) != 264 or min(len(v) for v in rr.values()) != TOP_K:
            henti(f"run {rn}: {len(rr)} kueri / panjang minimum {min(len(v) for v in rr.values())}")
    log(f"hasil_pool_v2: {d} | {len(runs)} run x 264 kueri x top-{TOP_K} | pool_run {len(meta['pool_run'])} "
        f"x kedalaman {meta['pool_kedalaman']}")
    return d, meta, runs


def susun_pool(runs, qids, daftar_run, kedalaman):
    rows = []
    for qid in qids:
        seen = {}
        for rn in daftar_run:
            for rank, u in enumerate(runs[rn][qid][:kedalaman], 1):
                d = seen.setdefault(u, dict(query_id=qid, unit_id=u, sumber=[], peringkat_terbaik=rank))
                d["sumber"].append(f"{rn}@{rank}")
                d["peringkat_terbaik"] = min(d["peringkat_terbaik"], rank)
        rows += list(seen.values())
    df = pd.DataFrame(rows)
    df["sumber"] = df["sumber"].map(";".join)
    return df


def baca_lembar(path):
    s = pd.read_excel(path, sheet_name="Penilaian")
    s = s.rename(columns={"kunci_unit": "unit_id"})
    return s[["query_id", "unit_id", "relevansi", "catatan"]].copy()


def pilih_lembar(pola, kunci_harap, nama):
    """Dari semua berkas yang cocok pola, ambil yang kuncinya = kunci_harap dan relevansinya terisi penuh."""
    ok, laporan = [], []
    for p in cari(pola, ket=f"Tambahkan {nama}."):
        try:
            s = baca_lembar(p)
        except Exception as e:
            laporan.append(f"{p}: tidak terbaca ({e})"); continue
        kunci = set(zip(s.query_id, s.unit_id))
        terisi = s.relevansi.notna().all()
        if kunci != kunci_harap:
            laporan.append(f"{p}: kunci tidak sama dengan pool ({len(kunci)} vs {len(kunci_harap)})"); continue
        if not terisi:
            laporan.append(f"{p}: {s.relevansi.isna().sum()} baris belum dinilai"); continue
        if not s.relevansi.isin([0, 1, 2]).all():
            henti(f"{p}: relevansi di luar 0/1/2")
        ok.append((p, s))
    if not ok:
        henti(f"{nama}: tidak ada lembar yang lengkap & cocok.\n  " + "\n  ".join(laporan))
    if len(ok) > 1 and any(not o[1].relevansi.equals(ok[0][1].relevansi) for o in ok[1:]):
        henti(f"{nama}: lebih dari satu lembar lengkap dengan nilai berbeda: {[o[0] for o in ok]}")
    s = ok[0][1].copy()
    s["relevansi"] = s.relevansi.astype(int)
    return ok[0][0], s


def kappa(a, b):
    from sklearn.metrics import cohen_kappa_score as ck
    a, b = np.asarray(a, int), np.asarray(b, int)
    return dict(n=len(a), setuju=round(float((a == b).mean()), 3), kappa=round(float(ck(a, b)), 3),
                kappa_linear=round(float(ck(a, b, weights="linear")), 3),
                kappa_kuadrat=round(float(ck(a, b, weights="quadratic")), 3),
                kappa_biner_rel1=round(float(ck(a >= 1, b >= 1)), 3),
                kappa_biner_rel2=round(float(ck(a == 2, b == 2)), 3))


def gabung_adjudikasi(p1, p2, pola_adj, nama):
    """Nilai akhir = nilai sama P1/P2; bila beda -> nilai_akhir di lembar adjudikasi. Kembalikan (akhir, beda, path)."""
    m = p1.merge(p2[["query_id", "unit_id", "relevansi", "catatan"]], on=["query_id", "unit_id"],
                 suffixes=("_P1", "_P2"))
    beda = m[m.relevansi_P1 != m.relevansi_P2]
    akhir = dict(zip(zip(m.query_id, m.unit_id), m.relevansi_P1))
    if beda.empty:
        return akhir, beda, None
    kunci_beda = set(zip(beda.query_id, beda.unit_id))
    for p in cari(pola_adj, wajib=False):
        a = pd.read_excel(p, sheet_name="Adjudikasi")
        if set(zip(a.query_id, a.kunci_unit)) != kunci_beda:
            continue
        if a.nilai_akhir.isna().any() or not a.nilai_akhir.isin([0, 1, 2]).all():
            henti(f"{p}: nilai_akhir belum lengkap / di luar 0/1/2")
        for qq, u, v in zip(a.query_id, a.kunci_unit, a.nilai_akhir):
            akhir[(qq, u)] = int(v)
        luar = ((a.nilai_akhir != a.nilai_P1) & (a.nilai_akhir != a.nilai_P2)).sum()
        if luar:
            log(f"  PERINGATAN {nama}: {luar} nilai_akhir di luar nilai P1/P2")
        return akhir, beda, p
    return None, beda, None


# ============================================================
# [1] LEMBAR PENILAIAN (pedoman final)
# ============================================================
PEDOMAN = [
    ("SKALA", ""),
    ("2 = menjawab langsung", "Unit ini SENDIRI memuat jawaban utuh atas kueri; cukup dibaca unit ini saja."),
    ("1 = relevan sebagian", "Unit memuat SEBAGIAN dari jawaban: salah satu syarat, langkah, atau kelompok, atau informasi "
                             "yang harus digabung dengan unit lain. Kesamaan topik saja TIDAK cukup."),
    ("0 = tidak relevan", "Unit tidak memuat bagian dari jawaban, walaupun topiknya mirip. Definisi, tujuan, ruang "
                          "lingkup, kewajiban pelaporan, dan sanksi bernilai 0, kecuali hal itu yang ditanyakan."),
    ("", ""), ("ATURAN", ""),
    ("A1 Lembaga", "Kueri menyebut lembaga tertentu: unit dari peraturan lembaga itu dinilai menurut isi; unit dari "
                   "peraturan yang hanya berlaku bagi lembaga LAIN = 0 (catatan 'lembaga lain'); unit dari peraturan "
                   "umum yang juga berlaku bagi lembaga itu dinilai menurut isi (catatan 'aturan umum'). "
                   "Kueri TIDAK menyebut lembaga: unit dari peraturan mana pun boleh 1/2."),
    ("A2 Rujukan", "Unit merujuk ayat/pasal lain ('sebagaimana dimaksud pada ayat (1)'): pastikan dulu hal yang "
                   "dirujuk lewat kolom 'dokumen' dan 'letak'. Nilai 2 hanya bila hal yang dirujuk sesuai kueri. "
                   "Bila tidak dapat dipastikan: 1, catatan 'rujukan'."),
    ("A3 Kelengkapan", "Bila unit MENYATAKAN jawabannya juga mencakup pasal lain ('selain memenuhi syarat ... Pasal X'), "
                       "atau 'letak' menunjukkan unit hanya SATU jenis dari beberapa jenis yang ditanyakan "
                       "(mis. 'Paragraf 1 Syarat Materiil'): 1, catatan 'sebagian'."),
    ("A4 Potongan pasal", "Unit berkode _B1, _B2, ... adalah potongan satu pasal panjang. Nilai menurut isi yang ada: "
                          "boleh 2 bila potongan itu memuat inti jawaban."),
    ("A5 Subjek/tahap", "Unit yang mengatur subjek atau tahap lain dari yang ditanyakan (mis. pemegang izin yang sudah "
                        "berproduksi, padahal kueri tentang perusahaan baru) dinilai menurut bagian yang benar-benar "
                        "menjawab; bila tidak ada, 0."),
    ("A6 Penilaian absolut", "Nilai setiap unit terhadap kueri, BUKAN dibandingkan dengan unit lain di lembar ini. "
                             "Bila korpus tidak memuat jawaban utuh, memang tidak ada unit bernilai 2."),
    ("A7 Ragu", "Pilih nilai yang lebih rendah dan tulis alasannya: 'ragu: <alasan singkat>'."),
    ("", ""), ("CATATAN BAKU", "Kosongkan untuk 0 dan 2 yang jelas. Lebih dari satu: pisahkan dengan titik koma."),
    ("lembaga lain", "-> nilai 0"), ("aturan umum", "-> nilai 1 atau 2"), ("sebagian", "-> nilai 1"),
    ("rujukan", "-> nilai 1"), ("ragu: <alasan>", "-> nilai yang lebih rendah"),
    ("", ""), ("CONTOH (dari putaran 1)", ""),
    ("Statuta ISI Surakarta untuk kueri UIN Palangka Raya", "0, 'lembaga lain'"),
    ("Syarat Direksi BUMN, Pasal 3 (syarat materiil saja)", "1, 'sebagian' (A3)"),
    ("Pasal 105 ayat (2): hanya kategori persyaratan, kueri tentang cara melengkapi kekurangan", "0"),
    ("Pasal 100 ayat (2): kelengkapan pemegang izin yang sudah berproduksi, kueri tentang perusahaan baru", "0 (A5)"),
    ("Pasal 54 butir b: koreksi draf naskah oleh pejabat, kueri tentang naskah yang belum sesuai", "1, 'sebagian'"),
    ("Pasal 20 huruf a–m (_B1): tugas induk organisasi cabang olahraga dalam pembinaan atlet", "2 (A4)"),
    ("Definisi istilah untuk kueri tentang prosedur", "0"),
]


def jalur(r):
    return " > ".join(x for x in [r.get("buku"), r.get("bab"), r.get("bagian"), r.get("paragraf")]
                      if isinstance(x, str) and x.strip() and x.lower() != "nan")


def lembar(path, data, judul, catatan_atas):
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
    from openpyxl.worksheet.datavalidation import DataValidation
    A = "Arial"
    N, Bf = Font(name=A, size=10), Font(name=A, bold=True, size=10)
    H, HF, YF = Font(name=A, bold=True, color="FFFFFF"), PatternFill("solid", start_color="305496"), \
        PatternFill("solid", start_color="FFF2CC")
    QF = PatternFill("solid", start_color="DDEBF7")
    t = Side(style="thin", color="BFBFBF"); BR = Border(left=t, right=t, top=t, bottom=t)
    wrap = Alignment(wrap_text=True, vertical="top")
    wb = Workbook()
    p = wb.active; p.title = "Petunjuk"
    for r in [(judul, ""), ("", "")] + [(x, "") for x in catatan_atas] + [("", "")] + PEDOMAN + \
             [("", ""), ("Simpan tetap .xlsx, lalu unggah ke Drive (folder TAHAP 7).", "")]:
        p.append(list(r))
    p.column_dimensions["A"].width = 46; p.column_dimensions["B"].width = 110
    for row in p.iter_rows():
        for c in row:
            c.font, c.alignment = N, wrap
            if c.column == 1 and c.value in ("SKALA", "ATURAN", "CATATAN BAKU", "CONTOH (dari putaran 1)"):
                c.font = Font(name=A, bold=True, size=11)
    p.cell(1, 1).font = Font(name=A, bold=True, size=12)
    s = wb.create_sheet("Penilaian")
    s.append(["No", "query_id", "kueri", "kunci_unit", "dokumen", "letak", "teks_unit", "relevansi", "catatan"])
    for c in s[1]:
        c.font, c.fill, c.border = H, HF, BR
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    q_lama = None
    for i, r in enumerate(data.itertuples(index=False), 2):
        s.append([i - 1, r.query_id, r.query, r.unit_id, r.dokumen, r.letak, r.teks_unit, None, None])
        for c in range(1, 10):
            cell = s.cell(i, c); cell.font, cell.alignment, cell.border = N, wrap, BR
            if c in (8, 9):
                cell.fill = YF
            elif r.query_id != q_lama:
                cell.fill = QF
        s.cell(i, 8).alignment = Alignment(horizontal="center", vertical="top")
        q_lama = r.query_id
    for k, w in dict(A=6, B=9, C=36, D=16, E=30, F=26, G=80, H=10, I=24).items():
        s.column_dimensions[k].width = w
    n = len(data) + 1
    s.freeze_panes = "D2"; s.auto_filter.ref = f"A1:I{n}"
    dv = DataValidation(type="list", formula1='"0,1,2"', allow_blank=True, showErrorMessage=True,
                        errorTitle="Isi 0, 1, atau 2", error="Relevansi hanya boleh 0, 1, atau 2.")
    s.add_data_validation(dv); dv.add(f"H2:H{n}")
    k = wb.create_sheet("Rekap")
    R = f"Penilaian!$H$2:$H${n}"
    k.append(["Ukuran", "Nilai"])
    for a, b in [("Jumlah baris", f"=COUNTA(Penilaian!$B$2:$B${n})"), ("Sudah dinilai", f"=COUNT({R})"),
                 ("Belum dinilai", "=B2-B3"), ("", None), ("relevansi 2", f"=COUNTIF({R},2)"),
                 ("relevansi 1", f"=COUNTIF({R},1)"), ("relevansi 0", f"=COUNTIF({R},0)")]:
        k.append([a, b])
    for c in k[1]:
        c.font, c.fill = H, HF
    k.column_dimensions["A"].width = 30
    wb.save(path)


def lembar_adjudikasi(path, beda, teks):
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook(); p = wb.active; p.title = "Petunjuk"
    for x in [f"LEMBAR ADJUDIKASI PUTARAN 2 — {len(beda)} pasangan berbeda ({beda.query_id.nunique()} kueri)", "",
              "Kedua penilai bersama (atau promotor) mengisi kolom kuning nilai_akhir (0/1/2) dan alasan.",
              "Nilai asli P1/P2 JANGAN diubah (dipakai untuk kappa putaran 2). Pedoman: lihat lembar penilaian2."]:
        p.append([x])
    p.column_dimensions["A"].width = 120
    s = wb.create_sheet("Adjudikasi")
    s.append(["No", "query_id", "kueri", "kunci_unit", "dokumen", "letak", "teks_unit",
              "nilai_P1", "catatan_P1", "nilai_P2", "catatan_P2", "nilai_akhir", "alasan"])
    for c in s[1]:
        c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", start_color="305496")
    YF = PatternFill("solid", start_color="FFF2CC")
    for i, r in enumerate(beda.itertuples(index=False), 2):
        t = teks.loc[(r.query_id, r.unit_id)]
        s.append([i - 1, r.query_id, t["query"], r.unit_id, t["dokumen"], t["letak"], t["teks_unit"],
                  int(r.relevansi_P1), "" if pd.isna(r.catatan_P1) else r.catatan_P1,
                  int(r.relevansi_P2), "" if pd.isna(r.catatan_P2) else r.catatan_P2, None, None])
        for c in range(1, 14):
            s.cell(i, c).alignment = Alignment(wrap_text=True, vertical="top")
        s.cell(i, 12).fill = YF; s.cell(i, 13).fill = YF
    for k, w in dict(A=5, B=8, C=34, D=15, E=28, F=24, G=70, H=8, I=18, J=8, K=18, L=10, M=28).items():
        s.column_dimensions[k].width = w
    dv = DataValidation(type="list", formula1='"0,1,2"', allow_blank=True)
    s.add_data_validation(dv); dv.add(f"L2:L{len(beda) + 1}")
    wb.save(path)


# ============================================================
# [2] NILAI AKHIR PUTARAN 1 & PUTARAN 2
# ============================================================
def putaran1(d_pool, meta, runs, q):
    pool1 = pd.read_csv(os.path.join(d_pool, "pool", "pool_putaran1.csv"), encoding="utf-8-sig")
    q1 = sorted(pool1.query_id.unique())
    ulang = susun_pool(runs, q1, meta["pool_run"], meta["pool_kedalaman"])
    if set(zip(ulang.query_id, ulang.unit_id)) != set(zip(pool1.query_id, pool1.unit_id)):
        henti("pool putaran 1 yang disusun ulang dari runs/*.trec TIDAK identik dengan pool_putaran1.csv "
              "(run bukan versi beku?).")
    kunci1 = set(zip(pool1.query_id, pool1.unit_id))
    kp = pd.read_csv(os.path.join(d_pool, "pool", "kunci_penilai.csv"), encoding="utf-8-sig")
    kunci2 = set(zip(kp[kp.penilai2].query_id, kp[kp.penilai2].unit_id))
    p_a, a = pilih_lembar("penilaian_P1*.xlsx", kunci1, "penilaian_P1 putaran 1 (sudah dinilai)")
    p_b, b = pilih_lembar("penilaian_P2*.xlsx", kunci2, "penilaian_P2 putaran 1 (sudah dinilai)")
    m = a.merge(b[["query_id", "unit_id", "relevansi"]], on=["query_id", "unit_id"], suffixes=("_P1", "_P2"))
    k1 = kappa(m.relevansi_P1, m.relevansi_P2)
    akhir_o, beda, p_adj = gabung_adjudikasi(a[a.set_index(["query_id", "unit_id"]).index.isin(kunci2)], b,
                                             "adjudikasi_P1_P2_P3_final*.xlsx", "putaran 1")
    if akhir_o is None:
        henti(f"adjudikasi putaran 1 ({len(beda)} pasangan) tidak ditemukan / kuncinya tidak cocok.")
    nilai = dict(zip(zip(a.query_id, a.unit_id), a.relevansi))
    nilai.update(akhir_o)
    log(f"putaran 1: P1 {p_a} | P2 {p_b} | adjudikasi {p_adj} ({len(beda)} pasangan) | kappa {k1['kappa']}")
    info = dict(P1=p_a, P2=p_b, adjudikasi=p_adj, n_pasangan=len(nilai), n_adjudikasi=len(beda), kappa=k1)
    return pool1, nilai, info


def kueri_gagal(q1_ids, nilai):
    ada = {qq for (qq, u), v in nilai.items() if v >= 1}
    return [x for x in q1_ids if x not in ada]


def cadangan_untuk(q, gagal):
    top = q.set_index("query_id").loc[gagal, "topic_id"].unique().tolist()
    c = q[(q.status_pool == "cadangan") & q.topic_id.isin(top)].sort_values(["topic_id", "urutan_lolos"])
    return c, top


# ============================================================
# [3] MODE PUTARAN2
# ============================================================
def muat_korpus():
    kand = cari("korpus.parquet", ket="Tambahkan dataset parquet_v5.")
    kand = [p for p in kand if "parquet_v5" in p.split(os.sep)] or kand
    p = kand[0]
    if sha256_berkas(p) != SHA_BERKAS_KORPUS:
        henti(f"sha256 {p} bukan korpus beku.")
    K = pd.read_parquet(p, columns=["unit_id", "parent_id", "ID_Dokumen", "tag", "buku", "bab", "bagian", "paragraf",
                                    "text_s1"])
    if len(K) != HARAPAN_UNIT:
        henti(f"korpus {len(K)} baris")
    D = pd.read_parquet(cari("dokumen.parquet")[0], columns=["ID", "judul_korpus"])
    return K.set_index("unit_id"), dict(zip(D["ID"].astype(int), D["judul_korpus"])), p


def mode_putaran2():
    t0 = time.time()
    q, p_q = muat_kueri()
    d_pool, meta, runs = muat_hasil_pool_v2()
    pool1, nilai1, info1 = putaran1(d_pool, meta, runs, q)
    q1 = sorted(pool1.query_id.unique())
    gagal = kueri_gagal(q1, nilai1)
    cad, top = cadangan_untuk(q, gagal)
    log(f"kueri gagal: {len(gagal)} {gagal} | topik {top} | cadangan {len(cad)}")
    if cad.empty:
        henti("tidak ada kueri cadangan untuk topik yang gagal.")
    pool2 = susun_pool(runs, cad.query_id.tolist(), meta["pool_run"], meta["pool_kedalaman"])
    K, judul, p_k = muat_korpus()
    tak = set(pool2.unit_id) - set(K.index)
    if tak:
        henti(f"{len(tak)} unit pool tidak ada di korpus.")
    pool2["dokumen"] = [judul.get(int(K.at[u, "ID_Dokumen"]), "") for u in pool2.unit_id]
    pool2["letak"] = [" | ".join(x for x in [jalur(K.loc[u]), str(K.at[u, "tag"])] if x and x != "nan")
                      for u in pool2.unit_id]
    pool2["teks_unit"] = [str(K.at[u, "text_s1"]) for u in pool2.unit_id]
    pool2["parent_id"] = [K.at[u, "parent_id"] for u in pool2.unit_id]
    pool2 = pool2.merge(cad[["query_id", "query", "topic_id", "ID_Dokumen", "strata", "urutan_lolos"]], on="query_id")
    rng = np.random.default_rng(SEED)
    pool2["acak"] = rng.random(len(pool2))
    pool2 = pool2.sort_values(["query_id", "acak"]).drop(columns="acak").reset_index(drop=True)
    os.makedirs(P("putaran2"), exist_ok=True)
    pool2.to_csv(P("putaran2", "pool_putaran2.csv"), index=False, encoding="utf-8-sig")
    peta = []
    for tp in top:
        g = [x for x in gagal if q.set_index("query_id").at[x, "topic_id"] == tp]
        c = cad[cad.topic_id == tp]
        peta.append(dict(topic_id=tp, kueri_gagal=";".join(g), n_gagal=len(g),
                         cadangan_urut=";".join(c.query_id), n_cadangan=len(c)))
    peta = pd.DataFrame(peta)
    peta.to_csv(P("putaran2", "daftar_penggantian.csv"), index=False, encoding="utf-8-sig")
    atas = [f"Putaran 2: {pool2.query_id.nunique()} kueri cadangan (pengganti kueri yang tidak punya unit relevan di "
            f"putaran 1), {len(pool2)} pasangan.",
            "Yang diisi: HANYA kolom kuning 'relevansi' (0/1/2) dan 'catatan' di lembar 'Penilaian'.",
            "Baris dikelompokkan per kueri (pita biru = kueri baru). Urutan unit ACAK; asal sistem & peringkat disembunyikan."]
    for pn in ("P1", "P2"):
        lembar(P("putaran2", f"penilaian2_{pn}.xlsx"), pool2,
               f"LEMBAR PENILAIAN RELEVANSI PUTARAN 2 — PENILAI {pn[1]} | {pool2.query_id.nunique()} kueri, "
               f"{len(pool2)} pasangan",
               atas + ["Kedua penilai menilai SEMUA pasangan secara MANDIRI (tanpa melihat lembar penilai lain); "
                       "hasilnya dipakai untuk Cohen's kappa putaran 2."])
    uk = pool2.groupby("query_id").size()
    L = [f"TAHAP 7 — PUTARAN 2 | {WAKTU}", f"kueri : {p_q}", f"pool  : {d_pool} (run beku, POOL_RUN {len(meta['pool_run'])}"
         f" x kedalaman {meta['pool_kedalaman']}; pool putaran 1 disusun ulang = identik)", f"korpus: {p_k}", "",
         f"PUTARAN 1: {len(q1)} kueri, {info1['n_pasangan']} pasangan, adjudikasi {info1['n_adjudikasi']}",
         f"  kappa (2 penilai, {info1['kappa']['n']} pasangan): " + ", ".join(f"{k} {v}" for k, v in info1['kappa'].items()),
         f"  kueri tanpa unit relevan: {len(gagal)} -> {', '.join(gagal)}", "",
         "PENGGANTIAN (aturan: cadangan pertama menurut urutan_lolos yang punya >= 1 unit relevan):",
         peta.to_string(index=False), "",
         f"POOL PUTARAN 2: {pool2.query_id.nunique()} kueri, {len(pool2)} pasangan (per kueri median {uk.median():.0f}, "
         f"min {uk.min()}, maks {uk.max()})",
         "  " + ", ".join(f"{a} {b}" for a, b in uk.items()),
         "  Lembar: putaran2/penilaian2_P1.xlsx & penilaian2_P2.xlsx (isi sama; kedua penilai menilai semua).",
         "", f"Waktu {time.time() - t0:.0f} dtk. Python {platform.python_version()}, pandas {pd.__version__}"]
    open(P("putaran2", "ringkasan_putaran2.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(dict(mode=MODE, waktu=WAKTU, kueri=p_q, hasil_pool=d_pool, pool_run=meta["pool_run"],
                   pool_kedalaman=meta["pool_kedalaman"], seed=SEED, putaran1=info1, kueri_gagal=gagal,
                   cadangan=cad.query_id.tolist(),
                   aturan_penggantian="per topik, kueri gagal (urut query_id) diganti cadangan pertama menurut "
                                      "urutan_lolos yang punya >=1 unit bernilai akhir >=1; paling banyak 2 kueri/topik"),
              open(P("putaran2", "meta_putaran2.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n".join(L))
    log(f"SELESAI -> {P('putaran2')} (unduh folder putaran2/)")


# ============================================================
# [4] QRELS
# ============================================================
def kunci_pasal(u):
    return "_".join(str(u).split("_")[:2])


def bangun_qrels():
    q, p_q = muat_kueri()
    d_pool, meta, runs = muat_hasil_pool_v2()
    pool1, nilai1, info1 = putaran1(d_pool, meta, runs, q)
    q1 = sorted(pool1.query_id.unique())
    gagal = kueri_gagal(q1, nilai1)
    cad, top = cadangan_untuk(q, gagal)
    pool2 = susun_pool(runs, cad.query_id.tolist(), meta["pool_run"], meta["pool_kedalaman"])
    kunci_p2 = set(zip(pool2.query_id, pool2.unit_id))
    p_a, a = pilih_lembar("penilaian2_P1*.xlsx", kunci_p2, "penilaian2_P1 (putaran 2, sudah dinilai)")
    p_b, b = pilih_lembar("penilaian2_P2*.xlsx", kunci_p2, "penilaian2_P2 (putaran 2, sudah dinilai)")
    m = a.merge(b[["query_id", "unit_id", "relevansi"]], on=["query_id", "unit_id"], suffixes=("_P1", "_P2"))
    k2 = kappa(m.relevansi_P1, m.relevansi_P2)
    akhir2, beda2, p_adj2 = gabung_adjudikasi(a, b, "adjudikasi2*.xlsx", "putaran 2")
    if akhir2 is None:
        os.makedirs(P("putaran2"), exist_ok=True)
        t = pd.read_excel(p_a, sheet_name="Penilaian").rename(columns={"kunci_unit": "unit_id", "kueri": "query"})
        t = t.set_index(["query_id", "unit_id"])
        lembar_adjudikasi(P("putaran2", "adjudikasi2_P1_P2.xlsx"), beda2, t)
        henti(f"putaran 2: kappa {k2['kappa']} (linear {k2['kappa_linear']}); {len(beda2)} pasangan berbeda. "
              f"Lembar adjudikasi dibuat: {P('putaran2', 'adjudikasi2_P1_P2.xlsx')}. Isi nilai_akhir, unggah sebagai "
              f"input (nama adjudikasi2*.xlsx), lalu jalankan lagi.")
    # aturan penggantian
    rel2 = {qq for (qq, u), v in akhir2.items() if v >= 1}
    qi = q.set_index("query_id")
    pengganti, kosong, rinci = {}, [], []
    for tp in top:
        g = [x for x in gagal if qi.at[x, "topic_id"] == tp]
        c = cad[cad.topic_id == tp].query_id.tolist()
        lolos = [x for x in c if x in rel2]
        for i, x in enumerate(g):
            if i < len(lolos):
                pengganti[x] = lolos[i]
            else:
                kosong.append(x)
        rinci.append(dict(topic_id=tp, gagal=";".join(g), cadangan=";".join(c),
                          cadangan_relevan=";".join(lolos), dipakai=";".join(lolos[:len(g)])))
    final = [x for x in q1 if x not in gagal] + sorted(pengganti.values())
    dk = qi.loc[final, ["topic_id", "ID_Dokumen", "strata", "query", "overlap_judul"]].reset_index()
    dk["putaran"] = [2 if x in pengganti.values() else 1 for x in dk.query_id]
    inv = {v: k for k, v in pengganti.items()}
    dk["menggantikan"] = [inv.get(x, "") for x in dk.query_id]
    dk = dk.sort_values("query_id").reset_index(drop=True)
    nilai = {**nilai1, **akhir2}
    qr = pd.DataFrame([(qq, u, v) for (qq, u), v in nilai.items() if qq in set(final)],
                      columns=["query_id", "unit_id", "rel"]).sort_values(["query_id", "unit_id"])
    qr["pasal"] = qr.unit_id.map(kunci_pasal)
    qp = qr.groupby(["query_id", "pasal"], as_index=False).rel.max()
    info = dict(kueri=p_q, hasil_pool=d_pool, putaran1=info1,
                putaran2=dict(P1=p_a, P2=p_b, adjudikasi=p_adj2, n_pasangan=len(kunci_p2), n_adjudikasi=len(beda2),
                              kappa=k2),
                kueri_gagal=gagal, pengganti=pengganti, slot_kosong=kosong, rinci_penggantian=rinci,
                n_kueri_final=len(final))
    return q, runs, dk, qr, qp, info


def tulis_qrels(dk, qr, qp, info):
    os.makedirs(P("qrels"), exist_ok=True)
    with open(P("qrels", "qrels_unit.txt"), "w", encoding="utf-8") as f:
        for r in qr.itertuples(index=False):
            f.write(f"{r.query_id} 0 {r.unit_id} {int(r.rel)}\n")
    with open(P("qrels", "qrels_pasal.txt"), "w", encoding="utf-8") as f:
        for r in qp.itertuples(index=False):
            f.write(f"{r.query_id} 0 {r.pasal} {int(r.rel)}\n")
    dk.to_csv(P("qrels", "daftar_kueri_final.csv"), index=False, encoding="utf-8-sig")
    g = qr.groupby("query_id").rel
    rel = g.apply(lambda s: (s >= 1).sum()); dua = g.apply(lambda s: (s == 2).sum())
    k1, k2 = info["putaran1"]["kappa"], info["putaran2"]["kappa"]
    L = [f"TAHAP 7 — QRELS | {WAKTU}",
         f"putaran 1: {info['putaran1']['n_pasangan']} pasangan; adjudikasi {info['putaran1']['n_adjudikasi']} "
         f"({info['putaran1']['adjudikasi']})",
         "  kappa putaran 1: " + ", ".join(f"{k} {v}" for k, v in k1.items()),
         f"putaran 2: {info['putaran2']['n_pasangan']} pasangan; adjudikasi {info['putaran2']['n_adjudikasi']}",
         "  kappa putaran 2: " + ", ".join(f"{k} {v}" for k, v in k2.items()), "",
         f"kueri gagal putaran 1 ({len(info['kueri_gagal'])}): {', '.join(info['kueri_gagal'])}",
         "pengganti: " + (", ".join(f"{a}->{b}" for a, b in info["pengganti"].items()) or "-"),
         "slot kosong (cadangan habis/tidak relevan): " + (", ".join(info["slot_kosong"]) or "-"),
         pd.DataFrame(info["rinci_penggantian"]).to_string(index=False), "",
         f"KUERI FINAL: {len(dk)} (putaran 1: {(dk.putaran == 1).sum()}, putaran 2: {(dk.putaran == 2).sum()}) | "
         f"topik {dk.topic_id.nunique()} | strata {dk.strata.value_counts().to_dict()}",
         f"qrels_unit : {len(qr)} pasangan | rel 0/1/2 = {qr.rel.value_counts().reindex([0, 1, 2], fill_value=0).tolist()} | "
         f"unit relevan per kueri median {rel.median():.0f} (min {rel.min()}, maks {rel.max()}) | "
         f"kueri dengan nilai 2: {(dua > 0).sum()}",
         f"qrels_pasal: {len(qp)} pasangan | rel 0/1/2 = {qp.rel.value_counts().reindex([0, 1, 2], fill_value=0).tolist()}"]
    open(P("qrels", "ringkasan_qrels.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(dict(waktu=WAKTU, **{k: v for k, v in info.items()}), open(P("qrels", "meta_qrels.json"), "w",
              encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
    print("\n".join(L))


def mode_qrels():
    q, runs, dk, qr, qp, info = bangun_qrels()
    tulis_qrels(dk, qr, qp, info)
    log(f"SELESAI -> {P('qrels')}")


# ============================================================
# [5] EVAL
# ============================================================
def metrik_satu(rank, judg, k=K_EVAL, kr=K_RECALL):
    """rank: daftar id terurut; judg: {id: rel} untuk kueri ini (semua yang dinilai, termasuk 0)."""
    rels = sorted((v for v in judg.values() if v > 0), reverse=True)
    n_rel = sum(1 for v in judg.values() if v >= 1)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    idcg = float(np.sum(np.array(rels[:k], float) * disc[:len(rels[:k])])) if rels else 0.0

    def ndcg(lst):
        g = np.array([judg.get(u, 0) for u in lst[:k]], float)
        return float(np.sum(g * disc[:len(g)]) / idcg) if idcg > 0 else 0.0
    top = rank[:kr]
    hit = [judg.get(u, 0) >= 1 for u in top]
    mrr = next((1.0 / (i + 1) for i, h in enumerate(hit[:k]) if h), 0.0)
    ap, c = 0.0, 0
    for i, h in enumerate(hit):
        if h:
            c += 1; ap += c / (i + 1)
    return dict(ndcg10=ndcg(rank), ndcg10_kondensasi=ndcg([u for u in rank if u in judg]), mrr10=mrr,
                ap100=ap / n_rel if n_rel else 0.0, recall100=c / n_rel if n_rel else 0.0,
                judged10=float(np.mean([u in judg for u in rank[:k]])))


def ke_pasal(lst):
    seen, out = set(), []
    for u in lst:
        p = kunci_pasal(u)
        if p not in seen:
            seen.add(p); out.append(p)
    return out


def uji_acak(a, b, rng, B=N_PERMUTASI):
    d = np.asarray(a) - np.asarray(b)
    obs = d.mean()
    tanda = rng.choice([-1.0, 1.0], size=(B, len(d)))
    perm = (tanda * d).mean(1)
    return float(obs), float((np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (B + 1))


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def mode_eval():
    t0 = time.time()
    q, runs, dk, qr, qp, info = bangun_qrels()
    tulis_qrels(dk, qr, qp, info)
    final = dk.query_id.tolist()
    J_u = {qq: dict(zip(g.unit_id, g.rel)) for qq, g in qr.groupby("query_id")}
    J_p = {qq: dict(zip(g.pasal, g.rel)) for qq, g in qp.groupby("query_id")}
    baris = []
    for rn, rr in runs.items():
        sis, S = rn.split("__")
        for qq in final:
            for tingkat, lst, J in (("unit", rr[qq], J_u[qq]), ("pasal", ke_pasal(rr[qq]), J_p[qq])):
                baris.append(dict(run=rn, sistem=sis, skenario=S, query_id=qq, tingkat=tingkat, **metrik_satu(lst, J)))
    pk = pd.DataFrame(baris).merge(dk[["query_id", "strata", "putaran"]], on="query_id")
    os.makedirs(P("eval"), exist_ok=True)
    pk.to_csv(P("eval", "metrik_per_kueri.csv"), index=False, encoding="utf-8-sig")
    MET = ["ndcg10", "ndcg10_kondensasi", "mrr10", "ap100", "recall100", "judged10"]
    pr = pk.groupby(["tingkat", "run", "sistem", "skenario"], as_index=False)[MET].mean()
    pr.to_csv(P("eval", "metrik_per_run.csv"), index=False, encoding="utf-8-sig")
    # uji S2..S5 vs S1 per sistem (nDCG@10 & nDCG'@10), Holm di seluruh 28 uji per (tingkat, metrik)
    rng = np.random.default_rng(SEED)
    uji = []
    for tingkat in ("unit", "pasal"):
        for met in ("ndcg10", "ndcg10_kondensasi"):
            blok = []
            for sis in SISTEM:
                base = pk[(pk.tingkat == tingkat) & (pk.run == f"{sis}__S1")].set_index("query_id")[met].loc[final]
                for S in SKENARIO[1:]:
                    x = pk[(pk.tingkat == tingkat) & (pk.run == f"{sis}__{S}")].set_index("query_id")[met].loc[final]
                    selisih, p = uji_acak(x.values, base.values, rng)
                    blok.append(dict(tingkat=tingkat, metrik=met, sistem=sis, skenario=S, rerata_S1=base.mean(),
                                     rerata=x.mean(), selisih=selisih, p=p,
                                     menang=int((x.values > base.values).sum()), kalah=int((x.values < base.values).sum())))
            ph = holm([b_["p"] for b_ in blok])
            for b_, h in zip(blok, ph):
                b_["p_holm"] = h; b_["signifikan_0.05"] = bool(h < 0.05)
            uji += blok
    uji = pd.DataFrame(uji)
    uji.to_csv(P("eval", "uji_vs_S1.csv"), index=False, encoding="utf-8-sig")
    strata = pk.groupby(["tingkat", "run", "strata"], as_index=False)["ndcg10"].mean()
    strata.to_csv(P("eval", "ndcg10_per_strata.csv"), index=False, encoding="utf-8-sig")

    def tabel(tingkat, met):
        t = pr[pr.tingkat == tingkat].pivot(index="sistem", columns="skenario", values=met).reindex(SISTEM)[SKENARIO]
        return t.round(3).to_string()
    L = [f"TAHAP 7 — EVAL | {WAKTU} | {len(final)} kueri final, {N_RUN} run",
         "Metrik: gain linear (0/1/2) seperti trec_eval; nDCG'@10 = daftar kondensasi (unit belum dinilai dibuang); "
         "MRR/AP/Recall memakai rel >= 1. Tingkat pasal: unit dipetakan ke pasal (MaxP), duplikat dibuang.", ""]
    for tingkat in ("unit", "pasal"):
        for met, nama in (("ndcg10", "nDCG@10"), ("ndcg10_kondensasi", "nDCG'@10"), ("mrr10", "MRR@10"),
                          ("recall100", "Recall@100"), ("judged10", "judged@10")):
            L += [f"[{tingkat}] {nama}", tabel(tingkat, met), ""]
    for tingkat in ("unit", "pasal"):
        u = uji[(uji.tingkat == tingkat) & (uji.metrik == "ndcg10")]
        L += [f"[{tingkat}] nDCG@10: S2..S5 vs S1 (uji acak berpasangan {N_PERMUTASI} permutasi, Holm atas 28 uji)",
              u[["sistem", "skenario", "rerata_S1", "rerata", "selisih", "p", "p_holm", "menang", "kalah"]]
              .round(4).to_string(index=False), ""]
    s5 = strata[(strata.tingkat == "unit") & strata.run.str.endswith(("__S1", "__S5"))] \
        .pivot(index="run", columns="strata", values="ndcg10").round(3)
    L += ["[unit] nDCG@10 per strata (S1 & S5)", s5.to_string(), "",
          f"Waktu {time.time() - t0:.0f} dtk. Python {platform.python_version()}, pandas {pd.__version__}, "
          f"numpy {np.__version__}"]
    open(P("eval", "ringkasan_eval.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    log(f"SELESAI -> {P('eval')} dan {P('qrels')}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if MODE == "PUTARAN2":
        mode_putaran2()
    elif MODE == "QRELS":
        mode_qrels()
    elif MODE == "EVAL":
        mode_eval()
    else:
        sys.exit(f"MODE tidak dikenal: {MODE}")
