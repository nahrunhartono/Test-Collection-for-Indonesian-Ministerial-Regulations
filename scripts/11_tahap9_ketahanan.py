# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------------------------------
# English summary (comments, settings and messages below are in Indonesian; see GLOSSARY.md)
# Purpose: robustness analyses: topic-level randomization tests and topic bootstrap for Shapley values;
#   pool reusability by leave-one-run-out and leave-one-group-out (Kendall tau, score drop).
# Modes: SEMUA (real data) | UJI (synthetic). CPU. Input: hasil_tahap7/ (qrels, final queries), hasil_pool_v2/ (runs).
# Output: hasil_tahap9/{gambar/, tabel/, ringkasan_tahap9.txt}.
# ----------------------------------------------------------------------------------------------------
"""
tahap9_ketahanan.py — TAHAP 9: uji ketahanan (robustness) untuk reviewer LRE. Satu file, satu sel Kaggle (CPU).
Artikel: "Does Document Structure Matter? Zero-Shot Structure-Aware Retrieval and Shapley Attribution for
Indonesian Ministerial Regulations".

DUA ANALISIS (semua membaca run & qrels BEKU; tidak ada retrieval, embedding, atau penilaian baru):
  [A] UJI TINGKAT TOPIK. 154 kueri berasal dari 79 topik (kueri satu topik tidak saling bebas).
      * RQ1: S2..S5 vs S1 per sistem (28 uji). Uji acak berpasangan dengan pembalikan tanda PER TOPIK (semua kueri
        satu topik dibalik bersama; statistik = rerata per kueri, sama dengan efek yang dilaporkan). Holm atas 28.
      * Shapley: IK 95% bootstrap dengan menarik ulang TOPIK (semua kuerinya ikut); uji phi_judul vs phi_jalur dan uji
        interaksi dengan pembalikan tanda per topik; Holm atas 7 sistem.
      Versi tingkat kueri dihitung ulang berdampingan agar perbandingan apel-dengan-apel.
  [B] KELAYAKAN PAKAI ULANG KOLEKSI (pool reusability).
      * leave-one-run-out (LORO): untuk tiap run pembentuk pool (16), pasangan qrels yang HANYA disumbang run itu
        dibuang; nDCG@10 ke-35 run dihitung ulang; Kendall tau-b urutan 35 run (lengkap vs dikurangi) dan penurunan
        skor run yang dikeluarkan.
      * leave-one-group-out (LOGO): semua run pembentuk pool dari SATU sistem dikeluarkan sekaligus (7 sistem);
        penurunan = rerata atas kelima run sistem itu (S1..S5), yang mensimulasikan sistem baru utuh.
      Unit yang tidak lagi dinilai dianggap tidak relevan (nDCG@10, baku) dan dibuang (nDCG'@10, kondensasi).
      Acuan: tau >= 0,9 = urutan sistem praktis setara (Voorhees, 2000).

PEMERIKSAAN (BERHENTI bila gagal): 35 run x top-100; meta_pool.json berisi 16 run x kedalaman 5; pool yang disusun
ulang dari run beku untuk kueri final IDENTIK dengan pasangan di qrels_unit.txt; nDCG@10 hitung ulang = nilai di
metrik_per_kueri.csv (bila berkas itu ada).

INPUT (Add Input di Kaggle):
  1. hasil_tahap7  : qrels/qrels_unit.txt, qrels/daftar_kueri_final.csv  (+ eval/metrik_per_kueri.csv, opsional)
     ATAU hasil_tahap11_eval (qrels v2): folder qrels/ (+ kunci_putaran3.csv) dan eval/. Jangan keduanya sekaligus.
     Dengan qrels v2, pasangan putaran 3 dicatat bersama run penyumbangnya (S2/S4/S4p); LOGO ikut membuangnya.
  2. hasil_pool_v2 : runs/*.trec (35 berkas), meta_pool.json
KELUARAN: /kaggle/working/hasil_tahap9/{gambar/, tabel/, ringkasan_tahap9.txt}
  gambar/FigOR_topik.{pdf,eps,png}        -> Online Resource: IK Shapley & nilai p, tingkat kueri vs topik
  gambar/FigOR_reusabilitas.{pdf,eps,png} -> Online Resource: Kendall tau & penurunan skor (LORO & LOGO)
MODE: "SEMUA" (data asli) | "UJI" (data sintetis kecil, menguji alur tanpa input)
"""
import os, sys, glob, json, time, platform, datetime, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ============================================================
# KONFIGURASI
# ============================================================
MODE = "SEMUA"                        # "SEMUA" | "UJI"
BAHASA = "en"                          # "en" = teks gambar berbahasa Inggris | "id" = bahasa Indonesia
EN = {"Kontribusi terhadap nDCG@10 (IK 95%)": "Contribution to nDCG@10 (95% CI)", "φ judul": "φ$_\\mathregular{title}$",
      "φ jalur": "φ$_\\mathregular{path}$", "bootstrap kueri": "query bootstrap", "bootstrap topik": "topic bootstrap",
      "p Holm, pengacakan tingkat kueri": "Holm-adjusted p, query-level randomization",
      "p Holm, pengacakan tingkat topik": "Holm-adjusted p, topic-level randomization",
      "Kendall τ urutan 35 run (lengkap vs dikurangi)": "Kendall τ of the 35-run ranking (full vs reduced pool)",
      "Penurunan nDCG@10 sistem yang dikeluarkan": "nDCG@10 drop of the held-out system",
      "nDCG′@10 (kondensasi)": "nDCG′@10 (condensed)", "(semua)": "(all)"}


def TR(s):
    return EN.get(s, s) if BAHASA == "en" else s
SEED = 42
N_PERM, N_BOOT = 10_000, 10_000
DIR_INPUT, DIR_KERJA = "/kaggle/input", "/kaggle/working"
if not os.path.isdir(DIR_INPUT):      # uji lokal
    DIR_INPUT, DIR_KERJA = "input", "working"
OUT = os.path.join(DIR_KERJA, "hasil_tahap9")
N_RUN, TOP_K, K_EVAL = 35, 100, 10
SKENARIO = ["S1", "S2", "S3", "S4", "S5"]
SISTEM = ["bm25", "bge_m3", "jina_v3", "indogovbert_c2", "indogovbert_c1", "cahya_bert", "mbert_uncased"]
NAMA = {"bm25": "BM25", "bge_m3": "BGE-M3", "jina_v3": "jina-embeddings-v3", "indogovbert_c2": "IndoGovBERT-SC-C2",
        "indogovbert_c1": "IndoGovBERT-SC-C1", "cahya_bert": "cahya-BERT", "mbert_uncased": "mBERT"}
TAU_ACUAN = 0.9

P = lambda *a: os.path.join(OUT, *a)
WAKTU = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
RINGKAS = []


def log(*a):
    print(f"[{datetime.datetime.now():%H:%M:%S}]", *a, flush=True)


def catat(*baris):
    for b in baris:
        RINGKAS.append(str(b)); print(b, flush=True)


def henti(pesan):
    sys.exit("BERHENTI: " + pesan)


def cari(pola, wajib=True, ket=""):
    k = sorted(glob.glob(os.path.join(DIR_INPUT, "**", pola), recursive=True))
    if not k and wajib:
        henti(f"{pola} tidak ditemukan di {DIR_INPUT}. {ket}")
    return k


# ============================================================
# [0] MUAT & PERIKSA
# ============================================================
def muat():
    d = [os.path.dirname(m) for m in cari("meta_pool.json", ket="Tambahkan hasil_pool_v2.")
         if len(glob.glob(os.path.join(os.path.dirname(m), "runs", "*.trec"))) >= N_RUN]
    if len(d) != 1:
        henti(f"harus tepat satu folder hasil_pool_v2 (meta_pool.json + runs/ {N_RUN} berkas), ditemukan {d}")
    meta = json.load(open(os.path.join(d[0], "meta_pool.json"), encoding="utf-8"))
    pool_run, depth = meta.get("pool_run"), meta.get("pool_kedalaman")
    if not pool_run or depth is None:
        henti("meta_pool.json tidak memuat pool_run / pool_kedalaman.")
    runs = {}
    for f in sorted(glob.glob(os.path.join(d[0], "runs", "*.trec"))):
        r = pd.read_csv(f, sep=" ", header=None, names=["q", "x", "u", "rank", "s", "tag"], dtype={"q": str, "u": str})
        r = r.sort_values(["q", "rank"])
        runs[os.path.basename(f)[:-5]] = {qq: g["u"].tolist() for qq, g in r.groupby("q", sort=False)}
    if len(runs) != N_RUN:
        henti(f"jumlah run {len(runs)} != {N_RUN}")
    tak = [r for r in pool_run if r not in runs]
    if tak:
        henti(f"pool_run memuat run yang tidak ada di runs/: {tak}")
    pq = cari("qrels_unit.txt", ket="Tambahkan hasil_tahap7 (folder qrels/).")[0]
    qr = pd.read_csv(pq, sep=" ", header=None, names=["query_id", "x", "unit_id", "rel"], dtype={"query_id": str, "unit_id": str})
    dk = pd.read_csv(cari("daftar_kueri_final.csv")[0], encoding="utf-8-sig", dtype={"query_id": str})
    final = sorted(dk["query_id"].tolist())
    for rn, rr in runs.items():
        kurang = [qq for qq in final if qq not in rr or len(rr[qq]) < K_EVAL]
        if kurang:
            henti(f"run {rn}: {len(kurang)} kueri final tidak ada / kurang dari {K_EVAL} hasil")
    if set(qr.query_id) - set(final):
        henti("qrels memuat kueri di luar daftar_kueri_final.csv")
    log(f"hasil_pool_v2: {d[0]} | {len(runs)} run | pool {len(pool_run)} run x kedalaman {depth}")
    log(f"qrels: {pq} | {len(qr)} pasangan | {len(final)} kueri final | {dk.topic_id.nunique()} topik")
    return runs, pool_run, int(depth), qr, dk, final, d[0], pq


def sumbangan_pool(runs, pool_run, depth, final):
    """{(q,u): set(run penyumbang)} untuk kueri final. Bila qrels v2 (tahap 11) dipakai, pasangan putaran 3 ikut
    dengan run penyumbangnya (S2/S4/S4p BM25, BGE-M3, jina-v3; dari kunci_putaran3.csv)."""
    s = {}
    for qq in final:
        for rn in pool_run:
            for u in runs[rn][qq][:depth]:
                s.setdefault((qq, u), set()).add(rn)
    for (qq, u), src in PUTARAN3.items():
        if qq in set(final):
            s.setdefault((qq, u), set()).update(src)
    return s


PUTARAN3 = {}


def muat_putaran3():
    """kunci_putaran3.csv (tahap 11): pasangan tambahan di luar pool 16 run. Tidak ada -> qrels v1 (tahap 7)."""
    f = cari("kunci_putaran3.csv", wajib=False)
    if not f:
        return 0
    k = pd.read_csv(f[0], encoding="utf-8-sig", dtype={"query_id": str, "unit_id": str})
    for qq, u, sb in zip(k.query_id, k.unit_id, k.sumber):
        PUTARAN3[(qq, u)] = {x.split("@")[0] for x in str(sb).split(";")}
    log(f"qrels v2: {f[0]} | {len(PUTARAN3)} pasangan putaran 3 (S2/S4/S4p)")
    return len(PUTARAN3)


# ============================================================
# [1] METRIK (identik dengan tahap7_evaluasi.py)
# ============================================================
DISC = 1.0 / np.log2(np.arange(2, K_EVAL + 2))


def ndcg_satu(rank, judg):
    rels = sorted((v for v in judg.values() if v > 0), reverse=True)[:K_EVAL]
    idcg = float(np.sum(np.array(rels, float) * DISC[:len(rels)])) if rels else 0.0
    if idcg <= 0:
        return 0.0, 0.0
    g = np.array([judg.get(u, 0) for u in rank[:K_EVAL]], float)
    kd = [u for u in rank if u in judg][:K_EVAL]
    gk = np.array([judg[u] for u in kd], float)
    return float(np.sum(g * DISC[:len(g)]) / idcg), float(np.sum(gk * DISC[:len(gk)]) / idcg)


def nilai_semua(runs, J, final):
    """DataFrame [run, query_id, ndcg10, ndcg10_kondensasi] untuk qrels J = {q: {u: rel}}."""
    rows = []
    for rn, rr in runs.items():
        for qq in final:
            a, b = ndcg_satu(rr[qq], J.get(qq, {}))
            rows.append((rn, qq, a, b))
    return pd.DataFrame(rows, columns=["run", "query_id", "ndcg10", "ndcg10_kondensasi"])


def ke_J(qr):
    return {qq: dict(zip(g.unit_id, g.rel)) for qq, g in qr.groupby("query_id")}


# ============================================================
# [2] STATISTIK
# ============================================================
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def uji_tanda(d, grup, rng):
    """Uji acak pembalikan tanda; grup = label klaster (kueri sendiri -> tingkat kueri). Statistik = rerata d."""
    d = np.asarray(d, float)
    kode, inv = np.unique(grup, return_inverse=True)
    s = np.bincount(inv, weights=d, minlength=len(kode))
    obs = d.mean()
    tanda = rng.choice([-1.0, 1.0], size=(N_PERM, len(kode)))
    perm = tanda @ s / len(d)
    return float(obs), float((np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (N_PERM + 1))


def bootstrap_ik(x, grup, rng):
    x = np.asarray(x, float)
    kode, inv = np.unique(grup, return_inverse=True)
    s = np.bincount(inv, weights=x, minlength=len(kode)); n = np.bincount(inv, minlength=len(kode)).astype(float)
    idx = rng.integers(0, len(kode), size=(N_BOOT, len(kode)))
    m = s[idx].sum(1) / n[idx].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ============================================================
# [3] ANALISIS A — TINGKAT TOPIK
# ============================================================
def analisis_topik(M, dk, final):
    W = M.pivot(index="query_id", columns="run", values="ndcg10").loc[final]
    topik = dk.set_index("query_id").loc[final, "topic_id"].astype(str).values
    kueri = np.array(final)
    catat("", "=" * 100, "[A] UJI TINGKAT TOPIK "
          f"({len(final)} kueri, {len(set(topik))} topik; {N_PERM:,} pengacakan, {N_BOOT:,} bootstrap)", "=" * 100)
    # --- RQ1 ---
    rows = []
    for tingkat, grup in (("kueri", kueri), ("topik", topik)):
        rng = np.random.default_rng(SEED)
        blok = []
        for s in SISTEM:
            for S in SKENARIO[1:]:
                d = W[f"{s}__{S}"].values - W[f"{s}__S1"].values
                obs, p = uji_tanda(d, grup, rng)
                blok.append(dict(tingkat=tingkat, sistem=s, skenario=S, selisih=obs, p=p))
        for b, h in zip(blok, holm([b["p"] for b in blok])):
            b["p_holm"] = h
        rows += blok
    R = pd.DataFrame(rows)
    T = R.pivot_table(index=["sistem", "skenario"], columns="tingkat", values=["p_holm"]).droplevel(0, axis=1)
    T = T.reset_index().merge(R[R.tingkat == "kueri"][["sistem", "skenario", "selisih"]], on=["sistem", "skenario"])
    T["sig_kueri"] = T["kueri"] < 0.05; T["sig_topik"] = T["topik"] < 0.05
    T["berubah"] = T.sig_kueri != T.sig_topik
    T = T.rename(columns={"kueri": "p_holm_kueri", "topik": "p_holm_topik"})
    T["urut"] = T.sistem.map(SISTEM.index); T = T.sort_values(["urut", "skenario"]).drop(columns="urut")
    T.to_csv(P("tabel", "uji_rq1_kueri_vs_topik.csv"), index=False, encoding="utf-8-sig")
    catat("", "RQ1: nDCG@10 S2..S5 vs S1 (Holm atas 28 uji). '*' = p_holm < 0,05",
          T.assign(selisih=T.selisih.round(4), p_holm_kueri=T.p_holm_kueri.round(4), p_holm_topik=T.p_holm_topik.round(4))
          [["sistem", "skenario", "selisih", "p_holm_kueri", "p_holm_topik", "sig_kueri", "sig_topik", "berubah"]]
          .to_string(index=False),
          f"-> keputusan signifikansi yang berubah: {int(T.berubah.sum())} dari {len(T)}"
          + ("" if not T.berubah.any() else ": " + ", ".join(f"{a} {b}" for a, b in T[T.berubah][["sistem", "skenario"]].values)))
    # --- Shapley ---
    rows = []
    for tingkat, grup in (("kueri", kueri), ("topik", topik)):
        rng = np.random.default_rng(SEED)
        for s in SISTEM:
            v = {S: W[f"{s}__{S}"].values for S in SKENARIO}
            komp = dict(tag=v["S2"] - v["S1"], phi_jalur=0.5 * ((v["S3"] - v["S2"]) + (v["S5"] - v["S4"])),
                        phi_judul=0.5 * ((v["S4"] - v["S2"]) + (v["S5"] - v["S3"])),
                        interaksi=v["S5"] - v["S4"] - v["S3"] + v["S2"])
            r = dict(tingkat=tingkat, sistem=s)
            for k, x in komp.items():
                lo, hi = bootstrap_ik(x, grup, rng)
                r.update({k: float(x.mean()), f"{k}_ik_bawah": lo, f"{k}_ik_atas": hi,
                          f"{k}_ik_memuat_0": bool(lo <= 0 <= hi)})
            r["p_judul_vs_jalur"] = uji_tanda(komp["phi_judul"] - komp["phi_jalur"], grup, rng)[1]
            r["p_interaksi"] = uji_tanda(komp["interaksi"], grup, rng)[1]
            rows.append(r)
    Sh = pd.DataFrame(rows)
    for tingkat in ("kueri", "topik"):
        m = Sh.tingkat == tingkat
        for c in ("p_judul_vs_jalur", "p_interaksi"):
            Sh.loc[m, f"{c}_holm"] = holm(Sh.loc[m, c].values)
    Sh.to_csv(P("tabel", "shapley_kueri_vs_topik.csv"), index=False, encoding="utf-8-sig")
    kol = ["sistem", "phi_judul", "phi_judul_ik_bawah", "phi_judul_ik_atas", "phi_jalur", "phi_jalur_ik_bawah",
           "phi_jalur_ik_atas", "tag_ik_memuat_0", "p_judul_vs_jalur_holm", "p_interaksi_holm"]
    for tingkat in ("kueri", "topik"):
        catat("", f"SHAPLEY — IK bootstrap & uji tingkat {tingkat.upper()} (Holm atas 7 sistem)",
              Sh[Sh.tingkat == tingkat][kol].round(4).to_string(index=False))
    a, b = Sh[Sh.tingkat == "kueri"].set_index("sistem"), Sh[Sh.tingkat == "topik"].set_index("sistem")
    lebar = ((b.phi_judul_ik_atas - b.phi_judul_ik_bawah) / (a.phi_judul_ik_atas - a.phi_judul_ik_bawah)).mean()
    catat("", "Ringkas perubahan kueri -> topik:",
          f"  IK phi_judul melebar rata-rata {lebar:.2f}x",
          f"  IK phi_judul memuat 0: kueri {int(a.phi_judul_ik_memuat_0.sum())}/7, topik {int(b.phi_judul_ik_memuat_0.sum())}/7",
          f"  IK phi_jalur memuat 0: kueri {int(a.phi_jalur_ik_memuat_0.sum())}/7 "
          f"({', '.join(a.index[a.phi_jalur_ik_memuat_0]) or '-'}), topik {int(b.phi_jalur_ik_memuat_0.sum())}/7 "
          f"({', '.join(b.index[b.phi_jalur_ik_memuat_0]) or '-'})",
          f"  phi_judul > phi_jalur signifikan (Holm): kueri {int((a.p_judul_vs_jalur_holm < .05).sum())}/7, "
          f"topik {int((b.p_judul_vs_jalur_holm < .05).sum())}/7",
          f"  interaksi signifikan (Holm): kueri {int((a.p_interaksi_holm < .05).sum())}/7, "
          f"topik {int((b.p_interaksi_holm < .05).sum())}/7")
    return T, Sh


# ============================================================
# [4] ANALISIS B — REUSABILITAS POOL
# ============================================================
def analisis_reusabilitas(runs, pool_run, depth, qr, final, M_lengkap):
    from scipy.stats import kendalltau
    catat("", "=" * 100, f"[B] KELAYAKAN PAKAI ULANG POOL ({len(pool_run)} run pembentuk x kedalaman {depth}; "
          f"acuan Kendall tau >= {TAU_ACUAN})", "=" * 100)
    sumb = sumbangan_pool(runs, pool_run, depth, final)
    J_full = ke_J(qr)
    rel = {(a, b): v for a, b, v in zip(qr.query_id, qr.unit_id, qr.rel)}
    rata_full = M_lengkap.groupby("run")[["ndcg10", "ndcg10_kondensasi"]].mean()
    urut_run = list(rata_full.index)

    def evaluasi(keluar, nama, jenis, sistem_grup):
        sisa = {k for k, src in sumb.items() if not src <= keluar}           # tetap dinilai bila ada penyumbang lain
        hilang = [k for k in sumb if k not in sisa]
        qr_r = qr[[(a, b) in sisa for a, b in zip(qr.query_id, qr.unit_id)]]
        M_r = nilai_semua(runs, ke_J(qr_r), final)
        rata_r = M_r.groupby("run")[["ndcg10", "ndcg10_kondensasi"]].mean().loc[urut_run]
        out = dict(jenis=jenis, dikeluarkan=nama, sistem=sistem_grup, n_run_keluar=len(keluar),
                   pasangan_hilang=len(hilang), relevan_hilang=int(sum(rel.get(k, 0) >= 1 for k in hilang)))
        for met in ("ndcg10", "ndcg10_kondensasi"):
            tau = kendalltau(rata_full[met].values, rata_r[met].values).correlation
            rk_f, rk_r = rata_full[met].rank(ascending=False), rata_r[met].rank(ascending=False)
            target = list(keluar) if jenis == "LORO" else [f"{sistem_grup}__{S}" for S in SKENARIO]
            turun = (rata_full.loc[target, met] - rata_r.loc[target, met])
            out.update({f"tau_{met}": float(tau),
                        f"turun_{met}": float(turun.mean()),
                        f"turun_relatif_{met}": float((turun / rata_full.loc[target, met]).mean()),
                        f"maks_geser_peringkat_{met}": int((rk_f - rk_r).abs().max()),
                        f"geser_peringkat_target_{met}": float((rk_f.loc[target] - rk_r.loc[target]).abs().mean())})
        return out

    hasil = []
    for rn in pool_run:
        hasil.append(evaluasi({rn}, rn, "LORO", rn.split("__")[0]))
    for s in SISTEM:
        g = {r for r in pool_run if r.split("__")[0] == s} | \
            {r for src in PUTARAN3.values() for r in src if r.split("__")[0] == s}
        if g:
            hasil.append(evaluasi(g, s, "LOGO", s))
    H = pd.DataFrame(hasil)
    H.to_csv(P("tabel", "reusabilitas_loro_logo.csv"), index=False, encoding="utf-8-sig")
    kol = ["dikeluarkan", "pasangan_hilang", "relevan_hilang", "tau_ndcg10", "turun_ndcg10", "turun_relatif_ndcg10",
           "tau_ndcg10_kondensasi", "turun_ndcg10_kondensasi", "maks_geser_peringkat_ndcg10"]
    for jenis, ket in (("LORO", "satu run dikeluarkan; penurunan = skor run itu sendiri"),
                       ("LOGO", "semua run pool satu sistem dikeluarkan; penurunan = rerata 5 run sistem itu")):
        h = H[H.jenis == jenis]
        catat("", f"{jenis} — {ket}", h[kol].round(4).to_string(index=False),
              f"  tau nDCG@10: min {h.tau_ndcg10.min():.3f}, median {h.tau_ndcg10.median():.3f} | "
              f"tau nDCG'@10: min {h.tau_ndcg10_kondensasi.min():.3f} | "
              f"di bawah {TAU_ACUAN}: {int((h.tau_ndcg10 < TAU_ACUAN).sum())}/{len(h)} (nDCG@10), "
              f"{int((h.tau_ndcg10_kondensasi < TAU_ACUAN).sum())}/{len(h)} (nDCG'@10)",
              f"  penurunan nDCG@10 maks {h.turun_ndcg10.max():.4f} ({h.turun_relatif_ndcg10.max():.1%}); "
              f"nDCG'@10 maks {h.turun_ndcg10_kondensasi.max():.4f} ({h.turun_relatif_ndcg10_kondensasi.max():.1%})")
    return H


# ============================================================
# [5] GAMBAR (gaya sama dengan tahap8: 174 mm, sans 8 pt, Okabe-Ito, bentuk/arsiran tetap terbaca abu-abu)
# ============================================================
MM = 1 / 25.4
LEBAR = 174 * MM
OI = dict(biru="#0072B2", merah="#D55E00", hijau="#009E73", oranye="#E69F00", ungu="#CC79A7",
          langit="#56B4E9", hitam="#000000", abu="#999999")
WARNA_SISTEM = {"bm25": OI["hitam"], "bge_m3": OI["biru"], "jina_v3": OI["merah"], "indogovbert_c2": OI["hijau"],
                "indogovbert_c1": OI["oranye"], "cahya_bert": OI["ungu"], "mbert_uncased": OI["langit"]}
NAMA_PENDEK = {"bm25": "BM25", "bge_m3": "BGE-M3", "jina_v3": "jina-v3", "indogovbert_c2": "IndoGovBERT-C2",
               "indogovbert_c1": "IndoGovBERT-C1", "cahya_bert": "cahya-BERT", "mbert_uncased": "mBERT"}
WARNA_S = {"S2": OI["abu"], "S3": OI["biru"], "S4": OI["oranye"], "S5": OI["merah"]}
PENANDA_S = {"S2": "o", "S3": "s", "S4": "^", "S5": "D"}


def gaya():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    ada = {f.name for f in font_manager.fontManager.ttflist}
    huruf = next((h for h in ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"] if h in ada), "DejaVu Sans")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [huruf], "font.size": 8,
                         "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.0, "hatch.linewidth": 0.5,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
    return plt


def simpan(fig, nama):
    import matplotlib.pyplot as plt
    os.makedirs(P("gambar"), exist_ok=True)
    for ext, kw in (("pdf", {}), ("eps", {}), ("png", {"dpi": 600, "facecolor": "white"})):
        fig.savefig(P("gambar", f"{nama}.{ext}"), **kw)
    plt.close(fig)


def label_panel(ax, h):
    ax.text(-0.02, 1.02, f"({h})", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")


def gambar_topik(T, Sh):
    plt = gaya()
    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(1, 2, figsize=(LEBAR, 78 * MM), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.45))
    # (a) IK Shapley: phi_judul & phi_jalur, kueri (tipis) vs topik (tebal)
    ax = axs[0]; label_panel(ax, "a")
    for i, s in enumerate(SISTEM):
        for j, (k, c, mk) in enumerate((("phi_jalur", OI["biru"], "s"), ("phi_judul", OI["merah"], "D"))):
            for t, (tingkat, lw, off, mfc) in enumerate((("kueri", 0.8, -0.11, "white"), ("topik", 1.6, 0.11, c))):
                r = Sh[(Sh.tingkat == tingkat) & (Sh.sistem == s)].iloc[0]
                yy = i + (j - 0.5) * 0.42 + off * 0.9
                ax.plot([r[f"{k}_ik_bawah"], r[f"{k}_ik_atas"]], [yy, yy], color=c, lw=lw, solid_capstyle="butt")
                ax.plot(r[k], yy, marker=mk, ms=3.2, mfc=mfc, mec=c, mew=0.8, ls="none")
    ax.axvline(0, color="0.5", lw=0.6, ls="--")
    ax.set_yticks(range(len(SISTEM))); ax.set_yticklabels([NAMA_PENDEK[s] for s in SISTEM]); ax.invert_yaxis()
    ax.set_xlabel(TR("Kontribusi terhadap nDCG@10 (IK 95%)"))
    h = [Line2D([], [], color=OI["merah"], marker="D", ms=3.2, lw=1.2, label=TR("φ judul")),
         Line2D([], [], color=OI["biru"], marker="s", ms=3.2, lw=1.2, label=TR("φ jalur")),
         Line2D([], [], color="0.3", lw=0.8, marker="o", mfc="white", ms=3, label=TR("bootstrap kueri")),
         Line2D([], [], color="0.3", lw=1.8, marker="o", ms=3, label=TR("bootstrap topik"))]
    ax.legend(handles=h, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, handlelength=1.8)
    # (b) p Holm RQ1: kueri vs topik
    ax = axs[1]; label_panel(ax, "b")
    lo = 1 / (N_PERM + 1) * 0.6
    for S in ("S5", "S4", "S3", "S2"):                     # S2 terakhir & berongga: banyak titik bertumpuk di (1, 1)
        t = T[T.skenario == S]
        kw = dict(fc="none", ec="0.35", lw=0.8, s=34) if S == "S2" else dict(fc=WARNA_S[S], ec="0.15", lw=0.3, s=16)
        ax.scatter(np.clip(t.p_holm_kueri, lo, 1), np.clip(t.p_holm_topik, lo, 1), marker=PENANDA_S[S],
                   label=f"{S} vs S1", zorder=3, **kw)
    h_, l_ = ax.get_legend_handles_labels(); urut = np.argsort(l_); h_, l_ = [h_[i] for i in urut], [l_[i] for i in urut]
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo * 0.7, 1.6); ax.set_ylim(lo * 0.7, 1.6)
    ax.plot([lo * 0.7, 1.6], [lo * 0.7, 1.6], color="0.6", lw=0.6, ls=":")
    ax.axvline(0.05, color="0.4", lw=0.6, ls="--"); ax.axhline(0.05, color="0.4", lw=0.6, ls="--")
    ax.fill_between([0.05, 1.6], lo * 0.7, 0.05, color="#FCEFD9", lw=0, zorder=0)
    ax.fill_between([lo * 0.7, 0.05], 0.05, 1.6, color="#FCEFD9", lw=0, zorder=0)
    ax.set_xlabel(TR("p Holm, pengacakan tingkat kueri")); ax.set_ylabel(TR("p Holm, pengacakan tingkat topik"))
    ax.set_aspect("equal")
    ax.legend(h_, l_, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, handletextpad=0.2)
    simpan(fig, "FigOR_topik")


def gambar_reusabilitas(H):
    plt = gaya()
    from matplotlib.patches import Patch
    h = pd.concat([H[H.jenis == "LORO"], H[H.jenis == "LOGO"]]).reset_index(drop=True)
    lab = [(f"{NAMA_PENDEK[r.sistem]} {r.dikeluarkan.split('__')[1]}" if r.jenis == "LORO"
            else f"{NAMA_PENDEK[r.sistem]} {TR('(semua)')}") for r in h.itertuples()]
    y = np.arange(len(h)) + np.where(h.jenis == "LOGO", 0.8, 0.0)
    warna = [WARNA_SISTEM[s] for s in h.sistem]
    arsir = ["////" if j == "LOGO" else "" for j in h.jenis]
    fig, axs = plt.subplots(1, 2, figsize=(LEBAR, 112 * MM), sharey=True, gridspec_kw=dict(wspace=0.14))
    # (a) Kendall tau
    ax = axs[0]; label_panel(ax, "a")
    ax.barh(y, h.tau_ndcg10, height=0.7, color=warna, edgecolor="0.15", lw=0.3, hatch=arsir)
    ax.plot(h.tau_ndcg10_kondensasi, y, ls="none", marker="D", ms=3.4, mfc="white", mec="0.1", mew=0.8, label="nDCG′@10")
    ax.axvline(TAU_ACUAN, color=OI["merah"], lw=0.9, ls="--")
    ax.text(TAU_ACUAN, -1.0, f" τ = {TAU_ACUAN}", color=OI["merah"], fontsize=6.5, va="center")
    xmin = min(0.8, float(min(h.tau_ndcg10.min(), h.tau_ndcg10_kondensasi.min())) - 0.02)
    ax.set_xlim(xmin, 1.0); ax.set_xticks(np.arange(np.ceil(xmin * 20) / 20, 1.0001, 0.05)); ax.set_xlabel(TR("Kendall τ urutan 35 run (lengkap vs dikurangi)"))
    ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=6.3); ax.invert_yaxis()
    # (b) penurunan skor
    ax = axs[1]; label_panel(ax, "b")
    ax.barh(y, h.turun_ndcg10, height=0.7, color=warna, edgecolor="0.15", lw=0.3, hatch=arsir)
    ax.plot(h.turun_ndcg10_kondensasi, y, ls="none", marker="D", ms=3.4, mfc="white", mec="0.1", mew=0.8)
    ax.axvline(0, color="0.5", lw=0.6)
    ax.set_xlabel(TR("Penurunan nDCG@10 sistem yang dikeluarkan"))
    for yy, v, r in zip(y, h.turun_ndcg10, h.turun_relatif_ndcg10):
        ax.text(max(v, 0), yy, f" {r:+.1%}", va="center", fontsize=5.8, color="0.25")
    ax.set_xlim(min(0, h.turun_ndcg10_kondensasi.min() * 1.2), max(h.turun_ndcg10.max() * 1.25, 0.01))
    ysep = (y[h.jenis == "LORO"].max() + y[h.jenis == "LOGO"].min()) / 2
    for a in axs:
        a.axhline(ysep, color="0.6", lw=0.5, ls=":")
    leg = [Patch(fc="0.75", ec="0.15", lw=0.3, label="leave-one-run-out"),
           Patch(fc="0.75", ec="0.15", lw=0.3, hatch="////", label="leave-one-group-out"),
           plt.Line2D([], [], ls="none", marker="D", ms=3.4, mfc="white", mec="0.1", mew=0.8, label=TR("nDCG′@10 (kondensasi)"))]
    fig.legend(handles=leg, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.045))
    simpan(fig, "FigOR_reusabilitas")


# ============================================================
# [6] DATA UJI SINTETIS
# ============================================================
def buat_data_uji():
    global DIR_INPUT
    base = os.path.join(DIR_KERJA, "uji_tahap9"); DIR_INPUT = base
    rng = np.random.default_rng(1)
    n_top, n_unit = 30, 3000
    qids = [f"H{i:04d}" for i in range(n_top * 2)]
    topik = {q: f"T{i // 2:03d}" for i, q in enumerate(qids)}
    unit = [f"{10000 + i // 30}_P{i % 30}_A1" for i in range(n_unit)]
    relevan = {q: set(rng.choice(n_unit, 12, replace=False)) for q in qids}
    pool_run = ["bm25__S1", "bm25__S5", "bge_m3__S1", "bge_m3__S3", "bge_m3__S5", "jina_v3__S1", "jina_v3__S3",
                "jina_v3__S5"] + [f"{s}__{S}" for s in SISTEM[3:] for S in ("S1", "S5")]
    d_pool = os.path.join(base, "hasil_pool_v2"); os.makedirs(os.path.join(d_pool, "runs"), exist_ok=True)
    kuat = {s: k for s, k in zip(SISTEM, [0.35, 0.55, 0.6, 0.3, 0.25, 0.2, 0.15])}
    for s in SISTEM:
        for j, S in enumerate(SKENARIO):
            p = min(0.9, kuat[s] * (1 + 0.15 * j + (0.3 if S in ("S4", "S5") else 0)))
            with open(os.path.join(d_pool, "runs", f"{s}__{S}.trec"), "w") as f:
                for q in qids:
                    rel = list(relevan[q]); lain = [i for i in rng.permutation(n_unit)[:200] if i not in relevan[q]]
                    urut = []
                    while len(urut) < TOP_K:
                        src = rel if (rng.random() < p and rel) else lain
                        urut.append(src.pop(0))
                    for k, i in enumerate(urut):
                        f.write(f"{q} Q0 {unit[i]} {k + 1} {1 - k / 100:.4f} {s}__{S}\n")
    json.dump(dict(pool_run=pool_run, pool_kedalaman=5), open(os.path.join(d_pool, "meta_pool.json"), "w"))
    runs = {os.path.basename(f)[:-5]: pd.read_csv(f, sep=" ", header=None).groupby(0)[2].apply(list).to_dict()
            for f in glob.glob(os.path.join(d_pool, "runs", "*.trec"))}
    t7 = os.path.join(base, "hasil_tahap7", "qrels"); os.makedirs(t7, exist_ok=True)
    with open(os.path.join(t7, "qrels_unit.txt"), "w") as f:
        for q in qids:
            seen = []
            for rn in pool_run:
                for u in runs[rn][q][:5]:
                    if u not in seen:
                        seen.append(u)
            for u in seen:
                i = unit.index(u)
                f.write(f"{q} 0 {u} {(2 if rng.random() < 0.1 else 1) if i in relevan[q] else 0}\n")
    pd.DataFrame(dict(query_id=qids, topic_id=[topik[q] for q in qids],
                      strata=["dalam" if i % 3 else "dangkal" for i in range(len(qids))])) \
        .to_csv(os.path.join(t7, "daftar_kueri_final.csv"), index=False, encoding="utf-8-sig")
    log(f"data uji sintetis -> {base}")


# ============================================================
# MAIN
# ============================================================
def main():
    t0 = time.time()
    os.makedirs(P("tabel"), exist_ok=True)
    if MODE == "UJI":
        buat_data_uji()
    elif MODE != "SEMUA":
        henti(f"MODE tidak dikenal: {MODE}")
    catat(f"TAHAP 9 — UJI KETAHANAN | MODE {MODE} | {WAKTU} | Python {platform.python_version()}, "
          f"pandas {pd.__version__}, numpy {np.__version__}")
    runs, pool_run, depth, qr, dk, final, d_pool, p_qr = muat()
    n3 = muat_putaran3()
    # --- pemeriksaan pool (+ putaran 3) = qrels ---
    sumb = sumbangan_pool(runs, pool_run, depth, final)
    k_pool, k_qr = set(sumb), set(zip(qr.query_id, qr.unit_id))
    if k_pool != k_qr:
        henti(f"pool yang disusun ulang ({len(k_pool)} pasangan) TIDAK identik dengan qrels ({len(k_qr)}): "
              f"{len(k_pool - k_qr)} hanya di pool, {len(k_qr - k_pool)} hanya di qrels. Contoh: "
              f"{list(k_pool - k_qr)[:3]} / {list(k_qr - k_pool)[:3]}")
    catat(f"pool disusun ulang dari run beku{' + putaran 3 (' + str(n3) + ' pasangan)' if n3 else ''} = qrels: "
          f"{len(k_qr)} pasangan, identik ✓")
    # --- metrik lengkap + cek terhadap tahap 7 ---
    M = nilai_semua(runs, ke_J(qr), final)
    pm = cari("metrik_per_kueri.csv", wajib=False)
    if pm:
        ref = pd.read_csv(pm[0], encoding="utf-8-sig", dtype={"query_id": str})
        ref = ref[ref.tingkat == "unit"][["run", "query_id", "ndcg10"]]
        cek = M.merge(ref, on=["run", "query_id"], suffixes=("", "_t7"))
        sel = float((cek.ndcg10 - cek.ndcg10_t7).abs().max())
        if len(cek) != len(M) or sel > 1e-9:
            henti(f"nDCG@10 hitung ulang berbeda dari metrik_per_kueri.csv (baris {len(cek)}/{len(M)}, selisih maks {sel:.2e})")
        catat(f"nDCG@10 hitung ulang = metrik_per_kueri.csv tahap 7 ({len(cek)} baris, selisih maks {sel:.1e}) ✓")
    else:
        catat("metrik_per_kueri.csv tidak ditambahkan sebagai input -> pemeriksaan silang dengan tahap 7 dilewati")
    ringkas = M.groupby("run").ndcg10.mean()
    catat("rerata nDCG@10 S1 -> S5: " + "; ".join(f"{NAMA_PENDEK[s]} {ringkas[f'{s}__S1']:.3f}->{ringkas[f'{s}__S5']:.3f}"
                                                  for s in SISTEM))
    T, Sh = analisis_topik(M, dk, final)
    H = analisis_reusabilitas(runs, pool_run, depth, qr, final, M)
    gambar_topik(T, Sh)
    gambar_reusabilitas(H)
    catat("", f"Gambar: {P('gambar')} (FigOR_topik, FigOR_reusabilitas; pdf/eps/png 600 dpi)",
          f"Tabel : {P('tabel')}", f"Waktu total {time.time() - t0:.0f} dtk")
    if MODE == "UJI":
        RINGKAS.insert(1, "*** MODE UJI: data sintetis — angka tidak bermakna ***")
    open(P("ringkasan_tahap9.txt"), "w", encoding="utf-8").write("\n".join(RINGKAS) + "\n")
    log(f"SELESAI -> {OUT} (unduh folder gambar/, tabel/, ringkasan_tahap9.txt)")


if __name__ == "__main__":
    main()
