# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------------------------------
# English summary (comments, settings and messages below are in Indonesian; see GLOSSARY.md)
# Purpose: embed the queries exactly as the corpus; run BM25 and dense retrieval for 7 systems x 5 scenarios
#   (35 runs, top 100); build the round-1 pool (16 runs x depth 5) and the assessor sheets (P1 all, P2 30%).
# Modes, in order: KUERI (5 encoders, GPU) -> KUERI_JINA (jina-v3, fresh kernel) -> POOL; UJI = random query vectors.
# Input: parquet_v5/, emb/ (stage 07), query_kandidat.csv (stage 06).
# Output: hasil_pool_v2/{runs/*.trec, kueri_emb/, pool/pool_putaran1.csv, pool/penilaian_P1.xlsx, penilaian_P2.xlsx,
#   pool/kunci_penilai.csv, meta_pool.json, ringkasan_pool.txt}.
# ----------------------------------------------------------------------------------------------------
"""
tahap6_pooling.py — TAHAP 6: embedding kueri Q-topik v3 + retrieval 35 run + pooling + lembar penilaian relevansi.
Artikel: "Does Document Structure Matter? Zero-Shot Structure-Aware Retrieval and Shapley Attribution for
Indonesian Ministerial Regulations". Satu file, satu sel Kaggle.

MODE (jalankan berurutan; jina WAJIB sesi/kernel sendiri karena memakai transformers 4, sama dengan embed_korpus.py)
  "KUERI"      -> GPU: embed kueri dengan 5 encoder (IndoGovBERT C2/C1, cahya, mBERT, bge-m3) -> kueri_emb/<enc>.npy
  "KUERI_JINA" -> GPU, KERNEL BARU: embed kueri dengan jina-v3 (task='retrieval.query') -> kueri_emb/jina_v3.npy
  "POOL"       -> GPU bila ada (CPU juga bisa): retrieval 6 encoder x S1–S5 (dense) + BM25 x S1–S5 = 35 run,
                  top-100 untuk SEMUA kueri lolos saringan (pool + cadangan) -> runs/; pool putaran 1 dari kueri
                  berstatus "pool" -> lembar penilaian 0/1/2 untuk penilai 1 (semua kueri) dan penilai 2 (subset).
  "UJI"        -> CPU: seperti POOL, tetapi vektor kueri ACAK (menguji alur & berkas tanpa GPU/model).

INPUT (Add Input di Kaggle):
  1. dataset parquet_v5 (korpus.parquet, dokumen.parquet, manifest_indeks.json)
  2. keluaran notebook embedding TAHAP 5 (6 encoder; tiap folder <enc>/ berisi S1..S5.npy, meta.json; + unit_id.txt)
  3. hasil TAHAP 4 v2 (query_kandidat.csv dari penuh_qtopik_v3/qwen3-14b/, prompt qtopik_v3)
  4. (mode POOL di sesi lain) keluaran versi notebook ini yang berisi kueri_emb/ — atau jalankan semua mode di sesi
     yang sama (kueri_emb/ ada di /kaggle/working).

PEMERIKSAAN (berhenti bila gagal): hash berkas korpus = nilai beku; tiap meta.json: n = 198.815, hash isi korpus
sama, dim cocok; unit_id.txt = urutan unit_id korpus.parquet; query_kandidat.csv: hash prompt qtopik_v3 & hash indeks.
Kueri di-embed PERSIS seperti korpus (embed_korpus.py): MLM = mean pooling (attention mask) + L2; bge-m3 = [CLS] + L2
tanpa prefiks; jina = encode(task='retrieval.query') + L2; revisi HF = revisi di meta.json korpus; max_length 512.
BM25 (Lucene, k1 = 0,9, b = 0,4): token = kata huruf/angka huruf kecil, tanpa stemming dan tanpa daftar kata henti
(sama untuk S1–S5). Skor dense = hasil kali titik vektor ter-normalisasi (= kosinus).

POOLING (ditetapkan SEBELUM melihat hasil): POOL_RUN x kedalaman POOL_KEDALAMAN; unit unik per kueri; urutan unit
diacak per kueri (seed 42); sistem asal & peringkat DISEMBUNYIKAN dari penilai. Statistik ukuran pool untuk
beberapa konfigurasi alternatif juga dicetak (untuk keputusan beban penilaian; konfigurasi dipilih sebelum menilai).
Penilaian: 2 = menjawab langsung, 1 = relevan sebagian, 0 = tidak relevan. Unit dari dokumen LAIN boleh relevan.
Penilai 2 menilai subset FRAKSI_PENILAI2 kueri (berstrata dangkal/dalam, seed 42) untuk Cohen's kappa.
"""
import os, re, sys, gc, glob, json, time, random, hashlib, platform, subprocess, datetime
import numpy as np
import pandas as pd

# ============================================================
# KONFIGURASI
# ============================================================
MODE = "POOL"                         # "KUERI" | "KUERI_JINA" | "POOL" | "UJI"
SEED = 42
DIR_INPUT, DIR_KERJA = "/kaggle/input", "/kaggle/working"
if not os.path.isdir(DIR_INPUT):      # uji lokal
    DIR_INPUT, DIR_KERJA = "input", "working"
OUT = os.path.join(DIR_KERJA, "hasil_pool_v2")        # v1 = pool 9 run (tidak dipakai)

SHA_BERKAS_KORPUS = "686950bca341e8d5a87ff3abab4e1c6ef181f3fcca25ea3607b9d12a5801eaf4"
SHA_ISI_KORPUS = "e17d3b63d1c7869db7d2afe441f92db9682817e77b68e1c6b383414a2bd77649"
HARAPAN_UNIT = 198_815
HASH_PROMPT_QTOPIK = "4d5c00f2546598a84a74faa936a732b9103d7ae9ee09d7cc13660a753a356e0a"   # qtopik_v3
SKENARIO = ["S1", "S2", "S3", "S4", "S5"]
MAX_LEN = 512
TRANSFORMERS_JINA = "4.46.3"          # sama dengan embed_korpus.py

ENCODER = {   # IDENTIK dengan embed_korpus.py (repo, pooling); revisi diambil dari meta.json korpus
    "indogovbert_c2": dict(repo="just-108/IndoGovBERT-SC-C2", pooling="mean"),
    "indogovbert_c1": dict(repo="just-108/IndoGovBERT-SC-C1", pooling="mean"),
    "cahya_bert":     dict(repo="cahya/bert-base-indonesian-522M", pooling="mean"),
    "mbert_uncased":  dict(repo="bert-base-multilingual-uncased", pooling="mean"),
    "bge_m3":         dict(repo="BAAI/bge-m3", pooling="cls"),
    "jina_v3":        dict(repo="jinaai/jina-embeddings-v3", pooling="jina_encode", task="retrieval.query"),
}
BM25_K1, BM25_B = 0.9, 0.4
TOP_K = 100                           # kedalaman run yang disimpan (untuk evaluasi nanti)

# --- Pool putaran 1 (ditetapkan sebelum melihat hasil; ubah HANYA sebelum mulai menilai) ---
# v2 (20 Nov 2026): pool v1 (9 run) membuat run MLM hanya 12–33% top-10-nya dinilai (bias pool) ->
#   pilihan C: semua encoder MLM ikut pool lewat S1 (tanpa struktur) dan S5 (struktur penuh).
POOL_RUN = ["bm25__S1", "bm25__S5",
            "bge_m3__S1", "bge_m3__S3", "bge_m3__S5",
            "jina_v3__S1", "jina_v3__S3", "jina_v3__S5",
            "indogovbert_c2__S1", "indogovbert_c2__S5",
            "indogovbert_c1__S1", "indogovbert_c1__S5",
            "cahya_bert__S1", "cahya_bert__S5",
            "mbert_uncased__S1", "mbert_uncased__S5"]
POOL_KEDALAMAN = 5
FRAKSI_PENILAI2 = 0.30
ALT_POOL = {   # hanya statistik ukuran pool, untuk pertimbangan beban
    "semua 35 run, kedalaman 3": ("semua", 3),
    "semua 35 run, kedalaman 5": ("semua", 5),
    "BM25 + bge-m3 + jina, S1–S5, kedalaman 5": ("kontrastif_bm25", 5),
    "POOL_RUN, kedalaman 10": ("pool_run", 10),
}

P = lambda *a: os.path.join(OUT, *a)
WAKTU = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def log(*a):
    print(f"[{datetime.datetime.now():%H:%M:%S}]", *a, flush=True)


def sha256_berkas(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cari(pola, wajib=True, ket=""):
    k = sorted(p for p in glob.glob(os.path.join(DIR_INPUT, "**", pola), recursive=True))
    if not k and wajib:
        sys.exit(f"BERHENTI: {pola} tidak ditemukan di {DIR_INPUT}. {ket}")
    return k


# ============================================================
# [0] MUAT & PERIKSA MASUKAN
# ============================================================
def muat_korpus(kolom):
    kand = cari("korpus.parquet", ket="Tambahkan dataset parquet_v5.")
    kand = [p for p in kand if "parquet_v5" in p.split(os.sep)] or kand
    p = kand[0]
    h = sha256_berkas(p)
    if h != SHA_BERKAS_KORPUS:
        sys.exit(f"BERHENTI: sha256 {p} = {h[:16]}…, seharusnya {SHA_BERKAS_KORPUS[:16]}…")
    K = pd.read_parquet(p, columns=kolom)
    if len(K) != HARAPAN_UNIT or not K["unit_id"].is_unique:
        sys.exit(f"BERHENTI: korpus {len(K)} baris / unit_id unik {K['unit_id'].is_unique}")
    log(f"korpus: {p} | sha256 cocok | {len(K):,} unit")
    return K, p


def muat_kueri():
    kand = cari("query_kandidat.csv", ket="Tambahkan hasil TAHAP 4 v2 (penuh_qtopik_v3/qwen3-14b/).")
    pilih = []
    for p in kand:
        q = pd.read_csv(p, encoding="utf-8-sig")
        if "hash_prompt" in q.columns and (q["hash_prompt"] == HASH_PROMPT_QTOPIK).all() and len(q) >= 300:
            pilih.append((p, q))
    if len(pilih) != 1:
        sys.exit(f"BERHENTI: harus tepat satu query_kandidat.csv hasil PENUH qtopik_v3 (hash prompt "
                 f"{HASH_PROMPT_QTOPIK[:8]}…), ditemukan {len(pilih)}: {[a for a, _ in pilih] or kand}")
    p, q = pilih[0]
    if not (q["indeks_sha256_isi"] == SHA_ISI_KORPUS).all():
        sys.exit("BERHENTI: query_kandidat.csv dibuat dari indeks lain (indeks_sha256_isi berbeda).")
    q = q[q["lolos_saringan"].astype(bool)].copy()
    q["status_pool"] = q["status_pool"].fillna("")
    q = q.sort_values("query_id").reset_index(drop=True)
    log(f"kueri: {p} | lolos saringan {len(q)} (pool {(q.status_pool == 'pool').sum()}, "
        f"cadangan {(q.status_pool == 'cadangan').sum()})")
    return q, p


def meta_korpus_semua():
    """{encoder: (dir, meta)} dari keluaran TAHAP 5 (meta.json + S1..S5.npy)."""
    hasil = {}
    for mp in cari("meta.json", ket="Tambahkan keluaran notebook embedding TAHAP 5."):
        try:
            m = json.load(open(mp, encoding="utf-8"))
        except Exception:
            continue
        enc = m.get("encoder")
        if enc not in ENCODER or m.get("sha256_isi_korpus") != SHA_ISI_KORPUS:
            continue
        d = os.path.dirname(mp)
        ada = [S for S in SKENARIO if os.path.exists(os.path.join(d, f"{S}.npy"))]
        if enc not in hasil or len(ada) > len(hasil[enc][2]):
            hasil[enc] = (d, m, ada)
    return hasil


def periksa_unit_id(dir_enc, unit_korpus):
    for p in [os.path.join(dir_enc, "unit_id.txt"), os.path.join(os.path.dirname(dir_enc), "unit_id.txt")]:
        if os.path.exists(p):
            u = open(p, encoding="utf-8").read().split()
            return u == unit_korpus, p
    return None, None


# ============================================================
# [1] EMBED KUERI (cara IDENTIK dengan embed_korpus.py)
# ============================================================
def embed_kueri(enc, revisi, teks):
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModel
    cfg = ENCODER[enc]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(cfg["repo"], revision=revisi)
    if cfg["pooling"] == "jina_encode":
        import inspect
        model = AutoModel.from_pretrained(cfg["repo"], revision=revisi, trust_remote_code=True).to(dev).eval()
        model.half()
        par = inspect.signature(model.encode).parameters
        arg = "task" if "task" in par else ("task_type" if "task_type" in par else None)
        if arg is None:
            sys.exit(f"BERHENTI: model.encode jina tanpa argumen task/task_type: {list(par)}")
        with torch.inference_mode():
            v = model.encode(list(teks), **{arg: cfg["task"]}, max_length=MAX_LEN, batch_size=32,
                             show_progress_bar=False)
        v = F.normalize(torch.as_tensor(np.asarray(v, dtype=np.float32)), dim=-1).numpy()
        if not np.isfinite(v).all():                      # fp16 bermasalah -> fp32
            model.float()
            with torch.inference_mode():
                v = model.encode(list(teks), **{arg: cfg["task"]}, max_length=MAX_LEN, batch_size=32,
                                 show_progress_bar=False)
            v = F.normalize(torch.as_tensor(np.asarray(v, dtype=np.float32)), dim=-1).numpy()
        ket = f"jina encode({arg}='{cfg['task']}'), L2-norm"
    else:
        model = AutoModel.from_pretrained(cfg["repo"], revision=revisi, torch_dtype=torch.float16).to(dev).eval()
        out = []
        for i in range(0, len(teks), 64):
            e = tok(list(teks[i:i + 64]), padding=True, truncation=True, max_length=MAX_LEN,
                    return_tensors="pt").to(dev)
            with torch.inference_mode():
                h = model(**e).last_hidden_state.float()
            if cfg["pooling"] == "mean":
                m = e["attention_mask"].unsqueeze(-1).float()
                out.append(F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1.0), dim=-1).cpu().numpy())
            else:
                out.append(F.normalize(h[:, 0], dim=-1).cpu().numpy())
        v = np.concatenate(out)
        ket = ("mean pooling (attention mask), L2-norm" if cfg["pooling"] == "mean"
               else "dense [CLS], L2-norm, tanpa prefiks")
    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return v.astype(np.float32), ket


def mode_kueri(jina):
    daftar = ["jina_v3"] if jina else [e for e in ENCODER if e != "jina_v3"]
    if jina:
        if "transformers" in sys.modules:
            sys.exit("BERHENTI: transformers sudah terimpor di kernel ini. Restart kernel, lalu jalankan "
                     "MODE = \"KUERI_JINA\" sebagai sel pertama.")
        log(f"memasang transformers=={TRANSFORMERS_JINA} untuk jina-v3 …")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"transformers=={TRANSFORMERS_JINA}",
                            "einops"], capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"BERHENTI: pip install gagal:\n{r.stderr[-1500:]}")
    import torch, transformers
    if not torch.cuda.is_available():
        log("PERINGATAN: GPU tidak aktif — embedding kueri tetap jalan di CPU (lebih lambat, hasil sama).")
    q, p_q = muat_kueri()
    teks = q["query"].astype(str).tolist()
    meta_k = meta_korpus_semua()
    os.makedirs(P("kueri_emb"), exist_ok=True)
    for enc in daftar:
        if enc not in meta_k:
            sys.exit(f"BERHENTI: meta.json korpus untuk {enc} tidak ditemukan di input.")
        d, m, _ = meta_k[enc]
        log(f"{enc}: revisi {m['revisi_hf'][:12]} (dari meta korpus) | {len(teks)} kueri")
        t0 = time.time()
        v, ket = embed_kueri(enc, m["revisi_hf"], teks)
        if v.shape[1] != m["dim"]:
            sys.exit(f"BERHENTI: dim kueri {v.shape[1]} != dim korpus {m['dim']} ({enc})")
        sepadan = ket == m["pooling"] or (enc == "jina_v3" and
                                         ket.replace("retrieval.query", "retrieval.passage") == m["pooling"])
        if not sepadan:   # jina: hanya task yang boleh beda (query vs passage)
            sys.exit(f"BERHENTI: cara vektor kueri '{ket}' tidak sepadan dengan korpus '{m['pooling']}' ({enc}).")
        np.save(P("kueri_emb", f"{enc}.npy"), v)
        json.dump(dict(encoder=enc, repo=ENCODER[enc]["repo"], revisi_hf=m["revisi_hf"], pooling=ket, dim=int(v.shape[1]),
                       n_kueri=len(teks), query_id=q["query_id"].tolist(), sumber_kueri=p_q,
                       hash_prompt=HASH_PROMPT_QTOPIK, waktu=WAKTU, detik=round(time.time() - t0, 1),
                       lingkungan=dict(python=platform.python_version(), torch=torch.__version__,
                                       transformers=transformers.__version__,
                                       gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")),
                  open(P("kueri_emb", f"{enc}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        log(f"  tersimpan kueri_emb/{enc}.npy {v.shape} | {ket} | {time.time() - t0:.0f} dtk | "
            f"norma {np.linalg.norm(v, axis=1).min():.4f}–{np.linalg.norm(v, axis=1).max():.4f}")
    sisa = [e for e in ENCODER if not os.path.exists(P("kueri_emb", f"{e}.npy"))]
    log("SELESAI. " + ("Belum ada: " + ", ".join(sisa) + (" -> restart kernel, MODE = \"KUERI_JINA\"."
                                                            if "jina_v3" in sisa else "")
                       if sisa else "Semua 6 encoder selesai -> MODE = \"POOL\"."))


# ============================================================
# [2] RETRIEVAL
# ============================================================
def tokenisasi(s):
    return re.findall(r"[0-9a-zà-ɏ]+", str(s).lower())


def bm25_topk(teks_dok, teks_q, k):
    """BM25 Lucene (idf = ln(1 + (N - df + 0,5)/(df + 0,5))), k1 = BM25_K1, b = BM25_B."""
    from sklearn.feature_extraction.text import CountVectorizer
    cv = CountVectorizer(tokenizer=tokenisasi, lowercase=False, token_pattern=None, dtype=np.float32)
    X = cv.fit_transform(teks_dok).tocsr()                        # dok x term (tf)
    N = X.shape[0]
    dl = np.asarray(X.sum(1)).ravel()
    avgdl = dl.mean()
    df = np.bincount(X.indices, minlength=X.shape[1])
    idf = np.log1p((N - df + 0.5) / (df + 0.5)).astype(np.float32)
    X = X.tocoo()
    denom = X.data + BM25_K1 * (1 - BM25_B + BM25_B * dl[X.row] / avgdl)
    w = (X.data * (BM25_K1 + 1) / denom) * idf[X.col]
    from scipy.sparse import csr_matrix
    W = csr_matrix((w.astype(np.float32), (X.row, X.col)), shape=X.shape).T.tocsr()   # term x dok
    Q = cv.transform(teks_q).tocsr()                                # kueri x term (tf kueri)
    S = (Q @ W).toarray() if Q.shape[0] * N < 4e8 else None
    out_i, out_s = [], []
    for i in range(Q.shape[0]):
        s = S[i] if S is not None else (Q[i] @ W).toarray().ravel()
        top = np.argpartition(-s, k)[:k]
        top = top[np.lexsort((top, -s[top]))]                      # skor menurun, seri -> indeks kecil
        out_i.append(top); out_s.append(s[top])
    oov = [int((Q[i].sum() == 0)) for i in range(Q.shape[0])]
    return np.array(out_i), np.array(out_s), dict(kosakata=len(cv.vocabulary_), avgdl=float(avgdl),
                                                 kueri_tanpa_kata_dikenal=int(sum(oov)))


def dense_topk(E_path, V, k):
    E = np.load(E_path, mmap_mode="r")
    if E.shape[1] != V.shape[1]:
        sys.exit(f"BERHENTI: dim {E_path} {E.shape[1]} != dim kueri {V.shape[1]}")
    try:
        import torch
        if torch.cuda.is_available():
            Et = torch.as_tensor(np.ascontiguousarray(E), device="cuda")          # fp16
            Vt = torch.as_tensor(V, device="cuda").half()
            S = (Vt @ Et.T).float()
            s, i = torch.topk(S, k, dim=1)
            # urutan stabil untuk seri: urutkan ulang (skor menurun, indeks naik)
            i, s = i.cpu().numpy(), s.cpu().numpy()
            del Et, Vt, S
            torch.cuda.empty_cache()
            for r in range(len(i)):
                j = np.lexsort((i[r], -s[r])); i[r], s[r] = i[r][j], s[r][j]
            return i, s
    except ImportError:
        pass
    S = np.zeros((V.shape[0], E.shape[0]), dtype=np.float32)
    for a in range(0, E.shape[0], 50_000):
        S[:, a:a + 50_000] = V @ np.asarray(E[a:a + 50_000], dtype=np.float32).T
    i = np.argpartition(-S, k, axis=1)[:, :k]
    s = np.take_along_axis(S, i, 1)
    for r in range(len(i)):
        j = np.lexsort((i[r], -s[r])); i[r], s[r] = i[r][j], s[r][j]
    return i, s


# ============================================================
# [3] POOL + LEMBAR PENILAIAN
# ============================================================
def jalur(r):
    return " > ".join(x for x in [r.get("buku"), r.get("bab"), r.get("bagian"), r.get("paragraf")]
                      if isinstance(x, str) and x.strip() and x.lower() != "nan")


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


def lembar(path, data, judul, catatan_subset=""):
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
    from openpyxl.worksheet.datavalidation import DataValidation
    A = "Arial"
    N, B = Font(name=A, size=10), Font(name=A, bold=True, size=10)
    H, HF, YF = Font(name=A, bold=True, color="FFFFFF"), PatternFill("solid", start_color="305496"), \
        PatternFill("solid", start_color="FFF2CC")
    QF = PatternFill("solid", start_color="DDEBF7")
    t = Side(style="thin", color="BFBFBF"); BR = Border(left=t, right=t, top=t, bottom=t)
    wrap = Alignment(wrap_text=True, vertical="top")
    wb = Workbook()
    p = wb.active; p.title = "Petunjuk"
    isi = [(judul,), ("",),
           ("Yang diisi: HANYA kolom kuning 'relevansi' (0/1/2) dan 'catatan' di lembar 'Penilaian'.",),
           ("Baris dikelompokkan per kueri (pita biru = kueri baru). Urutan unit di dalam kueri ACAK; asal sistem dan "
            "peringkat sengaja tidak ditampilkan.",),
           (catatan_subset,) if catatan_subset else ("",), ("",), ("SKALA",),
           ("2 = menjawab langsung", "Unit ini sendiri memuat jawaban atas kueri (cukup dibaca unit ini saja)."),
           ("1 = relevan sebagian", "Unit memuat sebagian jawaban, informasi pendukung yang perlu digabung dengan unit "
                                    "lain, atau mengatur hal yang sama tetapi tidak menjawab tepat yang ditanyakan."),
           ("0 = tidak relevan", "Unit tidak membantu menjawab kueri, walaupun topiknya mirip."),
           ("", ""), ("PEDOMAN", ""),
           ("Dokumen lain", "Unit dari peraturan LAIN boleh dinilai 1 atau 2 bila memang menjawab kueri."),
           ("Nama lembaga", "Bila kueri menyebut lembaga/kementerian tertentu, unit dari peraturan lembaga lain yang "
                            "isinya sama-sama menjawab tetap boleh 1/2; beri catatan 'lembaga lain'."),
           ("Konteks", "Kolom 'dokumen' dan 'letak' membantu memahami unit; yang dinilai tetap isi kolom 'teks_unit'."),
           ("Ragu", "Pilih nilai yang lebih rendah dan tulis alasan singkat di 'catatan'."),
           ("", ""), ("Simpan tetap .xlsx, lalu unggah ke Drive (folder TAHAP 6).", "")]
    for r in isi:
        p.append(list(r))
    p.column_dimensions["A"].width = 24; p.column_dimensions["B"].width = 110
    for row in p.iter_rows():
        for c in row:
            c.font, c.alignment = N, wrap
    p.cell(1, 1).font = Font(name=A, bold=True, size=12)
    for r in (7, 12):
        p.cell(r, 1).font = Font(name=A, bold=True, size=11)
    s = wb.create_sheet("Penilaian")
    kol = ["No", "query_id", "kueri", "kunci_unit", "dokumen", "letak", "teks_unit", "relevansi", "catatan"]
    s.append(kol)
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
    s.freeze_panes = "D2"
    s.auto_filter.ref = f"A1:I{n}"
    dv = DataValidation(type="list", formula1='"0,1,2"', allow_blank=True, showErrorMessage=True,
                        errorTitle="Isi 0, 1, atau 2", error="Relevansi hanya boleh 0, 1, atau 2.")
    s.add_data_validation(dv); dv.add(f"H2:H{n}")
    k = wb.create_sheet("Rekap")
    R = f"Penilaian!$H$2:$H${n}"
    k.append(["Ukuran", "Nilai"])
    for a, b in [("Jumlah baris (pasangan kueri–unit)", f"=COUNTA(Penilaian!$B$2:$B${n})"),
                 ("Sudah dinilai", f"=COUNT({R})"), ("Belum dinilai", "=B2-B3"), ("", None),
                 ("relevansi 2", f"=COUNTIF({R},2)"), ("relevansi 1", f"=COUNTIF({R},1)"),
                 ("relevansi 0", f"=COUNTIF({R},0)"),
                 ("Jumlah kueri", f"=SUMPRODUCT(1/COUNTIF(Penilaian!$B$2:$B${n},Penilaian!$B$2:$B${n}))")]:
        k.append([a, b])
    for c in k[1]:
        c.font, c.fill = H, HF
    for row in k.iter_rows(min_row=2):
        for c in row:
            c.font = N
    k.column_dimensions["A"].width = 40; k.column_dimensions["B"].width = 12
    wb.save(path)


def mode_pool(uji):
    t_mulai = time.time()
    kol = ["unit_id", "parent_id", "ID_Dokumen", "tag", "buku", "bab", "bagian", "paragraf"] + \
          [f"text_s{i}" for i in range(1, 6)]
    K, p_k = muat_korpus(kol)
    D = pd.read_parquet(cari("dokumen.parquet")[0], columns=["ID", "judul_korpus"])
    judul = dict(zip(D["ID"].astype(int), D["judul_korpus"]))
    unit = K["unit_id"].astype(str).tolist()
    q, p_q = muat_kueri()
    qids = q["query_id"].tolist()
    meta_k = meta_korpus_semua()
    L = [f"TAHAP 6 — RETRIEVAL & POOLING | MODE {MODE} | {WAKTU}",
         f"korpus: {p_k} (sha256 berkas {SHA_BERKAS_KORPUS[:16]}…, isi {SHA_ISI_KORPUS[:16]}…)",
         f"kueri : {p_q} | {len(q)} kueri lolos saringan (prompt qtopik_v3 {HASH_PROMPT_QTOPIK[:12]}…)", "",
         "PEMERIKSAAN EMBEDDING KORPUS & KUERI"]
    os.makedirs(P("runs"), exist_ok=True); os.makedirs(P("pool"), exist_ok=True)
    rng = np.random.default_rng(SEED)
    vek_q, gagal = {}, []
    for enc in ENCODER:
        if enc not in meta_k:
            gagal.append(f"{enc}: meta.json korpus tidak ada"); continue
        d, m, ada = meta_k[enc]
        ok_u, p_u = periksa_unit_id(d, unit)
        cek = [m.get("n_unit") == HARAPAN_UNIT, m.get("sha256_berkas_korpus") == SHA_BERKAS_KORPUS,
               sorted(ada) == SKENARIO, ok_u is True]
        if uji:
            v = rng.standard_normal((len(q), m["dim"])).astype(np.float32)
            v /= np.linalg.norm(v, axis=1, keepdims=True); sumber_v = "ACAK (UJI)"
        else:
            pv = [x for x in [P("kueri_emb", f"{enc}.npy")] + cari(f"kueri_emb/{enc}.npy", wajib=False)
                  if os.path.exists(x)]
            if not pv:
                gagal.append(f"{enc}: kueri_emb/{enc}.npy tidak ada (jalankan MODE KUERI / KUERI_JINA)"); continue
            mj = json.load(open(pv[0].replace(".npy", ".json"), encoding="utf-8"))
            if mj["query_id"] != qids or mj["revisi_hf"] != m["revisi_hf"]:
                gagal.append(f"{enc}: kueri_emb tidak sepadan (query_id/revisi)"); continue
            v, sumber_v = np.load(pv[0]), pv[0]
        vek_q[enc] = v
        L.append(f"  {'OK   ' if all(cek) else 'GAGAL'} {enc:15s} dim {m['dim']:4d} | revisi {m['revisi_hf'][:10]} | "
                 f"S: {','.join(ada)} | unit_id.txt {'cocok' if ok_u else 'TIDAK COCOK/TIDAK ADA'} | kueri: {sumber_v}")
        if not all(cek):
            gagal.append(f"{enc}: pemeriksaan korpus gagal")
    print("\n".join(L))
    if gagal:
        sys.exit("BERHENTI:\n  " + "\n  ".join(gagal))

    # ---------- 35 run ----------
    runs, info_bm25 = {}, {}
    teks_q = q["query"].astype(str).tolist()
    for S in SKENARIO:
        t0 = time.time()
        i, s, inf = bm25_topk(K[f"text_s{S[1]}"].astype(str).tolist(), teks_q, TOP_K)
        info_bm25[S] = inf
        runs[f"bm25__{S}"] = (i, s)
        log(f"bm25__{S}: {time.time() - t0:.0f} dtk | kosakata {inf['kosakata']:,}")
    for enc in ENCODER:
        d = meta_k[enc][0]
        for S in SKENARIO:
            t0 = time.time()
            runs[f"{enc}__{S}"] = dense_topk(os.path.join(d, f"{S}.npy"), vek_q[enc], TOP_K)
            log(f"{enc}__{S}: {time.time() - t0:.0f} dtk")
        gc.collect()
    # simpan run (format TREC: query_id Q0 unit_id rank skor sistem)
    unit_arr = np.array(unit, dtype=object)
    ranked = {}
    for rn, (i, s) in runs.items():
        with open(P("runs", f"{rn}.trec"), "w", encoding="utf-8") as f:
            for r, qid in enumerate(qids):
                for k in range(TOP_K):
                    f.write(f"{qid} Q0 {unit_arr[i[r, k]]} {k + 1} {s[r, k]:.6f} {rn}\n")
        ranked[rn] = {qid: unit_arr[i[r]].tolist() for r, qid in enumerate(qids)}

    # ---------- diagnostik (BUKAN metrik evaluasi): dokumen topik di top-10 ----------
    dok_unit = dict(zip(unit, K["ID_Dokumen"].astype(int)))
    q_dok = dict(zip(q["query_id"], q["ID_Dokumen"].astype(int)))
    diag = []
    for rn in runs:
        hit = np.mean([any(dok_unit[u] == q_dok[qid] for u in ranked[rn][qid][:10]) for qid in qids])
        diag.append((rn, round(float(hit), 3)))
    diag = pd.DataFrame(diag, columns=["run", "dok_topik_di_top10"])
    diag.to_csv(P("diagnostik_dok_topik_top10.csv"), index=False, encoding="utf-8-sig")

    # ---------- pool putaran 1 ----------
    q1 = q[q.status_pool == "pool"]
    semua = list(runs)
    pilihan = dict(semua=semua, pool_run=POOL_RUN,
                   kontrastif_bm25=[r for r in semua if r.split("__")[0] in ("bm25", "bge_m3", "jina_v3")])
    tak_ada = [r for r in POOL_RUN if r not in runs]
    if tak_ada:
        sys.exit(f"BERHENTI: POOL_RUN memuat run yang tidak ada: {tak_ada}")
    pool = susun_pool(ranked, q1["query_id"].tolist(), POOL_RUN, POOL_KEDALAMAN)
    ukuran = pool.groupby("query_id").size()
    L += ["", f"RUN: {len(runs)} (BM25 x 5 + {len(ENCODER)} encoder x 5), top-{TOP_K}, {len(qids)} kueri -> runs/*.trec",
          "  BM25: " + "; ".join(f"{S} kosakata {v['kosakata']:,}, kueri tanpa kata dikenal {v['kueri_tanpa_kata_dikenal']}"
                               for S, v in info_bm25.items()),
          "", f"POOL PUTARAN 1: {len(q1)} kueri berstatus 'pool' | {len(POOL_RUN)} run x kedalaman {POOL_KEDALAMAN}",
          f"  run: {', '.join(POOL_RUN)}",
          f"  pasangan kueri–unit: {len(pool)} | per kueri: median {ukuran.median():.0f}, min {ukuran.min()}, "
          f"maks {ukuran.max()}",
          f"  unit dari dokumen topik: {np.mean([dok_unit[u] == q_dok[qq] for qq, u in zip(pool.query_id, pool.unit_id)]):.1%}",
          "  Alternatif (hanya ukuran; jumlah pasangan untuk kueri pool):"]
    for nama, (kunci, dalam) in ALT_POOL.items():
        a = susun_pool(ranked, q1["query_id"].tolist(), pilihan[kunci], dalam)
        L.append(f"    {nama:44s}: {len(a):6d} pasangan (median {a.groupby('query_id').size().median():.0f}/kueri)")

    # ---------- lembar penilaian ----------
    Ki = K.set_index("unit_id")
    pool["dokumen"] = [judul.get(int(Ki.at[u, "ID_Dokumen"]), "") for u in pool.unit_id]
    pool["letak"] = [" | ".join(x for x in [jalur(Ki.loc[u]), str(Ki.at[u, "tag"])] if x and x != "nan")
                     for u in pool.unit_id]
    pool["teks_unit"] = [str(Ki.at[u, "text_s1"]) for u in pool.unit_id]
    pool = pool.merge(q[["query_id", "query", "topic_id", "ID_Dokumen", "strata"]].rename(
        columns={"ID_Dokumen": "ID_Dokumen_topik"}), on="query_id")
    pool["parent_id"] = [Ki.at[u, "parent_id"] for u in pool.unit_id]
    pool["acak"] = rng.random(len(pool))
    pool = pool.sort_values(["query_id", "acak"]).drop(columns="acak").reset_index(drop=True)
    pool.to_csv(P("pool", "pool_putaran1.csv"), index=False, encoding="utf-8-sig")
    # subset penilai 2: berstrata dangkal/dalam
    sub = []
    for st, g in q1.groupby("strata"):
        n2 = int(round(FRAKSI_PENILAI2 * len(g)))
        sub += sorted(rng.choice(g["query_id"].to_numpy(), size=n2, replace=False).tolist())
    pool["penilai2"] = pool["query_id"].isin(sub)
    pool[["query_id", "unit_id", "penilai2"]].to_csv(P("pool", "kunci_penilai.csv"), index=False, encoding="utf-8-sig")
    lembar(P("pool", "penilaian_P1.xlsx"), pool,
           f"LEMBAR PENILAIAN RELEVANSI — PENILAI 1 | {pool.query_id.nunique()} kueri, {len(pool)} pasangan")
    p2 = pool[pool.penilai2]
    lembar(P("pool", "penilaian_P2.xlsx"), p2,
           f"LEMBAR PENILAIAN RELEVANSI — PENILAI 2 | {p2.query_id.nunique()} kueri, {len(p2)} pasangan",
           "Penilai 2 bekerja MANDIRI (tanpa melihat penilaian penilai 1); hasilnya dipakai untuk Cohen's kappa.")
    # ---------- diagnostik cakupan: proporsi top-k tiap run yang ada di pool (akan dinilai) ----------
    dinilai = set(zip(pool.query_id, pool.unit_id))
    q1id = q1["query_id"].tolist()
    cak = pd.DataFrame([(rn, *[round(float(np.mean([(qq, u) in dinilai for qq in q1id for u in ranked[rn][qq][:k]])), 3)
                               for k in (5, 10, 20)], "ya" if rn in POOL_RUN else "tidak") for rn in runs],
                       columns=["run", "dinilai@5", "dinilai@10", "dinilai@20", "ikut_pool"])
    cak.to_csv(P("diagnostik_cakupan_pool.csv"), index=False, encoding="utf-8-sig")
    L += ["", "CAKUPAN POOL: proporsi top-k tiap run yang ikut dinilai (laporkan sebagai judged@10)",
          cak.sort_values("dinilai@10", ascending=False).to_string(index=False)]
    L += ["", "LEMBAR PENILAIAN",
          f"  penilaian_P1.xlsx: {pool.query_id.nunique()} kueri, {len(pool)} pasangan",
          f"  penilaian_P2.xlsx: {p2.query_id.nunique()} kueri ({FRAKSI_PENILAI2:.0%}, berstrata), {len(p2)} pasangan",
          "", "DIAGNOSTIK (bukan metrik evaluasi): proporsi kueri yang dokumen topiknya muncul di top-10",
          diag.sort_values("dok_topik_di_top10", ascending=False).to_string(index=False),
          "", f"Waktu total {time.time() - t_mulai:.0f} dtk. Python {platform.python_version()}, pandas {pd.__version__}, "
          f"numpy {np.__version__}"]
    if uji:
        L.insert(1, "*** MODE UJI: vektor kueri ACAK — angka diagnostik tidak bermakna ***")
    open(P("ringkasan_pool.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(dict(mode=MODE, waktu=WAKTU, korpus=p_k, kueri=p_q, hash_prompt=HASH_PROMPT_QTOPIK,
                   bm25=dict(k1=BM25_K1, b=BM25_B, tokenisasi="[0-9a-zà-ɏ]+ huruf kecil, tanpa stemming/kata henti"),
                   top_k=TOP_K, pool_run=POOL_RUN, pool_kedalaman=POOL_KEDALAMAN, fraksi_penilai2=FRAKSI_PENILAI2,
                   seed=SEED, kueri_penilai2=sub,
                   encoder={e: dict(dir=meta_k[e][0], revisi=meta_k[e][1]["revisi_hf"]) for e in ENCODER}),
              open(P("meta_pool.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n".join(L[next(i for i, x in enumerate(L) if x.startswith("RUN:")) - 1:]))
    log(f"SELESAI -> {OUT} (unduh folder pool/, runs/, ringkasan_pool.txt, meta_pool.json, kueri_emb/)")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if MODE == "KUERI":
        mode_kueri(jina=False)
    elif MODE == "KUERI_JINA":
        mode_kueri(jina=True)
    elif MODE in ("POOL", "UJI"):
        mode_pool(uji=MODE == "UJI")
    else:
        sys.exit(f"MODE tidak dikenal: {MODE}")
