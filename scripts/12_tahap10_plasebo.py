# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------------------------------
# English summary (comments, settings and messages below are in Indonesian; see GLOSSARY.md)
# Purpose: title placebo control S4p (title of another regulation of similar length from a different
#   ministry): build S4p, retrieve with BM25, BGE-M3 and jina-v3, compare S4 vs S4p and S4p vs S2.
# Modes, in order: UTAMA (BM25 + BGE-M3, GPU) -> JINA (fresh kernel) -> EVAL (CPU); GAMBAR (figures only); UJI.
# Input: parquet_v5/, hasil_tahap7/, hasil_pool_v2/, kueri_emb/. Output: hasil_tahap10_<mode>/{runs/, tabel/,
#   gambar/, peta_judul_plasebo.csv, ringkasan_tahap10.txt}.
# ----------------------------------------------------------------------------------------------------
"""
tahap10_plasebo.py — TAHAP 10: kontrol plasebo judul (S4p). Satu file, satu sel Kaggle.
Artikel: "Does Document Structure Matter? Zero-Shot Structure-Aware Retrieval and Shapley Attribution for
Indonesian Ministerial Regulations".

PERTANYAAN: apakah kenaikan S4 (judul > penanda: teks) berasal dari INFORMASI judul, atau sekadar dari penambahan
token berbentuk judul? S4p = S4 dengan judul peraturan LAIN (Kuehlkamp dkk., 2026).

RANCANGAN (ditetapkan sebelum melihat hasil)
  * S4p = <judul peraturan donor> + " > " + text_s2. Teks unit dan penanda identik dengan S2/S4.
  * Satu donor per peraturan (dipakai untuk semua unitnya). Donor: peraturan dari KEMENTERIAN BERBEDA, panjang judul
    (jumlah kata) dalam ±15% judul asli, setiap judul donor dipakai sekali (permutasi), acak benih 42. Bila tidak ada
    calon, batas panjang dilonggarkan bertahap (±30%, lalu bebas) dan dilaporkan.
  * Sistem: BM25 (Lucene k1 0,9, b 0,4, tanpa stemming — identik TAHAP 6), BGE-M3 ([CLS]), jina-embeddings-v3
    (retrieval.passage) — cara encode identik embed_korpus.py (TAHAP 5); vektor kueri = kueri_emb beku (TAHAP 6).
  * Evaluasi: qrels beku TAHAP 7, 154 kueri final; nDCG@10 dan nDCG'@10 (S4p tidak ikut pool), judged@10.
    Uji acak berpasangan (10.000) S4 vs S4p (efek informasi) dan S4p vs S2 (efek token); Holm atas 6 uji per metrik;
    tingkat kueri dan tingkat topik. Diagnostik: porsi top-10 dari peraturan topik (S2, S4p, S4).

MODE (jalankan berurutan)
  "UTAMA" -> GPU: bangun S4p, cek token, BM25 S4p (+ cek: BM25 S4 dihitung ulang = run beku), BGE-M3 S4p
             (+ cek: encode ulang 512 unit S4 = vektor beku TAHAP 5, bila input emb bge_m3 ditambahkan) -> runs/
  "JINA"  -> GPU, KERNEL BARU, sel pertama (transformers 4.46.3): jina-embeddings-v3 S4p -> runs/
  "EVAL"  -> CPU: metrik, uji, tabel, gambar berwarna, ringkasan siap pakai untuk naskah
  "UJI"   -> CPU: data sintetis kecil (BM25 + EVAL; tanpa model) untuk menguji alur

INPUT (Add Input di Kaggle)
  1. parquet_v5           : korpus.parquet, dokumen.parquet                        (UTAMA, JINA)
  2. hasil_tahap7         : qrels/qrels_unit.txt, qrels/daftar_kueri_final.csv     (semua mode)
  3. hasil_pool_v2        : runs/*.trec (35), meta_pool.json                       (UTAMA, EVAL)
  4. kueri_emb            : bge_m3.npy/.json, jina_v3.npy/.json (Drive hasil_pool_v1/kueri_emb)   (UTAMA, JINA)
  5. (opsional) emb TAHAP 5 bge_m3/ dan jina_v3/ (S4.npy, meta.json) -> cek kesetiaan encode
  6. (EVAL) keluaran mode UTAMA dan JINA (folder hasil_tahap10_utama/runs/ dan hasil_tahap10_jina/runs/;
     bila dijalankan di sesi yang sama, folder di /kaggle/working ikut dicari otomatis)
KELUARAN: /kaggle/working/hasil_tahap10_<mode>/  (utama, jina, eval, uji)
  utama -> runs/ (bm25, bge_m3), tabel/peta_judul_plasebo.csv, ringkasan_tahap10.txt
  jina  -> runs/ (jina_v3), tabel/peta_judul_plasebo.csv, ringkasan_tahap10.txt
  eval  -> tabel/ (plasebo_*.csv), gambar/FigOR_plasebo.{pdf,eps,png}, ringkasan_tahap10.txt
"""
import os, re, sys, gc, glob, json, time, hashlib, platform, subprocess, datetime, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# ============================================================
# KONFIGURASI
# ============================================================
MODE = "UTAMA"                        # "UTAMA" | "JINA" | "EVAL" | "GAMBAR" | "UJI"
BAHASA = "en"                         # "en" = teks gambar berbahasa Inggris | "id" = bahasa Indonesia
# GAMBAR: menggambar ulang FigOR_plasebo dari tabel/plasebo_ringkas.csv hasil EVAL (tanpa menghitung ulang; CPU, detik)
SEED = 42
DIR_INPUT, DIR_KERJA = "/kaggle/input", "/kaggle/working"
if not os.path.isdir(DIR_INPUT):
    DIR_INPUT, DIR_KERJA = "input", "working"
OUT = os.path.join(DIR_KERJA, f"hasil_tahap10_{MODE.lower()}")   # folder keluaran per mode
SHA_BERKAS_KORPUS = "686950bca341e8d5a87ff3abab4e1c6ef181f3fcca25ea3607b9d12a5801eaf4"
HARAPAN_UNIT = 198_815
TOL_PANJANG = [0.15, 0.30, None]      # toleransi panjang judul donor (kata); None = bebas
MAX_LEN, TOP_K, K_EVAL = 512, 100, 10
N_PERM, N_BOOT = 10_000, 10_000
BM25_K1, BM25_B = 0.9, 0.4
TRANSFORMERS_JINA = "4.46.3"
SISTEM = ["bm25", "bge_m3", "jina_v3"]
NAMA = {"bm25": "BM25", "bge_m3": "BGE-M3", "jina_v3": "jina-v3"}
ENCODER = {"bge_m3": dict(repo="BAAI/bge-m3", pooling="cls"),
           "jina_v3": dict(repo="jinaai/jina-embeddings-v3", pooling="jina_encode", task="retrieval.passage")}
ANGGARAN_TOKEN, MAKS_TEKS_PER_BATCH = 32768, 1024

P = lambda *a: os.path.join(OUT, *a)
WAKTU = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
RINGKAS = []


def log(*a):
    print(f"[{datetime.datetime.now():%H:%M:%S}]", *a, flush=True)


def catat(*b):
    for x in b:
        RINGKAS.append(str(x)); print(x, flush=True)


def henti(m):
    sys.exit("BERHENTI: " + m)


def cari(pola, wajib=True, ket=""):
    k = sorted(glob.glob(os.path.join(DIR_INPUT, "**", pola), recursive=True)) + \
        sorted(glob.glob(os.path.join(OUT, "**", pola), recursive=True)) + \
        sorted(glob.glob(os.path.join(DIR_KERJA, "hasil_tahap10_*", "**", pola), recursive=True))  # + mode lain sesi ini
    k = list(dict.fromkeys(k))
    if not k and wajib:
        henti(f"{pola} tidak ditemukan. {ket}")
    return k


def sha256_berkas(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tulis_ringkasan(nama):
    os.makedirs(OUT, exist_ok=True)
    with open(P(nama), "a", encoding="utf-8") as f:
        f.write("\n".join(RINGKAS) + "\n\n")


# ============================================================
# [0] MUAT DATA
# ============================================================
def muat_korpus(uji):
    p = cari("korpus.parquet", ket="Tambahkan dataset parquet_v5.")
    p = [x for x in p if "parquet_v5" in x.split(os.sep)] or p
    if not uji and sha256_berkas(p[0]) != SHA_BERKAS_KORPUS:
        henti(f"sha256 {p[0]} bukan korpus beku.")
    K = pd.read_parquet(p[0], columns=["unit_id", "ID_Dokumen", "text_s2", "text_s4"])
    if not uji and (len(K) != HARAPAN_UNIT or not K.unit_id.is_unique):
        henti(f"korpus {len(K)} baris / unit_id unik {K.unit_id.is_unique}")
    D = pd.read_parquet(cari("dokumen.parquet")[0])
    kol = {c.lower(): c for c in D.columns}
    if "pemrakarsa" not in kol:
        henti(f"dokumen.parquet tanpa kolom pemrakarsa: {list(D.columns)}")
    D = D.rename(columns={kol["pemrakarsa"]: "pemrakarsa"})
    D["ID"] = D["ID"].astype(int)
    log(f"korpus: {p[0]} | {len(K):,} unit | {len(D)} dokumen")
    return K, D


def muat_tahap7():
    dk = pd.read_csv(cari("daftar_kueri_final.csv", ket="Tambahkan hasil_tahap7.")[0], encoding="utf-8-sig",
                     dtype={"query_id": str})
    qr = pd.read_csv(cari("qrels_unit.txt")[0], sep=" ", header=None, names=["query_id", "x", "unit_id", "rel"],
                     dtype={"query_id": str, "unit_id": str})
    return dk.sort_values("query_id").reset_index(drop=True), qr


def baca_trec(f):
    r = pd.read_csv(f, sep=" ", header=None, names=["q", "x", "u", "rank", "s", "t"], dtype={"q": str, "u": str})
    return {qq: g.sort_values("rank")["u"].tolist() for qq, g in r.groupby("q")}


def muat_runs_beku():
    d = [os.path.dirname(m) for m in cari("meta_pool.json", ket="Tambahkan hasil_pool_v2.")
         if len(glob.glob(os.path.join(os.path.dirname(m), "runs", "*.trec"))) >= 35]
    if not d:
        henti("folder hasil_pool_v2 dengan runs/*.trec (35) tidak ditemukan.")
    runs = {os.path.basename(f)[:-5]: baca_trec(f) for f in sorted(glob.glob(os.path.join(d[0], "runs", "*.trec")))
            if os.path.basename(f).split("__")[0] in SISTEM}
    log(f"run beku: {d[0]} | {len(runs)} run ({', '.join(SISTEM)})")
    return runs


def vektor_kueri(enc, qids):
    p = [x for x in cari(f"{enc}.npy", wajib=False) if os.path.exists(x[:-4] + ".json")]
    p = sorted(p, key=lambda x: os.sep + "kueri_emb" + os.sep not in x)
    if not p:
        henti(f"vektor kueri {enc}.npy + {enc}.json tidak ditemukan (Drive: hasil_pool_v1/kueri_emb/).")
    V = np.load(p[0]).astype(np.float32)
    ids = [str(x) for x in json.load(open(p[0][:-4] + ".json", encoding="utf-8"))["query_id"]]
    pos = {q: i for i, q in enumerate(ids)}
    kurang = [q for q in qids if q not in pos]
    if kurang:
        henti(f"{len(kurang)} kueri final tidak ada di {p[0]}")
    meta = json.load(open(p[0][:-4] + ".json", encoding="utf-8"))
    return V[[pos[q] for q in qids]], meta, p[0]


# ============================================================
# [1] TEKS PLASEBO S4p
# ============================================================
def bangun_s4p(K, D):
    # judul yang benar-benar dipakai di S4 = text_s4 tanpa akhiran " > " + text_s2
    akhir = " > " + K["text_s2"].astype(str)
    s4 = K["text_s4"].astype(str)
    cocok = np.array([a.endswith(b) for a, b in zip(s4, akhir)])
    if not cocok.all():
        henti(f"{(~cocok).sum()} unit: text_s4 bukan '<judul> > ' + text_s2. Contoh: {K.unit_id[~cocok].iloc[:3].tolist()}")
    judul_u = [a[:-len(b)] for a, b in zip(s4, akhir)]
    J = pd.DataFrame(dict(ID=K["ID_Dokumen"].astype(int), judul=judul_u)).drop_duplicates()
    ganda = J.ID.duplicated(keep=False)
    if ganda.any():
        henti(f"{J[ganda].ID.nunique()} dokumen punya lebih dari satu awalan judul di text_s4.")
    J = J.merge(D[["ID", "pemrakarsa"]], on="ID", how="left")
    if J.pemrakarsa.isna().any():
        henti(f"{J.pemrakarsa.isna().sum()} dokumen tanpa pemrakarsa.")
    J["n_kata"] = J.judul.str.split().map(len)
    rng = np.random.default_rng(SEED)
    urut = rng.permutation(len(J))
    pakai, donor, tol_pakai = set(), {}, {}
    ids, pem, nk = J.ID.to_numpy(), J.pemrakarsa.to_numpy(), J.n_kata.to_numpy()
    for i in urut:
        for tol in TOL_PANJANG:
            ok = (pem != pem[i]) & (ids != ids[i]) & ~np.isin(ids, list(pakai))
            if tol is not None:
                ok &= (nk >= nk[i] * (1 - tol)) & (nk <= nk[i] * (1 + tol))
            calon = np.where(ok)[0]
            if len(calon):
                j = calon[rng.integers(len(calon))]
                donor[ids[i]], tol_pakai[ids[i]] = ids[j], tol
                pakai.add(ids[j])
                break
        else:   # semua judul sudah terpakai: boleh dipakai ulang, tetap beda kementerian
            calon = np.where((pem != pem[i]) & (ids != ids[i]))[0]
            j = calon[rng.integers(len(calon))]
            donor[ids[i]], tol_pakai[ids[i]] = ids[j], "ulang"
    jd = dict(zip(J.ID, J.judul))
    Pt = pd.DataFrame(dict(ID=J.ID, pemrakarsa=J.pemrakarsa, judul=J.judul, n_kata=J.n_kata,
                           donor=[donor[x] for x in J.ID], toleransi=[str(tol_pakai[x]) for x in J.ID]))
    Pt["judul_donor"] = Pt.donor.map(jd)
    Pt["pemrakarsa_donor"] = Pt.donor.map(dict(zip(J.ID, J.pemrakarsa)))
    Pt["n_kata_donor"] = Pt.judul_donor.str.split().map(len)
    if (Pt.pemrakarsa == Pt.pemrakarsa_donor).any() or (Pt.ID == Pt.donor).any():
        henti("pemetaan donor melanggar syarat (kementerian sama / diri sendiri).")
    teks = Pt.set_index("ID").judul_donor.reindex(K["ID_Dokumen"].astype(int)).to_numpy() + akhir.to_numpy()
    h = hashlib.sha256("\x1f".join(f"{a}\x1e{b}" for a, b in zip(Pt.ID, Pt.donor)).encode()).hexdigest()
    return np.asarray(teks, dtype=object), Pt, h


def laporan_s4p(Pt, h):
    t = Pt.toleransi.value_counts().to_dict()
    r = (Pt.n_kata_donor / Pt.n_kata)
    catat("S4p — PEMETAAN JUDUL DONOR (benih 42; kementerian berbeda; satu donor per peraturan)",
          f"  dokumen {len(Pt)} | toleransi panjang terpakai {t} | rasio kata donor/asli median {r.median():.2f} "
          f"(p5 {r.quantile(.05):.2f}, p95 {r.quantile(.95):.2f}) | judul donor unik {Pt.donor.nunique()}",
          f"  hash pemetaan {h[:16]}…  (harus sama di mode UTAMA dan JINA)")


# ============================================================
# [2] RETRIEVAL
# ============================================================
def tokenisasi(s):
    return re.findall(r"[0-9a-zà-ɏ]+", str(s).lower())


def bm25_topk(teks_dok, teks_q, k):
    """Identik TAHAP 6: BM25 Lucene idf = ln(1 + (N - df + 0,5)/(df + 0,5))."""
    from sklearn.feature_extraction.text import CountVectorizer
    from scipy.sparse import csr_matrix
    cv = CountVectorizer(tokenizer=tokenisasi, lowercase=False, token_pattern=None, dtype=np.float32)
    X = cv.fit_transform(teks_dok).tocsr()
    N = X.shape[0]
    dl = np.asarray(X.sum(1)).ravel(); avgdl = dl.mean()
    df = np.bincount(X.indices, minlength=X.shape[1])
    idf = np.log1p((N - df + 0.5) / (df + 0.5)).astype(np.float32)
    X = X.tocoo()
    w = (X.data * (BM25_K1 + 1) / (X.data + BM25_K1 * (1 - BM25_B + BM25_B * dl[X.row] / avgdl))) * idf[X.col]
    W = csr_matrix((w.astype(np.float32), (X.row, X.col)), shape=X.shape).T.tocsr()
    Q = cv.transform(teks_q).tocsr()
    out_i, out_s = [], []
    for i in range(Q.shape[0]):
        s = (Q[i] @ W).toarray().ravel()
        top = np.argpartition(-s, k)[:k]
        top = top[np.lexsort((top, -s[top]))]
        out_i.append(top); out_s.append(s[top])
    return np.array(out_i), np.array(out_s)


def dense_topk(E, V, k):
    import torch
    if torch.cuda.is_available():
        Et = torch.as_tensor(np.ascontiguousarray(E), device="cuda")
        S = (torch.as_tensor(V, device="cuda").half() @ Et.T).float()
        s, i = torch.topk(S, k, dim=1)
        i, s = i.cpu().numpy(), s.cpu().numpy()
        del Et, S; torch.cuda.empty_cache()
    else:
        S = np.asarray(V, np.float32) @ np.asarray(E, np.float32).T
        i = np.argpartition(-S, k, axis=1)[:, :k]; s = np.take_along_axis(S, i, 1)
    for r in range(len(i)):
        j = np.lexsort((i[r], -s[r])); i[r], s[r] = i[r][j], s[r][j]
    return i, s


def tulis_trec(nama, qids, unit, i, s):
    os.makedirs(P("runs"), exist_ok=True)
    with open(P("runs", f"{nama}.trec"), "w", encoding="utf-8") as f:
        for r, q in enumerate(qids):
            for k in range(i.shape[1]):
                f.write(f"{q} Q0 {unit[i[r, k]]} {k + 1} {s[r, k]:.6f} {nama}\n")
    log(f"  tersimpan runs/{nama}.trec")


# ============================================================
# [3] ENCODE (identik embed_korpus.py)
# ============================================================
def muat_encoder(enc, revisi):
    import torch
    from transformers import AutoTokenizer, AutoModel
    cfg = ENCODER[enc]
    tok = AutoTokenizer.from_pretrained(cfg["repo"], revision=revisi)
    if cfg["pooling"] == "jina_encode":
        model = AutoModel.from_pretrained(cfg["repo"], revision=revisi, trust_remote_code=True).to("cuda").eval()
        model.half()
    else:
        model = AutoModel.from_pretrained(cfg["repo"], revision=revisi, torch_dtype=torch.float16).to("cuda").eval()
    return tok, model


def fungsi_kode(enc, tok, model):
    import torch, inspect
    import torch.nn.functional as F
    cfg = ENCODER[enc]
    if cfg["pooling"] == "jina_encode":
        par = inspect.signature(model.encode).parameters
        arg = "task" if "task" in par else ("task_type" if "task_type" in par else None)
        if arg is None:
            henti(f"model.encode jina tanpa argumen task/task_type: {list(par)}")

        def kode(teks):
            with torch.inference_mode():
                v = model.encode(teks, **{arg: cfg["task"]}, max_length=MAX_LEN, batch_size=len(teks),
                                 show_progress_bar=False)
            return F.normalize(torch.as_tensor(np.asarray(v, np.float32)), dim=-1).numpy()
        return kode

    def kode(teks):
        e = tok(teks, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            h = model(**e).last_hidden_state.float()
        return F.normalize(h[:, 0], dim=-1).cpu().numpy()
    return kode


def embed(teks, tok, kode):
    import torch
    codes, unik = pd.factorize(pd.Series(teks), sort=False)
    unik = np.asarray(unik, dtype=object)
    pj = np.fromiter((len(x) for x in tok(list(unik), add_special_tokens=True, truncation=False)["input_ids"]),
                     dtype=np.int64, count=len(unik))
    terpotong = int((pj > MAX_LEN).sum())
    urut = np.argsort(-np.minimum(pj, MAX_LEN), kind="stable"); pu = np.minimum(pj, MAX_LEN)[urut]
    out, i, ang, t0, lap = None, 0, ANGGARAN_TOKEN, time.time(), 0.2
    while i < len(unik):
        n = max(1, min(ang // max(1, int(pu[i])), MAKS_TEKS_PER_BATCH, len(unik) - i))
        idx = urut[i:i + n]
        try:
            v = kode([unik[k] for k in idx])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); ang //= 2; log(f"    OOM -> anggaran {ang}"); continue
        if out is None:
            out = np.zeros((len(unik), v.shape[1]), np.float32)
        out[idx] = v; i += n
        if i / len(unik) >= lap:
            log(f"    {i:,}/{len(unik):,} teks unik ({100 * i / len(unik):.0f}%), {time.time() - t0:.0f} dtk"); lap += 0.2
    return out[codes].astype(np.float16), dict(n_unik=len(unik), token_maks=int(pj.max()), terpotong=terpotong,
                                               detik=round(time.time() - t0))


def cek_kesetiaan(enc, K, tok, kode):
    """Encode ulang 512 unit S4 dan bandingkan dengan vektor beku TAHAP 5 (bila input tersedia)."""
    for mp in cari("meta.json", wajib=False):
        try:
            m = json.load(open(mp, encoding="utf-8"))
        except Exception:
            continue
        d = os.path.dirname(mp)
        if m.get("encoder") != enc or not os.path.exists(os.path.join(d, "S4.npy")):
            continue
        E = np.load(os.path.join(d, "S4.npy"), mmap_mode="r")
        if E.shape[0] != len(K):
            continue
        idx = np.random.default_rng(SEED).choice(len(K), 512, replace=False)
        v = kode(K["text_s4"].iloc[idx].astype(str).tolist())
        cos = (v * np.asarray(E[idx], np.float32)).sum(1)
        catat(f"  cek kesetiaan {enc}: encode ulang 512 unit S4 vs vektor beku -> kosinus min {cos.min():.4f}, "
              f"median {np.median(cos):.4f}")
        if cos.min() < 0.99:
            henti(f"{enc}: encode ulang tidak setia dengan vektor TAHAP 5 (kosinus min {cos.min():.4f}).")
        return m.get("revisi_hf")
    catat(f"  cek kesetiaan {enc}: input emb TAHAP 5 tidak ditambahkan -> dilewati (revisi dari kueri_emb .json)")
    return None


def mode_dense(enc, K, D, dk):
    import torch
    if not torch.cuda.is_available():
        henti("GPU tidak aktif (Settings -> Accelerator -> GPU T4).")
    teks, Pt, h = bangun_s4p(K, D)
    laporan_s4p(Pt, h)
    V, meta_q, pq = vektor_kueri(enc, dk.query_id.tolist())
    revisi = meta_q.get("revisi_hf")
    if not revisi:
        henti(f"{pq[:-4]}.json tanpa revisi_hf.")
    tok, model = muat_encoder(enc, revisi)
    kode = fungsi_kode(enc, tok, model)
    r5 = cek_kesetiaan(enc, K, tok, kode)
    if r5 and r5 != revisi:
        henti(f"{enc}: revisi kueri_emb {revisi[:10]} != revisi korpus TAHAP 5 {r5[:10]}")
    log(f"{enc}: revisi {revisi[:12]} | encode S4p {len(K):,} unit …")
    E, st = embed(teks, tok, kode)
    catat(f"  {enc} S4p: {st['n_unik']:,} teks unik | token maks {st['token_maks']} | terpotong {st['terpotong']} | "
          f"{st['detik'] / 60:.1f} menit")
    if st["terpotong"]:
        henti(f"{enc}: {st['terpotong']} teks S4p > {MAX_LEN} token.")
    del model; gc.collect(); torch.cuda.empty_cache()
    i, s = dense_topk(E, V, TOP_K)
    tulis_trec(f"{enc}__S4p", dk.query_id.tolist(), K.unit_id.astype(str).to_numpy(), i, s)
    return Pt, h


def mode_utama(uji=False):
    K, D = muat_korpus(uji)
    dk, qr = muat_tahap7()
    runs = muat_runs_beku()
    teks, Pt, h = bangun_s4p(K, D)
    laporan_s4p(Pt, h)
    os.makedirs(P("tabel"), exist_ok=True)
    Pt.to_csv(P("tabel", "peta_judul_plasebo.csv"), index=False, encoding="utf-8-sig")
    qids, unit = dk.query_id.tolist(), K.unit_id.astype(str).to_numpy()
    # BM25: cek reproduksi S4 lalu S4p
    t0 = time.time()
    i4, _ = bm25_topk(K["text_s4"].astype(str).tolist(), dk["query"].astype(str).tolist(), TOP_K)
    sama = np.mean([unit[i4[r]].tolist() == runs["bm25__S4"][q][:TOP_K] for r, q in enumerate(qids)])
    sama10 = np.mean([unit[i4[r][:10]].tolist() == runs["bm25__S4"][q][:10] for r, q in enumerate(qids)])
    catat(f"  cek BM25 S4 dihitung ulang vs run beku: top-10 identik {sama10:.1%}, top-100 identik {sama:.1%} "
          f"({time.time() - t0:.0f} dtk)")
    if sama10 < 0.99:
        henti("BM25 S4 hitung ulang tidak sama dengan run beku (cek teks kueri / korpus).")
    i, s = bm25_topk(list(teks), dk["query"].astype(str).tolist(), TOP_K)
    tulis_trec("bm25__S4p", qids, unit, i, s)
    if not uji:
        mode_dense("bge_m3", K, D, dk)


def mode_jina():
    if "transformers" in sys.modules:
        henti("transformers sudah terimpor. Restart kernel, lalu jalankan MODE = \"JINA\" sebagai sel pertama.")
    log(f"memasang transformers=={TRANSFORMERS_JINA} + einops …")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"transformers=={TRANSFORMERS_JINA}", "einops"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        henti(f"pip gagal:\n{r.stderr[-1500:]}")
    K, D = muat_korpus(False)
    dk, _ = muat_tahap7()
    mode_dense("jina_v3", K, D, dk)


# ============================================================
# [4] EVAL
# ============================================================
DISC = 1.0 / np.log2(np.arange(2, K_EVAL + 2))


def metrik(rank, judg):
    rels = sorted((v for v in judg.values() if v > 0), reverse=True)[:K_EVAL]
    idcg = float(np.sum(np.array(rels, float) * DISC[:len(rels)])) if rels else 0.0
    if idcg <= 0:
        return 0.0, 0.0, float(np.mean([u in judg for u in rank[:K_EVAL]]))
    g = np.array([judg.get(u, 0) for u in rank[:K_EVAL]], float)
    kd = [u for u in rank if u in judg][:K_EVAL]
    gk = np.array([judg[u] for u in kd], float)
    return (float(np.sum(g * DISC[:len(g)]) / idcg), float(np.sum(gk * DISC[:len(gk)]) / idcg),
            float(np.mean([u in judg for u in rank[:K_EVAL]])))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); a = np.empty(m); r = 0.0
    for i, j in enumerate(o):
        r = max(r, (m - i) * p[j]); a[j] = min(1.0, r)
    return a


def uji_tanda(d, grup, rng):
    d = np.asarray(d, float)
    kode, inv = np.unique(grup, return_inverse=True)
    s = np.bincount(inv, weights=d, minlength=len(kode))
    perm = rng.choice([-1.0, 1.0], size=(N_PERM, len(kode))) @ s / len(d)
    return float((np.sum(np.abs(perm) >= abs(d.mean()) - 1e-12) + 1) / (N_PERM + 1))


def ik(x, rng):
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    m = np.asarray(x)[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def mode_eval():
    dk, qr = muat_tahap7()
    beku = muat_runs_beku()
    plas, temu = {}, {s: cari(f"{s}__S4p.trec", wajib=False) for s in SISTEM}
    for s in SISTEM:
        log(f"run plasebo {s}: " + (temu[s][0] if temu[s] else "TIDAK DITEMUKAN"))
    hilang = [s for s in SISTEM if not temu[s]]
    if hilang:
        henti(f"run S4p tidak ditemukan: {', '.join(hilang)}. Dicari di {DIR_INPUT}/** dan {DIR_KERJA}/hasil_tahap10_*/**. "
              f"Tambahkan folder runs/ hasil mode UTAMA (bm25, bge_m3) dan JINA (jina_v3) sebagai Input "
              f"(Dataset dari Drive, atau Notebook Output dari versi yang disimpan).")
    for s in SISTEM:
        plas[f"{s}__S4p"] = baca_trec(temu[s][0])
    runs = {**{k: v for k, v in beku.items() if k.split("__")[1] in ("S1", "S2", "S4", "S5")}, **plas}
    qids = dk.query_id.tolist()
    J = {q: dict(zip(g.unit_id, g.rel)) for q, g in qr.groupby("query_id")}
    dok_q = dict(zip(dk.query_id, dk.ID_Dokumen.astype(int)))
    rows = []
    for rn, rr in runs.items():
        s, S = rn.split("__")
        for q in qids:
            if q not in rr:
                henti(f"{rn}: kueri {q} tidak ada.")
            a, b, c = metrik(rr[q], J.get(q, {}))
            dok10 = np.mean([int(u.split("_")[0]) == dok_q[q] for u in rr[q][:K_EVAL]])
            rows.append(dict(sistem=s, skenario=S, query_id=q, ndcg10=a, ndcg10_kondensasi=b, judged10=c, dok_topik10=dok10))
    M = pd.DataFrame(rows).merge(dk[["query_id", "topic_id"]], on="query_id")
    os.makedirs(P("tabel"), exist_ok=True)
    M.to_csv(P("tabel", "plasebo_per_kueri.csv"), index=False, encoding="utf-8-sig")
    pm = cari("metrik_per_kueri.csv", wajib=False)
    if pm:
        ref = pd.read_csv(pm[0], encoding="utf-8-sig", dtype={"query_id": str})
        ref = ref[(ref.tingkat == "unit") & ref.sistem.isin(SISTEM)][["sistem", "skenario", "query_id", "ndcg10"]]
        c = M.merge(ref, on=["sistem", "skenario", "query_id"], suffixes=("", "_t7"))
        sel = float((c.ndcg10 - c.ndcg10_t7).abs().max())
        catat(f"cek: nDCG@10 S1/S2/S4/S5 hitung ulang = metrik_per_kueri.csv ({len(c)} baris, selisih maks {sel:.1e})")
        if sel > 1e-9:
            henti("metrik hitung ulang berbeda dari TAHAP 7.")
    R = M.groupby(["sistem", "skenario"])[["ndcg10", "ndcg10_kondensasi", "judged10", "dok_topik10"]].mean()
    R = R.unstack("skenario")
    R.to_csv(P("tabel", "plasebo_ringkas.csv"), encoding="utf-8-sig")
    catat("", "RERATA (154 kueri)")
    for met in ("ndcg10", "ndcg10_kondensasi", "judged10", "dok_topik10"):
        t = R[met].reindex(SISTEM)[["S1", "S2", "S4p", "S4", "S5"]]
        catat(f"[{met}]", t.round(3).to_string())
    # uji
    hasil = []
    for met in ("ndcg10", "ndcg10_kondensasi"):
        W = M.pivot_table(index="query_id", columns=["sistem", "skenario"], values=met).loc[qids]
        top = dk.set_index("query_id").loc[qids, "topic_id"].astype(str).values
        for tingkat, grup in (("kueri", np.array(qids)), ("topik", top)):
            rng = np.random.default_rng(SEED); blk = []
            for s in SISTEM:
                for nama, a, b in (("informasi: S4 - S4p", "S4", "S4p"), ("token: S4p - S2", "S4p", "S2")):
                    d = W[(s, a)].values - W[(s, b)].values
                    lo, hi = ik(d, rng)
                    blk.append(dict(metrik=met, tingkat=tingkat, sistem=s, perbandingan=nama, selisih=d.mean(),
                                    ik_bawah=lo, ik_atas=hi, p=uji_tanda(d, grup, rng)))
            for x, hh in zip(blk, holm([x["p"] for x in blk])):
                x["p_holm"] = hh
            hasil += blk
    U = pd.DataFrame(hasil)
    U.to_csv(P("tabel", "plasebo_uji.csv"), index=False, encoding="utf-8-sig")
    catat("", "UJI ACAK BERPASANGAN (10.000; Holm atas 6 uji per metrik dan tingkat)",
          U.round(4).to_string(index=False))
    # porsi efek judul yang bersifat informasi
    catat("", "PORSI KENAIKAN S4 - S2 YANG HILANG PADA PLASEBO  ((S4 - S4p) / (S4 - S2))")
    for met in ("ndcg10", "ndcg10_kondensasi"):
        t = R[met]
        catat(f"  [{met}] " + "; ".join(f"{NAMA[s]} {((t.loc[s, 'S4'] - t.loc[s, 'S4p']) / (t.loc[s, 'S4'] - t.loc[s, 'S2'])):.0%}"
                                        for s in SISTEM))
    gambar(R, U)
    kalimat(R, U)


def kalimat(R, U):
    u = U[(U.tingkat == "kueri") & (U.metrik == "ndcg10")].set_index(["sistem", "perbandingan"])
    t = R["ndcg10"]
    catat("", "KALIMAT SIAP PAKAI (Bagian 5.3; periksa sebelum dipakai):")
    for s in SISTEM:
        a, b = u.loc[(s, "informasi: S4 - S4p")], u.loc[(s, "token: S4p - S2")]
        catat(f"  {NAMA[s]}: S2 {t.loc[s, 'S2']:.3f}, S4p {t.loc[s, 'S4p']:.3f}, S4 {t.loc[s, 'S4']:.3f}; "
              f"S4 − S4p = {a.selisih:+.3f} (IK {a.ik_bawah:+.3f} hingga {a.ik_atas:+.3f}; p Holm {a.p_holm:.3f}); "
              f"S4p − S2 = {b.selisih:+.3f} (p Holm {b.p_holm:.3f})")


# ============================================================
# [5] GAMBAR (gaya tahap8: 174 mm, sans 8 pt, Okabe-Ito)
# ============================================================
def gambar(R, U):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ada = {f.name for f in font_manager.fontManager.ttflist}
    huruf = next((h for h in ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"] if h in ada), "DejaVu Sans")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [huruf], "font.size": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
                         "hatch.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
    MM = 1 / 25.4
    gaya_s = {"S2": ("#BBBBBB", ""), "S4p": ("#E69F00", "////"), "S4": ("#D55E00", "")}
    fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 68 * MM), gridspec_kw=dict(wspace=0.32))
    for ax, met, lab, h in ((axs[0], "ndcg10", "nDCG@10", "a"), (axs[1], "dok_topik10", "Share of top 10 from the source regulation" if BAHASA == "en" else "Porsi top-10 dari peraturan topik", "b")):
        x = np.arange(len(SISTEM)); w = 0.26
        for k, S in enumerate(("S2", "S4p", "S4")):
            c, ha = gaya_s[S]
            ax.bar(x + (k - 1) * w, R[met].reindex(SISTEM)[S], w, color=c, hatch=ha, ec="0.15", lw=0.4)
            if met == "ndcg10":
                ax.plot(x + (k - 1) * w, R["ndcg10_kondensasi"].reindex(SISTEM)[S], ls="none", marker="D", ms=3.2,
                        mfc="white", mec="0.1", mew=0.7)
        ax.set_xticks(x); ax.set_xticklabels([NAMA[s] for s in SISTEM]); ax.set_ylabel(lab)
        ax.text(-0.02, 1.02, f"({h})", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")
    leg = [Patch(fc="#BBBBBB", ec="0.15", lw=0.4, label="S2 (tag)" if BAHASA == "en" else "S2 (penanda)"),
           Patch(fc="#E69F00", ec="0.15", lw=0.4, hatch="////", label="S4p (title of another regulation)" if BAHASA == "en" else "S4p (judul peraturan lain)"),
           Patch(fc="#D55E00", ec="0.15", lw=0.4, label="S4 (original title)" if BAHASA == "en" else "S4 (judul asli)"),
           Line2D([], [], ls="none", marker="D", ms=3.2, mfc="white", mec="0.1", label="nDCG′@10")]
    fig.legend(handles=leg, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08))
    os.makedirs(P("gambar"), exist_ok=True)
    for ext, kw in (("pdf", {}), ("eps", {}), ("png", {"dpi": 600, "facecolor": "white"})):
        fig.savefig(P("gambar", f"FigOR_plasebo.{ext}"), **kw)
    plt.close(fig)
    log("gambar: FigOR_plasebo (pdf/eps/png)")


# ============================================================
# [6] DATA UJI SINTETIS (tanpa model)
# ============================================================
def buat_uji():
    global DIR_INPUT, SISTEM
    base = os.path.join(DIR_KERJA, "uji_tahap10"); DIR_INPUT = base
    rng = np.random.default_rng(3)
    pv = os.path.join(base, "parquet_v5"); os.makedirs(pv, exist_ok=True)
    pem = [f"KEMENTERIAN {x}" for x in "ABCDEFGH"]
    tema = ["pajak", "pendidikan", "kesehatan", "pertanian", "perhubungan", "industri", "agama", "perdagangan"]
    docs, rows = [], []
    for d in range(60):
        ID = 30000 + d; tm = tema[d % 8]
        judul = f"Peraturan Menteri {tema[d % 8].title()} Nomor {d} Tahun 2020 tentang Tata Cara {tm} {'layanan ' * (d % 3)}".strip()
        docs.append(dict(ID=ID, judul_korpus=judul, pemrakarsa=pem[d % 8]))
        for p in range(15):
            teks = f"permohonan {tm} diajukan kepada pejabat dengan syarat dokumen {rng.choice(['lengkap', 'sah', 'asli'])}"
            tag = f"Pasal {p + 1} ayat (1)"
            rows.append(dict(unit_id=f"{ID}_P{p + 1}_A1", ID_Dokumen=ID, text_s2=f"{tag}: {teks}",
                             text_s4=f"{judul} > {tag}: {teks}"))
    K = pd.DataFrame(rows); D = pd.DataFrame(docs)
    K.to_parquet(os.path.join(pv, "korpus.parquet")); D.to_parquet(os.path.join(pv, "dokumen.parquet"))
    qids = [f"H{i:04d}" for i in range(40)]
    qdoc = [30000 + (i * 3) % 60 for i in range(40)]
    dk = pd.DataFrame(dict(query_id=qids, topic_id=[f"T{i // 2:02d}" for i in range(40)], ID_Dokumen=qdoc,
                           query=[f"bagaimana tata cara {tema[(q - 30000) % 8]} permohonan" for q in qdoc]))
    t7 = os.path.join(base, "hasil_tahap7", "qrels"); os.makedirs(t7, exist_ok=True)
    dk.to_csv(os.path.join(t7, "daftar_kueri_final.csv"), index=False, encoding="utf-8-sig")
    unit = K.unit_id.to_numpy()
    d_pool = os.path.join(base, "hasil_pool_v2"); os.makedirs(os.path.join(d_pool, "runs"), exist_ok=True)
    json.dump(dict(pool_run=["bm25__S1"], pool_kedalaman=5), open(os.path.join(d_pool, "meta_pool.json"), "w"))
    for S, kol in (("S1", "text_s2"), ("S2", "text_s2"), ("S3", "text_s2"), ("S4", "text_s4"), ("S5", "text_s4")):
        for s in ("bm25", "bge_m3", "jina_v3"):
            if s == "bm25":
                i, sc = bm25_topk(K[kol].tolist(), dk["query"].tolist(), 50)
            else:
                i = np.array([rng.permutation(len(K))[:50] for _ in qids]); sc = np.tile(np.linspace(1, 0, 50), (40, 1))
            with open(os.path.join(d_pool, "runs", f"{s}__{S}.trec"), "w") as f:
                for r, q in enumerate(qids):
                    for k in range(50):
                        f.write(f"{q} Q0 {unit[i[r, k]]} {k + 1} {sc[r, k]:.4f} {s}__{S}\n")
    for s in ("bge_m3", "jina_v3", "indogovbert_c2", "indogovbert_c1", "cahya_bert", "mbert_uncased"):
        for S in ("S1", "S2", "S3", "S4", "S5"):
            src = os.path.join(d_pool, "runs", f"bm25__{S}.trec")
            if s not in ("bge_m3", "jina_v3"):
                open(os.path.join(d_pool, "runs", f"{s}__{S}.trec"), "w").write(open(src).read())
    with open(os.path.join(t7, "qrels_unit.txt"), "w") as f:
        for q, d in zip(qids, qdoc):
            for p in range(15):
                f.write(f"{q} 0 {d}_P{p + 1}_A1 {1 if p < 4 else 0}\n")
    for s in ("bge_m3", "jina_v3"):   # run plasebo dense tiruan
        os.makedirs(P("runs"), exist_ok=True)
        with open(P("runs", f"{s}__S4p.trec"), "w") as f:
            for q in qids:
                for k, u in enumerate(rng.permutation(unit)[:50]):
                    f.write(f"{q} Q0 {u} {k + 1} {1 - k / 50:.4f} {s}__S4p\n")
    global TOP_K
    TOP_K = 50
    log(f"data uji -> {base}")


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    catat(f"TAHAP 10 — KONTROL PLASEBO | MODE {MODE} | {WAKTU} | Python {platform.python_version()}, "
          f"pandas {pd.__version__}, numpy {np.__version__}")
    if MODE == "UTAMA":
        mode_utama()
    elif MODE == "JINA":
        mode_jina()
    elif MODE == "EVAL":
        mode_eval()
    elif MODE == "GAMBAR":
        f = cari("plasebo_ringkas.csv", wajib=False)
        if not f:
            henti("plasebo_ringkas.csv tidak ditemukan; tambahkan folder hasil_tahap10_eval sebagai Input.")
        log(f"plasebo_ringkas: {f[0]}")
        gambar(pd.read_csv(f[0], header=[0, 1], index_col=0), None)
    elif MODE == "UJI":
        buat_uji(); RINGKAS.insert(1, "*** MODE UJI: data sintetis — angka tidak bermakna ***")
        mode_utama(uji=True); mode_eval()
    else:
        henti(f"MODE tidak dikenal: {MODE}")
    tulis_ringkasan("ringkasan_tahap10.txt")
    log(f"SELESAI -> {OUT}")
