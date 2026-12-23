# ----------------------------------------------------------------------------------------------------
# English summary (comments, settings and messages below are in Indonesian; see GLOSSARY.md)
# Purpose: embed all 198,815 units in scenarios S1-S5 with six encoders (mean pooling for MLM encoders,
#   [CLS] for BGE-M3, encode(task='retrieval.passage') for jina-v3); vectors are L2-normalised, stored in float16.
# Sessions (SESI), in order: A (IndoGovBERT C2, C1) -> B (cahya BERT, mBERT) -> C (BGE-M3) -> D (jina-v3, fresh
#   kernel, installs transformers 4.46.3). GPU required. Input: parquet_v5/korpus.parquet.
# Output: emb/<encoder>/S1..S5.npy, meta.json, ringkasan_embedding.txt; emb/unit_id.txt.
# ----------------------------------------------------------------------------------------------------
# =============================================================================
# embed_korpus.py  —  TAHAP 5: Embedding knowledge corpus (parquet v5)
# Artikel: "Does Document Structure Matter? Zero-Shot Structure-Aware Retrieval
#           and Shapley Attribution for Indonesian Ministerial Regulations"
#
# Satu sel Kaggle | Accelerator: GPU (T4/P100) | Internet: ON
# Input  : dataset Kaggle berisi parquet_v5/korpus.parquet
# Output : /kaggle/working/emb/<encoder>/S1..S5.npy (float16, baris = urutan unit_id)
#          /kaggle/working/emb/<encoder>/meta.json, ringkasan_embedding.txt
#          /kaggle/working/emb/unit_id.txt (urutan baris yang dipakai semua .npy)
#
# 6 encoder (keputusan E1, 15 Nov 2026). Pooling MLM = mean pooling (E2).
# Bobot model IndoGovBERT diperiksa otomatis sebelum dipakai (E3).
#
# Cara pakai: pilih SESI di bawah, lalu "Save Version → Save & Run All (Commit)"
# agar keluaran tersimpan walaupun browser ditutup. Bila sesi terputus, tambahkan
# keluaran versi sebelumnya sebagai Input: berkas yang sudah valid akan disalin
# dan tidak di-embed ulang.
# =============================================================================
import os, sys, json, time, glob, hashlib, shutil, platform, subprocess, gc, datetime

# ----------------------------- 0. KONFIGURASI --------------------------------
SESI = "A"   # "A" | "B" | "C" | "D" | "SEMUA"
PEMBAGIAN_SESI = {
    "A": ["indogovbert_c2", "indogovbert_c1"],   # ± 3,1 GB keluaran
    "B": ["cahya_bert", "mbert_uncased"],         # ± 3,1 GB
    "C": ["bge_m3"],                              # ± 2,0 GB
    "D": ["jina_v3"],                             # ± 2,0 GB — WAJIB sesi sendiri (transformers 4, lihat bawah)
}
# Kode khusus jina-v3 (XLMRobertaLoRA) tidak cocok dengan transformers 5 (run 16 Nov 2026:
# AttributeError 'all_tied_weights_keys'). Bila jina ada di sesi, versi ini dipasang otomatis SEBELUM
# transformers diimpor. Bila gagal juga, coba "4.44.2".
TRANSFORMERS_JINA = "4.46.3"
SKENARIO = ["S1", "S2", "S3", "S4", "S5"]
MAX_LEN = 512
SHA_BERKAS_KORPUS = "686950bca341e8d5a87ff3abab4e1c6ef181f3fcca25ea3607b9d12a5801eaf4"
SHA_ISI_KORPUS = "e17d3b63d1c7869db7d2afe441f92db9682817e77b68e1c6b383414a2bd77649"
DIR_KERJA = "/kaggle/working"
DIR_INPUT = "/kaggle/input"
# Anggaran token ter-padding per batch (jumlah teks × panjang terpanjang di batch).
# Otomatis dibagi dua bila GPU kehabisan memori.
ANGGARAN_TOKEN = {"base": 65536, "large": 32768}
MAKS_TEKS_PER_BATCH = 1024
SIMPAN_CLS = False   # True = MLM juga menyimpan vektor [CLS] (analisis kepekaan E2; +1,5 GB/encoder)
SEED = 42
PERANGKAT = "cuda"

ENCODER = {
    "indogovbert_c2": dict(repo="just-108/IndoGovBERT-SC-C2", kelompok="MLM, domain regulasi (MODEL UTAMA)",
                           pooling="mean", ukuran="base", cek_bobot=True),
    "indogovbert_c1": dict(repo="just-108/IndoGovBERT-SC-C1", kelompok="MLM, domain pemerintahan (surat dinas)",
                           pooling="mean", ukuran="base", cek_bobot=True),
    "cahya_bert":     dict(repo="cahya/bert-base-indonesian-522M", kelompok="MLM, Indonesia umum",
                           pooling="mean", ukuran="base", cek_bobot=True),
    "mbert_uncased":  dict(repo="bert-base-multilingual-uncased", kelompok="MLM, multilingual",
                           pooling="mean", ukuran="base", cek_bobot=True),
    "bge_m3":         dict(repo="BAAI/bge-m3", kelompok="embedding retrieval (contrastive)",
                           pooling="cls", ukuran="large", cek_bobot=False),
    "jina_v3":        dict(repo="jinaai/jina-embeddings-v3", kelompok="embedding retrieval (contrastive)",
                           pooling="jina_encode", ukuran="large", cek_bobot=False,
                           task="retrieval.passage", lisensi="CC BY-NC 4.0 (sebut di Metode)"),
}

# ----------------------------- 1. UTILITAS -----------------------------------
def log(*a):
    print(f"[{datetime.datetime.now():%H:%M:%S}]", *a, flush=True)

def sha256_berkas(path, blok=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(blok), b""):
            h.update(b)
    return h.hexdigest()

def pastikan_paket(daftar):
    if "jina_v3" in daftar:
        if len(daftar) > 1:
            sys.exit("BERHENTI: jina_v3 harus dijalankan sendirian (SESI = \"D\") karena memakai transformers 4.")
        if "transformers" in sys.modules:
            sys.exit("BERHENTI: transformers sudah terimpor di kernel ini. Restart kernel / jalankan via Save Version.")
        log(f"memasang transformers=={TRANSFORMERS_JINA} untuk jina-v3 …")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"transformers=={TRANSFORMERS_JINA}"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"BERHENTI: pip install transformers=={TRANSFORMERS_JINA} gagal:\n{r.stderr[-2000:]}")
    for modul, paket in [("einops", "einops")]:
        try:
            __import__(modul)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", paket], check=False)

def cari_korpus():
    kandidat = sorted(glob.glob(f"{DIR_INPUT}/**/korpus.parquet", recursive=True))
    if not kandidat:
        sys.exit("BERHENTI: korpus.parquet tidak ditemukan di /kaggle/input. Tambahkan dataset parquet_v5.")
    return kandidat[0]

def info_lingkungan():
    import numpy as np, pandas as pd, torch, transformers
    d = dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
             numpy=np.__version__, pandas=pd.__version__)
    if torch.cuda.is_available():
        d["gpu"] = torch.cuda.get_device_name(0)
    return d

def revisi_hf(repo):
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo)
    return info.sha, [s.rfilename for s in (info.siblings or [])]

def rencana_batch(panjang_urut, mulai, anggaran):
    """panjang_urut menurun. Ambil teks sejak `mulai` selama n × panjang_pertama ≤ anggaran."""
    L = max(1, int(panjang_urut[mulai]))
    n = max(1, min(anggaran // L, MAKS_TEKS_PER_BATCH, len(panjang_urut) - mulai))
    return mulai + n

# ----------------------------- 2. MUAT ENCODER -------------------------------
def muat_encoder(nama, cfg, dev):
    import torch
    from transformers import AutoTokenizer, AutoModel
    sha, berkas = revisi_hf(cfg["repo"])
    log(f"{nama}: repo {cfg['repo']} @ {sha[:12]}")
    # E3: repo harus memuat bobot, bukan hanya tokenizer
    bobot = [b for b in berkas if b.endswith(".safetensors") or (b.endswith(".bin") and "pytorch_model" in b)]
    if not bobot:
        sys.exit(f"BERHENTI (E3): repo {cfg['repo']} tidak memuat berkas bobot model. Berkas: {berkas}")
    tok = AutoTokenizer.from_pretrained(cfg["repo"], revision=sha, trust_remote_code=False)
    if cfg["pooling"] == "jina_encode":
        # Tanpa argumen dtype: transformers 5 meneruskan torch_dtype ke konfigurasi jina yang
        # mengharapkan string → TypeError (run sesi C, 15 Nov 2026). fp16 dipasang sesudah dimuat.
        model = AutoModel.from_pretrained(cfg["repo"], revision=sha, trust_remote_code=True)
        model.to(dev).eval()
        try:
            model.half()
            import inspect, numpy as _np
            arg = "task" if "task" in inspect.signature(model.encode).parameters else "task_type"
            uji = model.encode(["Pasal 1 Dalam Peraturan Menteri ini"], **{arg: cfg["task"]}, max_length=MAX_LEN)
            if not _np.isfinite(_np.asarray(uji, dtype=_np.float32)).all():
                raise ValueError("fp16 menghasilkan NaN/Inf")
            cfg["presisi"] = "fp16"
        except Exception as e:
            log(f"  fp16 gagal ({type(e).__name__}: {e}) → kembali ke fp32 (lebih lambat ±2×)")
            model.float()
            cfg["presisi"] = "fp32"
        log(f"  jina presisi inferensi: {cfg['presisi']}")
    else:
        model, info = AutoModel.from_pretrained(cfg["repo"], revision=sha, torch_dtype=torch.float16,
                                                output_loading_info=True)
        hilang = [k for k in info.get("missing_keys", []) if not k.startswith("pooler")]
        if cfg["cek_bobot"] and hilang:
            sys.exit(f"BERHENTI (E3): {len(hilang)} bobot encoder tidak ada di checkpoint "
                     f"(diinisialisasi acak), mis. {hilang[:5]}")
        if info.get("missing_keys"):
            log(f"  catatan: kunci hilang (diabaikan, tidak dipakai): {info['missing_keys'][:4]}")
    model.to(dev).eval()
    return tok, model, sha, bobot

def buat_fungsi_kode(cfg, tok, model, dev):
    import numpy as np, torch
    import torch.nn.functional as F
    if cfg["pooling"] == "jina_encode":
        # nama argumen task dibaca dari signature (kode jina terbaru: task= ; lama: task_type=).
        # Salah nama → adapter LoRA tidak aktif tanpa galat, jadi wajib dicek, bukan ditebak.
        import inspect
        param = inspect.signature(model.encode).parameters
        arg = "task" if "task" in param else ("task_type" if "task_type" in param else None)
        if arg is None:
            sys.exit(f"BERHENTI: model.encode jina tidak punya argumen task/task_type: {list(param)}")
        def kode(teks):
            with torch.inference_mode():
                v = model.encode(teks, **{arg: cfg["task"]}, max_length=MAX_LEN, batch_size=len(teks),
                                 show_progress_bar=False)
            v = torch.as_tensor(np.asarray(v, dtype=np.float32))
            return {"utama": F.normalize(v, dim=-1).numpy()}
        return kode, f"jina encode({arg}='{cfg['task']}'), L2-norm"

    def kode(teks):
        enc = tok(teks, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(dev)
        with torch.inference_mode():
            h = model(**enc).last_hidden_state.float()
        hasil = {}
        if cfg["pooling"] == "mean":
            m = enc["attention_mask"].unsqueeze(-1).float()
            hasil["utama"] = F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1.0), dim=-1).cpu().numpy()
            if SIMPAN_CLS:
                hasil["cls"] = F.normalize(h[:, 0], dim=-1).cpu().numpy()
        else:  # cls
            hasil["utama"] = F.normalize(h[:, 0], dim=-1).cpu().numpy()
        return hasil
    ket = "mean pooling (attention mask), L2-norm" if cfg["pooling"] == "mean" else "dense [CLS], L2-norm, tanpa prefiks"
    return kode, ket

# ----------------------------- 3. EMBED SATU SKENARIO ------------------------
def embed_teks_unik(teks_unik, tok, kode, ukuran):
    import numpy as np, torch
    t0 = time.time()
    ids = tok(list(teks_unik), add_special_tokens=True, truncation=False)["input_ids"]
    panjang = np.fromiter((len(x) for x in ids), dtype=np.int64, count=len(ids))
    del ids
    terpotong = int((panjang > MAX_LEN).sum())
    urut = np.argsort(-np.minimum(panjang, MAX_LEN), kind="stable")
    pj_urut = np.minimum(panjang, MAX_LEN)[urut]
    anggaran = ANGGARAN_TOKEN[ukuran]
    keluaran, i, n_batch, laporan = {}, 0, 0, 0.25
    N = len(teks_unik)
    while i < N:
        j = rencana_batch(pj_urut, i, anggaran)
        idx = urut[i:j]
        try:
            hasil = kode([teks_unik[k] for k in idx])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if anggaran <= 512:
                raise
            anggaran //= 2
            log(f"    OOM → anggaran token diturunkan ke {anggaran}")
            continue
        for kunci, v in hasil.items():
            if kunci not in keluaran:
                keluaran[kunci] = np.zeros((N, v.shape[1]), dtype=np.float32)
            keluaran[kunci][idx] = v
        i, n_batch = j, n_batch + 1
        if i / N >= laporan:
            log(f"    {i:,}/{N:,} teks unik ({100*i/N:.0f}%), {time.time()-t0:.0f} dtk")
            laporan += 0.25
    stat_tok = dict(token_maks=int(panjang.max()), token_median=float(np.median(panjang)),
                    token_p95=float(np.percentile(panjang, 95)), terpotong=terpotong, n_batch=n_batch)
    return keluaran, stat_tok, time.time() - t0

def statistik_vektor(E16, E_unik):
    import numpy as np
    rng = np.random.default_rng(SEED)
    X = E16.astype(np.float32)
    norma = np.linalg.norm(X, axis=1)
    m = len(E_unik)
    a, b = rng.integers(0, m, 10000), rng.integers(0, m, 10000)
    ok = a != b
    cos = (E_unik[a[ok]] * E_unik[b[ok]]).sum(1)
    return dict(nan=int(np.isnan(X).sum()), inf=int(np.isinf(X).sum()),
                norma_min=float(norma.min()), norma_maks=float(norma.max()), norma_rerata=float(norma.mean()),
                anisotropi_kos_acak=float(cos.mean()))

def simpan_npy(path, arr):
    import numpy as np
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)

# ----------------------------- 4. LANJUTAN (RESUME) --------------------------
def baca_meta(dir_enc):
    p = os.path.join(dir_enc, "meta.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return None

def berkas_valid(dir_enc, S, n):
    import numpy as np
    p = os.path.join(dir_enc, f"{S}.npy")
    meta = baca_meta(dir_enc)
    if not os.path.exists(p) or not meta:
        return False
    if meta.get("sha256_berkas_korpus") != SHA_BERKAS_KORPUS or S not in meta.get("skenario", {}):
        return False
    try:
        a = np.load(p, mmap_mode="r")
    except Exception:
        return False
    if a.ndim != 2 or a.shape[0] != n or a.dtype != np.float16 or a.shape[1] != meta.get("dim"):
        return False
    contoh = np.asarray(a[:: max(1, n // 2000)], dtype=np.float32)
    return bool(np.isfinite(contoh).all())

def ambil_dari_input(nama, S, n, dir_enc):
    """Salin S.npy yang sudah valid dari keluaran versi sebelumnya (dipasang sebagai Input)."""
    for meta_p in glob.glob(f"{DIR_INPUT}/**/emb/{nama}/meta.json", recursive=True):
        d = os.path.dirname(meta_p)
        if berkas_valid(d, S, n):
            os.makedirs(dir_enc, exist_ok=True)
            shutil.copy(os.path.join(d, f"{S}.npy"), os.path.join(dir_enc, f"{S}.npy"))
            if SIMPAN_CLS and os.path.exists(os.path.join(d, f"{S}_cls.npy")):
                shutil.copy(os.path.join(d, f"{S}_cls.npy"), os.path.join(dir_enc, f"{S}_cls.npy"))
            lama = baca_meta(d)
            meta = baca_meta(dir_enc) or {k: v for k, v in lama.items() if k != "skenario"} | {"skenario": {}}
            meta["skenario"][S] = lama["skenario"][S] | {"disalin_dari": d}
            with open(os.path.join(dir_enc, "meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
            return True
    return False

# ----------------------------- 5. RINGKASAN ----------------------------------
def tulis_ringkasan(dir_enc, meta):
    baris = [f"Encoder : {meta['encoder']}  ({meta['repo']} @ {meta['revisi_hf']})",
             f"Kelompok: {meta['kelompok']}",
             f"Vektor  : {meta['pooling']} | dim {meta['dim']} | max_length {MAX_LEN} | simpan float16",
             f"Korpus  : n={meta['n_unit']:,} | sha256 berkas {SHA_BERKAS_KORPUS[:16]}… | isi {SHA_ISI_KORPUS[:16]}…",
             f"Lingk.  : {meta['lingkungan']}", ""]
    kol = ["S", "n_unik", "tok_med", "tok_p95", "tok_maks", "terpotong", "detik", "NaN", "norma_min", "norma_maks", "aniso"]
    baris.append("  ".join(f"{k:>9}" for k in kol))
    for S, s in meta["skenario"].items():
        baris.append("  ".join(f"{v:>9}" for v in [
            S, f"{s['n_unik']:,}", f"{s['token_median']:.0f}", f"{s['token_p95']:.0f}", s["token_maks"],
            s["terpotong"], f"{s['waktu_detik']:.0f}", s["nan"] + s["inf"],
            f"{s['norma_min']:.4f}", f"{s['norma_maks']:.4f}", f"{s['anisotropi_kos_acak']:.3f}"]))
    baris += ["", "aniso = rerata kosinus 10.000 pasang teks unik acak (makin tinggi = ruang vektor makin 'menyempit').",
              "Syarat lolos: terpotong = 0, NaN = 0, norma ≈ 1,000 (galat float16 ±0,001)."]
    teks = "\n".join(baris)
    with open(os.path.join(dir_enc, "ringkasan_embedding.txt"), "w", encoding="utf-8") as f:
        f.write(teks + "\n")
    print(teks, flush=True)

# ----------------------------- 6. PROGRAM UTAMA ------------------------------
def main():
    import numpy as np, pandas as pd, torch
    daftar = list(ENCODER) if SESI == "SEMUA" else PEMBAGIAN_SESI[SESI]
    pastikan_paket(daftar)
    if PERANGKAT == "cuda" and not torch.cuda.is_available():
        sys.exit("BERHENTI: GPU tidak aktif. Settings → Accelerator → GPU T4/P100.")
    dev = torch.device(PERANGKAT)
    torch.manual_seed(SEED)

    path = cari_korpus()
    log(f"korpus: {path}")
    sha = sha256_berkas(path)
    if sha != SHA_BERKAS_KORPUS:
        sys.exit(f"BERHENTI: sha256 korpus.parquet = {sha}, seharusnya {SHA_BERKAS_KORPUS}")
    log("sha256 berkas korpus cocok ✔")

    kol_teks = [f"text_s{i}" for i in range(1, 6)]
    df = pd.read_parquet(path, columns=["unit_id"] + kol_teks)
    n = len(df)
    assert df["unit_id"].is_unique, "unit_id tidak unik"
    for c in kol_teks:
        kosong = int(df[c].isna().sum() + (df[c].astype(str).str.strip() == "").sum())
        assert kosong == 0, f"{c}: {kosong} teks kosong"
    log(f"{n:,} unit dimuat; kolom text_s1–s5 lengkap")

    dir_emb = os.path.join(DIR_KERJA, "emb")
    os.makedirs(dir_emb, exist_ok=True)
    with open(os.path.join(dir_emb, "unit_id.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(map(str, df["unit_id"].tolist())) + "\n")

    perkiraan_gb = sum(n * (1024 if ENCODER[e]["ukuran"] == "large" else 768) * 2 * len(SKENARIO)
                       * (2 if SIMPAN_CLS and ENCODER[e]["pooling"] == "mean" else 1) for e in daftar) / 1e9
    bebas_gb = shutil.disk_usage(DIR_KERJA).free / 1e9
    log(f"SESI {SESI}: {daftar} | perkiraan keluaran {perkiraan_gb:.1f} GB | ruang bebas {bebas_gb:.1f} GB")
    if perkiraan_gb > min(bebas_gb, 19.5):
        sys.exit("BERHENTI: ruang simpan tidak cukup untuk sesi ini; pecah ke sesi lebih kecil.")
    lingk = info_lingkungan()

    for nama in daftar:
        cfg = ENCODER[nama]
        dir_enc = os.path.join(dir_emb, nama)
        os.makedirs(dir_enc, exist_ok=True)
        sisa = []
        for S in SKENARIO:
            if berkas_valid(dir_enc, S, n):
                log(f"{nama}/{S}: sudah ada & valid → lewati")
            elif ambil_dari_input(nama, S, n, dir_enc):
                log(f"{nama}/{S}: disalin dari Input versi sebelumnya → lewati")
            else:
                sisa.append(S)
        if not sisa:
            meta = baca_meta(dir_enc)
            tulis_ringkasan(dir_enc, meta)
            continue

        tok, model, revisi, bobot = muat_encoder(nama, cfg, dev)
        kode, ket_pooling = buat_fungsi_kode(cfg, tok, model, dev)
        uji = kode(["Pasal 1 Dalam Peraturan Menteri ini yang dimaksud dengan:"])["utama"]
        dim = int(uji.shape[1])
        assert np.isfinite(uji).all(), "uji encode menghasilkan NaN/Inf"
        log(f"{nama}: dim {dim} | {ket_pooling} | bobot {bobot}")

        meta = baca_meta(dir_enc) or {}
        if meta and (meta.get("revisi_hf") != revisi or meta.get("dim") != dim):
            log(f"  PERINGATAN: meta lama berbeda revisi/dim → skenario lama dihitung ulang")
            sisa, meta = SKENARIO[:], {}
        meta.update(dict(encoder=nama, repo=cfg["repo"], revisi_hf=revisi, kelompok=cfg["kelompok"],
                         pooling=ket_pooling, dim=dim, max_length=MAX_LEN, dtype_simpan="float16",
                         presisi_inferensi=cfg.get("presisi", "fp16"), n_unit=n, urutan_baris="emb/unit_id.txt (= urutan korpus.parquet)",
                         sha256_berkas_korpus=SHA_BERKAS_KORPUS, sha256_isi_korpus=SHA_ISI_KORPUS,
                         lingkungan=lingk, lisensi=cfg.get("lisensi", "lihat kartu model HF")))
        meta.setdefault("skenario", {})

        for S in sisa:
            kolom = f"text_s{S[1]}"
            codes, unik = pd.factorize(df[kolom], sort=False)
            unik = np.asarray(unik, dtype=object)
            log(f"{nama}/{S}: {n:,} unit → {len(unik):,} teks unik")
            keluaran, st, detik = embed_teks_unik(unik, tok, kode, cfg["ukuran"])
            if st["terpotong"]:
                log(f"  PERINGATAN: {st['terpotong']} teks unik > {MAX_LEN} token (terpotong)")
            E16 = keluaran["utama"][codes].astype(np.float16)
            stat = statistik_vektor(E16, keluaran["utama"])
            simpan_npy(os.path.join(dir_enc, f"{S}.npy"), E16)
            if "cls" in keluaran:
                simpan_npy(os.path.join(dir_enc, f"{S}_cls.npy"), keluaran["cls"][codes].astype(np.float16))
            meta["skenario"][S] = dict(kolom=kolom, n_unik=int(len(unik)), waktu_detik=round(detik, 1),
                                       selesai=datetime.datetime.now().isoformat(timespec="seconds"),
                                       **st, **stat)
            with open(os.path.join(dir_enc, "meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
            log(f"  {S} tersimpan: {E16.shape}, {detik/60:.1f} menit, terpotong {st['terpotong']}, "
                f"NaN {stat['nan']}, aniso {stat['anisotropi_kos_acak']:.3f}")
            del keluaran, E16
            gc.collect()

        tulis_ringkasan(dir_enc, meta)
        del model, tok, kode
        gc.collect()
        torch.cuda.empty_cache()

    log(f"SELESAI SESI {SESI}. Klik 'Save Version' bila belum mode Commit; keluaran di {dir_emb}")

if __name__ == "__main__":
    main()
