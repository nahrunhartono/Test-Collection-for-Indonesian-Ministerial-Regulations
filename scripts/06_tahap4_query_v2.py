# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------------------------------
# English summary (comments, settings and messages below are in Indonesian; see GLOSSARY.md)
# Purpose: sample 80 topics (regulations) and build topic cards; generate at most 4 queries per topic
#   with Qwen3-14B (4-bit, seed 42); apply automatic filters; mark 2 queries per topic for pooling, the rest as reserve.
# Modes, in order: PILIH (topic selection only, CPU) -> RINTIS (pilot, 10 topics, GPU) -> PENUH (all topics, GPU);
#   UJI = mock generator for testing. Input: parquet_v5/ (frozen index).
# Output: hasil_qtopik_v3/topik/topik_terpilih.csv; penuh_qtopik_v3/qwen3-14b/{query_kandidat.csv,
#   kandidat_mentah.jsonl, meta_run.json, ringkasan_query.txt}.
# ----------------------------------------------------------------------------------------------------
"""
tahap4_query_v2.py — TAHAP 4 (versi 2): query berbasis TOPIK dokumen (Q-topik v1) dari INDEKS v5 beku.
Keputusan 17 Nov 2026 (artikel Q1/Q2): query dibangkitkan LLM dari GAMBARAN DOKUMEN (judul, pemrakarsa, alasan isi
bagian Menimbang) TANPA isi pasal; unit relevan ditentukan kemudian lewat pooling + penilaian 2 orang (skala 0/1/2).
Satu file, satu sel. Dijalankan di GOOGLE COLAB (GPU T4/L4/A100); Kaggle juga didukung.

MODE
  "PILIH"  -> CPU saja: [A] pilih topik + kartu topik -> <OUT_ROOT>/topik/   (periksa komposisi & kartu dulu)
  "UJI"    -> CPU saja: [A] + pembangkit TIRUAN (menguji saringan & keluaran)
  "RINTIS" -> [A] + 10 topik (5 dangkal, 5 dalam; pemrakarsa berbeda bila bisa) -> 40 kandidat -> baca_rintis.csv
  "PENUH"  -> [A] + N_TOPIK topik -> kandidat -> query_pool.csv (maks N_POOL_PER_TOPIK per topik + cadangan)

ALUR
  [0] MUAT INDEKS v5 BEKU (sama dengan tahap4_query.py): hash berkas korpus/dokumen = nilai beku = manifest,
      198.815 unit / 1.050 dokumen, unit_id unik -> bila tidak, skrip BERHENTI.
  [A] PILIH TOPIK (seed 42):
      a. Menimbang dibersihkan per butir "bahwa": butir prosedural dibuang (delegasi "untuk melaksanakan ketentuan
         Pasal ..." tanpa alasan isi, "berdasarkan pertimbangan sebagaimana dimaksud ...", persetujuan/surat nomor,
         "sudah tidak sesuai ... perlu diganti" tanpa alasan isi); sitasi peraturan, nomor, pasal/ayat/huruf, dan
         kalimat "perlu menetapkan Peraturan Menteri ..." dihapus; butir < 6 kata atau masih memuat nomor dibuang;
         alasan TEMPLAT (kalimat sama di >= 3 dokumen) dibuang.
      b. Dokumen layak topik = >= 1 alasan isi tersisa, bukan dokumen contoh prompt (KECUALIKAN_ID).
      c. N_TOPIK dokumen acak berstrata: dangkal (kedalaman <= 2) minimal MIN_DANGKAL_TOPIK; pemrakarsa proporsional
         (sisa terbesar) dengan plafon PLAFON_PEMRAKARSA_TOPIK. Dokumen lain tetap di indeks sebagai pengecoh.
      Keluaran topik/: kandidat_topik.csv (1.050 dokumen + status), topik_terpilih.csv (kartu topik),
      komposisi_topik.csv, ringkasan_topik.txt. Deterministik; bila topik_terpilih.csv sudah ada harus identik.
      Kartu topik TIDAK memuat judul BAB/Bagian, isi pasal, atau pasal ruang lingkup (mencegah kebocoran kata
      "jalur" ke query -> bias ke S3/S5) dan tidak memuat nomor peraturan.
  [B] PEMBANGKIT Qwen3-14B 4-bit (enable_thinking=False, suhu 0,7, top_p 0,8, top_k 20, seed 42): PALING BANYAK
      N_BANGKIT kueri per topik dalam satu panggilan (daftar kosong sah) -> kandidat_mentah.jsonl (cache per hash prompt).
  [C] SARINGAN OTOMATIS: S1 10–25 kata; S3 pasal/ayat/BAB, nomor peraturan, frasa rujukan; S4 duplikat persis &
      Jaccard >= 0,8 dalam topik; S5 JSON/"tidak ada informasi"; S7 nama kementerian/menteri; S8 menyalin judul utuh
      (hanya judul >= 4 kata); S9 bukan kalimat tanya. Dicatat (bukan saringan): overlap kata query–judul dan
      query–Menimbang (dianalisis per tertil; judul ada di S4/S5).
  [D] TANPA pemeriksa LLM: keterjawaban ditentukan manusia lewat pooling (langkah evaluasi berikutnya).
      Per topik: N_POOL_PER_TOPIK kueri pertama yang lolos (urutan keluaran model) -> status "pool"; sisanya yang
      lolos -> "cadangan" (dipakai berurutan bila kueri pool tidak punya unit relevan).
  [E] Keluaran: query_kandidat.csv, query_pool.csv, ringkasan_query.txt, meta_run.json (teks prompt utuh + hash);
      RINTIS/UJI: baca_rintis.csv (kartu topik + kueri, kolom layak/catatan diisi peneliti).
DILARANG menyaring dengan retriever (bias ke retriever itu).
"""
import os, re, gc, sys, json, glob, time, random, hashlib, platform
from collections import Counter
from datetime import datetime, timezone
import numpy as np
import pandas as pd

# ============================================================
# KONFIGURASI
# ============================================================
MODE = "PILIH"                       # "PILIH" | "UJI" | "RINTIS" | "PENUH"
SEED = 42

DI_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
DI_COLAB = (not DI_KAGGLE) and ("COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules)
# Colab: folder indeks dicari berurutan di daftar ini (yang pertama ada dipakai). Tambahkan jalur Anda bila berbeda.
INDEKS_DIR_KANDIDAT = [
    "/content/drive/MyDrive/Artikel Conference/TAHAP 3 - PARQUET Knowledge Corpus/parquet_v5",
    "/content/drive/MyDrive/TAHAP 3 - PARQUET Knowledge Corpus/parquet_v5",
]
DRIVE_OUT = "/content/drive/MyDrive/Artikel Conference/TAHAP 4 - QUERY pembangkitan query sintetis"

# --- Indeks v5 beku (claude/info_tahap3_knowledge_corpus_v5.md) ---
KORPUS_PARQUET = None                # None = cari otomatis
DOKUMEN_PARQUET = None
MANIFEST_JSON = None
FOLDER_INDEKS = "parquet_v5"
SHA_BERKAS_KORPUS = "686950bca341e8d5a87ff3abab4e1c6ef181f3fcca25ea3607b9d12a5801eaf4"
SHA_BERKAS_DOKUMEN = "8be8aab026f361c061dfb0f27137daf1943d23f9cf699d61075bc674f5a9425f"
SHA_ISI_KORPUS = "e17d3b63d1c7869db7d2afe441f92db9682817e77b68e1c6b383414a2bd77649"
HARAPAN_UNIT, HARAPAN_DOKUMEN = 198_815, 1_050

OUT_ROOT = (f"{DRIVE_OUT}/hasil_qtopik_v3" if DI_COLAB
            else "/kaggle/working/hasil_qtopik_v3" if DI_KAGGLE else "hasil_qtopik_v3")
PROMPT_VERSI = "qtopik_v3"           # ikut menjadi nama folder: rintis_qtopik_v3/, penuh_qtopik_v3/

# --- Langkah A: pemilihan topik ---
N_TOPIK = 80                         # sementara; ditetapkan ulang dengan topic set size design (Sakai, 2016)
BATAS_DANGKAL = 2                    # dangkal = kedalaman <= 2 (tanpa BAB / BAB saja)
MIN_DANGKAL_TOPIK = 24               # 30% dari N_TOPIK
PLAFON_PEMRAKARSA_TOPIK = 8          # 10% dari N_TOPIK
MIN_DOK_TEMPLAT = 3                  # alasan Menimbang yang sama di >= 3 dokumen = templat -> dibuang
KECUALIKAN_ID = [9459]               # dokumen yang dipakai sebagai contoh di prompt (Satu Data Bidang LH)
KECUALIKAN_DOK_CSV = None            # opsional: CSV berkolom ID/ID_Dokumen (mis. dokumen sumber Q-lokal) -> dikecualikan

# --- Rintis ---
RINTIS_TOPIK_IDS = None              # None = otomatis 10 topik (5 dangkal, 5 dalam, >= 1 berlatar 1 alasan & >= 1 >= 2)

# --- Pembangkit (Qwen3, Apache 2.0) ---
GEN_MODELS = [("Qwen/Qwen3-14B", "4bit")]
GEN_TEMPERATURE, GEN_TOP_P, GEN_TOP_K = 0.7, 0.8, 20
GEN_MAX_NEW_TOKENS = 512
N_BANGKIT = 4                        # PALING BANYAK 4 kueri per topik
N_POOL_PER_TOPIK = 2                 # kueri yang lolos saringan, urutan keluaran model -> pool; sisanya cadangan

# --- Saringan ---
KATA_MIN, KATA_MAKS = 10, 25
JACCARD_MAKS = 0.8
MIN_KATA_JUDUL_S8 = 4                # S8 hanya untuk judul >= 4 kata (judul pendek wajar terulang utuh)

# ============================================================
# PROMPT Q-topik v3 (18 Nov 2026; teks utuh dilampirkan di artikel; hash dicatat)
# v1 -> v2 (peneliti, setelah PILIH pertama): larangan nama kementerian dipisah menjadi poin 7 dengan pengecualian
# "kecuali nama itu bagian dari judul" (±17 dari 80 judul topik memuat nama kementerian, mis. OTK/Tata Naskah Dinas).
# v2 -> v3 (18 Nov 2026, setelah rintis v2): poin 2 diganti — kueri v2 menyalin daftar contoh aspek sebagai templat
# (siapa berwenang / tata cara / prinsip / siapa wajib) dan banyak yang umum ("siapa yang berwenang mengatur ...").
# v3: hal konkret dari sudut pandang orang dalam situasi tertentu; dilarang menanyakan siapa yang mengatur peraturan
# ini atau prinsip/tujuan/manfaatnya; larangan "angka, tanggal, sanksi, nama" dihapus (kueri tidak perlu tahu
# jawabannya). Rintis v3: overlap kueri–judul 0,43 -> 0,23, kueri–Menimbang 0,60 -> 0,34.
# ============================================================
PROMPT_QTOPIK = """Anda akan menulis kueri pencarian berbahasa Indonesia untuk mesin pencari
Peraturan Menteri.

Gambaran peraturan (isi pasalnya sengaja tidak diberikan):
Judul      : {judul}
Pemrakarsa : {pemrakarsa}
Tujuan pengaturan:
{menimbang_bersih}

Tugas: tulis PALING BANYAK {n} kueri yang akan diketik orang yang urusannya
terkait peraturan ini ketika mencari jawaban di mesin pencari.

Isi kueri
1. Setiap kueri berangkat dari tujuan pengaturan di atas. Bila ada lebih dari
   satu tujuan, sebarkan kueri ke tujuan yang berbeda.
2. Setiap kueri menanyakan hal konkret yang lazim diatur peraturan menteri dengan
   judul dan pemrakarsa seperti di atas, dari sudut pandang orang tertentu dalam
   situasi tertentu (misalnya pemohon yang berkasnya belum lengkap, pegawai yang
   akan naik jabatan, atau perusahaan yang baru memulai usaha). Variasikan bentuk
   pertanyaannya. Jangan menanyakan siapa yang mengatur atau menetapkan peraturan
   ini, dan jangan menanyakan prinsip, tujuan, atau manfaat peraturan.
3. Jangan menulis dua kueri yang menanyakan hal yang sama dengan kata berbeda.
4. Bila tujuan pengaturan terlalu umum, tulis lebih sedikit kueri. Daftar kosong
   diperbolehkan.

Bentuk kueri
5. Berupa kalimat tanya, panjang 10–25 kata, dengan bahasa sehari-hari yang sopan.
6. Jangan menyebut nomor peraturan, nomor pasal, atau frasa
   seperti "menurut peraturan ini" dan "dalam peraturan ini". Boleh memakai
   istilah kunci dari judul, tetapi jangan menyalin judul secara utuh.
7. Jangan menyebut nama kementerian, kecuali nama itu bagian dari judul.

Contoh
Judul      : Satu Data Bidang Lingkungan Hidup
Pemrakarsa : Kementerian Lingkungan Hidup
Tujuan pengaturan:
- meningkatkan tata kelola data bidang lingkungan hidup yang akurat, terpadu,
  dan berkualitas.
Keluaran:
{"queries": [
 "siapa yang bertanggung jawab memeriksa kualitas data lingkungan hidup sebelum data tersebut dibagikan kepada pihak lain",
 "bagaimana tata cara instansi daerah menyampaikan data lingkungan hidup kepada pemerintah pusat"
]}

Keluarkan HANYA JSON dengan format yang sama seperti contoh."""

PROMPT_QTOPIK = PROMPT_QTOPIK.replace("{n}", str(N_BANGKIT))   # hash atas templat yang benar-benar dipakai
sha = lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()
HASH_GEN = sha(PROMPT_QTOPIK)

OUT_TOPIK = os.path.join(OUT_ROOT, "topik")
OUT_INDUK = os.path.join(OUT_ROOT, f"{MODE.lower()}_{PROMPT_VERSI}")
OUT = OUT_INDUK
P = lambda f: os.path.join(OUT, f)
slug = lambda m: m.split("/")[-1].lower()
WAKTU_MULAI = datetime.now(timezone.utc).isoformat(timespec="seconds")
INDEKS_DIR = None


# ============================================================
# [0] MUAT INDEKS v5 BEKU
# ============================================================
def pasang_drive():
    global INDEKS_DIR
    if not DI_COLAB:
        return
    if not os.path.isdir("/content/drive/MyDrive"):
        from google.colab import drive
        drive.mount("/content/drive")
    INDEKS_DIR = next((d for d in INDEKS_DIR_KANDIDAT if os.path.isdir(d)), None)
    if INDEKS_DIR is None:
        raise SystemExit("Folder indeks parquet_v5 tidak ditemukan di:\n  " + "\n  ".join(INDEKS_DIR_KANDIDAT)
                         + "\nTambahkan jalurnya ke INDEKS_DIR_KANDIDAT (lihat panel Files Colab: drive/MyDrive/...).")
    print(f"    folder indeks: {INDEKS_DIR}")


def _cari(nama, path_konfig):
    if path_konfig:
        return path_konfig if os.path.isfile(path_konfig) else None
    if DI_COLAB:
        p = os.path.join(INDEKS_DIR, nama)
        return p if os.path.isfile(p) else None
    akar = "/kaggle/input" if DI_KAGGLE else "."
    kand = sorted(p for p in glob.glob(os.path.join(akar, "**", nama), recursive=True)
                  if not os.path.abspath(p).startswith(os.path.abspath(OUT_ROOT)))
    utama = [p for p in kand if FOLDER_INDEKS in p.split(os.sep)]
    if len(kand) > 1 and len(utama) != 1:
        raise SystemExit(f"Beberapa {nama} ditemukan:\n  " + "\n  ".join(kand) + "\nIsi path-nya di KONFIGURASI.")
    return (utama or kand or [None])[0]


def hash_berkas(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def muat_indeks():
    p_k, p_d = _cari("korpus.parquet", KORPUS_PARQUET), _cari("dokumen.parquet", DOKUMEN_PARQUET)
    p_m = _cari("manifest_indeks.json", MANIFEST_JSON)
    if not (p_k and p_d and p_m):
        hilang = [n for n, x in [("korpus.parquet", p_k), ("dokumen.parquet", p_d), ("manifest_indeks.json", p_m)]
                  if not x]
        raise SystemExit(f"{hilang} tidak ditemukan (folder indeks: {INDEKS_DIR or '/kaggle/input'}).")
    man = json.load(open(p_m, encoding="utf-8"))
    h_k, h_d = hash_berkas(p_k), hash_berkas(p_d)
    K = pd.read_parquet(p_k, columns=["unit_id", "ID_Dokumen"])
    D = pd.read_parquet(p_d)
    cek = [
        ("V0a SHA-256 berkas korpus = nilai beku", h_k[:16] + "…", h_k == SHA_BERKAS_KORPUS),
        ("V0b SHA-256 berkas korpus = manifest", "", h_k == man.get("korpus", {}).get("sha256_berkas")),
        ("V0c SHA-256 berkas dokumen = nilai beku", h_d[:16] + "…", h_d == SHA_BERKAS_DOKUMEN),
        ("V0d SHA-256 isi korpus (manifest) = nilai beku", "", man.get("korpus", {}).get("sha256_isi") == SHA_ISI_KORPUS),
        ("V0e jumlah unit / dokumen", f"{len(K)} / {len(D)}", len(K) == HARAPAN_UNIT and len(D) == HARAPAN_DOKUMEN),
        ("V0f unit_id unik", "", K["unit_id"].is_unique),
        ("V0g kolom Menimbang tersedia", "", "Menimbang" in D.columns),
    ]
    baris = [f"  {'OK   ' if ok else 'GAGAL'} {n:<46}: {v}" for n, v, ok in cek]
    print("\n".join(baris))
    if not all(ok for _, _, ok in cek):
        raise SystemExit("Indeks yang terbaca BUKAN indeks v5 beku -> skrip dihentikan (lihat baris GAGAL di atas).")
    D["ID"] = D["ID"].astype(int)
    info = dict(korpus_parquet=p_k, dokumen_parquet=p_d, manifest=p_m, sha256_berkas_korpus=h_k,
                sha256_berkas_dokumen=h_d, sha256_isi_korpus=SHA_ISI_KORPUS, n_unit=len(K), n_dokumen=len(D),
                status="LOLOS", cek=baris)
    del K
    return D, info


# ============================================================
# [A1] PEMBERSIH MENIMBANG
# ============================================================
RE_BUTIR = re.compile(r"(?:^|\s)[a-z]\.\s+(?=bahwa\b)", re.I)
RE_PROSEDURAL = re.compile(                       # selalu dibuang
    r"berdasarkan pertimbangan sebagaimana dimaksud|mendapat(?:kan)? persetujuan|surat\s+nomor", re.I)
RE_PROSEDURAL_LEMAH = re.compile(                 # dibuang bila tidak memuat alasan isi (RE_TUJUAN)
    r"^bahwa\s+(sesuai dengan|berdasarkan|dalam rangka melaksanakan)\s+ketentuan"
    r"|(sudah|telah)\s*tidak\s+sesuai|\btidak\s+sesuai\s+dengan\s+(kebutuhan|perkembangan)"
    r"|perlu (diganti|dicabut|diubah|disesuaikan)\b", re.I)
RE_DELEGASI = re.compile(r"untuk melaksanakan ketentuan|dalam rangka melaksanakan ketentuan|"
                         r"sebagai (tindak lanjut|pelaksanaan)", re.I)
RE_TUJUAN = re.compile(r"\b(guna|dalam rangka (?!melaksanakan)|untuk (meningkatkan|memberikan|menjamin|mewujudkan|"
                       r"melindungi|mendukung|mempercepat|mengoptimalkan|mendorong|menciptakan|menjaga|memenuhi|"
                       r"memperkuat|memudahkan|menyelenggarakan|mencegah|mengendalikan|menertibkan|menata|"
                       r"pelaksanaan|pengembangan))", re.I)
_JENIS = (r"(Undang-\s?Undang(?: Dasar)?|Peraturan Pemerintah(?: Pengganti Undang-\s?Undang)?|Peraturan Presiden|"
          r"Keputusan Presiden|Instruksi Presiden|Peraturan Menteri[^,;]*?|Peraturan Badan[^,;]*?|"
          r"Peraturan Lembaga[^,;]*?|Peraturan Kepala[^,;]*?|Keputusan Menteri[^,;]*?|Putusan Mahkamah Konstitusi|"
          r"Surat Edaran[^,;]*?|Surat Persetujuan[^,;]*?|Peraturan Bersama[^,;]*?)")
RE_SITASI = re.compile(
    _JENIS + r"\s+Nomor\s*:?\s*(?:PM\s+|PER\.?\s*)?[\w/.\-]+(?:\s+Tahun\s+\d{4})?"
    r"(?:\s+tanggal\s+\d{1,2}\s+\w+\s+\d{4})?"
    r"(?:\s+tentang\s+.*?)?(?=\s*(?:;|,\s*(?:perlu|sehingga|namun|maka|sudah|telah|belum|yang|"
    r"dan\s+(?:perlu|untuk|guna))\b|\bsebagaimana\b|\bperlu\b|\bsehingga\b|$))", re.I)
RE_DIUBAH = re.compile(r",?\s*sebagaimana telah (?:beberapa kali )?diubah(?:,?\s*terakhir)?(?:\s+dengan)?\s*[^,;]*",
                       re.I)
RE_PASAL = re.compile(r"\b(?:Pasal|ayat|huruf|angka)\s+(?:\(?\d+[a-z]?\)?|[a-z]\b)"
                      r"(?:\s*(?:,|dan|sampai dengan)\s*(?:\(?\d+[a-z]?\)?|[a-z]\b))*", re.I)
RE_PENUTUP = re.compile(r",?\s*perlu (?:menetapkan|mengatur dalam|diatur dengan|ditetapkan)\s+(?:dengan\s+)?"
                        r"Peraturan Menteri.*$", re.I)


def butir_menimbang(t):
    t = re.sub(r"\s+", " ", str(t or "")).strip()
    if not t or t.lower() in ("nan", "none"):
        return []
    b = [x.strip() for x in RE_BUTIR.split(t) if x and x.strip()]
    return b or [t]


def bersih_butir(x):
    """-> (teks_bersih | None, alasan_buang)."""
    if RE_PROSEDURAL.search(x) or (RE_PROSEDURAL_LEMAH.search(x) and not RE_TUJUAN.search(x)):
        return None, "prosedural"
    if RE_DELEGASI.search(x) and not RE_TUJUAN.search(x):
        return None, "delegasi"            # termasuk "... perlu mengatur <judul>": tidak menambah info di luar judul
    x = RE_DIUBAH.sub("", x)
    x = RE_SITASI.sub("", x)
    x = RE_PENUTUP.sub("", x)
    x = re.sub(r"(?:,?\s*(?:dan|serta)\s+)?(?:untuk\s+|dalam rangka\s+)?melaksanakan ketentuan[^,;]*[,;]?", "", x,
               flags=re.I)
    x = re.sub(r"sebagai (tindak lanjut|pelaksanaan)[^,;]*[,;]?", "", x, flags=re.I)
    x = RE_PASAL.sub("", x)
    x = re.sub(r"\bsebagaimana dimaksud (?:dalam|pada)\b", "", x, flags=re.I)
    x = re.sub(r"^\s*bahwa\s+", "", x, flags=re.I)
    x = re.sub(r"\b(dalam|berdasarkan|dengan|pada|oleh|di)\s*(?=[,;])\s*[,;]?", "", x, flags=re.I)
    x = re.sub(r"\(\s*\)|\s+([,;.])", r"\1", x)
    x = re.sub(r"([,;])\s*([,;])", r"\1", x)
    x = re.sub(r"\s{2,}", " ", x).strip(" ,;.:")
    x = re.sub(r"^(dan|serta|bahwa|sehingga|maka|namun|oleh karena itu)\s+", "", x, flags=re.I).strip(" ,;.:")
    x = re.sub(r"\btelah diatur dalam\s*$", "telah diatur sebelumnya", x, flags=re.I)
    x = re.sub(r",?\s*(dan\s*)?perlu menetapkan\s*$", "", x, flags=re.I)
    x = re.sub(r"(\s*(,|;|\bserta\b|\bdan\b|\batau\b|\bdengan\b|\bdalam\b|\boleh\b|\batas\b|\bterhadap\b|\bmengenai\b|\btentang\b))+$", "", x).strip(" ,;.:")
    if re.search(r"\bNomor\b\s*:?\s*(?:PM\s+)?\S*\d|\bPasal\s+\d|\bTahun\s+\d{4}\b", x):
        return None, "sisa_nomor"
    if len(x.split()) < 6:
        return None, "terlalu_pendek"
    return x, ""


def kunci_alasan(x):
    return " ".join(re.sub(r"[^a-z ]", " ", x.lower()).split())


def siapkan_menimbang(D):
    """Kolom: alasan (list), n_alasan, butir_dibuang (Counter teks)."""
    hasil = [[bersih_butir(b) for b in butir_menimbang(t)] for t in D["Menimbang"]]
    alasan = [[x for x, _ in h if x] for h in hasil]
    frek = Counter(k for a in alasan for k in {kunci_alasan(x) for x in a})
    templat = {k for k, v in frek.items() if v >= MIN_DOK_TEMPLAT}
    alasan = [[x for x in a if kunci_alasan(x) not in templat] for a in alasan]
    buang = Counter(w for h in hasil for x, w in h if not x)
    buang["templat"] = sum(1 for h in hasil for x, _ in h if x and kunci_alasan(x) in templat)
    D = D.copy()
    D["alasan"] = alasan
    D["n_alasan"] = [len(a) for a in alasan]
    D["n_butir_menimbang"] = [len(h) for h in hasil]
    return D, buang, len(templat)


# ============================================================
# [A2] PILIH TOPIK
# ============================================================
def alokasi(total, bobot, atas, bawah=None):
    """Bagi `total` proporsional terhadap `bobot`, bawah[k] <= x[k] <= atas[k]; sisa terbesar (deterministik).
    IDENTIK dengan tahap4_query.py."""
    bawah = bawah or {}
    kunci = [k for k in bobot if atas.get(k, 0) > 0 or bawah.get(k, 0) > 0]
    lo = {k: bawah.get(k, 0) for k in kunci}
    hi = {k: atas.get(k, 0) for k in kunci}
    if sum(lo.values()) > total or sum(hi.values()) < total:
        raise ValueError(f"alokasi tidak layak: total {total}, bawah {sum(lo.values())}, atas {sum(hi.values())}")
    tetap, bebas = {}, set(kunci)
    while True:
        sisa = total - sum(tetap.values())
        w = sum(bobot[k] for k in bebas)
        kuota = {k: (sisa * bobot[k] / w if w > 0 else sisa / max(len(bebas), 1)) for k in bebas}
        lewat = {k for k in bebas if kuota[k] > hi[k]}
        kurang = {k for k in bebas if kuota[k] < lo[k]}
        if not lewat and not kurang:
            break
        for k in lewat:
            tetap[k] = hi[k]
        for k in kurang:
            tetap[k] = lo[k]
        bebas -= lewat | kurang
        if not bebas:
            break
    x = dict(tetap)
    if bebas:
        sisa = total - sum(tetap.values())
        x.update({k: int(np.floor(kuota[k])) for k in bebas})
        kurang_n = sisa - sum(x[k] for k in bebas)
        for k in sorted(bebas, key=lambda k: (-(kuota[k] - np.floor(kuota[k])), -bobot[k], str(k))):
            if kurang_n <= 0:
                break
            if x[k] < hi[k]:
                x[k] += 1
                kurang_n -= 1
    assert sum(x.values()) == total, (sum(x.values()), total)
    return x


KECIL = {"dan", "atau", "dan/atau", "serta", "di", "ke", "dari", "untuk", "pada", "bagi", "yang", "dalam"}


def judul_prompt(r):
    """Bagian 'tentang ...' dari judul_korpus (tanpa jenis/nomor/tahun); cadangan: kolom Tentang."""
    j = str(r.get("judul_korpus") or "")
    m = re.search(r"\btentang\s+(.+)$", j, re.I)
    t = m.group(1).strip() if m else str(r.get("Tentang") or "").strip()
    if t.isupper():
        t = " ".join(w.lower() if (w.lower() in KECIL and i) else w.capitalize() for i, w in enumerate(t.split()))
    return t


def pemrakarsa_prompt(r):
    j = str(r.get("jabatan") or "").strip()
    if j.lower().startswith("menteri "):
        return "Kementerian " + j[len("Menteri "):]
    p = str(r.get("Pemrakarsa") or "").strip()
    return " ".join(w.lower() if (w.lower() in KECIL and i) else w.capitalize() for i, w in enumerate(p.split()))


def nama_pemrakarsa(s):
    return re.sub(r"\s+", " ", str(s)).strip().upper()


def langkah_a(D, info):
    os.makedirs(OUT_TOPIK, exist_ok=True)
    L = [f"TAHAP 4 v2 LANGKAH A — PEMILIHAN TOPIK | {datetime.now().strftime('%Y-%m-%d %H:%M')} | seed {SEED}",
         f"Indeks v5: {info['dokumen_parquet']}",
         f"  SHA-256 isi korpus {SHA_ISI_KORPUS}",
         f"  SHA-256 berkas korpus {info['sha256_berkas_korpus']} | dokumen {info['sha256_berkas_dokumen']}",
         f"  {info['n_unit']} unit, {info['n_dokumen']} dokumen", ""]
    D, buang, n_templat = siapkan_menimbang(D)
    D["pemrakarsa"] = D["Pemrakarsa"].map(nama_pemrakarsa)
    D["strata"] = np.where(D["kedalaman"].astype(int) <= BATAS_DANGKAL, "dangkal", "dalam")
    keluar = set(KECUALIKAN_ID)
    if KECUALIKAN_DOK_CSV:
        x = pd.read_csv(KECUALIKAN_DOK_CSV, encoding="utf-8-sig")
        keluar |= set(x[[c for c in x.columns if c in ("ID", "ID_Dokumen")][0]].astype(int))
    D["status_topik"] = np.select(
        [D["ID"].isin(keluar), D["n_butir_menimbang"] == 0, D["n_alasan"] == 0],
        ["dikecualikan", "menimbang_kosong", "menimbang_prosedural"], "layak")
    D["judul_prompt"] = D.apply(judul_prompt, axis=1)
    D["pemrakarsa_prompt"] = D.apply(pemrakarsa_prompt, axis=1)
    D["menimbang_bersih"] = D["alasan"].map(lambda a: "\n".join(f"- {x}." for x in a))
    E = D[D["status_topik"] == "layak"]
    if len(E) < N_TOPIK:
        raise SystemExit(f"Hanya {len(E)} dokumen layak topik (< N_TOPIK {N_TOPIK}).")

    rng = np.random.default_rng(SEED)
    n_p = E.groupby("pemrakarsa").size().to_dict()
    jatah = alokasi(N_TOPIK, n_p, {p: min(PLAFON_PEMRAKARSA_TOPIK, n) for p, n in n_p.items()})
    n_dk = E[E.strata == "dangkal"].groupby("pemrakarsa").size().to_dict()
    n_dl = E[E.strata == "dalam"].groupby("pemrakarsa").size().to_dict()
    aktif = [p for p in jatah if jatah[p] > 0]
    atas = {p: min(jatah[p], n_dk.get(p, 0)) for p in aktif}
    bawah = {p: max(0, jatah[p] - n_dl.get(p, 0)) for p in aktif}
    alami = int(round(N_TOPIK * (E.strata == "dangkal").mean()))
    S = max(MIN_DANGKAL_TOPIK, alami, sum(bawah.values()))
    if S > sum(atas.values()):
        raise SystemExit(f"Kuota dangkal {S} tidak bisa dipenuhi (maks {sum(atas.values())}).")
    dangkal = alokasi(S, {p: n_dk.get(p, 0) + 1e-9 for p in aktif}, atas, bawah)
    pilih = []
    for p in sorted(aktif):
        for st, n in [("dangkal", dangkal.get(p, 0)), ("dalam", jatah[p] - dangkal.get(p, 0))]:
            if n > 0:
                pool = E[(E.pemrakarsa == p) & (E.strata == st)].sort_values("ID")["ID"].to_numpy()
                pilih += rng.choice(pool, size=n, replace=False).tolist()
    T = D[D["ID"].isin(pilih)].sort_values(["strata", "pemrakarsa", "ID"]).reset_index(drop=True)
    T.insert(0, "topic_id", [f"T{i:03d}" for i in range(1, len(T) + 1)])
    kol = ["topic_id", "ID", "judul_prompt", "pemrakarsa_prompt", "menimbang_bersih", "n_alasan", "strata",
           "kedalaman", "pemrakarsa", "Tahun", "n_unit_korpus", "judul_korpus"]
    T = T[kol].rename(columns={"ID": "ID_Dokumen"})

    # komposisi
    def blok(nama, kolom, pop, smp):
        a, b = pop[kolom].astype(str).value_counts(), smp[kolom].astype(str).value_counts()
        t = pd.DataFrame({"n_indeks": a, "n_layak": E[kolom].astype(str).value_counts(), "n_topik": b}) \
            .fillna(0).astype(int)
        t["pct_indeks"] = (100 * t.n_indeks / len(pop)).round(1)
        t["pct_topik"] = (100 * t.n_topik / max(len(smp), 1)).round(1)
        t.insert(0, "dimensi", nama)
        return t.rename_axis("nilai").reset_index()
    Tk = T.rename(columns={"ID_Dokumen": "ID"})
    kompos = pd.concat([blok("strata", "strata", D, Tk), blok("kedalaman", "kedalaman", D, Tk),
                        blok("pemrakarsa", "pemrakarsa", D, Tk).sort_values("n_indeks", ascending=False),
                        blok("tahun", "Tahun", D, Tk).sort_values("nilai")], ignore_index=True)
    kompos.to_csv(os.path.join(OUT_TOPIK, "komposisi_topik.csv"), index=False, encoding="utf-8-sig")
    D[["ID", "judul_prompt", "pemrakarsa", "strata", "kedalaman", "n_butir_menimbang", "n_alasan", "status_topik",
       "menimbang_bersih"]].assign(terpilih=D["ID"].isin(pilih)) \
        .to_csv(os.path.join(OUT_TOPIK, "kandidat_topik.csv"), index=False, encoding="utf-8-sig")

    p_t = os.path.join(OUT_TOPIK, "topik_terpilih.csv")
    if os.path.exists(p_t):
        lama = pd.read_csv(p_t, encoding="utf-8-sig")
        if sorted(lama["ID_Dokumen"].astype(int)) != sorted(T["ID_Dokumen"].astype(int)) or \
                lama["menimbang_bersih"].tolist() != T["menimbang_bersih"].tolist():
            raise SystemExit(f"{p_t} sudah ada tetapi BERBEDA dari pemilihan sekarang. Hapus folder topik/ bila "
                             "parameter/pembersih memang diubah dengan sengaja.")
        L.append("  OK    topik/topik_terpilih.csv yang sudah ada identik dengan pemilihan ulang")
    T.to_csv(p_t, index=False, encoding="utf-8-sig")

    st = D["status_topik"].value_counts()
    L += ["MENIMBANG",
          f"  butir 'bahwa' total                         : {int(D.n_butir_menimbang.sum())}",
          "  butir dibuang                               : " + ", ".join(f"{k}={v}" for k, v in buang.most_common()),
          f"  alasan templat (sama di >= {MIN_DOK_TEMPLAT} dokumen)      : {n_templat} kalimat",
          "  status dokumen                              : " + ", ".join(f"{k}={v}" for k, v in st.items()),
          f"  layak per strata                            : dangkal {int((E.strata == 'dangkal').sum())}, "
          f"dalam {int((E.strata == 'dalam').sum())}", "",
          "TOPIK TERPILIH",
          f"  jumlah                                      : {len(T)} (dangkal {int((T.strata == 'dangkal').sum())}, "
          f"dalam {int((T.strata == 'dalam').sum())}); kuota dangkal {S} (alami {alami})",
          f"  pemrakarsa terwakili                        : {T.pemrakarsa.nunique()} dari {D.pemrakarsa.nunique()}",
          "  terbanyak per pemrakarsa                    : " + ", ".join(
              f"{p.replace('KEMENTERIAN ', 'K. ')} {n}" for p, n in T.pemrakarsa.value_counts().head(5).items()),
          f"  n_alasan 1 / >= 2                           : {int((T.n_alasan == 1).sum())} / {int((T.n_alasan >= 2).sum())}",
          f"  tahun min/median/maks                       : {T.Tahun.min()} / {int(T.Tahun.median())} / {T.Tahun.max()}",
          f"  kata kartu topik (judul+tujuan) median      : "
          f"{int((T.judul_prompt + ' ' + T.menimbang_bersih).str.split().str.len().median())}"]
    cek = [("topic_id unik", T.topic_id.is_unique), ("ID_Dokumen unik", T.ID_Dokumen.is_unique),
           (f"jumlah topik = {N_TOPIK}", len(T) == N_TOPIK),
           (f"plafon {PLAFON_PEMRAKARSA_TOPIK} per pemrakarsa", int(T.pemrakarsa.value_counts().max()) <= PLAFON_PEMRAKARSA_TOPIK),
           (f"dangkal >= {MIN_DANGKAL_TOPIK}", int((T.strata == "dangkal").sum()) >= MIN_DANGKAL_TOPIK),
           ("contoh prompt tidak terpilih", not T.ID_Dokumen.isin(KECUALIKAN_ID).any()),
           ("kartu tanpa nomor peraturan/pasal", not T.menimbang_bersih.str.contains(
               r"\bNomor\s*:?\s*\S*\d|\bPasal\s+\d", regex=True).any()),
           ("semua kartu punya >= 1 alasan", bool((T.n_alasan >= 1).all()))]
    L += ["", "PEMERIKSAAN TOPIK (harus OK):"] + [f"  {'OK   ' if ok else 'GAGAL'} {n}" for n, ok in cek]
    open(os.path.join(OUT_TOPIK, "ringkasan_topik.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    if not all(ok for _, ok in cek):
        raise SystemExit("Pemeriksaan topik GAGAL (lihat ringkasan_topik.txt).")
    return T, hash_berkas(p_t)


def pilih_rintis(T):
    if RINTIS_TOPIK_IDS:
        return T[T["topic_id"].isin(RINTIS_TOPIK_IDS)].copy()
    rng = random.Random(SEED)
    pilih, prk = [], set()

    def ambil(mask):
        c = T[mask & ~T.topic_id.isin(pilih)]
        c2 = c[~c.pemrakarsa.isin(prk)]
        ids = sorted((c2 if len(c2) else c).topic_id)
        if ids:
            t = rng.choice(ids)
            pilih.append(t); prk.add(T.loc[T.topic_id == t, "pemrakarsa"].iloc[0])
    ambil((T.n_alasan == 1) & (T.strata == "dangkal"))
    ambil((T.n_alasan >= 2) & (T.strata == "dalam"))
    for st in ["dangkal", "dalam"]:
        while (T.loc[T.topic_id.isin(pilih), "strata"] == st).sum() < 5:
            n0 = len(pilih)
            ambil(T.strata == st)
            if len(pilih) == n0:
                break
    return T[T.topic_id.isin(pilih)].copy()


def isi_prompt(t):
    return (PROMPT_QTOPIK.replace("{judul}", t["judul_prompt"]).replace("{pemrakarsa}", t["pemrakarsa_prompt"])
            .replace("{menimbang_bersih}", t["menimbang_bersih"]))


# ============================================================
# [B] LLM
# ============================================================
def siapkan_token_hf():
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        try:
            if DI_COLAB:
                from google.colab import userdata
                token = userdata.get("HF_TOKEN")
            elif DI_KAGGLE:
                from kaggle_secrets import UserSecretsClient
                token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception as e:
            print(f"    HF_TOKEN tidak terbaca dari Secrets ({type(e).__name__}).")
    token = (token or "").strip()
    if token:
        os.environ["HF_TOKEN"] = token
        from huggingface_hub import login
        login(token=token, add_to_git_credential=False)
        print("    token Hugging Face terpasang")
    else:
        print("    tanpa HF_TOKEN (Qwen3 tidak gated; unduhan tetap jalan, mungkin lebih lambat)")
    return token


def muat_model(model_id, quant):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    commit = None
    try:
        from huggingface_hub import HfApi
        commit = HfApi().model_info(model_id, token=os.environ.get("HF_TOKEN")).sha
    except Exception as e:
        print(f"    commit HF tidak terbaca ({type(e).__name__}); model dimuat tanpa revisi terkunci")
    tok = AutoTokenizer.from_pretrained(model_id, revision=commit, token=os.environ.get("HF_TOKEN"))
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    kw = dict(device_map="auto", torch_dtype=torch.bfloat16 if bf16 else torch.float16)
    if quant == "4bit":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=kw["torch_dtype"])
    elif quant == "8bit":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=commit, token=os.environ.get("HF_TOKEN"),
                                                 **kw).eval()
    info = dict(model=model_id, commit_hf=commit or "tidak_diketahui",
                kuantisasi=quant or str(kw["torch_dtype"]).replace("torch.", ""),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    print(f"    dimuat: {info}")
    return tok, model, info


def chat(tok, model, prompt, seed):
    import torch
    from transformers import set_seed
    teks = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    enc = tok(teks, return_tensors="pt").to(model.device)
    set_seed(seed)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=GEN_MAX_NEW_TOKENS, do_sample=True, temperature=GEN_TEMPERATURE,
                             top_p=GEN_TOP_P, top_k=GEN_TOP_K, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def parse_json(raw):
    """-> daftar string kueri (boleh kosong). Galat bila tidak ada JSON/kunci 'queries'."""
    s = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    s = re.sub(r"```(?:json)?", "", s).strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j < 0:
        raise ValueError("tidak ada objek JSON")
    data = json.loads(s[i:j + 1])
    items = data.get("queries") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise ValueError("kunci 'queries' tidak ada")
    out = []
    for d in items:
        q = d.get("query", "") if isinstance(d, dict) else d
        q = re.sub(r"\s+", " ", str(q)).strip()
        if q:
            out.append(q)
    return out


def _selesai():
    path = P("kandidat_mentah.jsonl")
    if not os.path.exists(path):
        return {}
    fin = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("final") and r.get("hash_prompt") == HASH_GEN:
            fin[r["topic_id"]] = r
    return fin


def bangkitkan(T, fn_gen):
    """fn_gen(prompt, seed) -> teks mentah. Cache kandidat_mentah.jsonl (per topik + hash prompt)."""
    selesai = set(_selesai())
    with open(P("kandidat_mentah.jsonl"), "a", encoding="utf-8") as f:
        for k, (_, t) in enumerate(T.iterrows()):
            if t["topic_id"] in selesai:
                continue
            prompt = isi_prompt(t)
            for percobaan in (1, 2):                      # ulang sekali bila JSON gagal / > N_BANGKIT
                seed = SEED + 1000 * percobaan + k
                t0 = time.time()
                raw, items, galat = fn_gen(prompt, seed), [], ""
                try:
                    items = parse_json(raw)
                    if len(items) > N_BANGKIT:
                        galat = f"lebih_dari_{N_BANGKIT}"
                except Exception as e:
                    galat = f"json_gagal: {e}"
                final = galat == "" or percobaan == 2
                f.write(json.dumps(dict(topic_id=t["topic_id"], ID_Dokumen=int(t["ID_Dokumen"]), percobaan=percobaan,
                                        seed=seed, final=final, galat=galat, items=items, raw=raw,
                                        detik=round(time.time() - t0, 1), hash_prompt=HASH_GEN),
                                   ensure_ascii=False) + "\n")
                f.flush()
                if final:
                    break
            print(f"    [{k + 1}/{len(T)}] {t['topic_id']} ({t['ID_Dokumen']}): {len(items)} kueri"
                  + (f" (galat: {galat})" if galat else ""))


def baca_mentah(T):
    fin = _selesai()
    rows, log = [], []
    for _, t in T.iterrows():
        r = fin.get(t["topic_id"])
        if r is None:
            continue
        log.append(dict(topic_id=t["topic_id"], percobaan=r["percobaan"], galat=r["galat"], n_item=len(r["items"])))
        items = r["items"][:N_BANGKIT]
        if r["galat"].startswith("json_gagal"):
            rows.append(dict(topic_id=t["topic_id"], urutan=0, query="", galat_json=r["galat"]))
        for i, q in enumerate(items, 1):
            rows.append(dict(topic_id=t["topic_id"], urutan=i, query=q, galat_json=""))
    return pd.DataFrame(rows, columns=["topic_id", "urutan", "query", "galat_json"]), pd.DataFrame(log)


# ============================================================
# [C] SARINGAN
# ============================================================
def norm(s):
    return re.sub(r"[^0-9a-zÀ-ɏ]+", " ", str(s).lower()).split()


RE_RUJUKAN_STRUKTUR = re.compile(
    r"\bpasal\b|\bayat\b|\bbab\b|\bparagraf\s+\d|\bbagian\s+(ke\s*-?\s*\w+|kesatu|pertama|kedua|ketiga|keempat|"
    r"kelima|keenam|ketujuh|kedelapan|kesembilan|kesepuluh)\b|\bhuruf\s+[a-z]\b|\bangka\s+\d+\b", re.I)
RE_NOMOR_PERATURAN = re.compile(
    r"\bnomor\s+\d|\bno\.?\s*\d|\b\d+\s*/\s*[a-z]|\bpm\s+\d|\bpmk\b|\bpermen\w*\b|\bperaturan\s+menteri\b|"
    r"\btahun\s+(19|20)\d\d\b", re.I)
RE_FRASA_TEKS = re.compile(
    r"\b(menurut|berdasarkan|dalam|sesuai)\s+(ketentuan|peraturan|aturan|teks)\s+(ini|tersebut)\b|"
    r"\b(ketentuan|peraturan|aturan|teks|standar|pedoman)\s+(ini|tersebut|di\s+atas|terbaru|terkait|yang\s+berlaku)\b|"
    r"\bsebagaimana\s+dimaksud\b|\banda\b", re.I)
RE_TIDAK_ADA_INFO = re.compile(r"tidak\s+ada\s+informasi|tidak\s+disebutkan|tidak\s+dijelaskan|informasi\s+tidak", re.I)
RE_KEMENTERIAN = re.compile(r"\bkementerian\b|\bmenteri\b|\bkemen[a-z]+\b|\bkem(nak|kes|dik\w*|ag|hub|kumham|"
                            r"keu|enkeu|endag|perin|pupr|lhk|kominfo|komdigi|sos|desa|pan)\b", re.I)
KATA_TANYA_INTI = {"apa", "apakah", "siapa", "siapakah", "bagaimana", "bagaimanakah", "berapa", "kapan", "mengapa",
                   "kenapa", "dimana", "bolehkah", "dapatkah", "bisakah", "haruskah", "wajibkah", "adakah", "perlukah",
                   "manakah", "mana"}


def kalimat_tanya(q):
    t = norm(q)
    return str(q).strip().endswith("?") or any(w in KATA_TANYA_INTI for w in t[:4])


def boleh_dari_judul(q, judul, pola):
    """Poin 7 prompt: sebutan kementerian/menteri (atau 'peraturan menteri') yang BAGIAN DARI JUDUL boleh.
    Setiap kecocokan pola di kueri harus muncul di judul, dan bila diikuti kata lain (mis. 'kementerian pertanian'),
    kata sesudahnya juga harus ada di judul. Bentuk lain (singkatan kemenkeu, nomor, tahun) tetap ditolak."""
    jt, jtxt = set(norm(judul)), " " + " ".join(norm(judul)) + " "
    qt = norm(q)
    for m in pola.finditer(q):
        frasa = norm(m.group(0))
        if not frasa or (" " + " ".join(frasa) + " ") not in jtxt:
            return False
        j = next((i for i in range(len(qt) - len(frasa) + 1) if qt[i:i + len(frasa)] == frasa), None)
        if frasa == ["kementerian"] and j is not None and j + 1 < len(qt):
            if qt[j + 1] not in jt:
                return False
    return True


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))


def overlap(q_tok, teks):
    s = set(norm(teks))
    return round(len(set(q_tok) & s) / max(1, len(set(q_tok))), 3)


def saring(q, T):
    t_idx = T.set_index("topic_id")
    alasan_all, n_kata, ov_j, ov_m = [], [], [], []
    for _, r in q.iterrows():
        a, tok = [], norm(r["query"])
        judul = t_idx.loc[r["topic_id"], "judul_prompt"]
        if r["galat_json"]:
            a.append("S5_json")
        else:
            if RE_TIDAK_ADA_INFO.search(r["query"]):
                a.append("S5_tidak_ada_informasi")
            if len(tok) < KATA_MIN:
                a.append("S1_kurang_10_kata")
            elif len(tok) > KATA_MAKS:
                a.append("S1_lebih_25_kata")
            if RE_RUJUKAN_STRUKTUR.search(r["query"]):
                a.append("S3_pasal_ayat_bab")
            if RE_NOMOR_PERATURAN.search(r["query"]) and not boleh_dari_judul(r["query"], judul, RE_NOMOR_PERATURAN):
                a.append("S3_nomor_peraturan")
            if RE_FRASA_TEKS.search(r["query"]):
                a.append("S3_frasa_rujukan")
            if RE_KEMENTERIAN.search(r["query"]) and not boleh_dari_judul(r["query"], judul, RE_KEMENTERIAN):
                a.append("S7_nama_kementerian")
            jt = norm(judul)
            if len(jt) >= MIN_KATA_JUDUL_S8 and (" " + " ".join(jt) + " ") in (" " + " ".join(tok) + " "):
                a.append("S8_salin_judul")
            if not kalimat_tanya(r["query"]):
                a.append("S9_bukan_kalimat_tanya")
        alasan_all.append(a)
        n_kata.append(len(tok))
        ov_j.append(overlap(tok, judul))
        ov_m.append(overlap(tok, t_idx.loc[r["topic_id"], "menimbang_bersih"]))
    q = q.copy()
    q["n_kata"], q["overlap_judul"], q["overlap_menimbang"] = n_kata, ov_j, ov_m
    persis, per_topik = set(), {}
    for i, r in q.iterrows():
        a = alasan_all[i]
        if a:
            continue
        tok = norm(r["query"]); key = " ".join(tok)
        if key in persis:
            a.append("S4_duplikat_persis")
        elif any(jaccard(tok, x) >= JACCARD_MAKS for x in per_topik.get(r["topic_id"], [])):
            a.append("S4_jaccard_0.8")
        else:
            persis.add(key); per_topik.setdefault(r["topic_id"], []).append(tok)
    q["lolos_saringan"] = [len(a) == 0 for a in alasan_all]
    q["alasan_gagal"] = [";".join(a) for a in alasan_all]
    urut = q[q["lolos_saringan"]].groupby("topic_id").cumcount()
    q["status_pool"] = ""
    q.loc[urut.index, "status_pool"] = np.where(urut < N_POOL_PER_TOPIK, "pool", "cadangan")
    q["urutan_lolos"] = 0
    q.loc[urut.index, "urutan_lolos"] = (urut + 1).astype(int)
    return q


# ============================================================
# [E] KELUARAN
# ============================================================
def tulis_keluaran(q, T, log, meta):
    q = q.merge(T[["topic_id", "ID_Dokumen", "strata", "kedalaman", "pemrakarsa", "n_alasan", "judul_prompt"]],
                on="topic_id", how="left")
    q.insert(0, "query_id", [f"H{i:04d}" for i in range(1, len(q) + 1)])
    q["indeks_sha256_isi"] = SHA_ISI_KORPUS
    q["hash_prompt"] = HASH_GEN
    kol = ["query_id", "topic_id", "ID_Dokumen", "urutan", "query", "n_kata", "lolos_saringan", "alasan_gagal",
           "status_pool", "urutan_lolos", "overlap_judul", "overlap_menimbang", "strata", "kedalaman", "pemrakarsa",
           "n_alasan", "indeks_sha256_isi", "hash_prompt"]
    q[kol].to_csv(P("query_kandidat.csv"), index=False, encoding="utf-8-sig")
    q.loc[q.status_pool != "", ["query_id", "topic_id", "ID_Dokumen", "query", "status_pool", "urutan_lolos",
                                "strata", "kedalaman", "pemrakarsa", "overlap_judul", "indeks_sha256_isi"]] \
        .to_csv(P("query_pool.csv"), index=False, encoding="utf-8-sig")
    if MODE != "PENUH":
        Tm = T[["topic_id", "judul_prompt", "pemrakarsa_prompt", "menimbang_bersih"]]
        q[["query_id", "topic_id", "ID_Dokumen", "strata", "urutan", "query", "n_kata", "alasan_gagal",
           "status_pool", "overlap_judul"]].merge(Tm, on="topic_id").assign(layak="", catatan="") \
            .to_csv(P("baca_rintis.csv"), index=False, encoding="utf-8-sig")

    L = []
    add = L.append
    add(f"RINGKASAN PEMBANGKITAN Q-TOPIK — MODE {MODE} | prompt {PROMPT_VERSI} | {meta['gen'].get('model')}")
    add(f"Mulai {WAKTU_MULAI} | selesai {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    add(f"Topik: {meta['input']} (SHA-256 {meta['input_sha']})")
    add(f"Python {platform.python_version()} | pandas {pd.__version__} | " + meta.get("versi", ""))
    v = meta["verifikasi"]
    add(f"INDEKS v5 BEKU: {v.get('status')} | {v.get('korpus_parquet')}")
    for b in v.get("cek", []):
        add(b)
    add("")
    add("PEMBANGKIT: " + json.dumps(meta["gen"], ensure_ascii=False))
    add(f"  suhu {GEN_TEMPERATURE}, top_p {GEN_TOP_P}, top_k {GEN_TOP_K}, seed dasar {SEED}, thinking=off, "
        f"paling banyak {N_BANGKIT} kueri/topik")
    add(f"  SHA-256 prompt Q-topik: {HASH_GEN}")
    add("")
    add(f"TOPIK: {len(T)} | strata {T['strata'].value_counts().to_dict()} | n_alasan 1: {(T.n_alasan == 1).sum()}, "
        f">=2: {(T.n_alasan >= 2).sum()}")
    if MODE != "PENUH":
        add("  topik rintis: " + ", ".join(f"{a} ({b})" for a, b in T[["topic_id", "ID_Dokumen"]].values))
    add(f"Panggilan ulang: {(log['percobaan'] == 2).sum()} topik | masih galat: {(log['galat'] != '').sum()} topik")
    if (log["galat"] != "").any():
        add("  " + "; ".join(f"{a}={b}" for a, b in log.loc[log['galat'] != '', ['topic_id', 'galat']].values))
    nq = q[q["urutan"] > 0]
    add("")
    add("CORONG")
    add(f"  kueri mentah                  : {len(nq)}  (maks {len(T) * N_BANGKIT}); per topik: "
        + str(log["n_item"].clip(upper=N_BANGKIT).value_counts().sort_index().to_dict()))
    add(f"  topik dengan daftar kosong    : {int((log['n_item'] == 0).sum())}")
    add(f"  lolos saringan                : {int(q.lolos_saringan.sum())}")
    add(f"  status pool / cadangan        : {(q.status_pool == 'pool').sum()} / {(q.status_pool == 'cadangan').sum()}")
    add(f"  topik dengan >= {N_POOL_PER_TOPIK} kueri pool   : "
        f"{(q[q.status_pool == 'pool'].groupby('topic_id').size() >= N_POOL_PER_TOPIK).sum()} dari {len(T)}; "
        f"tanpa kueri lolos: {len(T) - q[q.lolos_saringan].topic_id.nunique()}")
    add("  Gugur per alasan (satu kueri bisa > 1 alasan):")
    al = q["alasan_gagal"].str.split(";").explode()
    for k, n in al[al != ""].value_counts().items():
        add(f"    {k:28s} {n}")
    add("")
    add("SEBARAN")
    add("  per strata (mentah / pool): " + "; ".join(
        f"{s}: {((nq.strata == s)).sum()} / {((q.status_pool == 'pool') & (q.strata == s)).sum()}"
        for s in sorted(T.strata.unique())))
    if len(nq):
        add(f"  panjang kueri mentah (kata): median {nq.n_kata.median():.0f}; < {KATA_MIN}: "
            f"{(nq.n_kata < KATA_MIN).sum()}, > {KATA_MAKS}: {(nq.n_kata > KATA_MAKS).sum()}")
    pl = q[q.status_pool == "pool"]
    if len(pl):
        add(f"  overlap kata kueri–judul (pool): rata-rata {pl.overlap_judul.mean():.3f}; "
            f"tertil {np.round(pl.overlap_judul.quantile([1 / 3, 2 / 3]).values, 3).tolist()}")
        add(f"  overlap kata kueri–Menimbang (pool): rata-rata {pl.overlap_menimbang.mean():.3f}")
    add("")
    add("CATATAN: generasi berbasis sampling di GPU tidak dijamin identik bila dijalankan ulang;")
    add("kandidat_mentah.jsonl adalah arsip keluaran mentah yang menjadi acuan reprodusibilitas.")
    add("LANGKAH BERIKUT: query_pool.csv -> embedding kueri + retrieval semua skenario -> pooling -> penilaian 0/1/2.")
    open(P("ringkasan_query.txt"), "w", encoding="utf-8").write("\n".join(L))
    json.dump(dict(prompt_qtopik=PROMPT_QTOPIK, contoh_prompt_terisi=isi_prompt(T.iloc[0]), **meta),
              open(P("meta_run.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
    print("\n".join(L))
    return q


# ============================================================
# Tiruan MODE "UJI"
# ============================================================
def gen_tiruan(prompt, seed):
    rng = random.Random(seed)
    judul = re.search(r"Judul\s+:\s*(.+)", prompt).group(1).strip()
    if rng.random() < 0.08:
        return "Berikut kuerinya: {queries: [rusak"
    if rng.random() < 0.06:
        return '{"queries": []}'
    baik = ["siapa pihak yang berwenang menyetujui permohonan yang diajukan oleh instansi daerah kepada pusat?",
            "bagaimana tata cara pegawai mengajukan usulan kenaikan jenjang kepada pejabat yang berwenang di instansinya?",
            "apa saja syarat yang harus dipenuhi pelaku usaha sebelum mengajukan permohonan perizinan kepada pemerintah?",
            "siapa yang wajib menyampaikan laporan pelaksanaan kegiatan secara berkala kepada pimpinan instansi pembina?"]
    w = (norm(judul) or ["umum"])[-1]
    q = [x[:-1] + f" terkait {w}?" for x in baik]
    p = rng.random()
    if p < 0.12:
        q[0] = f"apa isi peraturan tentang {judul.lower()} dan siapa saja yang harus mematuhinya sekarang?"   # S8
    elif p < 0.22:
        q[1] = "syarat izin usaha"                                                                         # S1 + S9
    elif p < 0.32:
        q[2] = "apa saja syarat yang harus dipenuhi oleh kementerian sebelum menetapkan kebijakan ini di daerah?"  # S7
    elif p < 0.40:
        q[3] = q[2].replace("pelaku usaha", "para pelaku usaha")                                           # S4
    elif p < 0.47:
        q[0] = "bagaimana ketentuan pasal tentang batas waktu pengajuan menurut peraturan ini bagi pemohon izin?"  # S3
    elif p < 0.52:
        q = q + ["kueri kelima yang berlebih dan seharusnya dipotong karena melebihi batas jumlah kueri?"]
    elif p < 0.57:
        q[1] = "pelaku usaha wajib melaporkan kegiatan usahanya kepada pemerintah daerah setiap tahun sekali"   # S9
    elif p < 0.62:
        q = q[:1]
    return "```json\n" + json.dumps({"queries": q}, ensure_ascii=False) + "\n```"


# ============================================================
# UTAMA
# ============================================================
def main():
    global OUT
    random.seed(SEED); np.random.seed(SEED)
    if MODE not in ("PILIH", "UJI", "RINTIS", "PENUH"):
        raise SystemExit(f"MODE tidak dikenal: {MODE}")
    pasang_drive()
    print(f"[0] memuat indeks v5 beku ({'Colab' if DI_COLAB else 'Kaggle' if DI_KAGGLE else 'lokal'})")
    D, verif = muat_indeks()
    print("[A] memilih topik & menyusun kartu topik")
    T, sha_t = langkah_a(D, verif)
    if MODE == "PILIH":
        print(f"\nSELESAI (MODE PILIH): periksa {OUT_TOPIK}/ringkasan_topik.txt, topik_terpilih.csv (kolom "
              "menimbang_bersih), lalu jalankan MODE = \"RINTIS\".")
        return T
    T = (T if MODE == "PENUH" else pilih_rintis(T)).reset_index(drop=True)
    print(f"[A] diproses: {len(T)} topik | {T['strata'].value_counts().to_dict()}")
    meta = dict(mode=MODE, input=os.path.join(OUT_TOPIK, "topik_terpilih.csv"), input_sha=sha_t,
                indeks_sha256_isi=SHA_ISI_KORPUS, prompt_versi=PROMPT_VERSI, hash_prompt_qtopik=HASH_GEN,
                gen_param=dict(temperature=GEN_TEMPERATURE, top_p=GEN_TOP_P, top_k=GEN_TOP_K, seed=SEED,
                               max_new_tokens=GEN_MAX_NEW_TOKENS, enable_thinking=False, n_bangkit_maks=N_BANGKIT),
                topik=dict(n_topik=N_TOPIK, min_dangkal=MIN_DANGKAL_TOPIK, plafon=PLAFON_PEMRAKARSA_TOPIK,
                           kecualikan=KECUALIKAN_ID, min_dok_templat=MIN_DOK_TEMPLAT),
                saringan=dict(kata=[KATA_MIN, KATA_MAKS], jaccard=JACCARD_MAKS, min_kata_judul_s8=MIN_KATA_JUDUL_S8),
                n_pool_per_topik=N_POOL_PER_TOPIK, verifikasi=verif)
    if MODE == "PENUH" and len(GEN_MODELS) != 1:
        raise SystemExit("MODE PENUH: isi GEN_MODELS dengan SATU model.")
    if MODE != "UJI":
        import torch, transformers
        meta["versi"] = f"torch {torch.__version__} | transformers {transformers.__version__}"
        print("[B0] token Hugging Face")
        siapkan_token_hf()
    hasil = []
    for model_id, quant in GEN_MODELS:
        OUT = os.path.join(OUT_INDUK, slug(model_id)); os.makedirs(OUT, exist_ok=True)
        if MODE == "UJI":
            bangkitkan(T, gen_tiruan)
            info = dict(model=model_id + " (TIRUAN)")
        else:
            sisa = len(T) - len(set(_selesai()) & set(T.topic_id))
            if sisa:
                print(f"[B] memuat pembangkit {model_id} [{quant}] ({sisa} topik belum dibangkitkan)")
                tok, model, info = muat_model(model_id, quant)
                json.dump(info, open(P("info_pembangkit.json"), "w"))
                bangkitkan(T, lambda p, s: chat(tok, model, p, s))
                del model, tok; gc.collect()
                import torch; torch.cuda.empty_cache()
            else:
                print(f"[B] {model_id}: semua topik sudah ada di cache")
            info = json.load(open(P("info_pembangkit.json"))) if os.path.exists(P("info_pembangkit.json")) \
                else dict(model=model_id, catatan="dari cache")
        q, log = baca_mentah(T)
        q = saring(q, T)
        print(f"[C] lolos saringan {int(q.lolos_saringan.sum())}/{int((q.urutan > 0).sum())}")
        print(f"[E] menulis keluaran ke {OUT}")
        hasil.append(tulis_keluaran(q, T, log, dict(meta, gen=info)))
    return hasil


if __name__ == "__main__":
    hasil = main()