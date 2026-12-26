# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------------------------------
# English summary (comments, settings and messages below are in Indonesian; see GLOSSARY.md)
# Purpose: figures and analyses of the article: structure scheme and scenario example, corpus overview,
#   per-query nDCG@10, Shapley attribution of title and path, overlap and depth analyses, score margins, UMAP,
#   vector-space geometry, qualitative case study.
# Modes: HASIL (no embeddings) | EMBEDDING (needs stage-07 vectors, >= 13 GB RAM) | SEMUA (both) | UJI (synthetic).
# Input: parquet_v5/, hasil_tahap7/, hasil_pool_v2/ (runs, kueri_emb), emb/. Output: hasil_tahap8/{gambar/, tabel/,
#   ringkasan_tahap8.txt}. BAHASA = "en" gives English figure text.
# ----------------------------------------------------------------------------------------------------
"""
tahap8_visualisasi.py — TAHAP 8: gambar naskah + analisis yang tertunda.
Artikel: "Does Document Structure Matter? Zero-Shot Structure-Aware Retrieval and Shapley Attribution for
Indonesian Ministerial Regulations" (sasaran: Language Resources and Evaluation). Satu file, satu sel Kaggle.

MODE
  "HASIL"     -> CPU, tanpa embedding: Gambar 1 (skema struktur & S1–S5), Gambar 2 (korpus), Gambar 3 (nDCG@10 per
                 kueri S1 vs S5), Gambar 4 (Shapley per kueri + IK bootstrap 95%), uji phi_judul > phi_jalur,
                 uji interaksi skenario x tertil overlap dan x strata, porsi top-10 dari dokumen topik (Gambar 5b),
                 studi kasus kualitatif (Tabel 9).
  "EMBEDDING" -> CPU cukup (RAM >= 13 GB), perlu embedding TAHAP 5 + kueri_emb TAHAP 6: Gambar 5a (margin skor unit
                 relevan vs pesaing terkuat), Gambar 6 (UMAP unit, S1 vs S5), Tabel 10 (geometri ruang vektor).
  "SEMUA"     -> HASIL lalu EMBEDDING.
  "UJI"       -> membuat data sintetis kecil di working/uji_tahap8 lalu menjalankan SEMUA (menguji alur & gambar).

INPUT (Add Input di Kaggle) — semua BEKU, tidak ada yang dihitung ulang:
  1. parquet_v5 (korpus.parquet, dokumen.parquet)
  2. hasil_tahap7 (qrels/qrels_unit.txt, qrels/daftar_kueri_final.csv, eval/metrik_per_kueri.csv)
  3. hasil_pool_v2 (runs/*.trec 35 berkas; kueri_emb/<encoder>.npy + .json dari TAHAP 6 mode KUERI/KUERI_JINA)
  4. (EMBEDDING) keluaran TAHAP 5: <encoder>/S1..S5.npy, meta.json, unit_id.txt

KELUARAN (working/hasil_tahap8/)
  gambar/Fig1..Fig6.{pdf,eps,png}  -> lebar 174 mm, huruf sans 8 pt, tanpa judul di dalam gambar, pola/hatch agar
                                     terbaca hitam-putih (aturan LRE); PNG 600 dpi untuk pratinjau.
  tabel/*.csv                      -> angka di balik setiap gambar + Tabel 9 & 10.
  ringkasan_tahap8.txt             -> semua angka yang diisikan ke naskah (cari "[ISI]" di naskah).

Catatan metodologis
  * Margin (Gambar 5a) dihitung ulang dalam fp32 dari vektor beku; ini DIAGNOSTIK, bukan metrik evaluasi (run beku
    tetap sumber nDCG). Margin-z = (skor unit relevan terbaik - skor pesaing terkuat) / simpangan baku skor kueri itu
    atas seluruh korpus, sehingga sebanding antar-encoder walau anisotropinya berbeda. Unit yang belum dinilai
    diperlakukan tidak relevan, sama dengan evaluasi.
  * Uji strata mengacak label strata di tingkat TOPIK (strata adalah sifat topik); uji tertil overlap mengacak di
    tingkat kueri. Holm atas 7 sistem untuk setiap keluarga uji.
"""
import os, re, sys, glob, json, time, platform, datetime, textwrap, warnings
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")       # bungkam log TensorFlow/absl (ikut terimpor lewat umap; tidak dipakai)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="umap")
import numpy as np
import pandas as pd

# ============================================================
# KONFIGURASI
# ============================================================
MODE = "SEMUA"
FIG_KORPUS_LENGKAP = False   # False: Fig. 3 hanya (a) unit per peraturan dan (b) kedalaman; True: 4 panel                     # "HASIL" | "EMBEDDING" | "SEMUA" | "UJI"
BAHASA = "en"                      # "en" = teks gambar berbahasa Inggris (naskah submit) | "id" = bahasa Indonesia
GESER_NOMOR = 1                    # Fig1..Fig6 skrip disimpan sebagai Fig2..Fig7 (Fig1 naskah = alur penelitian)
SEED = 42
DIR_INPUT, DIR_KERJA = "/kaggle/input", "/kaggle/working"
if not os.path.isdir(DIR_INPUT):   # uji lokal
    DIR_INPUT, DIR_KERJA = "input", "working"
OUT = os.path.join(DIR_KERJA, "hasil_tahap8")

SKENARIO = ["S1", "S2", "S3", "S4", "S5"]
SISTEM = ["bm25", "bge_m3", "jina_v3", "indogovbert_c2", "indogovbert_c1", "cahya_bert", "mbert_uncased"]
ENCODER = SISTEM[1:]
NAMA = {"bm25": "BM25", "bge_m3": "BGE-M3", "jina_v3": "jina-v3", "indogovbert_c2": "IndoGovBERT-C2",
        "indogovbert_c1": "IndoGovBERT-C1", "cahya_bert": "cahya-BERT", "mbert_uncased": "mBERT"}
SISTEM_SCATTER = ["bm25", "bge_m3", "jina_v3"]          # Gambar 3
ENC_UMAP = ["jina_v3", "mbert_uncased"]                  # Gambar 6 (kontrastif terbaik vs MLM paling anisotropik)
SISTEM_KASUS = "jina_v3"                                 # Tabel 9
UNIT_CONTOH = "33989_P5_A2"                              # Gambar 1 (fallback: unit pertama ber-BAB & ber-Bagian)
N_BOOT, N_PERM = 10_000, 10_000
N_DOK_UMAP, MAKS_UNIT_UMAP = 8, 120
N_DOK_GEOM, MAKS_UNIT_GEOM, N_PASANGAN = 200, 30, 10_000

EN = {   # teks gambar -> bahasa Inggris (data peraturan tetap bahasa Indonesia; istilah BAB/Bagian/Paragraf/Pasal/ayat dipertahankan)
    "Keuangan": "Finance", "Pendidikan, Kebudayaan, Riset & Teknologi": "Education, Culture, Research & Technology",
    "Pendayagunaan Aparatur Negara dan Reformasi Birokrasi": "State Apparatus & Bureaucratic Reform",
    "Perhubungan": "Transportation", "Perdagangan": "Trade",
    "Hukum, HAM, Imigrasi & Pemasyarakatan": "Law, Human Rights, Immigration & Corrections",
    "Perindustrian": "Industry", "Agama": "Religious Affairs", "Pertahanan": "Defence", "Pertanian": "Agriculture",
    "Kelautan dan Perikanan": "Marine Affairs & Fisheries", "Lingkungan Hidup & Kehutanan": "Environment & Forestry",
    "Kesehatan": "Health", "Dalam Negeri": "Home Affairs", "Pekerjaan Umum & Perumahan": "Public Works & Housing",
    "Desa, PDT & Transmigrasi": "Villages, Disadvantaged Regions & Transmigration", "Ketenagakerjaan": "Manpower",
    "Komunikasi, Informatika & Digital": "Communication, Informatics & Digital",
    "Energi dan Sumber Daya Mineral": "Energy & Mineral Resources", "Luar Negeri": "Foreign Affairs",
    "Perencanaan Pembangunan Nasional/Badan Perencanaan Pembangunan Nasional": "National Development Planning/Bappenas",
    "Kemenko Kemaritiman, Investasi & Infrastruktur": "CM Maritime, Investment & Infrastructure",
    "Sosial": "Social Affairs", "Agraria dan Tata Ruang/Badan Pertanahan Nasional": "Agrarian & Spatial Planning/BPN",
    "Koperasi & UKM": "Cooperatives & SMEs", "Pemuda dan Olahraga": "Youth & Sports",
    "Pemberdayaan Perempuan dan Perlindungan Anak": "Women's Empowerment & Child Protection",
    "Kemenko Pembangunan Manusia & Kebudayaan": "CM Human Development & Culture",
    "Pariwisata & Ekonomi Kreatif": "Tourism & Creative Economy", "Koordinator bidang Perekonomian": "CM Economic Affairs",
    "Badan Usaha Milik Negara": "State-Owned Enterprises", "Kemenko Politik & Keamanan": "CM Political & Security Affairs",
    "Pelindungan Pekerja Migran Indonesia/Badan Pelindungan Pekerja Migran Indonesia": "Protection of Indonesian Migrant Workers",
    "Sekretariat Negara": "State Secretariat", "Haji dan Umrah": "Hajj & Umrah",
    "Investasi dan Hilirisasi/Bkpm": "Investment & Downstreaming/BKPM",
    "dalam": "deep", "dangkal": "shallow", "Jumlah peraturan": "Number of regulations",
    "Tahun penetapan": "Year of enactment", "Unit retrieval per peraturan (skala log)": "Retrieval units per regulation (log scale)",
    "tanpa\nBAB": "no\nBAB", "Judul": "Title", "Jalur": "Path", "Penanda": "Marker", "Teks unit": "Unit text",
    "Contoh S5:": "S5 example:", "… rincian a, b, c digabung ke ayatnya": "… items a, b, c merged into the paragraph",
    "[judul peraturan]": "[regulation title]",
    "φ jalur": "φ$_\\mathregular{path}$", "φ judul": "φ$_\\mathregular{title}$",
    "Kontribusi terhadap nDCG@10 (rerata per kueri, IK 95%)": "Contribution to nDCG@10 (mean per query, 95% CI)",
    "Margin-z (unit relevan − pesaing terkuat)": "Margin-z (relevant unit − strongest competitor)",
    "Porsi top-10 dari dokumen topik": "Share of top 10 from the source regulation",
}


# ---- teks sumber berbahasa Indonesia: ditulis DUA BAHASA, "English (Indonesia miring)" ----
ISTILAH = {"BAB": "Chapter", "Bagian": "Part", "Paragraf": "Subpart", "Pasal": "Article", "ayat": "paragraph"}
ORDINAL = {"Kesatu": "One", "Pertama": "One", "Kedua": "Two", "Ketiga": "Three", "Keempat": "Four", "Kelima": "Five",
           "Keenam": "Six", "Ketujuh": "Seven", "Kedelapan": "Eight", "Kesembilan": "Nine", "Kesepuluh": "Ten"}
# Terjemahan manual teks unit contoh (UNIT_CONTOH = 33989_P5_A2); kunci = awal teks Indonesia (huruf kecil).
# Bila UNIT_CONTOH diganti, isi ulang kamus ini; tanpa entri, hanya istilah struktur yang diterjemahkan.
TERJEMAH_CONTOH = {
    "peraturan menteri hukum dan hak asasi manusia nomor 14 tahun 2018":
        "Regulation of the Minister of Law and Human Rights Number 14 of 2018 on the Implementation of Special "
        "Immigration Education",
    "bab ii persyaratan menjadi peserta diksuskim": "Chapter II Requirements for Becoming a Diksuskim Participant",
    "selain melampirkan persyaratan sebagaimana dimaksud pada ayat (1)":
        "In addition to attaching the requirements referred to in paragraph (1), prospective Diksuskim participants "
        "who are Civil Servants of the Ministry of Law and Human Rights …",
}


def en_sumber(s):
    """Terjemahan Inggris untuk teks sumber berbahasa Indonesia (judul, BAB/Bagian/Paragraf/Pasal/ayat, teks unit)."""
    s = str(s).strip()
    kecil = re.sub(r"\s+", " ", s.lower())
    for k, v in TERJEMAH_CONTOH.items():
        if kecil.startswith(k):
            return v
    m = re.match(r"^Peraturan Menteri (.+?) Nomor (\S+) Tahun (\d{4})(?: tentang (.*))?$", s, flags=re.I)
    if m:
        return (f"Regulation of the Minister of {m.group(1)} Number {m.group(2)} of {m.group(3)}"
                + (f" on {m.group(4)}" if m.group(4) else ""))
    s2 = re.sub(r"^BAB\s+([IVXLC]+)\b", r"Chapter \1", s)
    s2 = re.sub(r"^Bagian\s+(\w+)", lambda x: "Part " + ORDINAL.get(x.group(1).title(), x.group(1)), s2)
    s2 = re.sub(r"^Paragraf\s+(\S+)", r"Subpart \1", s2)
    s2 = re.sub(r"^Pasal\s+(\S+)", r"Article \1", s2)
    s2 = re.sub(r"\bayat\s*(\(\w+\))", r"paragraph \1", s2)
    return s2[:1].upper() + s2[1:] if s2 else s2


def it(s):
    """Teks miring di dalam satu baris (mathtext; huruf sama dengan teks biasa)."""
    for a, b in (("\\", r"\backslash "), ("{", r"\{"), ("}", r"\}"), ("_", r"\_"), ("%", r"\%"), ("$", r"\$"),
                 ("&", r"\&"), ("#", r"\#"), ("+", "{+}"), (" ", r"\ ")):
        s = s.replace(a, b)
    return r"$\mathit{" + s + "}$"


def dua(en, idn):
    """Label dua bahasa: Inggris, baris kedua Indonesia miring dalam kurung (hanya bila BAHASA = 'en')."""
    return f"{en}\n{it('(' + idn + ')')}" if BAHASA == "en" else idn


def T(s):
    """Terjemahkan teks gambar bila BAHASA = 'en'."""
    return EN.get(s, s) if BAHASA == "en" else s


def angka(x):
    """Bilangan bulat dengan pemisah ribuan sesuai bahasa gambar."""
    return f"{x:,}" if BAHASA == "en" else f"{x:,}".replace(",", ".")


def lainnya(n):
    return f"Other ({n} groups)" if BAHASA == "en" else f"Lainnya ({n} rumpun)"


RUMPUN = {   # IDENTIK dengan peta_korpus.py
    'Pendidikan, Kebudayaan, Riset & Teknologi': [
        'KEMENTERIAN PENDIDIKAN DAN KEBUDAYAAN', 'KEMENTERIAN PENDIDIKAN, KEBUDAYAAN, RISET, DAN TEKNOLOGI',
        'KEMENTERIAN RISET, TEKNOLOGI, DAN PENDIDIKAN TINGGI', 'KEMENTERIAN PENDIDIKAN TINGGI, SAINS, DAN TEKNOLOGI',
        'KEMENTERIAN PENDIDIKAN DASAR DAN MENENGAH', 'KEMENTERIAN KEBUDAYAAN'],
    'Hukum, HAM, Imigrasi & Pemasyarakatan': [
        'KEMENTERIAN HUKUM DAN HAK ASASI MANUSIA', 'KEMENTERIAN HUKUM', 'KEMENTERIAN HAK ASASI MANUSIA',
        'KEMENTERIAN IMIGRASI DAN PEMASYARAKATAN'],
    'Lingkungan Hidup & Kehutanan': [
        'KEMENTERIAN LINGKUNGAN HIDUP DAN KEHUTANAN',
        'KEMENTERIAN LINGKUNGAN HIDUP/BADAN PENGENDALIAN LINGKUNGAN HIDUP', 'KEMENTERIAN KEHUTANAN'],
    'Pekerjaan Umum & Perumahan': [
        'KEMENTERIAN PEKERJAAN UMUM DAN PERUMAHAN RAKYAT', 'KEMENTERIAN PEKERJAAN UMUM',
        'KEMENTERIAN PERUMAHAN DAN KAWASAN PERMUKIMAN'],
    'Desa, PDT & Transmigrasi': [
        'KEMENTERIAN DESA, PEMBANGUNAN DAERAH TERTINGGAL, DAN TRANSMIGRASI',
        'KEMENTERIAN DESA DAN PEMBANGUNAN DAERAH TERTINGGAL', 'KEMENTERIAN TRANSMIGRASI'],
    'Komunikasi, Informatika & Digital': ['KEMENTERIAN KOMUNIKASI DAN INFORMATIKA', 'KEMENTERIAN KOMUNIKASI DAN DIGITAL'],
    'Koperasi & UKM': ['KEMENTERIAN KOPERASI, USAHA KECIL DAN MENENGAH', 'KEMENTERIAN KOPERASI'],
    'Pariwisata & Ekonomi Kreatif': ['KEMENTERIAN PARIWISATA', 'KEMENTERIAN PARIWISATA DAN EKONOMI KREATIF'],
    'Kemenko Kemaritiman, Investasi & Infrastruktur': [
        'KEMENTERIAN KOORDINATOR BIDANG KEMARITIMAN DAN INVESTASI', 'KEMENTERIAN KOORDINATOR BIDANG KEMARITIMAN',
        'KEMENTERIAN KOORDINATOR BIDANG INFRASTRUKTUR DAN PEMBANGUNAN KEWILAYAHAN'],
    'Kemenko Politik & Keamanan': ['KEMENTERIAN KOORDINATOR BIDANG POLITIK, HUKUM, DAN KEAMANAN',
                                   'KEMENTERIAN KOORDINATOR BIDANG POLITIK DAN KEAMANAN'],
    'Kemenko Pembangunan Manusia & Kebudayaan': ['KEMENTERIAN KOORDINATOR BIDANG PEMBANGUNAN MANUSIA DAN KEBUDAYAAN',
                                                 'KEMENTERIAN KOORDINATOR BIDANG PEMBERDAYAAN MASYARAKAT'],
}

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


def nama_baku(p):
    p = re.sub(r"\s+", " ", str(p).upper()).strip()
    p = re.sub(r"\s*/\s*", "/", p)
    return re.sub(r"\s+REPUBLIK INDONESIA$", "", p)


PETA_RUMPUN = {nama_baku(n): r for r, d in RUMPUN.items() for n in d}


def rumpun_dari(p):
    b = nama_baku(p)
    if b in PETA_RUMPUN:
        return PETA_RUMPUN[b]
    t = b.replace("KEMENTERIAN ", "").title()
    for k in ("Dan", "Atau", "Dan/Atau", "Bidang"):          # kata tugas huruf kecil (PUEBI)
        t = re.sub(rf"\b{k}\b", k.lower(), t)
    return t


# ============================================================
# GAYA GAMBAR (aturan LRE)
# ============================================================
MM = 1 / 25.4
LEBAR = 174 * MM
HATCH = ["", "////", "....", "xxxx", "\\\\\\\\", "oo", "++"]
PENANDA = ["o", "s", "^", "D", "v", "P", "X", "*"]
GARIS = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1)), (0, (1, 1))]
ABU = ["0.0", "0.35", "0.55", "0.7", "0.15", "0.45", "0.8", "0.25"]
# Palet Okabe-Ito (aman untuk buta warna); bentuk penanda/arsiran tetap dipertahankan agar terbaca bila dicetak abu-abu
OI = dict(biru="#0072B2", merah="#D55E00", hijau="#009E73", oranye="#E69F00", ungu="#CC79A7",
          langit="#56B4E9", kuning="#F0E442", hitam="#000000", abu="#999999")
WARNA8 = [OI[k] for k in ("biru", "merah", "hijau", "oranye", "ungu", "langit", "hitam", "abu")]
WARNA_SISTEM = {"bm25": OI["hitam"], "bge_m3": OI["biru"], "jina_v3": OI["merah"], "indogovbert_c2": OI["hijau"],
                "indogovbert_c1": OI["oranye"], "cahya_bert": OI["ungu"], "mbert_uncased": OI["langit"]}
C_DALAM, C_DANGKAL = OI["biru"], OI["oranye"]


def gaya():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    ada = {f.name for f in font_manager.fontManager.ttflist}
    huruf = next((h for h in ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"] if h in ada), "DejaVu Sans")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [huruf], "font.size": 8,
                         "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
                         "hatch.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight",
                         "savefig.pad_inches": 0.02, "mathtext.fontset": "custom", "mathtext.rm": huruf,
                         "mathtext.it": f"{huruf}:italic", "mathtext.bf": f"{huruf}:bold"})
    return plt, huruf


def simpan(fig, nama):
    m = re.fullmatch(r"Fig(\d+)", nama)
    if m and GESER_NOMOR:
        nama = f"Fig{int(m.group(1)) + GESER_NOMOR}"
    os.makedirs(P("gambar"), exist_ok=True)
    for ext, kw in (("pdf", {}), ("eps", {}), ("png", {"dpi": 600, "facecolor": "white"})):
        fig.savefig(P("gambar", f"{nama}.{ext}"), **kw)
    try:                                   # LRE: RGB 8 bit per kanal
        from PIL import Image
        Image.open(P("gambar", f"{nama}.png")).convert("RGB").save(P("gambar", f"{nama}.png"), dpi=(600, 600))
    except Exception:
        pass
    import matplotlib.pyplot as plt
    plt.close(fig)
    log(f"  tersimpan gambar/{nama}.pdf|eps|png")


def label_panel(ax, h):
    ax.text(-0.02, 1.02, f"({h})", transform=ax.transAxes, fontweight="bold", ha="right", va="bottom")


# ============================================================
# [0] MUAT DATA BEKU
# ============================================================
def muat_korpus(kolom):
    p = cari("korpus.parquet", ket="Tambahkan dataset parquet_v5.")
    p = [x for x in p if "parquet_v5" in x.split(os.sep)] or p
    import pyarrow.parquet as pq
    ada = set(pq.read_schema(p[0]).names)
    K = pd.read_parquet(p[0], columns=[c for c in kolom if c in ada])
    log(f"korpus: {p[0]} | {len(K):,} unit")
    return K


def muat_dokumen():
    D = pd.read_parquet(cari("dokumen.parquet")[0])
    kol = {c.lower(): c for c in D.columns}
    D = D.rename(columns={kol.get("pemrakarsa", "pemrakarsa"): "pemrakarsa", kol.get("tahun", "Tahun"): "Tahun"})
    D["ID"] = D["ID"].astype(int)
    return D


def muat_tahap7():
    dk = pd.read_csv(cari("daftar_kueri_final.csv", ket="Tambahkan hasil_tahap7.")[0], encoding="utf-8-sig")
    qr = pd.read_csv(cari("qrels_unit.txt")[0], sep=" ", header=None, names=["query_id", "x", "unit_id", "rel"],
                     dtype={"query_id": str, "unit_id": str})
    mk = pd.read_csv(cari("metrik_per_kueri.csv")[0], encoding="utf-8-sig", dtype={"query_id": str})
    dk["query_id"] = dk["query_id"].astype(str)
    if len(dk) < 10:
        henti("daftar_kueri_final.csv terlalu sedikit kueri.")
    log(f"tahap7: {len(dk)} kueri final | qrels {len(qr)} | metrik_per_kueri {len(mk)} baris")
    return dk, qr, mk


def muat_runs():
    d = [os.path.dirname(m) for m in cari("meta_pool.json", ket="Tambahkan hasil_pool_v2.")
         if len(glob.glob(os.path.join(os.path.dirname(m), "runs", "*.trec"))) >= 35]
    if not d:
        henti("folder hasil_pool_v2 dengan runs/*.trec (35) tidak ditemukan.")
    runs = {}
    for f in sorted(glob.glob(os.path.join(d[0], "runs", "*.trec"))):
        r = pd.read_csv(f, sep=" ", header=None, names=["q", "x", "u", "rank", "s", "t"], dtype={"q": str, "u": str})
        runs[os.path.basename(f)[:-5]] = {qq: g.sort_values("rank")["u"].tolist() for qq, g in r.groupby("q")}
    log(f"runs: {d[0]} | {len(runs)} run")
    return runs, d[0]


# ============================================================
# [1] GAMBAR 1 — struktur peraturan dan lima skenario
# ============================================================
def gambar1(K, D):
    plt, _ = gaya()
    from matplotlib.patches import FancyBboxPatch
    Ki = K.set_index("unit_id")
    u = UNIT_CONTOH if UNIT_CONTOH in Ki.index else None
    if u is None:
        c = K[K["bab"].astype(str).str.strip().ne("") & K["bagian"].astype(str).str.strip().ne("")]
        u = (c if len(c) else K)["unit_id"].iloc[0]
        log(f"  PERINGATAN: {UNIT_CONTOH} tidak ada; contoh = {u}")
    r = Ki.loc[u]
    doc = int(r["ID_Dokumen"])
    judul = str(D.set_index("ID").get("judul_korpus", pd.Series(dtype=str)).get(doc, T("[judul peraturan]")))
    bersih = lambda x: "" if str(x).strip().lower() in ("", "nan", "none") else str(x).strip()
    bab, bag, par, tag = bersih(r.get("bab")), bersih(r.get("bagian")), bersih(r.get("paragraf")), bersih(r["tag"])
    teks = bersih(r["text_s1"])
    fig = plt.figure(figsize=(LEBAR, 92 * MM))
    # (a) pohon dokumen
    ax = fig.add_axes([0.0, 0.0, 0.40, 1.0]); ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    label_panel(ax, "a")
    pendek = lambda x, n: textwrap.shorten(x, n, placeholder=" …")
    simpul = [(0, judul, False)]
    if bab:
        simpul.append((1, bab, True))
    if bag:
        simpul.append((2, bag, True))
    if par:
        simpul.append((3, par, True))
    lv = simpul[-1][0] + 1
    pasal = re.sub(r"\s+ayat.*$", "", tag) or "Pasal"
    simpul += [(lv, pasal, True), (lv + 1, "ayat (1)", False), (lv + 1, tag.replace(pasal, "").strip() or "ayat (2)", True),
               (lv + 1, None, False)]
    en2 = BAHASA == "en"
    tinggi = 0.088 if en2 else 0.07
    y = 0.93
    dy = 0.86 / max(len(simpul), 1)
    pos = []
    for lvl, s, sorot in simpul:
        x = 0.03 + 0.07 * lvl
        n = int(58 - 5 * lvl)
        ax.add_patch(FancyBboxPatch((x, y - tinggi / 2), 0.95 - x, tinggi, boxstyle="round,pad=0.005,rounding_size=0.01",
                                    fc="#CFE3F1" if sorot else "white", ec="0.2", lw=0.6))
        tebal = "bold" if sorot and lvl == lv + 1 else None
        if s is None:                                    # catatan rincian (bukan teks sumber)
            ax.text(x + 0.015, y, T("… rincian a, b, c digabung ke ayatnya"), va="center", fontsize=6.2, clip_on=True)
        elif en2:
            ax.text(x + 0.015, y + 0.018, pendek(en_sumber(s), n), va="center", fontsize=6.2, clip_on=True,
                    fontweight=tebal)
            ax.text(x + 0.015, y - 0.020, "(" + pendek(s, n - 2) + ")", va="center", fontsize=6.2, clip_on=True,
                    style="italic", fontweight=tebal)
        else:
            ax.text(x + 0.015, y, pendek(s, n - 8), va="center", fontsize=6.5, clip_on=True, fontweight=tebal)
        pos.append((x, y, lvl)); y -= dy
    for i in range(1, len(pos)):
        x, yy, lvl = pos[i]
        j = max(k for k in range(i) if pos[k][2] == lvl - 1) if lvl > 0 else 0
        px, py, _ = pos[j]
        ax.plot([px + 0.02, px + 0.02, x], [py - tinggi / 2, yy, yy], color="0.3", lw=0.5)
    # (b) lima skenario sebagai blok komponen
    bx = fig.add_axes([0.43, 0.36, 0.57, 0.64]); bx.set_axis_off(); bx.set_xlim(0, 1); bx.set_ylim(0, 1)
    label_panel(bx, "b")
    komp = {"Judul": ("#F9D9A6", "////"), "Jalur": ("#B3D4EC", "...."), "Penanda": ("#B2E0D3", "xxx"), "Teks unit": ("white", "")}
    baris = [("S1", ["Teks unit"]), ("S2", ["Penanda", "Teks unit"]), ("S3", ["Jalur", "Penanda", "Teks unit"]),
             ("S4", ["Judul", "Penanda", "Teks unit"]), ("S5", ["Judul", "Jalur", "Penanda", "Teks unit"])]
    lebar = {"Judul": 0.2, "Jalur": 0.17, "Penanda": 0.13, "Teks unit": 0.32}
    for i, (nm, kk) in enumerate(baris):
        yy = 0.86 - i * 0.17
        bx.text(0.0, yy, nm, va="center", fontweight="bold")
        x = 0.08
        for k in kk:
            fc, h = komp[k]
            bx.add_patch(FancyBboxPatch((x, yy - 0.055), lebar[k] - 0.01, 0.11, boxstyle="square,pad=0",
                                        fc=fc, ec="0.2", lw=0.6, hatch=h))
            bx.text(x + (lebar[k] - 0.01) / 2, yy, T(k), ha="center", va="center", fontsize=6.5,
                    bbox=dict(fc="white", ec="none", pad=0.6) if h else None)
            x += lebar[k]
    # contoh S5 nyata
    cx = fig.add_axes([0.43, 0.0, 0.57, 0.34]); cx.set_axis_off()
    s5 = " > ".join(x for x in [judul, bab, bag, par] if x) + f" > {tag}: {teks}"
    cx.text(0.0, 1.0, T("Contoh S5:"), va="top", fontsize=6.5, fontweight="bold")
    if BAHASA == "en":
        s5_en = " > ".join(en_sumber(x) for x in [judul, bab, bag, par] if x) + f" > {en_sumber(tag)}: {en_sumber(teks)}"
        b_en = textwrap.wrap(textwrap.shorten(s5_en, 330, placeholder=" …"), 96)
        b_id = textwrap.wrap("(" + textwrap.shorten(s5, 300, placeholder=" …") + ")", 96)
        cx.text(0.0, 0.87, "\n".join(b_en), va="top", fontsize=6.2, linespacing=1.25)
        cx.text(0.0, 0.87 - 0.088 * (len(b_en) + 0.5), "\n".join(b_id), va="top", fontsize=6.2, linespacing=1.25,
                style="italic")
    else:
        cx.text(0.0, 0.86, "\n".join(textwrap.wrap(textwrap.shorten(s5, 360, placeholder=" …"), 92)),
                va="top", fontsize=6.5, style="italic")
    simpan(fig, "Fig1")
    catat(f"Gambar 1: unit contoh {u} (dokumen {doc}); judul: {judul}", f"  jalur: {bab} | {bag} | {par} | {tag}",
          f"  teks S1: {teks}")


# ============================================================
# [2] GAMBAR 2 — korpus
# ============================================================
def gambar2(K, D):
    plt, _ = gaya()
    n_unit = K.groupby("ID_Dokumen").size()
    D = D.copy()
    D["n_unit"] = D["ID"].map(n_unit).fillna(0).astype(int)
    if "kedalaman" not in D:
        b = lambda c: K.assign(v=K[c].astype(str).str.strip().str.lower().ne("") &
                               ~K[c].astype(str).str.lower().isin(["nan", "none"])).groupby("ID_Dokumen")["v"].any()
        kd = 1 + b("bab").astype(int) + b("bagian").astype(int) + b("paragraf").astype(int)
        D["kedalaman"] = D["ID"].map(kd).fillna(1).astype(int)
    D["kedalaman"] = D["kedalaman"].astype(int)
    D["dangkal"] = D["kedalaman"] <= 2
    D["rumpun"] = D["pemrakarsa"].map(rumpun_dari) if "pemrakarsa" in D else "?"
    g = D.groupby("rumpun").agg(n=("ID", "size"), dangkal=("dangkal", "sum")).sort_values("n", ascending=False)
    if FIG_KORPUS_LENGKAP:
        fig, axs = plt.subplots(2, 2, figsize=(LEBAR, 120 * MM), gridspec_kw=dict(width_ratios=[1.35, 1], hspace=0.45,
                                                                                   wspace=0.35))
        ax_r, ax_t, ax_u, ax_k = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]
        lb = dict(r="a", t="b", u="c", k="d")
    else:                                            # hanya unit per peraturan dan kedalaman struktur
        fig, (ax_u, ax_k) = plt.subplots(1, 2, figsize=(LEBAR, 68 * MM), gridspec_kw=dict(width_ratios=[1.3, 1],
                                                                                         wspace=0.32))
        ax_r = ax_t = None
        lb = dict(u="a", k="b")
    # (a) rumpun
    if ax_r is not None:
        ax = ax_r; label_panel(ax, lb["r"])
        top = g.head(12)
        if len(g) > 12:
            top = pd.concat([top, pd.DataFrame([g.iloc[12:].sum()], index=[lainnya(len(g) - 12)])])
        top = top[::-1]
        lab = [textwrap.shorten(T(s).replace("Kementerian ", ""), 34 if BAHASA != "en" else 44, placeholder="…") for s in top.index]
        ax.barh(lab, top["n"] - top["dangkal"], color=C_DALAM, ec="0.1", lw=0.4, label=T("dalam"))
        ax.barh(lab, top["dangkal"], left=top["n"] - top["dangkal"], color=C_DANGKAL, ec="0.1", lw=0.4, hatch="////",
                label=T("dangkal"))
        ax.set_xlabel(T("Jumlah peraturan")); ax.tick_params(axis="y", labelsize=6)
        ax.legend(frameon=False, loc="upper right")      # pojok kanan atas kosong (bar terpanjang = Lainnya di bawah)
    if ax_t is not None:
        ax = ax_t; label_panel(ax, lb["t"])
        th = pd.to_numeric(D["Tahun"], errors="coerce").dropna().astype(int).value_counts().sort_index()
        ax.bar(th.index, th.values, color=OI["biru"], ec="0.1", lw=0.4)
        ax.set_xlabel(T("Tahun penetapan")); ax.set_ylabel(T("Jumlah peraturan"))
        ax.set_xticks([t for t in th.index if t % 2 == 0])
        ax.tick_params(axis="x", rotation=90)
    # (c) unit per dokumen
    ax = ax_u; label_panel(ax, lb["u"])
    nu = D.loc[D["n_unit"] > 0, "n_unit"]
    bins = np.logspace(np.log10(max(nu.min(), 1)), np.log10(nu.max()), 30)
    ax.hist(nu, bins=bins, color=OI["langit"], ec="0.1", lw=0.4)
    ax.set_xscale("log"); ax.set_xlabel(T("Unit retrieval per peraturan (skala log)")); ax.set_ylabel(T("Jumlah peraturan"))
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    tk = [t for t in (3, 10, 30, 100, 300, 1000, 3000) if nu.min() * 0.8 <= t <= nu.max() * 1.2]
    ax.xaxis.set_major_locator(FixedLocator(tk)); ax.set_xticklabels([angka(t) for t in tk])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.axvline(nu.median(), color=OI["merah"], ls="--", lw=0.9)
    ax.text(nu.median(), ax.get_ylim()[1] * 0.95, f" median {nu.median():.0f}", va="top", fontsize=6.5)
    # (d) kedalaman
    ax = ax_k; label_panel(ax, lb["k"])
    kd = D["kedalaman"].value_counts().reindex([1, 2, 3, 4], fill_value=0)
    lab = ([dua("No chapter", "tanpa BAB"), dua("Chapter", "BAB"), "Chapter\n+ Part\n" + it("(BAB +") + "\n" + it("Bagian)"),
            "Chapter + Part\n+ Subpart\n" + it("(BAB + Bagian") + "\n" + it("+ Paragraf)")] if BAHASA == "en"
           else ["tanpa\nBAB", "BAB", "BAB +\nBagian", "BAB + Bagian\n+ Paragraf"])
    bars = ax.bar(lab, kd.values, color=[C_DANGKAL, C_DANGKAL, C_DALAM, C_DALAM], hatch=["////", "////", "", ""],
                  ec="0.1", lw=0.4)
    for b_, v in zip(bars, kd.values):
        ax.text(b_.get_x() + b_.get_width() / 2, v, f"{v}", ha="center", va="bottom", fontsize=6.5)
    ax.set_ylabel(T("Jumlah peraturan")); ax.tick_params(axis="x", labelsize=5.8 if BAHASA == "en" else 6)
    simpan(fig, "Fig2")
    os.makedirs(P("tabel"), exist_ok=True)
    g.to_csv(P("tabel", "gambar2_rumpun.csv"), encoding="utf-8-sig")
    catat(f"Gambar 2: {len(D)} peraturan, {D['rumpun'].nunique()} rumpun; unit per peraturan median {nu.median():.0f}, "
          f"maks {nu.max()}; kedalaman 1–4 = {kd.tolist()}; dangkal {int(D['dangkal'].sum())}")


# ============================================================
# [3] GAMBAR 3 — nDCG@10 per kueri, S1 vs S5
# ============================================================
def pivot(mk, met="ndcg10", tingkat="unit"):
    m = mk[mk.tingkat == tingkat]
    return m.pivot_table(index="query_id", columns="run", values=met)


def gambar3(mk, dk):
    plt, _ = gaya()
    W = pivot(mk)
    st = dk.set_index("query_id")["strata"]
    fig, axs = plt.subplots(1, len(SISTEM_SCATTER), figsize=(LEBAR, 70 * MM), sharex=True, sharey=True)
    rows = []
    for i, (ax, s) in enumerate(zip(axs, SISTEM_SCATTER)):
        x, y = W[f"{s}__S1"], W[f"{s}__S5"]
        for strata, fc in (("dalam", C_DALAM), ("dangkal", C_DANGKAL)):
            idx = st.reindex(x.index) == strata
            ax.scatter(x[idx], y[idx], s=10, marker="o" if strata == "dalam" else "s", fc=fc, ec="0.15", lw=0.3, alpha=0.85,
                       label=T(strata))
        ax.plot([0, 1], [0, 1], color="0.5", lw=0.6, ls="--")
        naik, turun = int((y > x + 1e-9).sum()), int((y < x - 1e-9).sum())
        sama = len(x) - naik - turun
        ax.set_xlabel("nDCG@10 S1"); ax.set_aspect("equal"); ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
        # jumlah naik/turun/tetap di atas panel (bukan di dalam area data: titik di x = 0 padat)
        ax.text(0.5, 1.03, (f"{NAMA[s]}\nup {naik} · down {turun} · unchanged {sama}" if BAHASA == "en" else f"{NAMA[s]}\nnaik {naik} · turun {turun} · tetap {sama}"), transform=ax.transAxes,
                ha="center", va="bottom", fontsize=7)
        label_panel(ax, "abc"[i])
        rows.append(dict(sistem=s, naik=naik, turun=turun, tetap=sama, rerata_S1=x.mean(), rerata_S5=y.mean()))
    axs[0].set_ylabel("nDCG@10 S5")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    simpan(fig, "Fig3")
    t = pd.DataFrame(rows); t.to_csv(P("tabel", "gambar3_naik_turun.csv"), index=False, encoding="utf-8-sig")
    catat("Gambar 3 (per kueri, S5 vs S1):", t.round(3).to_string(index=False))


# ============================================================
# [4] SHAPLEY PER KUERI + IK BOOTSTRAP; GAMBAR 4
# ============================================================
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def uji_tanda(d, rng, B=N_PERM):
    d = np.asarray(d, float)
    perm = (rng.choice([-1.0, 1.0], size=(B, len(d))) * d).mean(1)
    return float((np.sum(np.abs(perm) >= abs(d.mean()) - 1e-12) + 1) / (B + 1))


def ik_boot(x, rng, B=N_BOOT):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def shapley(mk, met="ndcg10"):
    """met = "ndcg10" (utama; juga Gambar 4) atau "ndcg10_kondensasi" (nDCG′@10, Bagian 5.2).
    Setiap metrik memakai rng baru dengan SEED yang sama."""
    W = pivot(mk, met=met)
    rng = np.random.default_rng(SEED)
    akhiran = "" if met == "ndcg10" else "_kondensasi"
    rows, per_q = [], []
    for s in SISTEM:
        S = {k: W[f"{s}__{k}"] for k in SKENARIO}
        tag = S["S2"] - S["S1"]
        pj = 0.5 * ((S["S3"] - S["S2"]) + (S["S5"] - S["S4"]))
        pt = 0.5 * ((S["S4"] - S["S2"]) + (S["S5"] - S["S3"]))
        inter = S["S5"] - S["S4"] - S["S3"] + S["S2"]
        tot = S["S5"] - S["S1"]
        d = dict(sistem=s)
        for nm, v in (("tag", tag), ("phi_jalur", pj), ("phi_judul", pt), ("interaksi", inter), ("S5_S1", tot)):
            lo, hi = ik_boot(v.values, rng)
            d.update({nm: v.mean(), f"{nm}_ik_bawah": lo, f"{nm}_ik_atas": hi})
        d["porsi_judul"] = pt.mean() / tot.mean() if tot.mean() else np.nan
        d["porsi_jalur"] = pj.mean() / tot.mean() if tot.mean() else np.nan
        d["p_judul_vs_jalur"] = uji_tanda((pt - pj).values, rng)
        d["p_interaksi"] = uji_tanda(inter.values, rng)
        rows.append(d)
        per_q.append(pd.DataFrame(dict(sistem=s, query_id=W.index, tag=tag.values, phi_jalur=pj.values,
                                       phi_judul=pt.values, interaksi=inter.values)))
    t = pd.DataFrame(rows)
    t["p_holm_judul_vs_jalur"] = holm(t["p_judul_vs_jalur"])
    t["p_holm_interaksi"] = holm(t["p_interaksi"])
    t.to_csv(P("tabel", f"shapley_ik{akhiran}.csv"), index=False, encoding="utf-8-sig")
    pd.concat(per_q).to_csv(P("tabel", f"shapley_per_kueri{akhiran}.csv"), index=False, encoding="utf-8-sig")
    kol = ["sistem", "tag", "phi_jalur", "phi_jalur_ik_bawah", "phi_jalur_ik_atas", "phi_judul", "phi_judul_ik_bawah",
           "phi_judul_ik_atas", "porsi_judul", "porsi_jalur", "interaksi", "p_holm_judul_vs_jalur", "p_holm_interaksi"]
    catat("", f"SHAPLEY ({'nDCG@10' if met == 'ndcg10' else 'nDCG′@10 kondensasi'} unit; rerata per kueri, IK bootstrap 95% atas kueri; uji tanda acak, Holm atas 7):",
          t[kol].round(4).to_string(index=False))
    if met != "ndcg10":          # Gambar 4 hanya untuk nDCG@10
        return t
    # Gambar 4: forest plot
    plt, _ = gaya()
    fig, ax = plt.subplots(figsize=(LEBAR * 0.62, 70 * MM))
    komp = [("tag", T("Penanda"), "o", OI["hijau"]), ("phi_jalur", T("φ jalur"), "s", OI["biru"]), ("phi_judul", T("φ judul"), "D", OI["merah"])]
    for i, s in enumerate(SISTEM):
        r = t[t.sistem == s].iloc[0]
        for j, (k, lab, mk_, fc) in enumerate(komp):
            yy = i + (j - 1) * 0.25
            ax.errorbar(r[k], yy, xerr=[[r[k] - r[f"{k}_ik_bawah"]], [r[f"{k}_ik_atas"] - r[k]]], fmt=mk_, ms=4,
                        mfc=fc, mec="0.1", mew=0.4, ecolor=fc, elinewidth=0.8, capsize=1.5, label=lab if i == 0 else None)
    ax.axvline(0, color="0.5", lw=0.6, ls="--")
    ax.set_yticks(range(len(SISTEM))); ax.set_yticklabels([NAMA[s] for s in SISTEM]); ax.invert_yaxis()
    ax.set_xlabel(T("Kontribusi terhadap nDCG@10 (rerata per kueri, IK 95%)"))
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    simpan(fig, "Fig4")
    return t


# ============================================================
# [5] UJI INTERAKSI: tertil overlap & strata
# ============================================================
def interaksi(mk, dk):
    W = pivot(mk)
    rng = np.random.default_rng(SEED + 1)
    q = dk.set_index("query_id").reindex(W.index)
    # label tertil sebagai array numpy biasa (bukan Categorical) agar rng.shuffle mengacak dengan benar
    # tertil dari peringkat bilangan bulat (ikatan dipecah menurut urutan query_id): n//3 terendah = rendah,
    # sampai 2n//3 = sedang, sisanya = tinggi (154 kueri -> 51/51/52). Ditulis eksplisit karena pd.qcut pada
    # peringkat 1..n bergantung pada pembulatan floating point (pandas 2.x -> 51/51/52, pandas 3.x -> 52/51/51).
    rk = q["overlap_judul"].rank(method="first").astype(int).to_numpy(); n_q = len(rk)
    tert = np.where(rk <= n_q // 3, "rendah", np.where(rk <= 2 * n_q // 3, "sedang", "tinggi")).astype(object)
    topik = q["topic_id"]
    st_topik = q.groupby("topic_id")["strata"].first()
    rows = []
    for s in SISTEM:
        g = (W[f"{s}__S5"] - W[f"{s}__S1"]).values
        m3 = [g[tert == k].mean() for k in ["rendah", "sedang", "tinggi"]]
        obs_r = max(m3) - min(m3); obs_d = m3[2] - m3[0]
        lab = tert.copy(); cr = cd = 0
        for _ in range(N_PERM):
            rng.shuffle(lab)
            mm = [g[lab == k].mean() for k in ["rendah", "sedang", "tinggi"]]
            cr += (max(mm) - min(mm)) >= obs_r - 1e-12; cd += abs(mm[2] - mm[0]) >= abs(obs_d) - 1e-12
        dalam = (q["strata"] == "dalam").to_numpy(dtype=bool)
        obs_s = g[dalam].mean() - g[~dalam].mean()
        tp = np.asarray(st_topik.index, dtype=object); sv = np.asarray(st_topik.values, dtype=object).copy(); cs = 0
        for _ in range(N_PERM):
            rng.shuffle(sv)
            dl = topik.map(dict(zip(tp, sv))).values == "dalam"
            cs += abs(g[dl].mean() - g[~dl].mean()) >= abs(obs_s) - 1e-12
        rows.append(dict(sistem=s, naik_rendah=m3[0], naik_sedang=m3[1], naik_tinggi=m3[2],
                         p_rentang_tertil=(cr + 1) / (N_PERM + 1), p_tinggi_vs_rendah=(cd + 1) / (N_PERM + 1),
                         naik_dalam=g[dalam].mean(), naik_dangkal=g[~dalam].mean(), selisih_dalam_dangkal=obs_s,
                         p_strata_topik=(cs + 1) / (N_PERM + 1)))
    t = pd.DataFrame(rows)
    for c in ["p_rentang_tertil", "p_tinggi_vs_rendah", "p_strata_topik"]:
        t[c.replace("p_", "p_holm_")] = holm(t[c])
    batas = q.groupby(tert)["overlap_judul"].agg(["min", "max", "size"])
    t.to_csv(P("tabel", "uji_interaksi.csv"), index=False, encoding="utf-8-sig")
    catat("", "UJI INTERAKSI (kenaikan nDCG@10 S1->S5; acak 10.000x; Holm atas 7 sistem)",
          "batas tertil overlap kueri–judul:", batas.round(3).to_string(), t.round(4).to_string(index=False))


# ============================================================
# [6] PORSI TOP-10 DARI DOKUMEN TOPIK (Gambar 5b) + STUDI KASUS (Tabel 9)
# ============================================================
def porsi_topik(runs, dk, K, qr):
    dok = dict(zip(K["unit_id"].astype(str), K["ID_Dokumen"].astype(int)))
    qd = dict(zip(dk["query_id"], dk["ID_Dokumen"].astype(int)))
    rows = []
    for s in SISTEM:
        for S in SKENARIO:
            rr = runs[f"{s}__{S}"]
            v = [np.mean([dok.get(u) == qd[qq] for u in rr[qq][:10]]) for qq in dk["query_id"]]
            rows.append(dict(sistem=s, skenario=S, porsi_top10_dok_topik=float(np.mean(v))))
    t = pd.DataFrame(rows)
    rel = qr[qr.rel >= 1].copy()
    rel["dok_topik"] = [dok.get(u) == qd.get(qq) for qq, u in zip(rel.query_id, rel.unit_id)]
    porsi_rel = float(rel["dok_topik"].mean())
    t.to_csv(P("tabel", "porsi_top10_dok_topik.csv"), index=False, encoding="utf-8-sig")
    catat("", f"PORSI TOP-10 DARI DOKUMEN TOPIK (unit relevan yang berasal dari dokumen topik: {porsi_rel:.1%})",
          t.pivot(index="sistem", columns="skenario", values="porsi_top10_dok_topik").reindex(SISTEM).round(3).to_string())
    return t, porsi_rel


def studi_kasus(runs, mk, dk, qr, K, D):
    W = pivot(mk)
    g = (W[f"{SISTEM_KASUS}__S5"] - W[f"{SISTEM_KASUS}__S1"]).sort_values()
    pilih = list(g.index[-3:][::-1]) + list(g.index[:3])
    Ki = K.set_index("unit_id")
    jd = D.set_index("ID")["judul_korpus"] if "judul_korpus" in D else pd.Series(dtype=str)
    J = {(a, b): c for a, b, c in zip(qr.query_id, qr.unit_id, qr.rel)}
    qi = dk.set_index("query_id")
    rows = []
    for qq in pilih:
        for S in ("S1", "S5"):
            for k, u in enumerate(runs[f"{SISTEM_KASUS}__{S}"][qq][:5], 1):
                d = int(Ki.at[u, "ID_Dokumen"])
                rows.append(dict(query_id=qq, kueri=qi.at[qq, "query"], selisih_ndcg=round(float(g[qq]), 3),
                                 skenario=S, peringkat=k, unit_id=u, dok_topik=d == int(qi.at[qq, "ID_Dokumen"]),
                                 judul=textwrap.shorten(str(jd.get(d, d)), 90, placeholder=" …"), tag=Ki.at[u, "tag"],
                                 rel=J.get((qq, u), "tidak dinilai"),
                                 teks=textwrap.shorten(str(Ki.at[u, "text_s1"]), 160, placeholder=" …")))
    t = pd.DataFrame(rows)
    t.to_csv(P("tabel", "tabel9_studi_kasus.csv"), index=False, encoding="utf-8-sig")
    catat("", f"STUDI KASUS ({NAMA[SISTEM_KASUS]}; 3 kueri naik terbesar, 3 turun terbesar) -> tabel9_studi_kasus.csv")
    for qq in pilih:
        catat(f"  {qq} (Δ {g[qq]:+.3f}): {qi.at[qq, 'query']}")


# ============================================================
# [7] EMBEDDING: margin (Gambar 5a), UMAP (Gambar 6), geometri (Tabel 10)
# ============================================================
def meta_embedding():
    hasil = {}
    for mp in cari("meta.json", ket="Tambahkan keluaran TAHAP 5."):
        try:
            m = json.load(open(mp, encoding="utf-8"))
        except Exception:
            continue
        e, d = m.get("encoder"), os.path.dirname(mp)
        if e in ENCODER and all(os.path.exists(os.path.join(d, f"{S}.npy")) for S in SKENARIO):
            hasil[e] = d
    kurang = [e for e in ENCODER if e not in hasil]
    if kurang:
        henti(f"embedding TAHAP 5 tidak lengkap untuk: {kurang}")
    return hasil


def vektor_kueri(enc, dk):
    # vektor kueri = <enc>.npy yang punya pasangan <enc>.json berisi query_id (nama folder tidak penting)
    p = [x for x in cari(f"{enc}.npy", wajib=False) if os.path.exists(x[:-4] + ".json")]
    p = sorted(p, key=lambda x: os.sep + "kueri_emb" + os.sep not in x)
    if not p:
        henti(f"vektor kueri {enc}.npy + {enc}.json tidak ditemukan. Tambahkan folder kueri_emb/ hasil TAHAP 6 "
              f"mode KUERI/KUERI_JINA (di Drive: TAHAP 6 - Query Pooling/hasil_pool_v1/kueri_emb/).")
    V = np.load(p[0]).astype(np.float32)
    ids = [str(x) for x in json.load(open(p[0][:-4] + ".json", encoding="utf-8"))["query_id"]]
    pos = {q: i for i, q in enumerate(ids)}
    return V[[pos[q] for q in dk["query_id"]]]


def muat_E(d, S):
    E = np.load(os.path.join(d, f"{S}.npy"), mmap_mode="r")
    return E


def skor_semua(E, V):
    out = np.empty((V.shape[0], E.shape[0]), np.float32)
    for a in range(0, E.shape[0], 40_000):
        out[:, a:a + 40_000] = V @ np.asarray(E[a:a + 40_000], np.float32).T
    return out


def mode_embedding(K, D, dk, qr, runs_porsi, runs):
    plt, _ = gaya()
    dirs = meta_embedding()
    unit = K["unit_id"].astype(str).to_numpy()
    for e, d in dirs.items():
        pu = os.path.join(d, "unit_id.txt")
        pu = pu if os.path.exists(pu) else os.path.join(os.path.dirname(d), "unit_id.txt")
        if os.path.exists(pu) and open(pu, encoding="utf-8").read().split() != unit.tolist():
            henti(f"urutan unit_id.txt {e} tidak sama dengan korpus.parquet")
    idx = {u: i for i, u in enumerate(unit)}
    rel = qr[qr.rel >= 1]
    R = [np.array([idx[u] for u in rel.loc[rel.query_id == q, "unit_id"] if u in idx]) for q in dk["query_id"]]
    doc = K["ID_Dokumen"].astype(int).to_numpy()
    rng = np.random.default_rng(SEED)
    # sampel geometri (tetap untuk semua encoder/skenario)
    ukuran = pd.Series(doc).value_counts()
    dk_geom = rng.choice(ukuran[ukuran >= 10].index.to_numpy(), size=min(N_DOK_GEOM, (ukuran >= 10).sum()), replace=False)
    smp = np.concatenate([rng.choice(np.where(doc == x)[0], size=min(MAKS_UNIT_GEOM, ukuran[x]), replace=False)
                          for x in dk_geom])
    lab = doc[smp]
    pa, pb = rng.integers(0, len(unit), N_PASANGAN), rng.integers(0, len(unit), N_PASANGAN)
    ia, ib = rng.integers(0, len(smp), 4 * N_PASANGAN), rng.integers(0, len(smp), 4 * N_PASANGAN)
    beda = lab[ia] != lab[ib]
    ia, ib = ia[beda][:N_PASANGAN], ib[beda][:N_PASANGAN]
    # sampel UMAP: N_DOK_UMAP dokumen dari rumpun berbeda, 60–400 unit
    Dx = D.copy()
    Dx["rumpun"] = Dx["pemrakarsa"].map(rumpun_dari) if "pemrakarsa" in Dx else Dx["ID"]
    Dx["n"] = Dx["ID"].map(ukuran).fillna(0)
    cal = Dx[(Dx.n >= 60) & (Dx.n <= 400)].sample(frac=1, random_state=SEED).drop_duplicates("rumpun")
    if len(cal) < N_DOK_UMAP:
        cal = Dx[Dx.n >= 20].sample(frac=1, random_state=SEED).drop_duplicates("rumpun")
    dok_umap = cal["ID"].head(N_DOK_UMAP).astype(int).tolist()
    smp_u = np.concatenate([rng.choice(np.where(doc == x)[0], size=min(MAKS_UNIT_UMAP, ukuran[x]), replace=False)
                            for x in dok_umap])
    margin, geom, emb_u, cocok = [], [], {}, []
    from sklearn.metrics import silhouette_score
    for e in ENCODER:
        V = vektor_kueri(e, dk)
        for S in SKENARIO:
            t0 = time.time()
            E = muat_E(dirs[e], S)
            Sc = skor_semua(E, V)
            # cek sepadan dengan run BEKU: top-10 dari vektor ini vs top-10 di runs/*.trec
            top = np.argpartition(-Sc, 10, axis=1)[:, :10]
            rr = runs[f"{e}__{S}"]
            cocok.append(dict(encoder=e, skenario=S, irisan_top10=float(np.mean(
                [len(set(unit[top[i]]) & set(rr[q][:10])) / 10 for i, q in enumerate(dk["query_id"])]))))
            for i, q in enumerate(dk["query_id"]):
                s = Sc[i]; r = R[i]
                if len(r) == 0:
                    continue
                m = np.ones(len(s), bool); m[r] = False
                srel, skomp = float(s[r].max()), float(s[m].max())
                margin.append(dict(encoder=e, skenario=S, query_id=q, skor_rel=srel, skor_pesaing=skomp,
                                   margin=srel - skomp, margin_z=(srel - skomp) / float(s.std()),
                                   peringkat_rel=int((s[m] > srel).sum()) + 1))
            del Sc
            X = np.asarray(E[smp], np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True)
            A = np.asarray(E[pa], np.float32); B = np.asarray(E[pb], np.float32)
            A /= np.linalg.norm(A, axis=1, keepdims=True); B /= np.linalg.norm(B, axis=1, keepdims=True)
            intra = []
            for x in np.unique(lab):
                Y = X[lab == x]; G = Y @ Y.T; n = len(Y)
                intra.append((G.sum() - n) / (n * (n - 1)))
            inter = float(np.mean(np.sum(X[ia] * X[ib], 1)))
            geom.append(dict(encoder=e, skenario=S, anisotropi=float(np.mean(np.sum(A * B, 1))),
                             kos_intra_dok=float(np.mean(intra)), kos_antar_dok=inter,
                             pemisahan=float(np.mean(intra)) - inter,
                             silhouette_dok=float(silhouette_score(X, lab, metric="cosine"))))
            if e in ENC_UMAP and S in ("S1", "S5"):
                Z = np.asarray(E[smp_u], np.float32); emb_u[(e, S)] = Z / np.linalg.norm(Z, axis=1, keepdims=True)
            del E
            log(f"  {e} {S}: {time.time() - t0:.0f} dtk")
    C = pd.DataFrame(cocok)
    C.to_csv(P("tabel", "cek_kueri_emb_vs_run_beku.csv"), index=False, encoding="utf-8-sig")
    catat("", "CEK VEKTOR KUERI vs RUN BEKU (irisan top-10; ~1,00 = vektor kueri sama dengan yang dipakai TAHAP 6;"
          " sedikit < 1 wajar karena fp32 vs fp16 pada skor hampir seri):",
          C.pivot(index="encoder", columns="skenario", values="irisan_top10").round(3).to_string())
    if C["irisan_top10"].min() < 0.9:
        catat("  PERINGATAN: irisan < 0,90 — vektor kueri kemungkinan BUKAN yang dipakai run beku; periksa sumbernya.")
    M = pd.DataFrame(margin); G = pd.DataFrame(geom)
    M.to_csv(P("tabel", "margin_per_kueri.csv"), index=False, encoding="utf-8-sig")
    G.to_csv(P("tabel", "tabel10_geometri.csv"), index=False, encoding="utf-8-sig")
    rm = M.groupby(["encoder", "skenario"]).agg(margin_z_median=("margin_z", "median"),
                                                rel_di_peringkat1=("peringkat_rel", lambda x: (x == 1).mean()),
                                                peringkat_rel_median=("peringkat_rel", "median")).reset_index()
    rm.to_csv(P("tabel", "margin_ringkas.csv"), index=False, encoding="utf-8-sig")
    catat("", "MARGIN skor unit relevan terbaik vs pesaing terkuat (fp32, diagnostik):",
          rm.round(3).to_string(index=False),
          "", "TABEL 10 — GEOMETRI (sampel tetap: " f"{len(dk_geom)} dokumen x <= {MAKS_UNIT_GEOM} unit; "
          f"anisotropi = rerata kosinus {N_PASANGAN} pasangan unit acak):", G.round(3).to_string(index=False))
    # ---- Gambar 5: (a) margin-z, (b) porsi top-10 dokumen topik ----
    fig, axs = plt.subplots(1, 2, figsize=(LEBAR, 68 * MM), gridspec_kw=dict(width_ratios=[1.3, 1], wspace=0.28))
    ax = axs[0]; label_panel(ax, "a")
    data, pos, warna = [], [], []
    for i, e in enumerate(ENCODER):
        for j, S in enumerate(("S1", "S5")):
            data.append(M[(M.encoder == e) & (M.skenario == S)]["margin_z"].values); pos.append(i * 3 + j)
    bp = ax.boxplot(data, positions=pos, widths=0.8, patch_artist=True, showfliers=False,
                    medianprops=dict(color="0", lw=1.0), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6),
                    boxprops=dict(lw=0.6))
    for k, b_ in enumerate(bp["boxes"]):
        b_.set_facecolor(OI["langit"] if k % 2 == 0 else OI["merah"]); b_.set_alpha(0.85)
        b_.set_hatch("" if k % 2 == 0 else "////")
    ax.axhline(0, color="0.4", lw=0.6, ls="--")
    ax.set_xticks([i * 3 + 0.5 for i in range(len(ENCODER))])
    ax.set_xticklabels([NAMA[e] for e in ENCODER], rotation=35, ha="right")
    ax.set_ylabel(T("Margin-z (unit relevan − pesaing terkuat)"))
    from matplotlib.patches import Patch
    ax.legend([Patch(fc=OI["langit"], ec="0"), Patch(fc=OI["merah"], ec="0", hatch="////")], ["S1", "S5"], frameon=False,
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax = axs[1]; label_panel(ax, "b")
    gaya_s = {"bm25": ("0.0", "--"), "bge_m3": ("0.0", "-"), "jina_v3": ("0.0", "-")}
    for k, s in enumerate(SISTEM):
        v = runs_porsi[runs_porsi.sistem == s].set_index("skenario").reindex(SKENARIO)["porsi_top10_dok_topik"]
        _, ls = gaya_s.get(s, (None, ":"))            # kontrastif: garis penuh; BM25: putus; MLM: titik
        c = WARNA_SISTEM[s]
        ax.plot(SKENARIO, v.values, marker=PENANDA[k], ls=ls, color=c, ms=3.5,
                mfc="white" if s in ("bge_m3", "indogovbert_c2", "cahya_bert") else c, label=NAMA[s])
    ax.set_ylabel(T("Porsi top-10 dari dokumen topik")); ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    simpan(fig, "Fig5")
    # ---- Gambar 6: UMAP 2 x 2 ----
    try:
        import umap
        proyeksi = lambda Z: umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=SEED).fit_transform(Z)
        nama_p = "UMAP (n_neighbors 15, min_dist 0,1, kosinus)"
    except ImportError:
        from sklearn.manifold import TSNE
        proyeksi = lambda Z: TSNE(n_components=2, metric="cosine", init="pca", random_state=SEED,
                                  perplexity=30).fit_transform(Z)
        nama_p = "t-SNE (perplexity 30, kosinus) — umap-learn tidak terpasang"
    lab_u = doc[smp_u]
    fig, axs = plt.subplots(2, 2, figsize=(LEBAR, LEBAR * 0.86))
    for r_, e in enumerate(ENC_UMAP):
        for c_, S in enumerate(("S1", "S5")):
            ax = axs[r_, c_]; Y = proyeksi(emb_u[(e, S)])
            for k, x in enumerate(dok_umap):
                m = lab_u == x
                ax.scatter(Y[m, 0], Y[m, 1], s=5, marker=PENANDA[k % 8], fc=WARNA8[k % 8], ec="none", alpha=0.8,
                           label=f"D{k + 1}")
            sil = G[(G.encoder == e) & (G.skenario == S)]["silhouette_dok"].iloc[0]
            ax.text(0.5, 1.01, f"{NAMA[e]} · {S}", transform=ax.transAxes, ha="center", va="bottom")
            ax.text(0.98, 0.02, (f"silhouette (Table 10) {sil:.2f}" if BAHASA == "en" else f"silhouette (Tabel 10) {sil:.2f}"), transform=ax.transAxes, ha="right", fontsize=6)
            ax.set_xticks([]); ax.set_yticks([]); label_panel(ax, "abcd"[r_ * 2 + c_])
    axs[0, 1].legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0), markerscale=1.5)
    simpan(fig, "Fig6")
    Dd = D.set_index("ID")
    catat("", f"Gambar 6: {nama_p}; dokumen D1–D{len(dok_umap)}:")
    for k, x in enumerate(dok_umap):
        catat(f"  D{k + 1} = {x} | {textwrap.shorten(str(Dd['judul_korpus'].get(x, '')), 110)} | "
              f"{int(ukuran[x])} unit (sampel <= {MAKS_UNIT_UMAP})")


# ============================================================
# [8] DATA UJI SINTETIS
# ============================================================
def buat_data_uji():
    global DIR_INPUT
    base = os.path.join(DIR_KERJA, "uji_tahap8"); DIR_INPUT = base
    rng = np.random.default_rng(0)
    pv = os.path.join(base, "parquet_v5"); os.makedirs(pv, exist_ok=True)
    pem = ["KEMENTERIAN KEUANGAN", "KEMENTERIAN PERHUBUNGAN", "KEMENTERIAN AGAMA", "KEMENTERIAN PENDIDIKAN DAN KEBUDAYAAN",
           "KEMENTERIAN KESEHATAN", "KEMENTERIAN PERTANIAN", "KEMENTERIAN SOSIAL", "KEMENTERIAN PERDAGANGAN",
           "KEMENTERIAN DALAM NEGERI", "KEMENTERIAN PERINDUSTRIAN"]
    docs, rows = [], []
    for d in range(40):
        ID = 30000 + d; n = int(rng.integers(20, 150)); kd = int(rng.integers(1, 5))
        docs.append(dict(ID=ID, judul_korpus=f"Peraturan Menteri Contoh Nomor {d} Tahun 20{17 + d % 9} tentang Hal {d}",
                         pemrakarsa=pem[d % 10], Tahun=2017 + d % 9, kedalaman=kd))
        for i in range(n):
            p = i // 2 + 1
            rows.append(dict(unit_id=f"{ID}_P{p}_A{i % 2 + 1}", parent_id=f"{ID}_P{p}", ID_Dokumen=ID,
                             tag=f"Pasal {p} ayat ({i % 2 + 1})", buku="", bab="BAB II Persyaratan" if kd > 1 else "",
                             bagian="Bagian Kesatu Umum" if kd > 2 else "", paragraf="Paragraf 1" if kd > 3 else "",
                             text_s1=f"teks unit {i} dokumen {d} tentang syarat dan tata cara permohonan izin"))
    rows[5]["unit_id"] = UNIT_CONTOH
    K = pd.DataFrame(rows); K.to_parquet(os.path.join(pv, "korpus.parquet")); pd.DataFrame(docs).to_parquet(
        os.path.join(pv, "dokumen.parquet"))
    unit = K.unit_id.tolist()
    t7 = os.path.join(base, "hasil_tahap7"); os.makedirs(os.path.join(t7, "qrels"), exist_ok=True)
    os.makedirs(os.path.join(t7, "eval"), exist_ok=True)
    nq = 30; qids = [f"H{i:04d}" for i in range(nq)]
    qdoc = [30000 + (i // 2) % 40 for i in range(nq)]
    dk = pd.DataFrame(dict(query_id=qids, topic_id=[f"T{(i // 2):03d}" for i in range(nq)], ID_Dokumen=qdoc,
                           strata=["dalam" if (i // 2) % 3 else "dangkal" for i in range(nq)],
                           query=[f"bagaimana cara mengurus izin nomor {i}?" for i in range(nq)],
                           overlap_judul=rng.random(nq), putaran=1, menggantikan=""))
    dk.to_csv(os.path.join(t7, "qrels", "daftar_kueri_final.csv"), index=False, encoding="utf-8-sig")
    qr = []
    for q, d in zip(qids, qdoc):
        u = K[K.ID_Dokumen == d].unit_id.tolist()
        for x in rng.choice(u, size=8, replace=False):
            qr.append(f"{q} 0 {x} {int(rng.choice([0, 1, 2], p=[0.6, 0.35, 0.05]))}")
        qr.append(f"{q} 0 {u[0]} 1")
    open(os.path.join(t7, "qrels", "qrels_unit.txt"), "w").write("\n".join(qr) + "\n")
    pool = os.path.join(base, "hasil_pool_v2"); os.makedirs(os.path.join(pool, "runs"), exist_ok=True)
    os.makedirs(os.path.join(pool, "kueri_emb"), exist_ok=True)
    json.dump({"hash_prompt": "uji"}, open(os.path.join(pool, "meta_pool.json"), "w"))
    mk = []
    for s in SISTEM:
        for j, S in enumerate(SKENARIO):
            with open(os.path.join(pool, "runs", f"{s}__{S}.trec"), "w") as f:
                for q, d in zip(qids, qdoc):
                    own = K[K.ID_Dokumen == d].unit_id.tolist()
                    lst = list(dict.fromkeys(list(rng.choice(own, size=min(j * 2, len(own)), replace=False)) +
                                             list(rng.choice(unit, size=100, replace=False))))[:100]
                    for k, u in enumerate(lst, 1):
                        f.write(f"{q} Q0 {u} {k} {1 - k / 200:.6f} {s}__{S}\n")
            for q in qids:
                b = rng.random() * 0.5 + 0.08 * j
                mk.append(dict(run=f"{s}__{S}", sistem=s, skenario=S, query_id=q, tingkat="unit",
                               ndcg10=min(1, b), ndcg10_kondensasi=min(1, b), mrr10=0, ap100=0, recall100=0, judged10=1))
    pd.DataFrame(mk).to_csv(os.path.join(t7, "eval", "metrik_per_kueri.csv"), index=False, encoding="utf-8-sig")
    t5 = os.path.join(base, "emb")
    for e in ENCODER:
        d = os.path.join(t5, e); os.makedirs(d, exist_ok=True)
        dim = 24
        base_v = rng.standard_normal((len(unit), dim)).astype(np.float32)
        docv = {x: rng.standard_normal(dim) for x in K.ID_Dokumen.unique()}
        for j, S in enumerate(SKENARIO):
            E = base_v + j * 0.4 * np.stack([docv[x] for x in K.ID_Dokumen])
            E /= np.linalg.norm(E, axis=1, keepdims=True); np.save(os.path.join(d, f"{S}.npy"), E.astype(np.float16))
        json.dump(dict(encoder=e, dim=dim), open(os.path.join(d, "meta.json"), "w"))
        open(os.path.join(d, "unit_id.txt"), "w").write("\n".join(unit))
        V = rng.standard_normal((nq + 5, dim)).astype(np.float32); V /= np.linalg.norm(V, axis=1, keepdims=True)
        np.save(os.path.join(pool, "kueri_emb", f"{e}.npy"), V)
        json.dump(dict(query_id=qids + [f"C{i}" for i in range(5)]),
                  open(os.path.join(pool, "kueri_emb", f"{e}.json"), "w"))
    log(f"data uji sintetis dibuat di {base}")


# ============================================================
# UTAMA
# ============================================================
def jalankan(mode):
    global N_BOOT, N_PERM
    os.makedirs(P("tabel"), exist_ok=True)
    catat(f"TAHAP 8 — VISUALISASI & ANALISIS | MODE {mode} | {WAKTU} | Python {platform.python_version()}, "
          f"pandas {pd.__version__}, numpy {np.__version__}")
    kol = ["unit_id", "ID_Dokumen", "tag", "buku", "bab", "bagian", "paragraf", "text_s1"]
    K = muat_korpus(kol); D = muat_dokumen(); dk, qr, mk = muat_tahap7(); runs, _ = muat_runs()
    if mode in ("HASIL", "SEMUA"):
        gambar1(K, D); gambar2(K, D); gambar3(mk, dk)
        shapley(mk); shapley(mk, met="ndcg10_kondensasi"); interaksi(mk, dk)
        studi_kasus(runs, mk, dk, qr, K, D)
    porsi, porsi_rel = porsi_topik(runs, dk, K, qr)
    if mode in ("EMBEDDING", "SEMUA"):
        mode_embedding(K, D, dk, qr, porsi, runs)
    open(P("ringkasan_tahap8.txt"), "w", encoding="utf-8").write("\n".join(RINGKAS) + "\n")
    log(f"SELESAI -> {OUT} (unduh folder gambar/, tabel/, ringkasan_tahap8.txt)")


if __name__ == "__main__":
    if MODE == "UJI":
        buat_data_uji(); OUT = os.path.join(DIR_KERJA, "hasil_tahap8_uji"); N_BOOT = N_PERM = 300
        jalankan("SEMUA")
    elif MODE in ("HASIL", "EMBEDDING", "SEMUA"):
        jalankan(MODE)
    else:
        sys.exit(f"MODE tidak dikenal: {MODE}")
