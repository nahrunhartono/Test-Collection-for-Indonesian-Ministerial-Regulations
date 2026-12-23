# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------------------------------
# English summary (comments, settings and messages below are in Indonesian; see GLOSSARY.md)
# Purpose: build the retrieval units (paragraph level; long units split at item or sentence boundaries,
#   identical in all scenarios) and the five scenario texts S1-S5; flag special units; validate (V1-V3 must be 0).
# Modes: none. Needs internet for the six encoders' tokenizers (no GPU).
# Input: audit_tahap4/lolos/*.csv, audit_tahap4/hasil_audit.csv.
# Output: knowledge_corpus_v5/korpus/<ID>.csv, dokumen_korpus.csv, ringkasan_langkah2.txt.
# ----------------------------------------------------------------------------------------------------
"""
TAHAP 2 — KNOWLEDGE CORPUS
  audit_tahap4/lolos/<ID>.csv (keluaran ekstrak_permen_v3.py, lolos audit_pemisahan.py)
  -> knowledge_corpus_v5/korpus/<ID>.csv  (1 baris = 1 unit, text_s1 … text_s5)

SATU FILE: bisa ditempel ke satu sel notebook Kaggle atau dijalankan  python3 bangun_korpus.py
Menggantikan draf bangun_unit.py.

UNIT DASAR (sama dengan audit_pemisahan.py, sehingga jumlahnya bisa dicocokkan dengan hasil_audit.csv)
  - unit = ayat; pasal tanpa ayat = 1 unit; rincian digabung ke induknya
  - pasal dikenali per BLOK (urutan kemunculan), bukan per NO_PASAL -> pasal bernomor ganda di naskah
    (34555: Pasal 1..15 lalu 1..11; 22975: Pasal 35 dua kali) tetap menjadi unit terpisah
  - unit baru setiap (blok, ayat) berubah BERURUTAN -> dua "ayat (4)" berbeda isi = 2 unit (28123 Pasal 101)
  - sel berisi teks literal "nan" diperlakukan kosong
Tambahan Langkah 2 (dicatat terpisah di laporan, tidak mengubah hitungan unit dasar):
  - L2a kalimat pengantar pasal (ISI_PASAL) yang hanya tersimpan di baris berayat -> unit "pengantar_pasal"
        (di audit teks ini tidak terhitung; tanpa aturan ini teksnya hilang dari korpus)
  - L2b nomor ayat yang sama muncul dua kali BERTURUT-TURUT dengan isi berbeda -> 2 unit (sufiks _v2)

PEMECAHAN (keputusan pecah diambil SEKALI -> unit identik di S1–S5; yang berbeda hanya awalannya)
  A1 anggaran teks inti = min(MAKS_INTI, MAKS_TOTAL − panjang awalan S5) token
  A2 pasal/ayat definisi ("yang dimaksud dengan:" + rincian) -> 1 unit per angka/huruf
  A3 unit > anggaran -> dipecah di batas rincian, kalimat induk diulang
  A3b satu rincian > anggaran -> dipecah di batas sub-rincian, kalimat induk + rincian diulang
  A4 tanpa rincian & > anggaran -> dipecah di batas kalimat
  parent_id menunjuk unit asal (untuk qrels MaxP)

LIMA SKENARIO REPRESENTASI
  S1 teks | S2 tag: teks | S3 jalur > tag: teks | S4 judul > tag: teks | S5 judul > jalur > tag: teks
  judul dokumen memuat nama kementerian; huruf diseragamkan (PUEBI, singkatan dipertahankan)

PENANDA PER UNIT
  ketentuan (peralihan/penutup), pencabutan, pasal_ganda, boilerplate (teks sama di >= AMBANG_BOILERPLATE
  dokumen), penunjuk_lampiran ("tercantum dalam Lampiran ... bagian tidak terpisahkan"), peralihan (BAB
  Ketentuan Peralihan atau "Pada saat Peraturan Menteri ini mulai berlaku"), ruang_lingkup ("Ruang lingkup
  Peraturan Menteri ini"), layak_sumber_query (bukan penutup, bukan pencabutan, bukan pasal ganda, bukan
  boilerplate, bukan penunjuk lampiran, bukan peralihan, bukan ruang lingkup,
  >= MIN_KATA_QUERY kata), melebihi_batas_s5

13 Nov 2026: masukan = ekstraksi & audit TERKUNCI (hasil_ekstrak_permen_v3_2 -> audit_tahap4; lihat
  claude/info_tahap2_ekstraksi_terkunci.md). Audit sudah mengeluarkan G10, jadi KECUALIKAN_ID kini hanya
  pengaman (ID-nya memang tidak ada di folder lolos). Syarat lolos: 1.050 dokumen, unit dasar 176.259, V1–V3 = 0
  (dicetak sebagai SYARAT di ringkasan).
P17b (12 Nov 2026): sisa OCR pada nomor dari kepala PDF dikoreksi (bersihkan_nomor) dan 'Menteri/Kementerian
  dalam Negeri' -> 'Dalam Negeri'; dicatat di kolom koreksi_judul dokumen_korpus.csv. Sejak parser P17b
  koreksi ini dikerjakan parser, jadi di sini diharapkan 0 dokumen.
P17 (11 Nov 2026): judul dokumen diambil dari kolom judul_peraturan (disusun parser dari KEPALA PDF).
  WAJIB_JUDUL_PDF = True -> skrip berhenti bila tidak ada satu pun CSV dengan judul_peraturan.

KELUARAN (FOLDER_OUT)
  korpus/<ID>.csv            knowledge corpus per dokumen
  dokumen_korpus.csv         1 baris per dokumen: metadata, konsideran (Menimbang/Mengingat), statistik, VALIDASI
  unit_melebihi_batas.csv    unit yang text_s5-nya > BATAS_ENCODER token (bahan Langkah 3)
  ringkasan_langkah2.txt     angka untuk artikel + hasil validasi

VALIDASI (lihat ringkasan; harus 0 sebelum lanjut ke Langkah 3)
  V1 unit dasar != n_unit di hasil_audit.csv
  V2 kata di CSV parser yang tidak ada di teks unit (isi hilang di Langkah 2)
  V3 unit_id ganda
"""
import glob, hashlib, os, re, sys
from collections import Counter, defaultdict
from functools import lru_cache

import pandas as pd

# ==========================================
# KONFIGURASI
# ==========================================
# 13 Nov 2026: masukan = audit_tahap4. None = dicari otomatis di /kaggle/input (atau folder kerja):
#   FOLDER_LOLOS -> folder 'lolos' di dalam folder 'audit_tahap4'; FILE_AUDIT -> audit_tahap4/hasil_audit.csv
FOLDER_LOLOS = None
FILE_AUDIT = None
NAMA_FOLDER_AUDIT = 'audit_tahap4'
FOLDER_OUT = '/kaggle/working/knowledge_corpus_v5' if os.path.isdir('/kaggle/working') else 'knowledge_corpus_v5'
WAJIB_JUDUL_PDF = True         # P17: berhenti bila CSV masukan belum memuat kolom judul_peraturan
FILE_DAFTAR_ID = None          # None = semua CSV di FOLDER_LOLOS; uji cepat: [34555, 22975, 28123]

# Syarat run (info_tahap2_ekstraksi_terkunci.md). None = tidak dicek.
HARAPAN_DOKUMEN = 1_050
HARAPAN_UNIT_DASAR = 176_259

# Dokumen yang lolos audit tetapi DIKELUARKAN dari knowledge corpus (keputusan peneliti, 6 Nov 2026).
# Sejak audit_tahap4, G10 sudah dikeluarkan oleh audit -> daftar ini hanya pengaman.
KECUALIKAN_ID = {
    21846: 'G10 bukan Peraturan Menteri: Peraturan Lembaga Administrasi Negara',
    22592: 'G10 bukan Peraturan Menteri: Peraturan Badan Nasional Penempatan dan Perlindungan TKI',
    23118: 'G10 bukan Peraturan Menteri: Peraturan Badan Riset dan Inovasi Nasional',
    32708: 'G10 bukan Peraturan Menteri: Peraturan Lembaga Ilmu Pengetahuan Indonesia',
}

# Tokenizer acuan untuk keputusan pemecahan (A1). Panjang sebuah teks = MAKSIMUM jumlah token di antara
# semua tokenizer di daftar ini, sehingga unit identik untuk semua encoder DAN tidak ada encoder yang
# memotong unit (> 512). Isi daftar = semua encoder yang akan diuji di artikel.
TOKENIZER_ACUAN = [
    'just-108/IndoGovBERT-SC-C2',          # model utama: IndoGovBERT dilatih dari nol pada korpus C2 (regulasi)
    'just-108/IndoGovBERT-SC-C1',          # versi terbaik di artikel BDCC (korpus C1 = surat internal)
    'cahya/bert-base-indonesian-522M',     # pembanding umum Indonesia (Wirawan's, baseline BDCC)
    'bert-base-multilingual-uncased',      # pembanding multilingual (baseline BDCC)
    'BAAI/bge-m3',                         # keluarga BGE (AT-RAFT), versi multilingual; tokenizer XLM-R
    'jinaai/jina-embeddings-v3',           # keluarga jina (AT-RAFT), versi multilingual
    # bert-base-uncased & roberta-base (inisialisasi Caseformer, Inggris) DIKELUARKAN (run 5 Nov 2026):
    # 2,8–2,9 token/kata vs 1,24 IndoGovBERT, menjadi penentu anggaran pada 100% unit -> unit dipecah
    # terlalu kecil untuk semua model Indonesia/multilingual.
]
WAJIB_TOKENIZER = True        # False = boleh memakai perkiraan kata × 1,4 (hanya untuk uji)

MAKS_INTI, MAKS_TOTAL = 350, 500
BATAS_ENCODER = 510            # 512 − [CLS] − [SEP]
AMBANG_BOILERPLATE = 5
MIN_KATA_QUERY = 15
MAKS_KATA_PENUNJUK = 45   # Temuan 1: batas panjang unit penunjuk lampiran
NORMALKAN_JUDUL_BAB = True     # "BAB IV KETENTUAN PENUTUP" -> "BAB IV Ketentuan Penutup" (tidak mengubah isi norma)

# ==========================================
# TOKENIZER
# ==========================================
_TOK = {}                      # nama -> tokenizer


def siapkan_tokenizer():
    daftar = [TOKENIZER_ACUAN] if isinstance(TOKENIZER_ACUAN, str) else list(TOKENIZER_ACUAN or [])
    if not daftar:
        if WAJIB_TOKENIZER:
            raise SystemExit('TOKENIZER_ACUAN kosong padahal WAJIB_TOKENIZER = True')
        return 'perkiraan kata x 1,4'
    from transformers import AutoTokenizer
    gagal = []
    for nama in daftar:
        try:
            tk = AutoTokenizer.from_pretrained(nama, trust_remote_code=False)
        except Exception as e:
            gagal.append(f'{nama}: {str(e)[:120]}')
            continue
        tk.model_max_length = 10 ** 9          # tanpa peringatan "sequence length > 512"
        _TOK[nama] = tk
    if gagal:
        pesan = 'Tokenizer gagal dimuat (Kaggle: Settings -> Internet ON):\n  ' + '\n  '.join(gagal)
        if WAJIB_TOKENIZER:
            raise SystemExit(pesan)
        print('[PERINGATAN] ' + pesan)
    return ', '.join(_TOK) if _TOK else 'perkiraan kata x 1,4'


@lru_cache(maxsize=1_000_000)
def n_token(t):
    """Jumlah token TERBESAR di antara semua tokenizer acuan (tanpa [CLS]/[SEP])."""
    if _TOK:
        return max(len(tk.encode(t, add_special_tokens=False)) for tk in _TOK.values())
    return int(round(len(t.split()) * 1.4))


def n_token_per_tokenizer(teks):
    """{nama: [jumlah token per teks]} untuk semua tokenizer acuan."""
    out = {}
    for nama, tk in _TOK.items():
        v = []
        for i in range(0, len(teks), 2048):
            v += [len(x) for x in tk(teks[i:i + 2048], add_special_tokens=False)['input_ids']]
        out[nama] = v
    return out


def n_token_banyak(teks):
    if not _TOK:
        return [n_token(t) for t in teks]
    per = n_token_per_tokenizer(teks)
    return [max(x) for x in zip(*per.values())]


# ==========================================
# PEMBACAAN CSV PARSER
# ==========================================
KOSONG = {'', 'nan', 'none', 'nat'}
KOL_RP = [f'RINCIAN_PASAL_LEVEL_{i}' for i in range(1, 5)]
KOL_RA = [f'RINCIAN_AYAT_LEVEL_{i}' for i in range(1, 5)]
KOL_ISI = ['ISI_PASAL'] + KOL_RP + ['ISI_AYAT'] + KOL_RA


def bersih(v):
    s = '' if v is None else str(v).strip()
    return '' if s.lower() in KOSONG else s


def baca_csv(path):
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    d.columns = [c.replace('﻿', '').strip() for c in d.columns]
    d = d.apply(lambda c: c.map(bersih))
    for c in ['BUKU', 'BAB', 'BAGIAN', 'PARAGRAF', 'NO_PASAL', 'NO_AYAT'] + KOL_ISI:
        if c not in d:
            d[c] = ''
    return d


def rapi(t):
    """Spasi tunggal, nomor halaman '- 5 -' dibuang, kata terpotong baris 'perundang- undangan' disambung."""
    t = re.sub(r'\s+', ' ', t or '')
    t = re.sub(r'(^|\s)-\s*\d{1,3}\s*-(?=\s|$)', ' ', t)
    t = re.sub(r'(\w)- (\w)', r'\1-\2', t)
    return re.sub(r'\s+', ' ', t).strip()


def blok_pasal(d):
    """IDENTIK dengan audit_pemisahan.py. Nomor urut kemunculan pasal per baris CSV. Blok baru bila:
      a. NO_PASAL berubah dari baris sebelumnya;
      b. NO_PASAL sama tetapi pasal "mulai lagi": dari baris berayat ke baris tanpa ayat yang punya ISI_PASAL
         sendiri, atau ISI_PASAL berganti ke kalimat lain (bukan perpanjangan kalimat sebelumnya).
      Nomor ayat yang turun TIDAK dipakai (kesalahan penomoran ayat di naskah, bukan pasal baru)."""
    blok, b = [], 0
    prev = None
    for r in d[['NO_PASAL', 'NO_AYAT', 'ISI_PASAL']].itertuples(index=False):
        baru = prev is None or r.NO_PASAL != prev.NO_PASAL
        if not baru:
            ay, pay = r.NO_AYAT, prev.NO_AYAT
            if not ay and pay and r.ISI_PASAL:
                baru = True
            elif r.ISI_PASAL and prev.ISI_PASAL and not (r.ISI_PASAL.startswith(prev.ISI_PASAL)
                                                       or prev.ISI_PASAL.startswith(r.ISI_PASAL)):
                baru = True
        b += baru
        blok.append(b)
        prev = r
    return blok


def terpanjang(vals):
    vals = [v for v in vals if v]
    return max(vals, key=len) if vals else ''


def perpanjangan(a, b):
    return a.startswith(b) or b.startswith(a)


def rincian(g, kol):
    """Rincian satu unit sebagai daftar item {'top', 'subs'}. Nilai dihitung dengan DETEKSI PERUBAHAN
    berurutan (bukan buang-duplikat): sub-rincian kembar di bawah induk berbeda tetap terhitung
    (pelajaran koreksi G4 pada ID 35988)."""
    flat, prev = [], [''] * len(kol)
    for vals in g[kol].itertuples(index=False):
        ganti = False
        for i, v in enumerate(vals):
            if ganti or v != prev[i]:
                ganti = True
                if v:
                    flat.append((i + 1, rapi(v)))
        prev = list(vals)
    if not flat:
        return []
    top = min(lv for lv, _ in flat)
    items = []
    for lv, v in flat:
        if lv == top or not items:
            items.append({'top': v, 'subs': []})
        elif lv == top + 1 or not items[-1]['subs']:
            items[-1]['subs'].append(v)
        else:
            items[-1]['subs'][-1] += ' ' + v          # level lebih dalam menempel ke sub sebelumnya
    return items


def teks_sumber(d):
    """Semua teks isi CSV (deteksi perubahan berurutan, sama dengan G4 parser) untuk validasi V2."""
    hier = ['_blok', 'NO_PASAL', 'ISI_PASAL'] + KOL_RP + ['NO_AYAT', 'ISI_AYAT'] + KOL_RA
    out, prev = [], {}
    for r in d[hier].itertuples(index=False):
        ganti = False
        for c, v in zip(hier, r):
            v = str(v)
            if ganti or v != prev.get(c, ''):
                ganti = True
                if v and c in KOL_ISI:
                    out.append(RE_MARK.sub(' ', rapi(v), count=1))   # penanda "a." / "1." -> tag, bukan isi
            prev[c] = v
    return out


def token_kata(t):
    # penanda rincian di mana pun; (?=\s|$) agar kata pendek di AKHIR sel ("...yang sah.", "...TNI.") diperlakukan
    # sama di sumber dan korpus (sebelumnya: 142 'kata hilang' palsu di 91 dokumen)
    t = re.sub(r'(^|\s)([a-z]{1,3}|\d{1,3})[.)](?=\s|$)', ' ', t.lower())
    return re.findall(r'[a-z0-9]+', re.sub(r'\(\s*\d{1,3}\s*\)', ' ', t))


# ==========================================
# PENANDA, TAG, PEMECAHAN
# ==========================================
RE_DEF = re.compile(r'yang\s+dimaksud\s+dengan\b[^.]*:\s*$', re.I)
RE_CABUT = re.compile(r'dicabut\s+dan\s+dinyatakan\s+tidak\s+berlaku', re.I)
RE_BERLAKU = re.compile(r'mulai\s+berlaku\s+pada\s+tanggal\s+di\s*undangkan', re.I)
# Temuan 1: unit yang tetap diindeks tetapi lemah sebagai bahan query (tidak memuat norma yang bisa ditanyakan)
RE_PENUNJUK_LAMPIRAN = re.compile(r'tercantum\s+dalam\s+Lampiran\b.{0,200}?bagian\s+(?:yang\s+)?tidak\s+terpisahkan', re.I | re.S)
RE_PERALIHAN = re.compile(r'^\W*Pada\s+saat\s+Peraturan\s+(?:Menteri\s+|Lembaga\s+|Badan\s+)?ini\s+mulai\s+berlaku', re.I)
RE_RUANG_LINGKUP = re.compile(r'Ruang\s+lingkup\s+Peraturan\s+(?:Menteri\s+|Lembaga\s+|Badan\s+)?ini\b', re.I)
RE_UBAH = re.compile(r'diubah\s+sehingga\s+berbunyi|diubah\s+sebagai\s+berikut|disisipkan\s+\S+\s*(\(\w+\)\s*)?'
                     r'(pasal|ayat|huruf|angka|bab|bagian|paragraf)', re.I)
RE_MARK = re.compile(r'^\s*([a-z]{1,3}|\d{1,3})[.)]\s')


def marker(t):
    m = RE_MARK.match(t or '')
    return m.group(1) if m else None


def jenis(k):
    return 'angka' if (k or '').isdigit() else 'huruf'


def rentang(a, b):
    if not a:
        return ''
    return f'{jenis(a)} {a}' if a == b or not b else f'{jenis(a)} {a}–{b}'


def full(it):
    return ' '.join([it['top']] + it['subs'])


def split_kalimat(t, budget):
    s = re.split(r'(?<=[.;:])\s+(?=[A-Z(a-z])', t)
    parts, cur = [], ''
    for x in s:
        if cur and n_token(cur + ' ' + x) > budget:
            parts.append(cur)
            cur = x
        else:
            cur = (cur + ' ' + x).strip()
    if cur:
        parts.append(cur)
    # kalimat tunggal yang tetap > anggaran: potong per kata (jarang; dicatat lewat aturan_pecah)
    hasil = []
    for p in parts:
        if n_token(p) <= budget:
            hasil.append(p)
            continue
        w, cur = p.split(), []
        for x in w:
            if cur and n_token(' '.join(cur + [x])) > budget:
                hasil.append(' '.join(cur))
                cur = []
            cur.append(x)
        if cur:
            hasil.append(' '.join(cur))
    return hasil


def segmen(head, items, budget):
    """A3 / A3b. Kembalikan daftar (label_tag, teks, aturan) yang masing-masing <= anggaran."""
    out, buf = [], []

    def flush():
        if buf:
            out.append((rentang(marker(buf[0]['top']), marker(buf[-1]['top'])),
                        ' '.join([head] + [full(x) for x in buf]).strip(), 'A3'))
            buf.clear()

    for it in items:
        if n_token(f"{head} {full(it)}".strip()) > budget:          # A3b: satu rincian terlalu panjang
            flush()
            k = marker(it['top'])
            induk = f"{head} {it['top']}".strip()
            if it['subs'] and n_token(induk) < budget * 0.8:
                cur = []

                def emit(cur):
                    lab = f"{rentang(k, k)} {rentang(marker(cur[0]), marker(cur[-1]))}".strip()
                    txt = ' '.join([induk] + cur)
                    if n_token(txt) <= budget:
                        out.append((lab, txt, 'A3b'))
                    else:
                        sisa = max(budget - n_token(induk), 32)
                        for p in split_kalimat(' '.join(cur), sisa):
                            out.append((lab, f'{induk} {p}', 'A3b+A4'))

                for s_ in it['subs']:
                    if cur and n_token(' '.join([induk] + cur + [s_])) > budget:
                        emit(cur)
                        cur = []
                    cur.append(s_)
                if cur:
                    emit(cur)
            else:
                for p in split_kalimat(f"{head} {full(it)}".strip(), budget):
                    out.append((rentang(k, k), p, 'A3+A4'))
            continue
        if buf and n_token(' '.join([head] + [full(x) for x in buf + [it]])) > budget:
            flush()
        buf.append(it)
    flush()
    return out


# ==========================================
# JUDUL DOKUMEN & JALUR
# ==========================================
KATA_TUGAS = {'dan', 'atau', 'di', 'ke', 'dari', 'untuk', 'pada', 'yang', 'dengan', 'dalam', 'terhadap',
              'tentang', 'oleh', 'bagi', 'serta', 'sebagai', 'atas', 'antara', 'melalui', 'kepada', 'per'}
SINGKATAN = {'SNI', 'APEC', 'BOS', 'ASN', 'UPT', 'BUMN', 'BUMD', 'PNBP', 'APBN', 'APBD', 'TNI', 'POLRI', 'NKRI',
             'RI', 'UIN', 'IAIN', 'STAIN', 'PTN', 'PTKIN', 'BLU', 'SDM', 'TIK', 'K3', 'UMKM', 'OSS', 'NIB', 'KEK',
             'LPG', 'BBM', 'DAK', 'PPN', 'PPH', 'PPNBM', 'COVID-19', 'II', 'III', 'IV', 'VI', 'VII', 'VIII', 'IX',
             'XI', 'XII', 'PNS', 'PPPK', 'KUR', 'LKPP', 'BPJS', 'SPBU', 'SMK', 'SMA', 'SMP', 'SD', 'PAUD', 'TK',
             'RPJMN', 'RKP', 'DIPA', 'SPM', 'SP2D', 'NPWP', 'NIK', 'KTP', 'HAM', 'KUHP', 'PMK', 'ESDM', 'DPR',
             'DPD', 'MPR', 'BPK', 'KPK', 'OJK', 'BI', 'LPS', 'BKN', 'BPS', 'BNPB', 'BSSN', 'PLN', 'IUP', 'IUPK',
             'AMDAL', 'UKL-UPL', 'SPPL', 'B3', 'TKDN', 'P3DN', 'SKPD', 'OPD', 'ULP', 'UKPBJ', 'PBJ', 'JDIH', 'SAKTI', 'RSUP', 'RSUD', 'UIN', 'IAIN', 'IAKN', 'ATI'}


def _kapital(x):
    """'(COMPREHENSIVE' -> '(Comprehensive' (huruf pertama yang berupa huruf, bukan karakter pertama)."""
    m = re.search(r'[A-Za-z]', x)
    return x if not m else x[:m.start()] + x[m.start()].upper() + x[m.start() + 1:].lower()


def huruf_judul(t, singkatan_dok=frozenset()):
    """singkatan_dok: kata berhuruf kapital yang juga tertulis kapital di batang tubuh dokumen
    (mis. 'STIA', 'LAN' pada ID 21846) -> dipertahankan walau tidak ada di SINGKATAN."""
    t = re.sub(r'\s+', ' ', t or '').strip()
    if not t:
        return t
    # judul dianggap 'kapital semua' bila >= 80% kata berhurufnya kapital ("... PUSAT Dr. RIVAI ABDULLAH", 31497)
    berhuruf = [w for w in t.split() if re.search(r'[A-Za-z]', w)]
    caps = bool(berhuruf) and sum(w.isupper() for w in berhuruf) >= 0.8 * len(berhuruf)
    out = []
    for i, w in enumerate(t.split()):
        inti = re.sub(r'[^\w-]', '', w)
        if inti.upper() in SINGKATAN or (caps and inti in singkatan_dok):
            out.append(w.upper() if caps else w)
            continue
        if caps and w.isupper():
            w = '-'.join(_kapital(x) for x in w.split('-'))
            w = '/'.join(_kapital(x) for x in w.split('/')) if '/' in w else w
        if i > 0 and inti.lower() in KATA_TUGAS:
            w = w.lower()
        elif '/' in w:                                   # "Dan/Atau" -> "dan/atau", "Barang/Jasa" tetap
            w = '/'.join(x.lower() if re.sub(r'[^\w]', '', x).lower() in KATA_TUGAS else x for x in w.split('/'))
        out.append(w)
    return ' '.join(out)


def singkatan_dokumen(d):
    """Singkatan dokumen ini: kata 2–6 karakter yang ditulis KAPITAL di isi norma dan TIDAK PERNAH muncul
    dalam huruf kecil/kapital awal di isi norma. Contoh: 'STIA', 'LAN' (21846) lolos; 'ISLAM', 'NEGERI',
    'BANTEN' tidak, karena isi norma juga menulis 'Islam', 'negeri', 'Banten' (statuta menulis nama lembaga
    dengan huruf kapital semua)."""
    teks = ' '.join(dict.fromkeys(v for c in KOL_ISI for v in d[c] if v))
    kata = re.findall(r'\b[A-Za-z][A-Za-z0-9]*\b', teks)
    bentuk_biasa = {w.lower() for w in kata if not w.isupper()}
    kata_tugas_kapital = {k.upper() for k in KATA_TUGAS}
    return frozenset(w for w in kata if w.isupper() and 2 <= len(w) <= 6 and w not in kata_tugas_kapital
                     and w.lower() not in bentuk_biasa)


def bersihkan_nomor(nomor, tahun=''):
    """P17b (12 Nov 2026): sisa OCR pada nomor yang dibaca dari kepala PDF (18 dokumen di run 11 Nov):
    '8 TAHUN 2023.' / 'PM 76 TAHUN 2021PM 17' / '38TAHUN 2020' -> potong di 'TAHUN' (tahun diambil dari sana);
    '201/PMK.07/202219' -> '201/PMK.07/2022'; '…', '`' dibuang; dua kode nomor berturut-turut -> yang pertama.
    Return (nomor, tahun)."""
    s = re.sub(r'[…`´’]+', '', str(nomor or '')).strip()
    m = re.search(r'\s*TAHUN\W*(\d{4})?', s)
    if m:
        tahun = m.group(1) or tahun
        s = s[:m.start()]
    m = re.match(r'^(\S+/\d{4})\d+$', s)
    if m:
        s = m.group(1)
    p = s.split()
    if len(p) >= 2 and all('/' in x for x in p[:2]):
        s = p[0]
    return re.sub(r'[\s.,;:]+$', '', s).strip(), str(tahun or '').strip()


RE_DALAM_NEGERI = re.compile(r'\b(Menteri|Kementerian)\s+dalam\s+Negeri\b')   # nama resmi: 'Dalam Negeri'


def koreksi_judul_p17(judul, nomor, tahun):
    """Terapkan bersihkan_nomor ke judul_peraturan (hanya bila nomor memang berubah) + 'Dalam Negeri'.
    Return (judul, daftar_koreksi)."""
    kor = []
    j = RE_DALAM_NEGERI.sub(lambda m: f'{m.group(1)} Dalam Negeri', judul)
    if j != judul:
        kor.append('Dalam Negeri')
    n2, t2 = bersihkan_nomor(nomor, tahun)
    mm = re.match(r'^(.*?) Nomor (.*?) tentang (.*)$', j, re.S)
    if mm and n2 and n2 != str(nomor or '').strip():
        nt = f'Nomor {n2}' + ('' if (not t2 or re.search(r'/\d{4}$', n2)) else f' Tahun {t2}')
        j = f'{mm.group(1)} {nt} tentang {mm.group(3)}'
        kor.append(f'nomor "{nomor}" -> "{n2}"' + (f' tahun {t2}' if t2 != str(tahun or '') else ''))
    return j, kor


def judul_dok(m, singkatan_dok=frozenset()):
    # P17: parser sudah menyusun judul lengkap dari KEPALA PDF (nomor, bentuk, tentang tervalidasi).
    if m.get('judul_peraturan', ''):
        jab = m.get('jabatan_penetap', '') or m.get('Pemrakarsa', '')
        J, kor = koreksi_judul_p17(rapi(m['judul_peraturan']), m.get('Nomor', ''), m.get('Tahun', ''))
        m['_koreksi_judul'] = '; '.join(kor)
        jabatan = RE_DALAM_NEGERI.sub(lambda x: f'{x.group(1)} Dalam Negeri',
                                      huruf_judul(jab.split('/')[0].strip().upper(), singkatan_dok))
        return J, jabatan
    # CSV lama (sebelum P17): susun dari metadata
    pem = re.sub(r'\s+', ' ', m.get('Pemrakarsa', '')).strip().split('/')[0].strip()
    if re.match(r'KEMENTERIAN\b', pem, re.I):
        jabatan = 'Menteri ' + huruf_judul(re.sub(r'^KEMENTERIAN\s+', '', pem, flags=re.I).upper())
    else:
        jabatan = huruf_judul(pem.upper())
    nomor, tahun = m.get('Nomor', ''), m.get('Tahun', '')
    nt = f'Nomor {nomor}' + ('' if (tahun and tahun in nomor) or not tahun else f' Tahun {tahun}')
    tentang = m.get('Tentang', '') or m.get('judul_dokumen', '')
    return rapi(f'Peraturan {jabatan} {nt} tentang {huruf_judul(tentang, singkatan_dok)}'), jabatan


def judul_struktur(t):
    t = rapi(t)
    if not NORMALKAN_JUDUL_BAB or not t:
        return t
    m = re.match(r'^(BAB\s+[IVXLC]+|BUKU\s+\S+)\s*(.*)$', t, re.I)
    if m:
        kepala = m.group(1).upper().replace('BUKU', 'Buku') if m.group(1).upper().startswith('BUKU') \
            else m.group(1).upper()
        return rapi(f'{kepala} {huruf_judul(m.group(2))}')
    return t


def jenis_ketentuan(bab, teks):
    b = (bab or '').upper()
    if 'KETENTUAN PENUTUP' in b:
        return 'penutup'
    if 'KETENTUAN PERALIHAN' in b:
        return 'peralihan'
    if RE_BERLAKU.search(teks) or RE_CABUT.search(teks):
        return 'penutup'                                  # dokumen tanpa BAB / BAB penutup tanpa judul
    return ''


def kunci_boilerplate(t):
    w = re.sub(r'[^a-z ]+', ' ', re.sub(r'\d+', ' ', t.lower())).split()
    return hashlib.md5(' '.join(w).encode()).hexdigest() if len(w) >= 5 else None


# ==========================================
# PEMBANGUN PER DOKUMEN
# ==========================================
def unit_dasar(d):
    """Daftar unit dasar (sebelum pemecahan). Return (units, n_unit_audit, n_L2a, n_L2b)."""
    d = d[d['NO_PASAL'] != ''].reset_index(drop=True)
    d['_blok'] = blok_pasal(d)
    kunci = d['_blok'].astype(str) + '|' + d['NO_AYAT']
    d['_unit'] = (kunci != kunci.shift()).cumsum()
    blok_per_pasal = d.groupby('NO_PASAL')['_blok'].nunique()
    ganda = set(blok_per_pasal[blok_per_pasal > 1].index)

    units, n_audit, n_l2a, n_l2b = [], 0, 0, 0
    isi_pasal_terpakai = defaultdict(list)            # blok -> ISI_PASAL yang sudah menjadi unit
    for _, g in d.groupby('_unit', sort=False):
        n_audit += 1
        r0 = g.iloc[0]
        blok, ps, ay = int(r0['_blok']), r0['NO_PASAL'], r0['NO_AYAT']
        st = dict(buku=judul_struktur(r0['BUKU']), bab=judul_struktur(r0['BAB']),
                  bab_asli=rapi(r0['BAB']), bagian=rapi(r0['BAGIAN']), paragraf=rapi(r0['PARAGRAF']))
        pid = f'P{ps}' + (f'b{blok}' if ps in ganda else '')
        dasar = dict(blok=blok, no_pasal=ps, pasal_ganda=ps in ganda, **st)
        if not ay:
            head = rapi(terpanjang(g['ISI_PASAL']))
            isi_pasal_terpakai[blok].append(head)
            units.append(dict(dasar, id=pid, no_ayat='', level='pasal', head=head, items=rincian(g, KOL_RP)))
            continue
        # L2a: kalimat pengantar pasal yang tersimpan di baris berayat
        isi_ps = rapi(terpanjang(g['ISI_PASAL']))
        if isi_ps and not any(perpanjangan(isi_ps, x) for x in isi_pasal_terpakai[blok]):
            isi_pasal_terpakai[blok].append(isi_ps)
            units.append(dict(dasar, id=f'{pid}_I', no_ayat='', level='pengantar_pasal', head=isi_ps,
                              items=rincian(g, KOL_RP)))
            n_l2a += 1
        # L2b: ayat bernomor sama berturut-turut dengan isi berbeda -> segmen terpisah
        seg, cur_head = [], None
        for i, v in enumerate(g['ISI_AYAT']):
            if not seg or (v and cur_head and not perpanjangan(v, cur_head)):
                seg.append([])
                cur_head = v or cur_head
            elif v:
                cur_head = v if len(v) > len(cur_head or '') else cur_head
            seg[-1].append(i)
        for k, idx in enumerate(seg, 1):
            gs = g.iloc[idx]
            units.append(dict(dasar, id=f'{pid}_A{ay}' + (f'_v{k}' if k > 1 else ''), no_ayat=ay, level='ayat',
                              head=rapi(terpanjang(gs['ISI_AYAT'])), items=rincian(gs, KOL_RA)))
        n_l2b += len(seg) - 1
    return units, n_audit, n_l2a, n_l2b, d


def bangun_dokumen(path, doc_id):
    d = baca_csv(path)
    m = d.iloc[0].to_dict()
    J, jabatan = judul_dok(m, singkatan_dokumen(d))
    units, n_audit, n_l2a, n_l2b, d_isi = unit_dasar(d)

    rows = []
    for u in units:
        jalur = ' > '.join(x for x in [u['buku'], u['bab'], u['bagian'], u['paragraf']] if x)
        tag0 = f"Pasal {u['no_pasal']}" + (f" ayat ({u['no_ayat']})" if u['no_ayat'] else '')
        awalan = n_token(' > '.join(x for x in [J, jalur, f'{tag0} huruf aa angka 10–99:'] if x))  # A1
        anggaran = max(min(MAKS_INTI, MAKS_TOTAL - awalan), 64)
        head, items = u['head'], u['items']
        teks_utuh = ' '.join([head] + [full(x) for x in items]).strip()
        base = f"{doc_id}_{u['id']}"
        common = dict(ID_Dokumen=doc_id, unit_level=u['level'], buku=u['buku'], bab=u['bab'], bagian=u['bagian'],
                      paragraf=u['paragraf'], jalur=jalur, no_pasal=u['no_pasal'], no_ayat=u['no_ayat'],
                      blok_pasal=u['blok'], pasal_ganda=u['pasal_ganda'], bab_asli=u['bab_asli'],
                      n_token_awalan_s5=awalan, anggaran_teks=anggaran)

        def tambah(uid, tag, teks, aturan):
            rows.append(dict(common, unit_id=uid, parent_id=base, tag=tag, text=teks, aturan_pecah=aturan))

        if RE_DEF.search(head) and items:                                  # A2
            for i, it in enumerate(items, 1):
                k = marker(it['top']) or str(i)
                uid = f'{base}_N{k}'
                isi = RE_MARK.sub('', full(it), count=1)
                tg = f'{tag0} {jenis(k)} {k}'
                if n_token(f'{head} {isi}') <= anggaran:
                    tambah(uid, tg, f'{head} {isi}', 'A2')
                else:
                    for j, (lab, txt, at) in enumerate(segmen(head, [it], anggaran), 1):
                        tambah(f'{uid}_B{j}', f'{tag0} {lab}'.strip(), txt, f'A2+{at}')
        elif n_token(teks_utuh) <= anggaran:
            tambah(base, tag0, teks_utuh, 'utuh')
        elif items:                                                        # A3 / A3b
            for j, (lab, txt, at) in enumerate(segmen(head, items, anggaran), 1):
                tambah(f'{base}_B{j}', f'{tag0} {lab}'.strip(), txt, at)
        else:                                                              # A4
            for j, txt in enumerate(split_kalimat(teks_utuh, anggaran), 1):
                tambah(f'{base}_B{j}', tag0, txt, 'A4')

    U = pd.DataFrame(rows)
    U = U[U['text'].str.strip() != ''].reset_index(drop=True)
    # unit_id unik (penomoran rincian ganda di naskah, mis. dua "angka 3" dalam satu pasal definisi)
    dup = U.groupby('unit_id').cumcount()
    U.loc[dup > 0, 'unit_id'] = U.loc[dup > 0, 'unit_id'] + '_d' + (dup[dup > 0] + 1).astype(str)

    U['ketentuan'] = [jenis_ketentuan(b, t) for b, t in zip(U['bab_asli'], U['text'])]
    U['pencabutan'] = U['text'].str.contains(RE_CABUT)
    U['text_s1'] = U['text']
    U['text_s2'] = U['tag'] + ': ' + U['text']
    U['text_s3'] = [' > '.join(x for x in [j, t] if x) + ': ' + s for j, t, s in zip(U['jalur'], U['tag'], U['text'])]
    U['text_s4'] = J + ' > ' + U['tag'] + ': ' + U['text']
    U['text_s5'] = [' > '.join(x for x in [J, j, t] if x) + ': ' + s for j, t, s in zip(U['jalur'], U['tag'], U['text'])]
    U['n_kata_s1'] = U['text_s1'].str.split().str.len()

    # V2: semua kata di CSV parser harus ada di teks unit
    sumber = Counter(w for t in teks_sumber(d_isi) for w in token_kata(t))
    hasil = Counter(w for t in U['text_s1'] for w in token_kata(t))
    hilang = sumber - hasil

    info = dict(ID=doc_id, judul_korpus=J, koreksi_judul=m.get('_koreksi_judul', ''), jabatan=jabatan, Pemrakarsa=m.get('Pemrakarsa', ''),
                Nomor=m.get('Nomor', ''), Tahun=m.get('Tahun', ''), Tentang=m.get('Tentang', ''),
                Menimbang=m.get('Menimbang', ''), Mengingat=m.get('Mengingat', ''),
                tanggal_penetapan_iso=m.get('tanggal_penetapan_iso', ''),
                n_unit_dasar_l2=n_audit, n_pengantar_pasal_L2a=n_l2a, n_ayat_ganda_berurutan_L2b=n_l2b,
                n_unit_korpus=len(U), n_unit_dipecah=int(U['parent_id'].duplicated(keep=False).sum()),
                v2_kata_hilang=sum(hilang.values()), v2_contoh=' '.join(list(hilang.elements())[:15]))
    return U, info


# ==========================================
# UTAMA
# ==========================================
KOLOM = ['unit_id', 'parent_id', 'ID_Dokumen', 'unit_level', 'aturan_pecah', 'ketentuan', 'tag', 'buku', 'bab',
         'bagian', 'paragraf', 'no_pasal', 'no_ayat', 'blok_pasal',
         'text_s1', 'text_s2', 'text_s3', 'text_s4', 'text_s5',
         'n_token_awalan_s5', 'anggaran_teks', 'n_token_s1', 'n_token_s2', 'n_token_s3', 'n_token_s4', 'n_token_s5',
         'melebihi_batas_s5', 'n_kata_s1', 'pasal_ganda', 'pencabutan', 'boilerplate', 'penunjuk_lampiran',
         'peralihan', 'ruang_lingkup', 'layak_sumber_query']


def cari_masukan():
    """13 Nov 2026: cari <NAMA_FOLDER_AUDIT>/lolos (berisi CSV) dan <NAMA_FOLDER_AUDIT>/hasil_audit.csv.
    Keduanya boleh berada di dataset Kaggle yang sama atau berbeda."""
    global FOLDER_LOLOS, FILE_AUDIT
    akar = '/kaggle/input' if os.path.isdir('/kaggle/input') else '.'
    if not FOLDER_LOLOS:
        kand = [p for p in sorted(glob.glob(os.path.join(akar, '**', 'lolos'), recursive=True))
                if os.path.isdir(p) and glob.glob(os.path.join(p, '*.csv'))]
        tepat = [p for p in kand if os.path.basename(os.path.dirname(p)) == NAMA_FOLDER_AUDIT]
        if not tepat:
            raise SystemExit(f'Folder {NAMA_FOLDER_AUDIT}/lolos tidak ditemukan di {akar}. Folder lolos yang ada: '
                             f'{kand[:10]}. Tambahkan dataset audit_tahap4 atau isi FOLDER_LOLOS.')
        FOLDER_LOLOS = tepat[0]
    if not FILE_AUDIT:
        kand = [p for p in sorted(glob.glob(os.path.join(akar, '**', 'hasil_audit.csv'), recursive=True))
                if os.path.basename(os.path.dirname(p)) == NAMA_FOLDER_AUDIT]
        sejajar = os.path.join(os.path.dirname(FOLDER_LOLOS), 'hasil_audit.csv')
        FILE_AUDIT = sejajar if os.path.isfile(sejajar) else (kand[0] if kand else None)
        if not FILE_AUDIT:
            raise SystemExit(f'{NAMA_FOLDER_AUDIT}/hasil_audit.csv tidak ditemukan di {akar} (V1 wajib dicek). '
                             'Tambahkan berkas itu atau isi FILE_AUDIT.')


def main():
    cari_masukan()
    print(f'Masukan (FOLDER_LOLOS): {FOLDER_LOLOS}')
    print(f'Audit   (FILE_AUDIT)  : {FILE_AUDIT}')
    print(f'Keluaran (FOLDER_OUT) : {FOLDER_OUT}')
    tok = siapkan_tokenizer()
    print(f'Tokenizer acuan: {tok}')
    out_korpus = os.path.join(FOLDER_OUT, 'korpus')
    os.makedirs(out_korpus, exist_ok=True)

    files = {}
    for f in glob.glob(os.path.join(FOLDER_LOLOS, '*.csv')):
        mm = re.fullmatch(r'(\d+)\.csv', os.path.basename(f))
        if mm:
            files[int(mm.group(1))] = f
    ids = sorted(files) if FILE_DAFTAR_ID is None else [i for i in FILE_DAFTAR_ID if i in files]
    dikecualikan = [i for i in ids if i in KECUALIKAN_ID]
    ids = [i for i in ids if i not in KECUALIKAN_ID]
    tak_ada = sorted(set(KECUALIKAN_ID) - set(files))
    if tak_ada:
        print(f'[info] ID KECUALIKAN_ID tidak ada di folder lolos (sudah dikeluarkan audit): {tak_ada}')
    pd.DataFrame([{'ID': i, 'alasan': KECUALIKAN_ID[i]} for i in dikecualikan], columns=['ID', 'alasan']) \
        .to_csv(os.path.join(FOLDER_OUT, 'dokumen_dikecualikan.csv'), index=False, encoding='utf-8-sig')
    # hapus keluaran lama dokumen yang kini dikecualikan (bila folder keluaran dipakai ulang)
    for i in dikecualikan:
        lama = os.path.join(out_korpus, f'{i}.csv')
        if os.path.exists(lama):
            os.remove(lama)
    print(f'CSV lolos: {len(files)} | dikecualikan: {len(dikecualikan)} | diproses: {len(ids)}')

    # P17: pastikan kolom identitas sudah diperbaiki dari kepala PDF
    def ada_judul_pdf(f):
        d = pd.read_csv(f, dtype=str, keep_default_na=False, nrows=1)
        v = d['judul_peraturan'].iloc[0].strip() if 'judul_peraturan' in d and len(d) else ''
        return bool(v) and v.lower() != 'nan'
    tanpa = [i for i in ids if not ada_judul_pdf(files[i])]
    n_judul_pdf = len(ids) - len(tanpa)
    print(f'Judul dari kepala PDF (judul_peraturan): {n_judul_pdf}/{len(ids)} dokumen'
          + (f' | tanpa: {tanpa[:15]}' if tanpa else ''))
    if WAJIB_JUDUL_PDF and n_judul_pdf == 0:
        raise SystemExit('Tidak ada CSV dengan kolom judul_peraturan: masukan BELUM diperbaiki metadatanya (P17). '
                         'Jalankan dulu ekstrak_permen_v3.py dengan MODE_PERBAIKI_METADATA = True.')

    A = None
    if FILE_AUDIT and os.path.exists(FILE_AUDIT):
        A = pd.read_csv(FILE_AUDIT, dtype={'ID': int}).set_index('ID')
    else:
        print(f'[PERINGATAN] {FILE_AUDIT} tidak ditemukan -> V1 tidak dicek')

    semua, infos = {}, []
    for i, ID in enumerate(ids, 1):
        try:
            U, info = bangun_dokumen(files[ID], ID)
        except Exception as e:
            print(f'  [GAGAL] {ID}: {e}')
            infos.append(dict(ID=ID, galat=str(e)))
            continue
        semua[ID] = U
        infos.append(info)
        if i % 50 == 0 or i == len(ids):
            print(f'  {i}/{len(ids)} dokumen')

    # ---- boilerplate lintas dokumen ----
    dok_per_kunci = defaultdict(set)
    for ID, U in semua.items():
        U['_kb'] = U['text_s1'].map(kunci_boilerplate)
        for k in U['_kb'].dropna().unique():
            dok_per_kunci[k].add(ID)

    besar = []
    for ID, U in semua.items():
        U['boilerplate'] = U['_kb'].map(lambda k: k is not None and len(dok_per_kunci[k]) >= AMBANG_BOILERPLATE)
        for s in range(1, 6):
            U[f'n_token_s{s}'] = n_token_banyak(U[f'text_s{s}'].tolist())
        U['melebihi_batas_s5'] = U['n_token_s5'] > BATAS_ENCODER
        # hanya unit PENDEK yang isinya sekadar menunjuk lampiran; unit bernorma yang kebetulan merujuk
        # lampiran (mis. rumus + 'tercantum dalam Lampiran') tetap layak
        U['penunjuk_lampiran'] = U['text'].str.contains(RE_PENUNJUK_LAMPIRAN) & (U['n_kata_s1'] <= MAKS_KATA_PENUNJUK)
        U['peralihan'] = (U['ketentuan'] == 'peralihan') | U['text'].str.contains(RE_PERALIHAN)
        U['ruang_lingkup'] = U['text'].str.contains(RE_RUANG_LINGKUP)
        U['layak_sumber_query'] = ((U['ketentuan'] != 'penutup') & ~U['pencabutan'] & ~U['pasal_ganda']
                                   & ~U['boilerplate'] & ~U['penunjuk_lampiran'] & ~U['peralihan']
                                   & ~U['ruang_lingkup'] & (U['n_kata_s1'] >= MIN_KATA_QUERY))
        U[KOLOM].to_csv(os.path.join(out_korpus, f'{ID}.csv'), index=False, encoding='utf-8-sig')
        if U['melebihi_batas_s5'].any():
            besar.append(U.loc[U['melebihi_batas_s5'], ['unit_id', 'ID_Dokumen', 'tag', 'aturan_pecah',
                                                        'n_token_s1', 'n_token_s5']])
        inf = next(x for x in infos if x.get('ID') == ID)
        inf.update(n_token_s5_maks=int(U['n_token_s5'].max()), n_melebihi_batas_s5=int(U['melebihi_batas_s5'].sum()),
                   n_boilerplate=int(U['boilerplate'].sum()), n_layak_query=int(U['layak_sumber_query'].sum()),
                   n_penutup=int((U['ketentuan'] == 'penutup').sum()), v3_unit_id_ganda=int(U['unit_id'].duplicated().sum()))

    D = pd.DataFrame(infos)
    if A is not None and len(D):
        kol_a = [c for c in ['n_unit', 'kedalaman', 'pasal_ganda', 'dok_besar', 'penomoran_tidak_urut'] if c in A]
        D = D.merge(A[kol_a].rename(columns={'n_unit': 'n_unit_audit', 'pasal_ganda': 'pasal_ganda_dok'}),
                    left_on='ID', right_index=True, how='left')
        D['v1_selisih_unit'] = D['n_unit_dasar_l2'] - D['n_unit_audit']
    D.to_csv(os.path.join(FOLDER_OUT, 'dokumen_korpus.csv'), index=False, encoding='utf-8-sig')
    if besar:
        pd.concat(besar).to_csv(os.path.join(FOLDER_OUT, 'unit_melebihi_batas.csv'), index=False, encoding='utf-8-sig')

    # ---- ringkasan ----
    K = pd.concat(semua.values(), ignore_index=True) if semua else pd.DataFrame(columns=KOLOM)
    ok = D[D.get('galat', pd.Series(dtype=str)).isna()] if 'galat' in D else D
    pct = lambda s: K[s].describe(percentiles=[.5, .95, .99])
    v1 = int((ok.get("v1_selisih_unit", pd.Series(0)) != 0).sum()) if A is not None else None
    v2 = int(ok.v2_kata_hilang.sum())
    v3 = int(ok.get("v3_unit_id_ganda", pd.Series(0)).sum())
    n_dasar = int(ok.n_unit_dasar_l2.sum())
    syarat = [
        ('dokumen diproses', len(semua), HARAPAN_DOKUMEN),
        ('dokumen gagal', len(D) - len(semua), 0),
        ('unit dasar', n_dasar, HARAPAN_UNIT_DASAR),
        ('V1 dokumen unit dasar != audit', v1, 0),
        ('V2 kata hilang', v2, 0),
        ('V3 unit_id ganda', v3, 0),
    ]
    L = [
        f'Masukan                              : {os.path.abspath(FOLDER_LOLOS)}',
        f'Audit                                : {os.path.abspath(FILE_AUDIT) if FILE_AUDIT else "-"}',
        f'Tokenizer acuan                      : {tok}',
        f'Dokumen lolos audit                  : {len(files)}',
        f'  dikecualikan (KECUALIKAN_ID)       : {len(dikecualikan)}'
        + (f"  -> {', '.join(map(str, dikecualikan))}" if dikecualikan else ''),
        f'Dokumen diproses / gagal             : {len(semua)} / {len(D) - len(semua)}',
        f'Unit dasar (= audit)                 : {n_dasar}',
        f'  + L2a pengantar pasal              : {int(ok.n_pengantar_pasal_L2a.sum())}',
        f'  + L2b ayat ganda berurutan         : {int(ok.n_ayat_ganda_berurutan_L2b.sum())}',
        f'Unit knowledge corpus (setelah pecah): {len(K)}',
        f'  aturan_pecah                       : ' + ', '.join(f'{k}={v}' for k, v in K['aturan_pecah'].value_counts().items()),
        f'  unit_level                         : ' + ', '.join(f'{k}={v}' for k, v in K['unit_level'].value_counts().items()),
        f'  ketentuan penutup / peralihan      : {int((K.ketentuan == "penutup").sum())} / {int((K.ketentuan == "peralihan").sum())}',
        f'  pasal ganda / boilerplate          : {int(K.pasal_ganda.sum())} / {int(K.boilerplate.sum())}',
        f'  penunjuk lampiran / peralihan / ruang lingkup (tidak layak query): '
        f'{int(K.penunjuk_lampiran.sum())} / {int(K.peralihan.sum())} / {int(K.ruang_lingkup.sum())}',
        f'  layak sumber query                 : {int(K.layak_sumber_query.sum())}',
        f'  judul dari kepala PDF (P17)        : {n_judul_pdf} dari {len(ids)} dokumen',
        f'  judul dikoreksi P17b (nomor/Dalam Negeri): {int((ok.get("koreksi_judul", pd.Series(dtype=str)).fillna("") != "").sum())} dokumen'
        ' (harapan 0: koreksi kini di parser)',
        '',
        'Panjang token (median / p95 / p99 / maks):',
    ] + [f'  S{s}: {pct(f"n_token_s{s}")["50%"]:.0f} / {pct(f"n_token_s{s}")["95%"]:.0f} / '
         f'{pct(f"n_token_s{s}")["99%"]:.0f} / {K[f"n_token_s{s}"].max():.0f}' for s in range(1, 6)] + [
        f'Unit text_s5 > {BATAS_ENCODER} token          : {int(K.melebihi_batas_s5.sum())}',
        '',
        'VALIDASI (harus 0):',
        f'  V1 dokumen dgn unit dasar != audit : {v1 if v1 is not None else "tidak dicek"}',
        f'  V2 kata hilang (total)             : {v2} di {int((ok.v2_kata_hilang > 0).sum())} dokumen',
        f'  V3 unit_id ganda                   : {v3}',
        '',
        'SYARAT RUN (info_tahap2_ekstraksi_terkunci.md):',
    ] + [f'  {"OK   " if (h is None or n == h) else "GAGAL"} {nama:<32}: {n}' + ('' if (h is None or n == h) else f'  (harapan {h})')
         for nama, n, h in syarat] + [
        '',
        'Jabatan bukan "Menteri ..." (cek judul korpus): ' +
        (', '.join(sorted(set(j for j in ok.jabatan if not str(j).startswith('Menteri')))) or '-'),
    ]
    # ---- fertilitas tiap tokenizer (token per kata) pada sampel unit: bahan pembahasan artikel ----
    if _TOK and len(K):
        sampel = K.sample(min(3000, len(K)), random_state=42)
        kata = sampel['text_s1'].str.split().str.len().sum()
        per = n_token_per_tokenizer(sampel['text_s5'].tolist())
        per1 = n_token_per_tokenizer(sampel['text_s1'].tolist())
        penentu = Counter(max(per, key=lambda n: per[n][i]) for i in range(len(sampel)))
        L += ['', f'Tokenizer pada sampel {len(sampel)} unit (seed 42): token/kata S1 | median token S5 | '
                  f'% unit tempat tokenizer ini paling panjang (penentu anggaran)']
        for nama in per:
            L.append(f'  {nama:<36} {sum(per1[nama]) / kata:5.2f} | {pd.Series(per[nama]).median():6.0f} | '
                     f'{100 * penentu[nama] / len(sampel):5.1f}%')
    txt = '\n'.join(L)
    print('\n' + txt)
    open(os.path.join(FOLDER_OUT, 'ringkasan_langkah2.txt'), 'w', encoding='utf-8').write(txt + '\n')
    print(f'\nKeluaran: {os.path.abspath(FOLDER_OUT)}')
    if not all(h is None or n == h for _, n, h in syarat):
        print('\n[PERHATIAN] SYARAT RUN TIDAK TERPENUHI -> jangan lanjut ke siapkan_indeks_dan_sumber.py; '
              'kirim ringkasan_langkah2.txt ke promotor.')


if __name__ == '__main__':
    main()