# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------------------------------
# English summary (comments, settings and messages below are in Indonesian; see GLOSSARY.md)
# Purpose: download each regulation PDF listed in the crawl CSV, extract its text (OCR for image-based
#   paragraph markers), parse the BAB-Bagian-Paragraf-Pasal-ayat hierarchy into one CSV per regulation, read the
#   identity (form, number, year, subject) from the PDF header, and check every CSV against the PDF text (G2/G4).
# Modes: normal run (default); MODE_PERIKSA_ULANG = True re-checks existing CSVs; MODE_PERBAIKI_METADATA = True
#   rewrites identity columns only. Requires the tesseract program.
# Input: crawl CSV "Peraturan Menteri Induk.csv" (INPUT_DIR). Output: OUTPUT_FOLDER/{induk,perubahan,cek_manual}/<ID>.csv,
#   laporan_klasifikasi.csv, laporan_metadata.csv, laporan_cek_manual.csv.
# ----------------------------------------------------------------------------------------------------
"""
EKSTRAKSI PERMEN v3  (turunan ekstrak_permen_v2.py)
=====================================================
SATU FILE: dapat ditempel ke satu sel notebook Kaggle atau dijalankan sebagai  python3 ekstrak_permen_v3.py
(penanda_gambar.py tidak diperlukan lagi).

Perubahan v3 (Okt 2026):
 6. PENANDA AYAT/RINCIAN BERUPA GAMBAR dipulihkan (kasus ID 10108).
    Sebagian PDF (Word yang dimodifikasi iTextSharp) menyimpan penanda "(1)", "(2)", ... sebagai
    gambar kecil di margin kiri. pdfplumber.extract_text() tidak melihatnya sehingga ayat tidak
    terdeteksi: kalimat ayat (1) masuk ISI_PASAL, huruf a/b masuk RINCIAN_PASAL, dan ayat (2) dst.
    menempel di rincian terakhir. Logika parse_legal_document() TIDAK diubah; yang diperbaiki
    adalah TEKS MASUKANNYA (lihat bagian PEMULIHAN PENANDA AYAT BERUPA GAMBAR):
      - halaman tanpa gambar penanda  -> page.extract_text() apa adanya (hasil identik dengan v2)
      - halaman dengan gambar penanda -> gambar di-OCR (tesseract) lalu "(n)" disisipkan di awal
        baris yang sejajar.
    Jumlah penanda yang dipulihkan dicatat di catatan_parsing: 'penanda_gambar_dipulihkan(n)'.
    Bila tesseract tidak tersedia, dicatat 'penanda_gambar_TIDAK_diproses(n)' agar bisa diaudit.
 7. TIMEOUT_DOKUMEN dinaikkan ke 300 dtk (OCR menambah ±1 menit pada dokumen seperti 10108).
 8. Perbaikan titik-titik yang dapat MENGHAPUS TEKS norma (diuji; hasil 10108/2433/32768 identik):
    P1 baris berisi angka polos hanya dibuang bila baris pertama/terakhir halaman (nomor halaman);
       v2 membuang di mana saja: "paling banyak\\n15\\norang" -> "paling banyak orang".
    P2 kop "2019, No. 1269 -5-" hanya dibuang bila satu baris penuh; v2 juga menghapus
       "Tahun 2019, No. 12" di dalam kalimat.
    P3 akhir batang tubuh: "Agar setiap orang mengetahuinya", atau "Ditetapkan di/Diundangkan di" di awal
       baris; v2 memotong di "ditetapkan di Jakarta" di dalam norma -> semua pasal sesudahnya hilang.
    P4 akhir kalimat Menetapkan dicari sebelum judul BAB/Pasal pertama; v2 dapat membuang isi Pasal 1
       bila kalimat Menetapkan tidak diakhiri titik.
    P5 penanda ayat berspasi "( 2 )" dinormalkan menjadi "(2)" (temuan 22243, 28107, 30892, ...).
    P6 rincian tanpa spasi di awal baris "1.Pengaduan" menjadi "1. Pengaduan" (temuan 34974, 30886, 34947).
    P7 "MENETAPKAN" berhuruf kapital dikenali (ID 35712: batang_tubuh_tidak_terdeteksi).
    P8 halaman dengan > 60 gambar kecil (bagan/tabel lampiran) tidak di-OCR (ID 30886: 15.115 gambar,
       timeout). Dicatat 'halaman_banyak_gambar_dilewati(n)'.
    P9 pengecualian "baris sebelumnya berakhir ayat/pasal/huruf/angka" memakai batas kata dan hanya untuk
       penanda ayat/rincian (bukan judul). Sejak v2, judul Pasal sesudah judul berakhiran "Ulayat",
       "Tersangka", "Kerangka", "Ukuran Huruf" tertelan ke judul Paragraf/Bagian (12 dokumen di korpus v2).
    P10 koreksi P7: hanya label "Menetapkan"/"MENETAPKAN" yang berada sebelum judul BAB/Pasal pertama.
       P7 (IGNORECASE) membuat kata kerja "menetapkan" di Pasal 8 dianggap label -> Pasal 1-8 hilang (33582).
    P11 "Pasal I" pada peraturan induk (tanpa "Pasal II") dibaca "Pasal 1" (ID 35494).
    P12 frasa "Agar setiap orang mengetahuinya" dicari toleran OCR rusak (ID 33446: ",mmengetahuinya,");
       batas akhir T_ref memakai cadangan "Ditetapkan di"/"Diundangkan di" seperti parser.
    Koreksi G4: teks CSV disusun dengan deteksi perubahan berurutan (bukan buang-duplikat per unit) ->
       menghilangkan 'kata hilang' palsu pada sub-rincian kembar (ID 35988: 1.689 kata palsu).
 9. Pemeriksaan kecocokan PDF vs CSV, ditulis ke laporan_klasifikasi.csv (lihat periksa_kecocokan()):
    T_ref = teks halaman (setelah OCR penanda) tanpa kop/nomor halaman satu-baris & watermark, dari judul
            BAB/Pasal pertama setelah MEMUTUSKAN s.d. "Agar setiap orang mengetahuinya" (dibangun TERPISAH
            dari aturan pemotongan parser).
    G2  pasal_tidak_tertangkap = judul "Pasal n" di T_ref yang tidak ada di NO_PASAL CSV  (gugur bila >= 1)
    G4  kata_hilang = kata T_ref yang tidak ada di CSV (dihitung dgn jumlah kemunculan)  (gugur bila >= 5)
        + cakupan_teks (info), contoh_kata_hilang, baris_hilang
    penomoran_tidak_urut = pasal loncat/ganda/mundur, BAB ganda/loncat, ayat loncat (penanda, tetap lolos)
    batas_akhir_tidak_pasti = "Agar setiap orang mengetahuinya" tidak ditemukan
    P13 sisa watermark dibuang dari T_ref: baris "w" per halaman (ID 31164, 31836) dan watermark berhuruf
        ganda "wwwwww..ppeerraattuurraann..ggoo..iidd" (ID 21202) -> sebelumnya 'kata hilang' palsu.
    P14 normalisasi judul pasal rusak (parser + T_ref): "Pasl 56", "Pasa l 91", "Pas al 16", "Psal 29",
        "Pasal 4 4", "Pasal3 5", "( Pasal 34" -> "Pasal n" (ID 24446, 35109, 32537, 21124, 34322, 13934, 32200).
    P15 isi BAB tanpa judul Pasal (penulis lupa menulis, mis. ID 32168 Pasal 99 -> [100] -> 101) disisipi
        'Pasal n' bila celah penomorannya tepat satu. Di CSV tertulis NO_PASAL = n biasa; nomor yang
        disisipkan hanya dicatat di laporan_klasifikasi.csv kolom 'pasal_disisipkan'.
    P16 judul_pasal_rusak = baris T_ref yang MIRIP judul pasal tetapi tidak dikenali ("Pasl 56", "Pasal3 5",
        "( Pasal 34"; ID 24446, 32200). G2/G4 tidak melihatnya bila isinya menempel ke pasal sebelumnya.
        Penanda untuk cek manual (n_judul_pasal_rusak >= 1), bukan gugur otomatis.
    MODE_PERIKSA_ULANG: hitung ulang G2/G4/P16 untuk CSV yang SUDAH ADA (tanpa parsing ulang) ->
        laporan_periksa_ulang.csv.
 10. P17 IDENTITAS DOKUMEN DARI SUMBER ASLI (kepala PDF), crawling hanya cadangan & pembanding
    (tetapkan_identitas()). Data crawling terbukti bisa salah: bentuk "PERATURAN MENTERI" pada Peraturan
    LAN/BNP2TKI/BRIN/LIPI (21846, 22592, 23118, 32708); nomor terpotong "41/PMK.03/202" (31453); mojibake
    "â€œVeteranâ€" (34096); kolom Tentang memuat seluruh kepala "PERATURAN ... TENTANG ..." (10064, 13944).
    - Jenis/Bentuk Peraturan, Nomor, Tahun, Tentang dibaca dari "PERATURAN <jabatan> NOMOR <n> [TAHUN <t>]
      TENTANG <judul> DENGAN RAHMAT", tahan OCR ("MENTER!", "DAR!", "JNDONESIA", kepala menempel 13944).
    - Bug lama diperbaiki: nomor dari crawling diambil dengan 'NOMOR spasi satu-kata' sehingga Kemenhub
      "NOMOR PM 31 TAHUN 2023" menjadi "PM". Kini seluruh teks antara NOMOR dan TAHUN.
    - Kata menempel di judul ("WEWENANGPENERBITAN", "DIPULAU") dipisah HANYA bila tiap potongannya ada di
      isi dokumen (bukan di baris yang mengutip judul itu sendiri); kata yang memang ada di isi tidak dipecah.
    - Kolom baru: judul_peraturan (judul lengkap berhuruf judul: "Peraturan Menteri Perhubungan Nomor PM 31
      Tahun 2023 tentang ..."; "dan/atau" kecil; "(Reimbursement)"; singkatan dari isi dipertahankan:
      "STIA LAN"), jabatan_penetap, sumber_identitas (PDF/crawling), validasi_metadata (selisih PDF vs
      crawling), judul_perlu_cek. Juga laporan_metadata.csv.
    MODE_PERBAIKI_METADATA: tulis ulang kolom identitas CSV yang SUDAH ADA dari kepala PDF, tanpa parsing ulang.
 11. P17b (12 Nov 2026) koreksi identitas setelah run penuh 1.054 dokumen, diverifikasi pada PDF asli:
    - nomor: lapisan teks PDF memuat SISA TEMPLAT di belakang nomor sah ('201/PMK.07/202219', '39/PMK.03/20172016',
      'PM 76 TAHUN 2021PM 17 TAHUN 2021', '24 TAHUN 2022HUN 2018', '130 TAHUN 2023 /PMK.07/2021', '8 TAHUN 2023.',
      '64 TAHUN` 2024', '11 TAHUN 2025……….', dua kode berderet 35376/35345/35304). urai_nomor(): nomor sah = pola
      PERTAMA dari kiri, sisanya dibuang dan dicatat. 20 dokumen; 1.034 lainnya tidak berubah (disimulasikan).
    - tahun divalidasi dengan tanggal "Ditetapkan di ... pada tanggal ..." (tanggal_penutup): 35020 kepala menulis
      "NOMOR 2 TAHUN 2016", ditetapkan 4 Januari 2017, resmi Nomor 2 Tahun 2017 -> 2017. Tanggal penetapan yang
      sesudah tanggal pengundangan (34983: 30 Desember 2017 vs 10 Januari 2017) dianggap salah tulis -> diabaikan.
    - nomor PDF yang tidak cocok dengan crawling dan tidak dapat dijelaskan (terpotong / tanpa 'PM') -> judul_perlu_cek.
    - kepala dengan huruf hilang OCR terbaca: 'ERATURAN MENTERI' (31041), 'NOMO 16' (32040).
    - Tentang: kepala PDF selalu diutamakan; crawling hanya bila hurufnya identik (13944, spasi hilang) atau jumlah
      katanya sama dan PDF lebih rusak. Mencegah 'RPMK tentang ...' (14099), 'Tentang Tentang ...' (31951),
      'Produk atau Jasa' untuk 'PRODUK/JASA' (12963). OCR: 'WlLAYAH' -> 'WILAYAH' (28311), 'RANGK A' -> 'RANGKA' (30892).
    - huruf judul: 'Menteri dalam Negeri' -> 'Menteri Dalam Negeri' ('dalam negeri' istilah majemuk; 37 dokumen).
    - kepala 'NOMOR13 TAHUN 2017' (36187), 'NOMOR125/PMK.08/2017' (35892) dan nomor '3.TAHUN 2024' (13324)
      terbaca; crawling 'pmk26' vs PDF '26' (14070) dianggap cocok.
 12. P18/P19 (12 Nov 2026) penanda struktur yang rusak, ditemukan dari run penuh 1.122 dokumen dan diverifikasi pada
    PDF asli (perbaiki_penanda_ocr, hanya dokumen induk, dijalankan sebelum P15). Teks tidak hilang sehingga G2/G4
    tidak menangkapnya, tetapi isi masuk ke pasal/ayat yang salah:
    - judul 'Pasal' tanpa nomor (32003) -> 'Pasal n' bila diapit n-1 dan n+1. Dulu P15 menyisipkan 'Pasal 3' di atas
      baris itu dan ayat (1) menjadi ISI_PASAL 'Pasal (1) ...';
    - penanda ayat (1) rusak OCR di baris pertama pasal: '(l)' (32254, 19 pasal), '1)' (32055), '(1 ' (31576);
    - P19 rujukan 'Pasal n' sendirian di awal baris ('... dimaksud dalam⏎Pasal 17⏎ayat (2) ...', 20940) bukan judul.
    Setiap perubahan dicatat di catatan_parsing: penanda_ocr_diperbaiki(n).

Perubahan v2 (keputusan Tahap 1.1, Okt 2026):
 1. STATUS REGULASI dibaca dari DOKUMEN SUMBER, bukan metadata crawling:
      a. Judul dokumen (antara "NOMOR ... TENTANG" dan "DENGAN RAHMAT TUHAN") memuat
         "Perubahan [Kedua/Ketiga/...] atas Peraturan/Keputusan" atau "Pencabutan atas ..."
         -> PERUBAHAN (pasti).
      b. Judul tidak, tetapi Menimbang memuat "perlu menetapkan ... tentang Perubahan atas ..."
         -> CEK MANUAL.
      c. Judul dan Menimbang sama-sama tidak terbaca -> CEK MANUAL.
      d. Selain itu -> INDUK.
 2. Pasal 1 tidak tertulis pada peraturan induk (kesalahan penulisan sumber, mis. ID 9540):
    teks sebelum Pasal pertama TIDAK dibuang, disisipkan sebagai "Pasal 1" sesuai hierarkinya
    (di bawah BAB/Bagian yang berlaku) dan dicatat 'pasal_1_implisit' untuk dicek manual.
 3. Heading Pasal/BAB yang menempel pada konsideran "Menetapkan" (mis. ID 32768:
    "...TAHUN 2020-2024.Pasal 1") dipisahkan ke baris sendiri.
 4. Heading hasil OCR dinormalkan ("Pasal1", "Pasa16", "Pasall", "BABI") dan titik dua
    Menimbang/Mengingat opsional (mis. ID 13944).
 5. Output dipisah per status:  <OUTPUT_FOLDER>/induk/  perubahan/  cek_manual/
    + laporan_klasifikasi.csv (semua dokumen) dan laporan_cek_manual.csv.
"""
import os
import re
import sys
import time
import signal
import statistics
import glob
import shutil
import subprocess
from datetime import datetime

import pandas as pd
import requests
import urllib3

# Pasang dependensi bila belum ada (Kaggle biasanya belum punya pdfplumber)
for _pkg in ('pdfplumber', 'gdown', 'pytesseract'):
    try:
        __import__(_pkg)
    except ImportError:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', _pkg])

# v3: program tesseract (OCR penanda gambar)
#   macOS  : brew install tesseract          (perlu Homebrew: https://brew.sh)
#   Linux  : sudo apt-get install tesseract-ocr
#   Kaggle : dipasang otomatis di bawah (Settings notebook -> Internet ON)
def cari_tesseract():
    p = shutil.which('tesseract')
    if p:
        return p
    for kandidat in ('/opt/homebrew/bin/tesseract', '/usr/local/bin/tesseract', '/usr/bin/tesseract',
                     r'C:\Program Files\Tesseract-OCR\tesseract.exe'):
        if os.path.exists(kandidat):
            return kandidat
    return None

TESSERACT = cari_tesseract()
if not TESSERACT and sys.platform.startswith('linux'):
    try:
        subprocess.run('apt-get -qq update && apt-get -qq install -y tesseract-ocr', shell=True,
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass
    TESSERACT = cari_tesseract()

# ==========================================
# v3: PEMULIHAN PENANDA AYAT BERUPA GAMBAR (dulu file terpisah penanda_gambar.py; kini digabung
#     agar skrip bisa dijalankan sebagai satu sel notebook Kaggle maupun sebagai file .py)
#  * halaman TANPA gambar penanda -> page.extract_text() apa adanya (hasil identik dengan v2)
#  * halaman DENGAN gambar penanda -> gambar di-OCR (pemungutan suara 4 pembacaan, cache per isi gambar)
#    lalu '(n)' disisipkan di awal baris yang sejajar
# ==========================================
from collections import Counter
MAKS_W, MAKS_H = 30.0, 22.0       # ukuran maksimum (pt) gambar yang dianggap penanda
_RE_ANGKA = re.compile(r"\(?(\d{1,3})\)?")
_RE_HURUF = re.compile(r"([a-z])\.?")

try:
    import pytesseract
    from PIL import ImageOps
    OCR_TERSEDIA = True
except ImportError:
    OCR_TERSEDIA = False


MAKS_PER_HALAMAN = 60            # satu halaman normal memuat < 30 penanda; lebih dari ini = bagan/tabel gambar


def _kandidat(page):
    return [im for im in page.images
            if (im["x1"] - im["x0"]) <= MAKS_W and (im["bottom"] - im["top"]) <= MAKS_H]


def gambar_penanda(page):
    """Gambar kecil yang ukurannya sebesar satu penanda.
    Halaman dengan > MAKS_PER_HALAMAN gambar kecil (mis. bagan lampiran ID 30886: 15.115 potongan gambar)
    dianggap BUKAN halaman penanda -> tidak di-OCR (mencegah timeout)."""
    ims = _kandidat(page)
    return [] if len(ims) > MAKS_PER_HALAMAN else ims


_CACHE = {}     # hash isi gambar -> hasil OCR (gambar penanda yang sama dipakai berulang; 10108: 121 penanda, 10 gambar unik)


def _kunci(im):
    """Kunci cache = isi gambar + isi masker transparansi (SMask).
    Pada 10108 data warna semua penanda identik (kotak hitam); bentuk angka ada di SMask."""
    try:
        import hashlib
        s = im["stream"]
        h = hashlib.md5(s.get_data())
        sm = s.attrs.get("SMask")
        if sm is not None:
            h.update(sm.resolve().get_data())
        return h.hexdigest()
    except Exception:
        return None          # tanpa cache: setiap penanda di-OCR sendiri (lebih lambat, tetap benar)


def _ocr(page, im):
    k = _kunci(im)
    if k and k in _CACHE:
        return _CACHE[k]
    hasil = _ocr_render(page, im)
    if k:
        _CACHE[k] = hasil
    return hasil


def _ocr_render(page, im):
    box =(max(im["x0"] - 3, 0), max(im["top"] - 2, 0),
           min(im["x1"] + 3, page.width), min(im["bottom"] + 2, page.height))
    suara = Counter()
    for res in (600, 900):
        img = page.crop(box).to_image(resolution=res).original.convert("L")
        img = ImageOps.expand(img, border=40, fill=255)
        for psm in (7, 13):
            t = pytesseract.image_to_string(
                img, config=f"--psm {psm} -c tessedit_char_whitelist=()0123456789abcdefghijklmnopqrstuvwxyz."
            ).strip().replace(" ", "")
            m = _RE_ANGKA.fullmatch(t)
            if m:
                suara[f"({int(m.group(1))})"] += 1
            elif _RE_HURUF.fullmatch(t):
                suara[t.rstrip(".") + "."] += 1
    return suara.most_common(1)[0][0] if suara else None


def extract_text_halaman(page, log=None):
    """Pengganti page.extract_text() pada parser."""
    n_kand = len(_kandidat(page)) if page.images else 0
    if n_kand > MAKS_PER_HALAMAN:
        if log is not None:
            log.append((page.page_number, 0, f"dilewati({n_kand})", "DILEWATI"))
        return page.extract_text()
    ims = gambar_penanda(page) if OCR_TERSEDIA else []
    if not ims:
        return page.extract_text()

    lines = [dict(top=l["top"], bottom=l["bottom"], x0=l["x0"], text=l["text"])
             for l in page.extract_text_lines()]
    for im in ims:
        tanda = _ocr(page, im)
        ym = (im["top"] + im["bottom"]) / 2
        cand = [l for l in lines if l["top"] - 3 <= ym <= l["bottom"] + 3 and l["x0"] >= im["x0"]]
        if tanda and cand:
            ln = min(cand, key=lambda l: abs((l["top"] + l["bottom"]) / 2 - ym))
            ln["text"] = f"{tanda} {ln['text'].lstrip()}"
            if log is not None:
                log.append((page.page_number, round(ym), tanda, ln["text"][:50]))
        elif log is not None:
            log.append((page.page_number, round(ym), tanda, "TIDAK DISISIPKAN"))
    lines.sort(key=lambda l: (round(l["top"]), l["x0"]))
    return "\n".join(l["text"] for l in lines)

OCR_TERSEDIA = OCR_TERSEDIA and bool(TESSERACT)
if TESSERACT:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = TESSERACT


def petunjuk_tesseract():
    if sys.platform == 'darwin':
        return "macOS: jalankan di Terminal ->  brew install tesseract   (Homebrew: https://brew.sh)"
    if sys.platform.startswith('win'):
        return "Windows: pasang dari https://github.com/UB-Mannheim/tesseract/wiki"
    return "Linux: sudo apt-get install tesseract-ocr   |   Kaggle: Settings -> Internet ON"

import pdfplumber
import gdown

# Mematikan peringatan SSL akibat opsi verify=False pada requests
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ==========================================
# KONFIGURASI (SESUAIKAN SEBELUM RUN)
# ==========================================
# Folder berisi "Peraturan Menteri Induk.csv" (Kaggle: /kaggle/input/<slug-dataset>)
INPUT_DIR = '/kaggle/input/datasets/nahrunhartono/1123-permen-file'
OUTPUT_FOLDER = '/kaggle/working/ekstrak_permen_v3_final'

# Batch baris yang diproses pada versi ini (indeks baris CSV, mulai dari 0).
# Ubah per Save Version, misal 0-1500, 1500-3000, dst. Set END_IDX = None untuk semua.
START_IDX = 0          # v3: bawaan 0 (v2 berisi 6000 dari batch lama -> melewati semua baris)
END_IDX = None

# Setelah selesai, zip folder output lalu hapus folder aslinya (mengurangi ribuan file kecil)
ZIP_AT_END = True

# v2: hanya proses ID tertentu (mis. 1.123 dokumen sampel). None = semua baris dalam batch.
#     Boleh: satu ID (10108), daftar ([10108, 9446]), path CSV (kolom 'ID'/'ID_Dokumen'), atau .txt satu ID per baris.
FILTER_ID_FILE = None

# v3: hentikan proses bila tesseract (OCR) tidak tersedia. Tanpa OCR, dokumen dengan penanda ayat
#     berupa gambar (mis. 10108) akan kembali terbaca salah seperti v2. Set False hanya untuk uji coba.
WAJIB_OCR = True

# v2: folder output per status regulasi
FOLDER_INDUK = 'induk'
FOLDER_PERUBAHAN = 'perubahan'
FOLDER_CEK = 'cek_manual'
# Peraturan induk dengan Pasal 1 implisit ikut dimasukkan ke folder cek_manual (True)
# atau tetap di folder induk dan hanya dicatat di laporan (False).
PASAL1_IMPLISIT_KE_CEK_MANUAL = True

# Batas waktu pengolahan SATU dokumen (ekstraksi PDF + parsing), dalam detik.
# Dokumen yang melebihi batas dicatat sebagai gagal (alasan 'Timeout') agar tidak
# menghabiskan jam sesi; jalankan ulang terpisah dengan batas lebih besar bila perlu.
# Isi 0 untuk menonaktifkan.
TIMEOUT_DOKUMEN = 300

# P13/P16: True = TIDAK parsing ulang. Untuk setiap dokumen yang CSV-nya sudah ada di OUTPUT_FOLDER,
# PDF diunduh lagi, T_ref dibangun, lalu G2/G4/judul_pasal_rusak dihitung terhadap CSV lama.
# Hasil: OUTPUT_FOLDER/laporan_periksa_ulang.csv. CSV dan laporan_klasifikasi.csv lama tidak diubah;
# ZIP_AT_END diabaikan pada mode ini. Arahkan OUTPUT_FOLDER ke folder hasil (mis. 'hasil_ekstrak_permen').
MODE_PERIKSA_ULANG = False

# P17: True = TIDAK parsing ulang. Untuk setiap CSV yang sudah ada, PDF diunduh lagi, kepala dokumen dibaca,
# lalu HANYA kolom identitas (Jenis/Bentuk Peraturan, Nomor, Tahun, Tentang, judul_peraturan, jabatan_penetap,
# sumber_identitas, validasi_metadata, judul_perlu_cek) ditulis ulang. Kolom pasal/ayat tidak disentuh.
# Hasil: CSV diperbarui di tempat + OUTPUT_FOLDER/laporan_metadata.csv. Tidak boleh bersamaan dengan
# MODE_PERIKSA_ULANG.
MODE_PERBAIKI_METADATA = False
KOLOM_IDENTITAS = ['Jenis/Bentuk Peraturan', 'Nomor', 'Tahun', 'Tentang', 'judul_peraturan', 'jabatan_penetap',
                   'sumber_identitas', 'validasi_metadata', 'judul_perlu_cek']

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

COLUMNS = [
    'ID_Dokumen', 'Jenis/Bentuk Peraturan', 'Pemrakarsa', 'Nomor', 'Tahun',
    'Tentang', 'judul_peraturan', 'jabatan_penetap', 'Menimbang', 'Mengingat',
    'tanggal_penetapan', 'tanggal_penetapan_iso',
    'tanggal_pengundangan', 'tanggal_pengundangan_iso',
    'tempat_penetapan', 'pejabat_yang_menetapkan', 'nomor_pengundangan', 'pejabat_pengundangan',
    'judul_dokumen', 'status_regulasi', 'catatan_parsing',
    'sumber_identitas', 'validasi_metadata', 'judul_perlu_cek',
    'BUKU', 'BAB', 'BAGIAN', 'PARAGRAF', 'NO_PASAL', 'ISI_PASAL',
    'RINCIAN_PASAL_LEVEL_1', 'RINCIAN_PASAL_LEVEL_2', 'RINCIAN_PASAL_LEVEL_3', 'RINCIAN_PASAL_LEVEL_4',
    'NO_AYAT', 'ISI_AYAT',
    'RINCIAN_AYAT_LEVEL_1', 'RINCIAN_AYAT_LEVEL_2', 'RINCIAN_AYAT_LEVEL_3', 'RINCIAN_AYAT_LEVEL_4'
]

class DocTimeout(BaseException):
    """Dilempar saat satu dokumen melebihi TIMEOUT_DOKUMEN. Turunan BaseException agar
    tidak tertelan oleh 'except Exception' di dalam pustaka PDF."""


def _on_alarm(signum, frame):
    raise DocTimeout()


# ==========================================
# HELPER NILAI BARIS CSV
# ==========================================
def val(row, *keys):
    """Ambil nilai string pertama yang tidak kosong dari beberapa kemungkinan nama kolom.
    Float bulat (123.0) dikembalikan sebagai '123'."""
    for k in keys:
        v = row.get(k, None)
        if v is None:
            continue
        if not isinstance(v, str) and pd.isna(v):
            continue
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        s = str(v).strip()
        if s and s.lower() != 'nan':
            return s
    return ''

# ==========================================
# FUNGSI PEMBERSIH NOISE GLOBAL
# ==========================================
def sanitize_text(text):
    # v2: awalan nomor halaman HARUS di awal baris. Versi lama memakai (?:^|\s) sehingga
    #     "Pasal 4\n2019, No. 1269" kehilangan angka 4 (heading Pasal di akhir halaman, ID 32768).
    # v3 (P2): kop "2019, No. 1269 -5-" hanya dihapus bila menempati SATU BARIS PENUH.
    #     Versi v2 menghapusnya di mana saja, sehingga kalimat "Surat Edaran Menteri Tahun 2019, No. 12
    #     tentang ..." kehilangan "2019, No. 12".
    header_regex = (r'^[ \t]*(?:-?[ \t]*\d{1,3}[ \t]*-?[ \t]*)?\d{4},\s*No\.\s*\d+'
                    r'(?:\s*-[ \t]*\d{1,3}[ \t]*-|[ \t]+\d{1,3})?[ \t]*$')

    # POLA WATERMARK MUTAN & NORMAL
    watermark_cacat = r'(w+\.+p+e+r+a+t+u+r+a+n+\.+g+o+\.+i+d+|w+\.+d+j+p+p+\.+k+e+m+e+n+k+u+m+h+a+m+\.+g+o+\.+i+d+|w+\.+d+j+p+p+\.+d+e+p+k+u+m+h+a+m+\.+g+o+\.+i+d+)'
    url_pattern = r'(https?://[^\s()]+|www\.[^\s()]+|' + watermark_cacat + r')'

    def url_replacer(match):
        url = match.group(0)
        start_pos = match.start()

        context_before = text[max(0, start_pos - 60):start_pos]

        if re.search(r'\b(laman|domain|website|situs|melalui|alamat|link|web|http|https|aplikasi|portal)[\s\n\r,;:.\-]*$', context_before, re.IGNORECASE):
            return url

        is_watermark = re.search(r'(peraturan\.go\.id|djpp\.kemenkumham\.go\.id|djpp\.depkumham\.go\.id|' + watermark_cacat + ')', url, re.IGNORECASE)

        if is_watermark:
            return ""

        return url

    text = re.sub(url_pattern, url_replacer, text, flags=re.IGNORECASE)
    # v3 (P5): penanda ayat berspasi "( 2 )", "( 2)", "(2 )" -> "(2)". Tanpa ini regex_ayat tidak mengenali
    #     ayat (temuan ID 22243, 22245, 28107: 127 penanda, 30892, 32200, ...).
    text = re.sub(r'\(\s*(\d{1,3})\s*\)', r'(\1)', text)
    # v3 (P6): penomoran rincian tanpa spasi di awal baris "1.Pengaduan", "a.Kepala" -> "1. Pengaduan".
    #     Tanpa ini rincian tidak dikenali dan menyatu ke ISI_PASAL (temuan ID 34974, 30886, 34947).
    text = re.sub(r'(?m)^([ \t]*(?:\d{1,3}|[a-z]{1,2})\.)(?=[A-Z])', r'\1 ', text)
    text = re.sub(header_regex, '', text, flags=re.IGNORECASE | re.MULTILINE)
    # v3 (P1): hanya nomor halaman berbentuk "- 5 -" yang dihapus di sini. Angka polos ("5") dihapus
    #     per halaman di buang_nomor_halaman() (baris pertama/terakhir halaman saja), karena baris yang
    #     hanya berisi angka bisa bagian kalimat: "paling banyak\n15\norang".
    text = re.sub(r'^[ \t]*-[ \t]*\d{1,3}[ \t]*-[ \t]*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'([^\n])\s+(\(\d+\)\s+[A-Z])', r'\1\n\2', text)
    text = re.sub(r'\n{2,}', '\n', text)

    return text.strip()

# ==========================================
# v2: NORMALISASI HEADING, JUDUL, KLASIFIKASI, BATANG TUBUH, PASAL 1 IMPLISIT
# ==========================================
RE_HEAD_PASAL_OCR = re.compile(r'^([ \t]*)Pasa[lI1|][ \t]*([0-9lI|O]+)[ \t]*$', re.MULTILINE)
# P14: judul pasal rusak salah ketik/OCR, wajib memuat >= 1 angka arab:
#   "Pasl 56" (24446), "Pasa l 91" (35109), "Pas al 16" (32537), "Psal 29" (21124), "Pasal 4 4" (34322),
#   "Pasal3 5" / "( Pasal 34" (32200). Tanpa tanda baca di akhir ("Pasal 21." = rujukan terpotong baris).
RE_HEAD_PASAL_OCR_LONGGAR = re.compile(
    r'^([ \t]*)[(\[]?[ \t]*P[ \t]*a?[ \t]*s[ \t]*a?[ \t]*[lI1|][ \t]*'
    r'((?=[0-9lI|O \t]*\d)[0-9lI|O][0-9lI|O \t]{0,5}?)[ \t]*$', re.MULTILINE)
RE_HEAD_BAB_OCR = re.compile(r'^([ \t]*)BAB[ \t]*([IVXLC]+)[ \t]*$', re.MULTILINE)
_PETA_DIGIT_OCR = str.maketrans({'l': '1', 'I': '1', '|': '1', 'O': '0'})
# Heading yang menempel di akhir baris setelah tanda baca: "...TAHUN 2020-2024.Pasal 1"
RE_HEADING_MENEMPEL = re.compile(r'(?<=[.;:])[ \t]*((?:Pasal[ \t]+\d+|BAB[ \t]+[IVXLC]+))[ \t]*$', re.MULTILINE)

RE_MENIMBANG = re.compile(r'^\s*Menimbang\b\s*:?\s*(.*?)(?=^\s*Mengingat\b|MEMUTUSKAN)', re.S | re.M)
RE_MENGINGAT = re.compile(r'^\s*Mengingat\b\s*:?\s*(.*?)(?=MEMUTUSKAN)', re.S | re.M)

# Judul perubahan/pencabutan. \s* (bukan \s+) agar tahan teks OCR yang kehilangan spasi.
# Mensyaratkan "atas Peraturan/Keputusan" agar judul induk seperti "Tata Cara Perubahan RPJPD"
# atau "Pendirian, Perubahan, Pembubaran PTN" tidak tertangkap.
RE_JUDUL_PERUBAHAN = re.compile(
    r'PERUBAHAN\s*(?:KE\s*[A-Z]+?(?:\s*(?:BELAS|PULUH))?\s*|KE-?\s*\d+\s*)?ATAS\s*(?:PERATURAN|KEPUTUSAN)',
    re.IGNORECASE)
RE_JUDUL_PENCABUTAN = re.compile(r'PENCABUTAN\s*(?:ATAS\s*)?(?:PERATURAN|KEPUTUSAN)', re.IGNORECASE)
# Klausa penetapan di Menimbang (dikaitkan ke "perlu menetapkan" agar rujukan ke peraturan lama
# yang diganti -- "...tentang Perubahan atas ... sudah tidak sesuai sehingga perlu diganti" -- tidak ikut)
RE_MENIMBANG_PERUBAHAN = re.compile(
    r'perlu\s+(?:menetapkan|mengatur)\s+(?:kembali\s+)?Peraturan\s+(?:\S+\s+){0,12}?tentang\s+'
    r'(Perubahan\s*(?:Ke\w+\s+)?atas|Pencabutan\s+(?:atas\s+)?Peraturan)', re.IGNORECASE)


def normalisasi_heading_ocr(text):
    """'Pasal1'->'Pasal 1', 'Pasa16'->'Pasal 6', 'Pasall'->'Pasal 1', 'BABI'->'BAB I'.
    'Pasal I'/'Pasal II' (angka Romawi pada peraturan perubahan) tidak diubah.
    Return (teks, jumlah_heading_diubah)."""
    n = [0]

    def ganti_pasal(m):
        nomor = re.sub(r'[ \t]+', '', m.group(2))          # P14: "4 4" -> "44"
        if re.fullmatch(r'[IVX]+', nomor):
            return m.group(0)
        angka = nomor.translate(_PETA_DIGIT_OCR)
        if not angka.isdigit():
            return m.group(0)
        baru = f'{m.group(1)}Pasal {int(angka)}'
        if baru != m.group(0):
            n[0] += 1
        return baru

    def ganti_bab(m):
        baru = f'{m.group(1)}BAB {m.group(2)}'
        if baru != m.group(0):
            n[0] += 1
        return baru

    text = RE_HEAD_PASAL_OCR.sub(ganti_pasal, text)
    text = RE_HEAD_PASAL_OCR_LONGGAR.sub(ganti_pasal, text)       # P14
    text = RE_HEAD_BAB_OCR.sub(ganti_bab, text)
    # v3 (P11): "Pasal I" pada peraturan INDUK = "Pasal 1" yang salah ketik/OCR (ID 35494). Peraturan
    #     perubahan memakai Pasal I bersama Pasal II, jadi hanya diubah bila tidak ada "Pasal II".
    if not re.search(r'^[ \t]*Pasal[ \t]+II[ \t]*$', text, re.M):
        text, k = re.subn(r'^([ \t]*)Pasal[ \t]+I[ \t]*$', r'\1Pasal 1', text, flags=re.M)
        n[0] += k
    return text, n[0]


def pisahkan_heading_menempel(text):
    """'...TAHUN 2020-2024.Pasal 1' -> '...TAHUN 2020-2024.' + baris baru 'Pasal 1'."""
    hasil, n = RE_HEADING_MENEMPEL.subn(lambda m: '\n' + re.sub(r'[ \t]+', ' ', m.group(1)), text)
    return hasil, n


def ekstrak_judul(clean_text):
    """Judul resmi dari kepala dokumen: teks setelah 'NOMOR ... TENTANG' sampai 'DENGAN RAHMAT TUHAN'.
    Baris-baris judul digabung, jadi 'PERUBAHAN' dan 'ATAS' yang terpisah baris tetap terbaca."""
    m_men = re.search(r'^\s*Menimbang\b', clean_text, re.M)
    kepala = clean_text[:m_men.start()] if m_men else clean_text[:4000]
    m = (re.search(r'\bNOMOR\b.*?\bTENTANG\b\s*(.*?)\s*DENGAN\s*RAHMAT', kepala, re.S)
         or re.search(r'\bTENTANG\b\s*(.*?)\s*DENGAN\s*RAHMAT', kepala, re.S))
    if not m:
        return ''
    return ' '.join(m.group(1).split())[:600]


# ==========================================
# P17: IDENTITAS DOKUMEN DARI KEPALA PDF (bentuk, jabatan penetap, nomor, tahun, tentang) + VALIDASI CRAWLING
# ==========================================
# Data crawling bisa salah (label "PERATURAN MENTERI" pada Peraturan LAN/BRIN/LIPI/BNP2TKI; nomor Kemenhub
# terpotong "PM"; "41/PMK.03/202"; mojibake "â€œ"; kolom Tentang berisi seluruh kepala dokumen). Kepala PDF
# adalah sumber resmi; crawling hanya cadangan dan pembanding.
_KATA_TUGAS = {'dan', 'atau', 'di', 'ke', 'dari', 'untuk', 'pada', 'yang', 'dengan', 'dalam', 'terhadap',
               'tentang', 'oleh', 'bagi', 'serta', 'sebagai', 'atas', 'antara', 'melalui', 'kepada', 'per'}
_SINGKATAN = {'SNI', 'APEC', 'BOS', 'ASN', 'UPT', 'BUMN', 'BUMD', 'PNBP', 'APBN', 'APBD', 'TNI', 'POLRI', 'NKRI',
              'RI', 'UIN', 'IAIN', 'STAIN', 'PTN', 'PTKIN', 'BLU', 'SDM', 'TIK', 'K3', 'UMKM', 'OSS', 'NIB', 'KEK',
              'LPG', 'BBM', 'DAK', 'PPN', 'PPH', 'PPNBM', 'COVID-19', 'II', 'III', 'IV', 'VI', 'VII', 'VIII', 'IX',
              'XI', 'XII', 'PNS', 'PPPK', 'KUR', 'LKPP', 'BPJS', 'SPBU', 'SMK', 'SMA', 'SMP', 'SD', 'PAUD', 'TK',
              'RPJMN', 'RKP', 'DIPA', 'SPM', 'SP2D', 'NPWP', 'NIK', 'KTP', 'HAM', 'KUHP', 'PMK', 'ESDM', 'DPR',
              'DPD', 'MPR', 'BPK', 'KPK', 'OJK', 'BI', 'LPS', 'BKN', 'BPS', 'BNPB', 'BSSN', 'PLN', 'IUP', 'IUPK',
              'AMDAL', 'UKL-UPL', 'SPPL', 'B3', 'TKDN', 'P3DN', 'SKPD', 'OPD', 'ULP', 'UKPBJ', 'PBJ', 'JDIH', 'SAKTI',
              'RSUP', 'RSUD', 'IAKN', 'ATI', 'PM', 'PMK', 'PERMEN-KP'}


def _kapital(x):
    """'(COMPREHENSIVE' -> '(Comprehensive': huruf pertama yang berupa HURUF dikapitalkan (bukan karakter pertama)."""
    m = re.search(r'[A-Za-z]', x)
    return x if not m else x[:m.start()] + x[m.start()].upper() + x[m.start() + 1:].lower()


def huruf_judul(t, singkatan_dok=frozenset()):
    """Huruf judul (PUEBI): kata tugas kecil kecuali di awal; 'DAN/ATAU' -> 'dan/atau'; '(REIMBURSEMENT)' ->
    '(Reimbursement)'; singkatan dipertahankan kapital bila ada di daftar _SINGKATAN atau di singkatan_dok
    (kata yang di isi dokumen hanya pernah ditulis kapital, mis. 'STIA', 'LAN' pada 21846)."""
    t = re.sub(r'\s+', ' ', t or '').strip()
    if not t:
        return t
    berhuruf = [w for w in t.split() if re.search(r'[A-Za-z]', w)]
    caps = bool(berhuruf) and sum(w.isupper() for w in berhuruf) >= 0.8 * len(berhuruf)
    out = []
    for i, w in enumerate(t.split()):
        inti = re.sub(r'[^\w-]', '', w)
        if inti.upper() in _SINGKATAN or (caps and inti in singkatan_dok) or re.fullmatch(r'[\d/.\-]+[A-Z][\w/.\-]*', w):
            out.append(w.upper() if caps else w)
            continue
        if caps and w.isupper():
            w = '-'.join(_kapital(x) for x in w.split('-'))
            w = '/'.join(_kapital(x) for x in w.split('/')) if '/' in w else w
        if i > 0 and inti.lower() in _KATA_TUGAS:
            w = w.lower()
        elif '/' in w:
            w = '/'.join(x.lower() if re.sub(r'[^\w]', '', x).lower() in _KATA_TUGAS else x for x in w.split('/'))
        out.append(w)
    # P17b: 'dalam negeri' adalah satu kesatuan istilah (Menteri/Kementerian Dalam Negeri, Institut Pemerintahan
    # Dalam Negeri, Tingkat Komponen Dalam Negeri), bukan preposisi 'dalam' + 'Negeri'
    return re.sub(r'\bdalam Negeri\b', 'Dalam Negeri', ' '.join(out))


def singkatan_dokumen(teks_isi):
    """Kata 2-6 huruf yang di isi norma SELALU ditulis kapital (tidak pernah huruf kecil/kapital awal)."""
    # baris yang seluruhnya kapital (judul BAB, kepala) tidak dipakai: 'TATA CARA', 'MAHA ESA' bukan singkatan
    baris = [b for b in (teks_isi or '').split('\n') if re.search(r'[a-z]', b)]
    kata = re.findall(r'\b[A-Za-z][A-Za-z0-9]*\b', '\n'.join(baris))
    biasa = {w.lower() for w in kata if not w.isupper()}
    tugas = {k.upper() for k in _KATA_TUGAS}
    return frozenset(w for w in kata if w.isupper() and 2 <= len(w) <= 6 and w not in tugas and w.lower() not in biasa)


def perbaiki_mojibake(s):
    """'â€œVeteranâ€' (UTF-8 terbaca sebagai cp1252) -> '“Veteran”'."""
    s = s or ''
    if not re.search('â€|Ã.|Â', s):
        return s
    try:
        return s.encode('cp1252', errors='strict').decode('utf-8')
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    try:
        return s.encode('latin-1', errors='strict').decode('utf-8')
    except (UnicodeEncodeError, UnicodeDecodeError):
        rep = {'â€œ': '“', 'â€\x9d': '”', 'â€': '”', 'â€™': '’', 'â€˜': '‘', 'â€“': '–', 'â€”': '—', 'Â': ''}
        for a, b in sorted(rep.items(), key=lambda x: -len(x[0])):     # pola terpanjang dahulu
            s = s.replace(a, b)
        return s


def _ocr_kepala(t):
    """Perbaikan OCR khusus kepala dokumen (huruf kapital): 'MENTER!' -> 'MENTERI', 'DAR!' -> 'DARI',
    'JNDONESIA' -> 'INDONESIA', 'MASA ESA' -> 'MAHA ESA'."""
    t = re.sub(r'(?<=[A-Z])!(?=[A-Z\s,.]|$)', 'I', t)
    t = re.sub(r'\bJNDONESIA\b', 'INDONESIA', t)
    t = re.sub(r'\bMASA\s+ESA\b', 'MAHA ESA', t)
    t = re.sub(r'(?<=[A-Z])l(?=[A-Z])', 'I', t)          # P17b: 'WlLAYAH' -> 'WILAYAH' (28311)
    return t


def _rapi(t):
    t = re.sub(r'\s+', ' ', t or '').strip()
    t = re.sub(r'\s*/\s*', '/', t)                       # "NASIONAL/ KEPALA", "197 /PMK.06/2019"
    t = re.sub(r',(?=[A-Za-z])', ', ', t)                # "DAGANG,KANDUNGAN" -> "DAGANG, KANDUNGAN"
    t = re.sub(r'\s+([,.;:)])', r'\1', t)
    t = re.sub(r'([(])\s+', r'\1', t)
    return re.sub(r'[\s(\[]+$', '', t).strip(' ,;')     # sisa "(" di akhir judul (32200)


_RE_RI = re.compile(r'\s*REPUBLIK\s*INDONESIA\s*', re.I)

# P17b: nomor pada lapisan teks PDF sering memuat SISA TEMPLAT/OCR di belakang nomor yang sah (18+ dokumen):
#   '11 TAHUN 2025……….', '8 TAHUN 2023.', '64 TAHUN` 2024', '38TAHUN 2020', '24 TAHUN 2022HUN 2018',
#   'PM 76 TAHUN 2021PM 17 TAHUN 2021', '130 TAHUN 2023 /PMK.07/2021', '201/PMK.07/202219',
#   '39/PMK.03/20172016', '55/PMK.01/2017 /PMK.01/2017', 'P.22/.../3/2017 P.72/Menlhk/Setjen/Kum.1/8/2016'.
# Aturan: nomor sah = POLA PERTAMA dari kiri; apa pun sesudahnya = sisa (dicatat di validasi_metadata).
#   R1  [PM|KM|P.]<angka>[huruf] TAHUN <yyyy>        -> nomor '<angka>', tahun yyyy
#   R2  <kode>/.../<yyyy>  (tahun = 4 digit PERTAMA sesudah garis miring yang berupa 19xx/20xx)
_RE_NOMOR_R1 = re.compile(r'^((?:[A-Z]{1,4}\.?\s?)?\d{1,4}[A-Z]?)[\s.,]*TAHUN\W*((?:19|20)\d{2})', re.I)   # '3.TAHUN 2024' (13324)
_RE_NOMOR_R2 = re.compile(r'^([A-Za-z0-9.\-]+(?:/[A-Za-z0-9.\-]+)*?/((?:19|20)\d{2}))')


def urai_nomor(no_raw):
    """Return (nomor, tahun, sisa). sisa = teks yang dibuang di belakang nomor sah ('' bila bersih)."""
    s = re.sub(r'[…`´’‘\'"]+', ' ', no_raw or '')
    s = _rapi(re.sub(r'\s+', ' ', s))
    m = _RE_NOMOR_R1.match(s)
    if m:
        return m.group(1).strip(), m.group(2), s[m.end():].strip(' .,;:')
    m = _RE_NOMOR_R2.match(s)
    if m:
        return m.group(1), m.group(2), s[m.end():].strip(' .,;:')
    return s.strip(' .,;:'), '', ''


_BULAN = {'januari': 1, 'februari': 2, 'pebruari': 2, 'maret': 3, 'april': 4, 'mei': 5, 'juni': 6, 'juli': 7,
          'agustus': 8, 'september': 9, 'oktober': 10, 'nopember': 11, 'november': 11, 'desember': 12}


def tanggal_penutup(clean_text):
    """(tanggal ditetapkan, tanggal diundangkan) dari bagian penutup naskah, masing-masing (yyyy, mm, dd) atau
    None. Dipakai untuk memvalidasi TAHUN pada kepala PDF (35020: kepala 'NOMOR 2 TAHUN 2016', ditetapkan
    4 Januari 2017, resmi Nomor 2 Tahun 2017)."""
    hasil = []
    for kata in ('Ditetapkan', 'Diundangkan'):
        m = re.search(kata + r'\s+di\s+[A-Za-z]+\s*,?\s*(?:pada\s+)?(?:tanggal\s*)?:?\s*(\d{1,2})\s+([A-Za-z]+)\s+((?:19|20)\d{2})',
                      clean_text or '', re.I)
        b = _BULAN.get(m.group(2).lower()) if m else None
        hasil.append((int(m.group(3)), b, int(m.group(1))) if m and b else None)
    return tuple(hasil)


def identitas_dari_kepala(clean_text):
    """Baca kepala resmi: 'PERATURAN <jabatan/lembaga> NOMOR <nomor> [TAHUN <tahun>] TENTANG <judul> DENGAN
    RAHMAT'. Tahan OCR menempel (13944: 'PERATURANMENTERIPERTAHANANREPUBLIKINDONESIA'). Return dict / {}."""
    m_men = re.search(r'^\s*Menimbang\b', clean_text or '', re.M)
    kepala = _ocr_kepala((clean_text or '')[:m_men.start()] if m_men else (clean_text or '')[:5000])
    # P17b: huruf pertama hilang karena OCR ('ERATURAN MENTERI' 31041) dan 'NOMO 16' (32040) tetap terbaca
    # 'NOMOR13 TAHUN 2017' (36187), 'NOMOR125/PMK.08/2017' (35892): nomor menempel pada kata NOMOR
    for m in re.finditer(r'P?ERATURAN\s*(?P<lem>.{3,250}?)\s*\bNOMOR?(?![A-Za-z])\s*:?\s*(?P<no>.{1,120}?)\s*TENTANG\s*'
                         r'(?P<judul>.+?)\s*DENGAN\s*RAHMAT', kepala, re.S):
        lem = _RE_RI.sub(' ', m.group('lem').replace('\n', ' '))
        lem = _rapi(lem).upper()
        if not re.match(r'(MENTERI|KEPALA|LEMBAGA|BADAN|KOMISI|DEWAN|JAKSA|SEKRETARIS|BERSAMA)', lem):
            continue
        no_raw = _rapi(m.group('no').replace('\n', ' '))
        nomor, tahun, sisa = urai_nomor(no_raw)
        judul = _rapi(m.group('judul').replace('\n', ' '))
        if not nomor or not judul:
            continue
        return {'jabatan': lem, 'nomor': nomor, 'tahun': tahun, 'tentang': judul, 'nomor_mentah': no_raw,
                'nomor_sisa': sisa,
                'bentuk': 'PERATURAN MENTERI' if lem.startswith('MENTERI') else f'PERATURAN {lem.split("/")[0]}'}
    return {}


def nomor_dari_crawling(no_uu, judul_nomor, nomor_kolom=''):
    """Cadangan bila kepala PDF tidak terbaca. Perbaikan bug lama: regex 'NOMOR\\s+([^\\s]+)' hanya
    memungut SATU kata ('NOMOR PM 37 TAHUN 2023' -> 'PM'); kini seluruh teks antara NOMOR dan TAHUN."""
    for src in (no_uu, judul_nomor):
        m = re.search(r'NOMOR\s+(.+?)(?:\s+TAHUN\s+(\d{4}))?\s*$', src or '', re.I)
        if m:
            nomor = _rapi(m.group(1))
            th = m.group(2) or (re.search(r'/(\d{4})$', nomor).group(1) if re.search(r'/(\d{4})$', nomor) else '')
            return nomor, th
    return (nomor_kolom or ''), ''


def _padat(t):
    return re.sub(r'[^A-Z0-9]', '', (t or '').upper())


def bersihkan_tentang_crawling(t):
    """Mojibake diperbaiki; awalan 'PERATURAN ... NOMOR ... TENTANG' (seluruh kepala ikut di kolom Tentang,
    mis. 13944, 10064) dibuang."""
    t = perbaiki_mojibake(t or '')
    m = re.match(r'^\s*PERATURAN\b.*?\bTENTANG\b\s*', t, re.I | re.S)
    if m and len(t) - m.end() > 5:
        t = t[m.end():]
    # P17b: 'Tentang Organisasi ...' (31951), 'RPMK tentang ...' (14099: judul rancangan)
    t = re.sub(r'^\s*(?:R\s?P\w{0,6}|RANCANGAN\b[^,]{0,80}?)?\s*\bTENTANG\b\s+', '', t, flags=re.I)
    return _rapi(t)


def sambung_huruf_lepas(judul, kosakata):
    """OCR memisah huruf terakhir: 'DALAM RANGK A PENANGANAN' (30892) -> 'RANGKA'. Hanya bila gabungannya ada
    di isi dokumen dan potongan pertamanya tidak."""
    ubah = []

    def g(m):
        a, b = m.group(1), m.group(2)
        if (a + b).lower() in kosakata and a.lower() not in kosakata:
            ubah.append(f'{a} {b}->{a}{b}')
            return a + b
        return m.group(0)
    return re.sub(r'\b([A-Za-z]{3,})\s([A-Za-z])\b(?!\.)', g, judul), ubah


def pisah_kata_menempel(judul, kosakata):
    """Kata judul yang TIDAK ada di isi dokumen tetapi bisa dipecah menjadi 2+ kata yang ADA di isi dokumen
    ('WEWENANGPENERBITAN' -> 'WEWENANG PENERBITAN', 'DIPULAU' -> 'DI PULAU'). Aman: kata yang memang ada di
    isi ('DITETAPKAN') tidak pernah dipecah; potongan harus >= 4 huruf atau kata tugas.
    Return (judul_baru, daftar_perubahan)."""
    ubah = []

    def pecah(w):
        n = len(w)
        best = [None] * (n + 1)
        best[0] = []
        for i in range(1, n + 1):
            for j in range(max(0, i - 25), i):
                if best[j] is None:
                    continue
                pot = w[j:i]
                if (len(pot) >= 4 and pot in kosakata) or pot in _KATA_TUGAS:
                    cand = best[j] + [pot]
                    if best[i] is None or len(cand) < len(best[i]):
                        best[i] = cand
        return best[n] if best[n] and len(best[n]) > 1 else None

    out = []
    for tok in judul.split():
        inti = re.sub(r'[^A-Za-z]', '', tok)
        if len(inti) >= 7 and inti.lower() not in kosakata and re.fullmatch(r'[A-Za-z]+', tok.strip(',.;:()"“”')):
            pc = pecah(inti.lower())
            if pc:
                baru = ' '.join(p.upper() if inti.isupper() else p for p in pc)
                tok = tok.replace(inti, baru)
                ubah.append(f'{inti}->{baru}')
        out.append(tok)
    return ' '.join(out), ubah


def kosakata_isi(teks_isi, judul_list):
    """Kosakata isi dokumen untuk memvalidasi kata judul. Baris yang memuat kutipan judul (3 kata judul
    berurutan, mis. judul lampiran 'KAWASAN ... TERTENTU DIPULAU') tidak dihitung, agar salah tulis judul
    yang ikut tersalin di isi tidak 'membenarkan' dirinya sendiri (33582)."""
    trigram = set()
    for j in judul_list:
        w = re.findall(r'[A-Z0-9]+', (j or '').upper())
        trigram |= {' '.join(w[i:i + 3]) for i in range(len(w) - 2)}
    kos = set()
    for b in (teks_isi or '').split('\n'):
        w = re.findall(r'[A-Z0-9]+', b.upper())
        if trigram and any(' '.join(w[i:i + 3]) in trigram for i in range(len(w) - 2)):
            continue
        kos |= {x.lower() for x in re.findall(r'[A-Za-z]{2,}', b)}
    return kos


def _skor_judul(t, kosakata):
    """Makin tinggi makin baik: kata yang dikenal isi dokumen, dikurangi karakter OCR rusak."""
    w = re.findall(r'[A-Za-z]+', t)
    dikenal = sum(1 for x in w if x.lower() in kosakata or x.lower() in _KATA_TUGAS)
    return dikenal - 3 * len(re.findall(r'[!|$@#^~]', t))


def tetapkan_identitas(clean_text, teks_isi, crawl):
    """Gabungan identitas resmi dokumen. crawl: dict Pemrakarsa, Tentang, Nomor, Tahun, no_uu, judul_nomor, Jenis.
    Return dict kolom metadata + validasi_metadata (catatan selisih PDF vs crawling) + judul_perlu_cek."""
    import difflib
    pdf = identitas_dari_kepala(clean_text)
    kosakata = kosakata_isi(teks_isi, [pdf.get('tentang', ''), crawl.get('Tentang', '')])
    cat, cek = [], False

    no_c, th_c = nomor_dari_crawling(crawl.get('no_uu', ''), crawl.get('judul_nomor', ''), crawl.get('Nomor', ''))
    th_c = crawl.get('Tahun') or th_c
    if pdf:
        nomor, tahun = pdf['nomor'], pdf['tahun'] or th_c
        if pdf.get('nomor_sisa'):                      # P17b: sisa templat/OCR di belakang nomor dibuang
            cat.append(f'nomor kepala PDF "{pdf["nomor_mentah"]}" -> "{nomor}" (sisa "{pdf["nomor_sisa"]}" dibuang)')
        if not re.fullmatch(r'(?:[A-Za-z]{1,4}\.?\s?)?\d{1,4}[A-Za-z]?|[A-Za-z0-9.\-]+(?:/[A-Za-z0-9.\-]+)*/(?:19|20)\d{2}', nomor):
            cek = True
            cat.append(f'nomor tidak berpola baku: "{nomor}"')
        pc, pn = _padat(no_c), _padat(nomor)
        if pc != pn:
            # selisih yang dapat dijelaskan: crawling terpotong ('41/PMK.03/202') atau tanpa awalan 'PM'
            tanpa_awalan = lambda x: re.sub(r'^[A-Z]{1,4}(?=\d)', '', x)      # 'PM 8' / 'pmk26' (14070)
            wajar = (pn.startswith(pc) and len(pc) >= len(pn) - 3) or tanpa_awalan(pn) == tanpa_awalan(pc)
            cat.append(f'nomor crawling "{no_c}" -> PDF "{nomor}"' + ('' if wajar else ' (TIDAK COCOK)'))
            cek = cek or not wajar
        # P17b: TAHUN divalidasi dengan tanggal penetapan di bagian penutup naskah
        tetap, undang = tanggal_penutup(clean_text)
        if tetap and undang and tetap > undang:
            cat.append(f'tanggal penetapan {tetap} sesudah pengundangan {undang} (salah tulis naskah): diabaikan')
            tetap = None
        if tetap and tahun and int(tahun) != tetap[0]:
            if '/' in nomor:                            # tahun melekat di nomor kode -> tidak diubah
                cek = True
                cat.append(f'tahun nomor {tahun} != tahun penetapan {tetap[0]} (perlu cek)')
            else:
                cat.append(f'tahun kepala PDF {tahun} != tahun penetapan {tetap[0]}: dipakai {tetap[0]}')
                tahun = str(tetap[0])
        if th_c and tahun and str(th_c) != tahun:
            cat.append(f'tahun crawling {th_c} -> {tahun}')
        bentuk = pdf['bentuk']
        jabatan = pdf['jabatan']
        # jabatan menempel OCR (13944 'MENTERIPERTAHANAN'): pakai versi berspasi dari crawling bila isinya sama
        pem = re.sub(r'^KEMENTERIAN\s+', 'MENTERI ', (crawl.get('Pemrakarsa') or '').upper())
        if _padat(pem) == _padat(jabatan) and pem.count(' ') > jabatan.count(' '):
            jabatan = pem                                   # 13944 'MENTERIPERTAHANAN' -> 'MENTERI PERTAHANAN'
        elif re.search(r'[A-Z]{12,}', jabatan):
            jabatan, ubah_j = pisah_kata_menempel(jabatan, kosakata)
            if ubah_j:
                cat.append('jabatan menempel dipisah: ' + ', '.join(ubah_j))
        jenis_c = (crawl.get('Jenis') or '').upper()
        if jenis_c and bentuk != jenis_c:
            cat.append(f'bentuk crawling "{jenis_c}" -> PDF "{bentuk}"')
    else:
        nomor, tahun = no_c, th_c
        bentuk = (crawl.get('Jenis') or '').upper()
        jabatan = re.sub(r'^KEMENTERIAN\s+', 'MENTERI ', (crawl.get('Pemrakarsa') or '').upper())
        cat.append('kepala PDF tidak terbaca: identitas dari crawling')
        cek = True
        if re.search(r'/\d{1,3}$', nomor):
            cat.append(f'nomor crawling tampak terpotong: "{nomor}"')

    # ---- tentang ----
    t_pdf = pdf.get('tentang', '')
    t_crw = bersihkan_tentang_crawling(crawl.get('Tentang', ''))
    if (crawl.get('Tentang') or '') and perbaiki_mojibake(crawl['Tentang']) != crawl['Tentang']:
        cat.append('Tentang crawling: karakter rusak (mojibake) diperbaiki')
    if t_pdf:
        t_pdf, ubah_h = sambung_huruf_lepas(t_pdf, kosakata)
        if ubah_h:
            cat.append('huruf terlepas disambung: ' + ', '.join(ubah_h))
    if t_pdf and t_crw:
        # P17b: kepala PDF = sumber utama. Crawling hanya dipakai bila kata-katanya SAMA dengan PDF (urutan &
        # jumlah) dan PDF memuat lebih banyak kata rusak (OCR). Crawling dengan kata tambahan ('RPMK tentang',
        # 'Tentang ...', 'Produk atau Jasa' untuk 'PRODUK/JASA') tidak pernah menggantikan PDF.
        w_p = re.findall(r'[a-z0-9]+', t_pdf.lower()); w_c = re.findall(r'[a-z0-9]+', t_crw.lower())
        rusak = lambda t: sum(1 for x in re.findall(r'[A-Za-z]+', t) if x.lower() not in kosakata
                              and x.lower() not in _KATA_TUGAS) + 3 * len(re.findall(r'[!|$@#^~]', t))
        if _padat(t_pdf) == _padat(t_crw) and len(w_c) > len(w_p) and rusak(t_crw) < rusak(t_pdf):
            tentang = t_crw                              # huruf identik, hanya spasi OCR hilang (13944)
            cat.append('Tentang: kata menempel OCR di kepala PDF, dipakai crawling (huruf identik)')
        elif len(w_p) == len(w_c) and difflib.SequenceMatcher(None, w_p, w_c).ratio() >= 0.8 and rusak(t_crw) < rusak(t_pdf):
            tentang = t_crw
            cat.append('Tentang: kata rusak OCR di kepala PDF, dipakai crawling yang sama isinya')
        else:
            tentang = t_pdf
            mirip = difflib.SequenceMatcher(None, _padat(t_pdf), _padat(t_crw)).ratio()
            if mirip < 0.9:
                cat.append(f'Tentang crawling berbeda dari PDF (kemiripan {mirip:.2f}): dipakai PDF')
    else:
        tentang = t_pdf or t_crw
    tentang, ubah = pisah_kata_menempel(tentang, kosakata)
    if ubah:
        cat.append('kata menempel dipisah: ' + ', '.join(ubah))
    sisa = [w for w in re.findall(r'[A-Za-z]{16,}', tentang) if w.lower() not in kosakata]
    if sisa or re.search(r'[!|$@#^~]', tentang):
        cek = True
        cat.append('judul masih perlu cek: ' + ', '.join(sisa or [tentang[:60]]))
    if not tentang or not nomor:
        cek = True

    sd = singkatan_dokumen(teks_isi)
    nt = f'Nomor {nomor}' + ('' if (not tahun or re.search(r'/' + tahun + r'$', nomor)) else f' Tahun {tahun}')
    judul_lengkap = re.sub(r'\s+', ' ', f'Peraturan {huruf_judul(jabatan, sd)} {nt} tentang {huruf_judul(tentang, sd)}').strip()
    return {'Jenis/Bentuk Peraturan': bentuk, 'jabatan_penetap': jabatan, 'Nomor': nomor, 'Tahun': tahun,
            'Tentang': tentang, 'judul_peraturan': judul_lengkap, 'sumber_identitas': 'PDF' if pdf else 'crawling',
            'validasi_metadata': '; '.join(cat), 'judul_perlu_cek': cek}


def klasifikasi_regulasi(judul, menimbang, tentang_meta=''):
    """Aturan keputusan v2 (lihat docstring modul)."""
    mj = RE_JUDUL_PERUBAHAN.search(judul) or RE_JUDUL_PENCABUTAN.search(judul)
    mm = RE_MENIMBANG_PERUBAHAN.search(menimbang or '')
    catatan_meta = ''
    meta_ubah = bool(RE_JUDUL_PERUBAHAN.search(tentang_meta or '') or RE_JUDUL_PENCABUTAN.search(tentang_meta or ''))
    if mj:
        jenis = 'pencabutan' if mj.group(0).upper().startswith('PENCABUTAN') else 'perubahan'
        status, alasan = FOLDER_PERUBAHAN, f'judul dokumen memuat "{mj.group(0)}"'
        if not meta_ubah:
            catatan_meta = 'metadata Tentang tidak menyebut perubahan/pencabutan'
    elif mm:
        jenis, status = 'perubahan?', FOLDER_CEK
        alasan = (f'Menimbang memuat "...tentang {mm.group(1)}..." tetapi judul dokumen tidak'
                  + ('' if judul else ' (judul tidak terbaca)'))
    elif not judul and not menimbang:
        jenis, status, alasan = 'tidak_diketahui', FOLDER_CEK, 'judul dan Menimbang tidak terbaca dari dokumen'
    else:
        jenis, status = 'induk', FOLDER_INDUK
        alasan = 'judul dan Menimbang tidak menyebut perubahan/pencabutan' + ('' if judul else ' (judul tidak terbaca)')
        if meta_ubah:
            catatan_meta = 'metadata Tentang menyebut perubahan, dokumen tidak'
    return {'status': status, 'jenis': jenis, 'alasan': alasan, 'catatan_metadata': catatan_meta,
            'judul_perubahan': bool(mj), 'menimbang_perubahan': bool(mm),
            'klausa_menimbang': mm.group(0)[-160:] if mm else ''}


def buang_nomor_halaman(teks):
    """v3 (P1): hapus nomor halaman polos ('5', '- 5 -') HANYA bila menjadi baris pertama atau terakhir
    halaman. Dipanggil per halaman sebelum teks halaman digabung."""
    if not teks:
        return teks
    baris = teks.split('\n')
    pola = re.compile(r'^[ \t]*-?[ \t]*\d{1,3}[ \t]*-?[ \t]*$')
    while baris and not baris[0].strip():
        baris.pop(0)
    if baris and pola.match(baris[0]):
        baris.pop(0)
    while baris and not baris[-1].strip():
        baris.pop()
    if baris and pola.match(baris[-1]):
        baris.pop()
    return '\n'.join(baris)


_RE_HEADING_AWAL = re.compile(r'^[ \t]*(BAB[ \t]+[IVXLC]+|Pasal[ \t]+\d+)[ \t]*$', re.M)


def potong_batang_tubuh(text):
    """Ambil batang tubuh: setelah kalimat 'Menetapkan : PERATURAN ... .' (setelah MEMUTUSKAN).
    Return (teks_batang_tubuh, berhasil). Bila gagal, teks utuh dikembalikan (perilaku lama).

    v3 (P4): titik akhir kalimat Menetapkan dicari HANYA sebelum judul BAB/Pasal pertama.
    Versi v2 mengambil titik pertama dalam 900 karakter; bila kalimat Menetapkan tidak diakhiri titik,
    titik itu berada di dalam Pasal 1 sehingga isi Pasal 1 ikut terbuang.
    Tanpa titik: judul Menetapkan = baris-baris huruf kapital berturut-turut."""
    m = re.search(r'MEMUTUSKAN\s*:?', text)
    if not m:
        return text, False
    sisa = text[m.end():]
    # v3 (P7, dikoreksi P10): label "Menetapkan" ATAU "MENETAPKAN" saja. Versi P7 sebelumnya memakai
    #     IGNORECASE sehingga, bila label tidak terbaca, kata kerja "menetapkan" di dalam pasal
    #     dianggap label dan Pasal 1-8 terbuang (ID 33582). Label juga harus berada SEBELUM judul
    #     BAB/Pasal pertama; bila tidak, dianggap tidak ditemukan (perilaku v2: teks utuh dipakai).
    m0 = re.search(r'Menetapkan\s*:?[ \t]*', sisa) or re.search(r'MENETAPKAN\s*:?[ \t]*', sisa)
    mh0 = _RE_HEADING_AWAL.search(sisa)
    if not m0 or (mh0 and m0.start() > mh0.start()):
        return text, False
    after = sisa[m0.end():]
    mh = _RE_HEADING_AWAL.search(after)
    batas = mh.start() if mh else len(after)
    mt = re.search(r'.{0,900}?\.(?=[ \t]*\n|\s*$)', after[:batas], re.S)
    if mt:
        return after[mt.end():], True
    # tanpa titik: lewati baris judul berhuruf kapital (baris pertama = sisa baris "Menetapkan :")
    baris = after.split('\n')
    pos, i = 0, 0
    while i < len(baris):
        b = baris[i]
        if _RE_HEADING_AWAL.match(b) or (i > 0 and re.search(r'[a-z]', b)) or (i > 0 and not b.strip()):
            break
        pos += len(b) + 1
        i += 1
    return after[pos:], True


_RE_HEAD_STRUKTUR = re.compile(r'^(BUKU\s+KE[A-Z]+|BAB\s+[IVXLC]+|Bagian\s+Ke[a-zA-Z]+(\s+(Belas|Puluh))?|Paragraf\s+\d+)\s*$',
                               re.IGNORECASE)
_RE_HEAD_PASAL = re.compile(r'^Pasal\s+(\d+)\s*$', re.IGNORECASE)


def _baris_isi(s):
    """True bila baris adalah teks norma (bukan judul BAB/Bagian/Paragraf)."""
    if not re.search(r'[a-z]', s):
        return False                                       # huruf kapital semua -> judul BAB
    return bool(re.search(r'[.:;,]\s*$', s) or s[0].islower() or re.match(r'^(\(?\d+[.)]|[a-z][.)])\s', s)
                or len(s) >= 70)


def sisipkan_pasal_1_implisit(body):
    """Bila Pasal pertama di batang tubuh bukan 'Pasal 1' dan ada teks norma sebelumnya,
    sisipkan baris 'Pasal 1' tepat sebelum teks itu (di bawah BAB/Bagian yang berlaku).
    Return (body, disisipkan:bool)."""
    baris = body.split('\n')
    idx_pertama, no_pertama = None, None
    for i, b in enumerate(baris):
        m = _RE_HEAD_PASAL.match(b.strip())
        if m:
            idx_pertama, no_pertama = i, m.group(1)
            break
    if no_pertama == '1':
        return body, False
    batas = idx_pertama if idx_pertama is not None else len(baris)
    for i in range(batas):
        s = baris[i].strip()
        if not s or _RE_HEAD_STRUKTUR.match(s):
            continue
        if _baris_isi(s):
            baris.insert(i, 'Pasal 1')
            return '\n'.join(baris), True
    return body, False


_RE_HEAD_BAB_SAJA = re.compile(r'^BAB\s+[IVXLC]+\s*$')


_RE_PASAL_TANPA_NOMOR = re.compile(r'^[ \t]*Pasal[ \t]*$')
_RE_PASAL_HURUF_LAIN = re.compile(r'^[ \t]*(?i:pasal)[ \t]+\d{1,4}[ \t]*$')   # 'pasal 661' (33127): judul bagi parser
_RE_AYAT_SAH = re.compile(r'^\s*\(\s*(\d{1,2})\s*\)\s')
_RE_AYAT1_OCR = re.compile(r'^(\s*)(\(\s*[lI1]\s*\)?|[lI1]\s*\))(?=\s)')


def perbaiki_penanda_ocr(body):
    """P18 (12 Nov 2026), diverifikasi pada PDF asli. Dua kerusakan penanda yang membuat isi masuk ke tempat
    yang salah (teksnya tetap ada sehingga G2/G4 tidak menangkapnya):
      a. judul 'Pasal' TANPA nomor (32003: BAB III -> 'Pasal' -> (1) ...). Tanpa aturan ini P15 menyisipkan
         'Pasal 3' di atas baris 'Pasal' dan ayat (1) menjadi ISI_PASAL 'Pasal (1) ...'. Diberi nomor n hanya
         bila Pasal sebelumnya n-1 dan Pasal sesudahnya n+1 (atau tidak ada lagi).
      b. penanda ayat (1) rusak OCR pada BARIS PERTAMA pasal: '(l)' (32254, 21 pasal), '1)' (32055),
         '(1 ' (31576). Diganti '(1)' hanya bila pasal itu memuat '(2)' di awal baris dan tidak memuat '(1)'.
    Dokumen berpola perubahan (judul 'Pasal II') tidak disentuh. Return (body, daftar_perubahan)."""
    baris = body.split('\n')
    if any(re.match(r'^\s*Pasal\s+II\s*$', b) for b in baris):
        return body, []
    ubah = []
    nomor = [(i, int(m.group(1))) for i, b in enumerate(baris) for m in [_RE_HEAD_PASAL.match(b.strip())] if m]
    for i, b in enumerate(baris):
        if not _RE_PASAL_TANPA_NOMOR.match(b):
            continue
        seb = [n for idx, n in nomor if idx < i]
        ses = [n for idx, n in nomor if idx > i]
        n = seb[-1] + 1 if seb else 1
        if (seb and (not ses or ses[0] == n + 1)) or (not seb and ses and ses[0] == 2):
            baris[i] = f'Pasal {n}'
            nomor = sorted(nomor + [(i, n)])
            ubah.append(f'Pasal {n}: judul tanpa nomor')
    # c. P19: rujukan 'Pasal n' yang kebetulan jatuh di awal baris sendirian (20940: '...sebagaimana dimaksud
    #    dalam⏎Pasal 17⏎ayat (2) huruf b ...' di dalam Pasal 18) dibaca sebagai judul -> Pasal 17 ganda dan isi
    #    Pasal 18 berpindah. Bukan judul bila SEMUA: baris sesudahnya diawali huruf kecil ('ayat', 'huruf', 'dan',
    #    'sampai dengan'), baris sebelumnya tidak berakhir . ; : dan bukan judul struktur, dan nomornya BUKAN
    #    nomor pasal berikutnya yang diharapkan. Baris itu disambung ke kalimat sebelumnya.
    terakhir, hapus = None, set()
    isi_idx = [k for k, b in enumerate(baris) if b.strip()]
    for pos, i in enumerate(isi_idx):
        m = _RE_HEAD_PASAL.match(baris[i].strip())
        if not m:
            continue
        n = int(m.group(1))
        p_ = baris[isi_idx[pos - 1]].strip() if pos > 0 else ''
        q_ = baris[isi_idx[pos + 1]].strip() if pos + 1 < len(isi_idx) else ''
        if (terakhir is not None and n != terakhir + 1 and re.match(r'^[a-z]', q_) and p_
                and not re.search(r'[.;:]\s*$', p_) and re.search(r'[a-z]', p_)
                and not _RE_HEAD_STRUKTUR.match(p_) and not _RE_HEAD_PASAL.match(p_)):
            baris[isi_idx[pos - 1]] = baris[isi_idx[pos - 1]].rstrip() + ' ' + baris[i].strip()
            hapus.add(i)
            ubah.append(f'rujukan "Pasal {n}" di awal baris bukan judul (sesudah Pasal {terakhir})')
            continue
        terakhir = n
    if hapus:
        baris = [b for k, b in enumerate(baris) if k not in hapus]
    heads = [i for i, b in enumerate(baris) if _RE_HEAD_PASAL.match(b.strip())]
    for h_i, h in enumerate(heads):
        akhir = heads[h_i + 1] if h_i + 1 < len(heads) else len(baris)
        # '(1)' sesudah baris berakhiran 'ayat' adalah rujukan terpotong baris ('pada ayat⏎(1) ...'), bukan ayat (P9)
        ay = {int(m.group(1)) for k in range(h + 1, akhir) for m in [_RE_AYAT_SAH.match(baris[k])]
              if m and not re.search(r'\b(ayat|pasal|huruf|angka)\s*$', baris[k - 1], re.I)}
        if 1 in ay or 2 not in ay:
            continue
        j = next((k for k in range(h + 1, akhir) if baris[k].strip()), None)
        if j is None or _RE_HEAD_STRUKTUR.match(baris[j].strip()):
            continue
        m = _RE_AYAT1_OCR.match(baris[j])
        if m:
            ubah.append(f'{baris[h].strip()}: ayat "{m.group(2).strip()}" -> "(1)"')
            baris[j] = m.group(1) + '(1)' + baris[j][m.end():]
    return '\n'.join(baris), ubah


def sisipkan_pasal_tak_tertulis(body):
    """P15: isi di bawah judul BAB yang TIDAK diawali judul Pasal karena penulis naskah lupa menulisnya
    (ID 32168: Pasal 99 -> BAB IX KETENTUAN PERALIHAN -> isi tanpa judul -> BAB X -> Pasal 101).
    Tanpa ini parser menganggap isi itu lanjutan judul BAB dan isinya hilang ketika BAB berikutnya datang.

    Hanya menyisipkan 'Pasal n' bila SEMUA syarat terpenuhi (sengaja ketat agar logika lain tidak berubah):
      1. tepat setelah 'BAB <romawi>' ada >= 1 baris judul berhuruf KAPITAL semua;
      2. lalu ada blok baris yang bukan huruf kapital semua, sampai judul struktur/Pasal berikutnya;
      3. blok itu berupa kalimat norma: >= 6 kata dan diakhiri '.', ';' atau ':';
      4. sudah ada Pasal bernomor arab sebelumnya (n-1), dan Pasal berikutnya bernomor n+1 atau tidak ada
         lagi Pasal sesudahnya (celah tepat satu nomor);
      5. dokumen bukan berpola perubahan (tidak ada judul 'Pasal II').
    Return (body, list_nomor_disisipkan)."""
    baris = body.split('\n')
    if any(re.match(r'^\s*Pasal\s+II\s*$', b) for b in baris):
        return body, []
    no_pasal = [(i, int(m.group(1))) for i, b in enumerate(baris) for m in [_RE_HEAD_PASAL.match(b.strip())] if m]
    sisip = []
    for i, b in enumerate(baris):
        if not _RE_HEAD_BAB_SAJA.match(b.strip()):
            continue
        j = i + 1
        while j < len(baris) and (not baris[j].strip() or
                                  (re.search(r'[A-Z]', baris[j]) and not re.search(r'[a-z]', baris[j]))):
            j += 1
        if j == i + 1 or j >= len(baris):
            continue                                            # syarat 1
        k = j
        while k < len(baris) and not (_RE_HEAD_STRUKTUR.match(baris[k].strip()) or
                                      _RE_HEAD_PASAL.match(baris[k].strip())):
            k += 1
        blok = ' '.join(x.strip() for x in baris[j:k] if x.strip())
        if not blok or len(blok.split()) < 6 or not re.search(r'[.;:]\s*$', blok):
            continue                                            # syarat 2-3
        sebelum = [n for idx, n in no_pasal if idx < i]
        sesudah = [n for idx, n in no_pasal if idx >= k]
        if not sebelum:
            continue                                            # syarat 4 (awal dokumen = urusan Pasal 1 implisit)
        n = sebelum[-1] + 1
        if sesudah and sesudah[0] != n + 1:
            continue                                            # syarat 4: celah harus tepat satu nomor
        sisip.append((j, n))
    for j, n in reversed(sisip):
        baris.insert(j, f'Pasal {n}')
    return '\n'.join(baris), [n for _, n in sisip]


def siapkan_dokumen(raw_text, tentang_meta=''):
    """Pipeline teks v2 (dipakai main() dan bisa diuji terpisah).
    Return dict: clean_text, text_without_footer, body, judul, menimbang, mengingat, klas, catatan(list)."""
    catatan = []
    clean_text = sanitize_text(raw_text)
    clean_text, n_ocr = normalisasi_heading_ocr(clean_text)
    if n_ocr:
        catatan.append(f'heading_ocr_dinormalkan({n_ocr})')
    clean_text, n_tempel = pisahkan_heading_menempel(clean_text)
    if n_tempel:
        catatan.append(f'heading_menempel_dipisah({n_tempel})')

    # v3 (P3): batas akhir batang tubuh. Versi v2 memotong di kemunculan PERTAMA salah satu frasa
    #     (tanpa membedakan huruf besar/kecil) di mana saja, sehingga norma "... ditetapkan di Jakarta oleh
    #     pejabat ..." memotong SELURUH pasal sesudahnya. Kini: utamakan "Agar setiap orang mengetahuinya";
    #     bila tidak ada, "Ditetapkan di"/"Diundangkan di" yang berada di AWAL BARIS dan berhuruf kapital D.
    m_agar = re.search(r'Agar\s+setiap\s+orang\W*\s*m+engetahuinya', clean_text, re.IGNORECASE)
    m_tet = m_agar or re.search(r'^[ \t]*(Ditetapkan|Diundangkan)\s+di\b', clean_text, re.M)
    text_without_footer = clean_text[:m_tet.start()] if m_tet else clean_text

    judul = ekstrak_judul(clean_text)
    if not judul:
        catatan.append('judul_tidak_terbaca')
    m_men = RE_MENIMBANG.search(text_without_footer)
    m_ing = RE_MENGINGAT.search(text_without_footer)
    menimbang = m_men.group(1).strip().replace('\n', ' ') if m_men else ''
    mengingat = m_ing.group(1).strip().replace('\n', ' ') if m_ing else ''
    if not menimbang:
        catatan.append('menimbang_tidak_terbaca')

    klas = klasifikasi_regulasi(judul, menimbang, tentang_meta)

    body, ok = potong_batang_tubuh(text_without_footer)
    if not ok:
        catatan.append('batang_tubuh_tidak_terdeteksi')
    pasal1_implisit = False
    if ok and klas['status'] == FOLDER_INDUK:      # hanya untuk induk; Pasal I/II perubahan tidak disentuh
        body, pasal1_implisit = sisipkan_pasal_1_implisit(body)
        if pasal1_implisit:
            catatan.append('pasal_1_implisit')
    pasal_disisipkan = []
    if ok and klas['status'] == FOLDER_INDUK:      # P18 dulu (judul 'Pasal' tanpa nomor), lalu P15
        body, penanda = perbaiki_penanda_ocr(body)
        if penanda:
            catatan.append(f'penanda_ocr_diperbaiki({len(penanda)}): ' + '; '.join(penanda[:5]))
        body, pasal_disisipkan = sisipkan_pasal_tak_tertulis(body)
    return {'clean_text': clean_text, 'text_without_footer': text_without_footer, 'body': body,
            'judul': judul, 'menimbang': menimbang, 'mengingat': mengingat, 'klas': klas,
            'pasal1_implisit': pasal1_implisit, 'pasal_disisipkan': pasal_disisipkan, 'catatan': catatan}


# ==========================================
# v3: PEMERIKSAAN KECOCOKAN PDF vs CSV  (G2, G4, penomoran_tidak_urut)
# ==========================================
# T_ref (teks pembanding) dibangun TERPISAH dari aturan pembersihan/pemotongan parser, sehingga kesalahan
# pemotongan parser (mis. P3, P4) tetap terlihat sebagai selisih.
_RE_KOP_BARIS = re.compile(r'^[ \t]*(?:-?[ \t]*\d{1,3}[ \t]*-?[ \t]*)?\d{4},\s*No\.\s*\d+'
                           r'(?:\s*-[ \t]*\d{1,3}[ \t]*-|[ \t]+\d{1,3})?[ \t]*$', re.I)
_RE_NOHAL_STRIP = re.compile(r'^[ \t]*-[ \t]*\d{1,3}[ \t]*-[ \t]*$')
_RE_WATERMARK = re.compile(r'(?:https?://)?(?:www\.)?(?:peraturan\.go\.id|djpp\.(?:kemenkumham|depkumham)\.go\.id)\S*', re.I)
_RE_JUDUL_PASAL = re.compile(r'^[ \t]*Pasal[ \t]+(\d+)[ \t]*$')
_RE_JUDUL_STRUKTUR = re.compile(r'^[ \t]*(BAB[ \t]+[IVXLC]+|Pasal[ \t]+\d+)[ \t]*$')
_RE_AGAR = re.compile(r'Agar\s+setiap\s+orang\W*\s*m+engetahuinya', re.I)
_RE_PENANDA_AWAL = re.compile(r'^\s*(?:[a-z]{1,2}|\d{1,3})[.)](?=\s|$|[A-Z])')   # juga "a.Ketua" (lih. P6)
_RE_PENANDA_AYAT = re.compile(r'\(\s*\d{1,3}\s*\)')
# P13: watermark berhuruf ganda (ID 21202) di tengah baris
_RE_WATERMARK_GANDA = re.compile(r'w{2,}\W*p+e+r+a+t+u+r+a+n+\W*g+o+\W*i+d+', re.I)
# P16: baris yang mirip judul pasal (salah ketik/OCR): "Pasl 56", "Pasal3 5", "( Pasal 34", "Pasal56"
_RE_JUDUL_PASAL_LONGGAR = re.compile(
    r'^[ \t]*[(\[•·*\-]?[ \t]*P[ \t]*a?[ \t]*s[ \t]*a?[ \t]*[lI1|i][ \t]*(?=[0-9lIO| \t]*\d)[0-9lIO|][0-9lIO| \t]{0,5}$', re.I)
#   wajib memuat >= 1 angka arab: "Pasal II" (pasal romawi dokumen perubahan) bukan judul rusak
#   tanpa tanda baca di akhir: "Pasal 21." / "Pasal 5)" = rujukan yang terpotong baris ("...dimaksud dalam\nPasal 21.")
_RE_JUDUL_PASAL_SAH = re.compile(r'^[ \t]*Pasal[ \t]+\d+[ \t]*$', re.I)   # termasuk "PASAL 5" (dikenali parser)


def _baris_watermark(b):
    """P13: True bila baris hanya berisi (potongan) watermark www.peraturan.go.id, termasuk versi huruf
    ganda dan baris "w" tunggal di setiap halaman (ID 31164, 31836, 21202)."""
    s = re.sub(r'[^a-z]', '', b.lower())
    if not s:
        return False
    s = re.sub(r'(.)\1+', r'\1', s)            # huruf ganda -> tunggal ("wwwwww" -> "w", "ppeerr" -> "per")
    return 'wperaturangoid'.startswith(s) and s.startswith('w') or 'peraturangoid' in s


def bangun_teks_pembanding(halaman_teks):
    """T_ref: gabungan teks halaman (sudah OCR penanda & buang_nomor_halaman per halaman), tanpa kop/
    nomor halaman satu-baris dan watermark; dari judul BAB/Pasal pertama setelah MEMUTUSKAN sampai
    'Agar setiap orang mengetahuinya'. Return (t_ref, batas_akhir_pasti)."""
    baris = []
    for t in halaman_teks:
        for b in (t or '').split('\n'):
            if _RE_KOP_BARIS.match(b) or _RE_NOHAL_STRIP.match(b) or _baris_watermark(b):   # P13
                continue
            b = _RE_WATERMARK.sub(' ', _RE_WATERMARK_GANDA.sub(' ', b))
            if b.strip():
                baris.append(b)
    teks = '\n'.join(baris)
    teks, _ = normalisasi_heading_ocr(teks)
    teks, _ = pisahkan_heading_menempel(teks)
    m = re.search(r'MEMUTUSKAN', teks)
    sisa = teks[m.end():] if m else teks
    lines = sisa.split('\n')
    mulai = next((i for i, b in enumerate(lines) if _RE_JUDUL_STRUKTUR.match(b)), 0)
    sisa = '\n'.join(lines[mulai:])
    # Akhir T_ref: "Agar setiap orang mengetahuinya" (toleran OCR rusak, mis. 33446 ",mmengetahuinya,");
    # bila tidak ada -> cadangan yang sama dengan parser: "Ditetapkan di"/"Diundangkan di" di awal baris.
    ma = _RE_AGAR.search(sisa) or re.search(r'^[ \t]*(Ditetapkan|Diundangkan)\s+di\b', sisa, re.M)
    return (sisa[:ma.start()] if ma else sisa), bool(ma)


def _token(teks):
    teks = _RE_PENANDA_AYAT.sub(' ', teks.lower())
    return re.findall(r'[a-z0-9]+', teks)


def _token_ref(t_ref):
    out = []
    for b in t_ref.split('\n'):
        if _RE_JUDUL_STRUKTUR.match(b) or _RE_PASAL_TANPA_NOMOR.match(b) or _RE_PASAL_HURUF_LAIN.match(b):
            continue                                         # judul Pasal/BAB pindah ke kolom NO_PASAL/BAB (P18: juga 'Pasal' tanpa nomor)
        b = re.sub(r'^\s*\(\s*[lI1]\s*\)?(?=\s)', ' ', b)  # P18: penanda ayat rusak OCR '(l)', '(1 ' = penanda, bukan kata
        out += _token(_RE_PENANDA_AWAL.sub(' ', b))
    return out


def teks_csv_per_unit(df):
    """Teks CSV disusun ulang dengan DETEKSI PERUBAHAN berurutan (v3, koreksi): tiap baris CSV mengulang
    nilai induknya, jadi sebuah nilai hanya dihitung bila berbeda dari baris sebelumnya ATAU induknya
    berganti. Versi awal membuang duplikat per unit, sehingga sub-rincian kembar di bawah induk berbeda
    ("b. ... 1. kertas kerja ...", "c. ... 1. kertas kerja ...") hanya terhitung sekali -> 'kata hilang'
    palsu (ID 35988: 1.689 kata)."""
    def ok(v):
        return isinstance(v, str) and v != '' and v != 'nan'
    hier = (['BUKU', 'BAB', 'BAGIAN', 'PARAGRAF', 'NO_PASAL', 'ISI_PASAL']
            + [f'RINCIAN_PASAL_LEVEL_{i}' for i in range(1, 5)]
            + ['NO_AYAT', 'ISI_AYAT'] + [f'RINCIAN_AYAT_LEVEL_{i}' for i in range(1, 5)])
    out, prev = [], {}
    for _, r in df.iterrows():
        ganti = False
        for c in hier:
            v = r.get(c)
            v = v if ok(v) else ''
            if ganti or v != prev.get(c, ''):
                ganti = True
                if v and c not in ('NO_PASAL', 'NO_AYAT'):
                    out.append(v)
            prev[c] = v
    return out


def _romawi(s):
    nilai = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100}
    s = s.upper(); tot = 0
    for i, ch in enumerate(s):
        v = nilai.get(ch, 0)
        tot += -v if i + 1 < len(s) and nilai.get(s[i + 1], 0) > v else v
    return tot


def periksa_kecocokan(t_ref, df):
    """Hitung G2 (pasal tidak tertangkap), G4 (kata hilang) dan penomoran_tidak_urut."""
    from collections import Counter
    hasil = {}
    # ---- G2 ----
    judul_ref = [int(m.group(1)) for b in t_ref.split('\n') for m in [_RE_JUDUL_PASAL.match(b)] if m]
    p_ref = set(judul_ref)
    p_csv = set(int(float(x)) for x in df['NO_PASAL'].dropna() if str(x) not in ('', 'nan'))
    g2 = sorted(p_ref - p_csv)
    hasil['pasal_tidak_tertangkap'] = ';'.join(map(str, g2))
    hasil['n_pasal_tidak_tertangkap'] = len(g2)
    # ---- G4 ----
    teks_csv = teks_csv_per_unit(df)
    k_ref = Counter(_token_ref(t_ref))
    k_csv = Counter(w for v in teks_csv for w in _token(_RE_PENANDA_AWAL.sub(' ', v)))
    hilang = k_ref - k_csv
    n_ref = sum(k_ref.values()); n_hil = sum(hilang.values())
    hasil['kata_ref'] = n_ref
    hasil['kata_hilang'] = n_hil
    hasil['contoh_kata_hilang'] = ' '.join(list(hilang.elements())[:20])
    hasil['cakupan_teks'] = round(100 * (n_ref - n_hil) / n_ref, 2) if n_ref else ''
    # baris T_ref yang tidak ditemukan di teks CSV (untuk ditelusuri)
    besar = ' ' + ' '.join(' '.join(_token(_RE_PENANDA_AWAL.sub(' ', v))) for v in teks_csv) + ' '
    baris_hilang = []
    if n_hil:
        for b in t_ref.split('\n'):
            if _RE_JUDUL_STRUKTUR.match(b):
                continue
            tk = _token(_RE_PENANDA_AWAL.sub(' ', b))
            if len(tk) >= 3 and (' ' + ' '.join(tk) + ' ') not in besar:
                baris_hilang.append(b.strip()[:120])
    hasil['baris_hilang'] = ' || '.join(baris_hilang[:5])
    # ---- P16: judul pasal rusak (tidak dikenali parser maupun G2) ----
    rusak = [b.strip() for b in t_ref.split('\n')
             if _RE_JUDUL_PASAL_LONGGAR.match(b) and not _RE_JUDUL_PASAL_SAH.match(b)]
    hasil['judul_pasal_rusak'] = ' | '.join(rusak[:10])
    hasil['n_judul_pasal_rusak'] = len(rusak)
    # ---- penomoran_tidak_urut ----
    cat = []
    if p_ref:
        loncat = sorted(set(range(1, max(p_ref) + 1)) - p_ref - p_csv)
        if loncat:
            cat.append('pasal loncat: ' + ','.join(map(str, loncat[:20])))
        ganda = sorted(k for k, v in Counter(judul_ref).items() if v > 1)
        if ganda:
            cat.append('pasal ganda: ' + ','.join(map(str, ganda[:20])))
        mundur = sum(1 for a, b in zip(judul_ref, judul_ref[1:]) if b < a)
        if mundur:
            cat.append(f'pasal mundur: {mundur}x')
    bab = [re.match(r'\s*BAB\s+([IVXLC]+)', str(v)) for v in df['BAB'].dropna()]
    bab = [m.group(1) for m in bab if m]
    bab_urut = [b for i, b in enumerate(bab) if i == 0 or b != bab[i - 1]]
    nb = [_romawi(b) for b in bab_urut]
    bg = sorted(set(b for b in bab_urut if bab_urut.count(b) > 1), key=_romawi)
    if bg:
        cat.append('BAB ganda: ' + ','.join(bg))
    if nb:
        bl = sorted(set(range(1, max(nb) + 1)) - set(nb))
        if bl:
            cat.append('BAB loncat: ' + ','.join(str(x) for x in bl))
    al = []
    for ps, g in df.groupby('NO_PASAL', sort=False):
        a = [int(float(x)) for x in g['NO_AYAT'].dropna() if str(x) not in ('', 'nan')]
        a = list(dict.fromkeys(a))
        if a and a != list(range(1, len(a) + 1)):
            al.append(f'P{ps}{a}')
    if al:
        cat.append('ayat loncat: ' + ' '.join(al[:10]))
    hasil['penomoran_tidak_urut'] = ' | '.join(cat)
    return hasil


# --- TANGGAL START ---
# ==========================================
# FUNGSI PENYERAGAMAN TANGGAL INDONESIA
# ==========================================
BULAN = {
    'januari': 1, 'jan': 1, 'februari': 2, 'feb': 2, 'pebruari': 2,
    'maret': 3, 'mar': 3, 'april': 4, 'apr': 4, 'mei': 5,
    'juni': 6, 'jun': 6, 'juli': 7, 'jul': 7,
    'agustus': 8, 'agu': 8, 'agt': 8, 'agus': 8, 'ags': 8,
    'september': 9, 'sep': 9, 'sept': 9,
    'oktober': 10, 'okt': 10, 'nopember': 11, 'november': 11, 'nov': 11,
    'desember': 12, 'des': 12,
}
BULAN_NAMA = {
    1: 'Januari', 2: 'Februari', 3: 'Maret', 4: 'April', 5: 'Mei', 6: 'Juni',
    7: 'Juli', 8: 'Agustus', 9: 'September', 10: 'Oktober', 11: 'November', 12: 'Desember'
}

def parse_tanggal(tanggal_input):
    """Mengembalikan (iso, indo).
    iso  : 'YYYY-MM-DD' (untuk pemrosesan mesin)
    indo : 'DD NamaBulan YYYY' (untuk tampilan)
    Format tidak dikenali -> ('', teks_asli) agar bisa diaudit."""
    if tanggal_input is None:
        return '', ''
    if not isinstance(tanggal_input, (pd.Timestamp, datetime)):
        if pd.isna(tanggal_input) or str(tanggal_input).strip().lower() in ('', 'nan', 'nat'):
            return '', ''

    if isinstance(tanggal_input, (pd.Timestamp, datetime)):
        d, m, y = tanggal_input.day, tanggal_input.month, tanggal_input.year
    else:
        s = str(tanggal_input).strip()
        m_iso = re.match(r'^(\d{4})-(\d{2})-(\d{2})', s)
        m_teks = re.match(r'^(\d{1,2})\s+([A-Za-z]+)\.?\s+(\d{4})', s)
        m_slash = re.match(r'^(\d{1,2})[/-](\d{1,2})[/-](\d{4})$', s)
        if m_iso:
            y, m, d = (int(g) for g in m_iso.groups())
        elif m_teks and m_teks.group(2).lower() in BULAN:
            d, y = int(m_teks.group(1)), int(m_teks.group(3))
            m = BULAN[m_teks.group(2).lower()]
        elif m_slash:
            d, m, y = (int(g) for g in m_slash.groups())
        else:
            return '', s

    if not (1 <= m <= 12 and 1 <= d <= 31):
        return '', str(tanggal_input).strip()
    return f"{y:04d}-{m:02d}-{d:02d}", f"{d:02d} {BULAN_NAMA[m]} {y}"
# --- TANGGAL END ---

# ==========================================
# HELPER BLOK PENGESAHAN (Ditetapkan di / Diundangkan di)
# ==========================================
def cari_blok_pengesahan(clean_text):
    """Kembalikan (blok_penetapan, blok_pengundangan) dari batang tubuh peraturan.
    Memakai kemunculan PERTAMA setelah kalimat 'Agar setiap orang mengetahuinya',
    BUKAN kemunculan terakhir: lampiran sering memuat contoh format keputusan
    ('Ditetapkan di Jakarta ... DIREKTUR TEKNIS KEPABEANAN') yang bukan pejabat sebenarnya."""
    m_agar = re.search(r'Agar\s+setiap\s+orang\W*\s*m+engetahuinya', clean_text, re.IGNORECASE)
    mulai = m_agar.start() if m_agar else 0
    i_tet = clean_text.find('Ditetapkan di', mulai)
    if i_tet == -1 and mulai:
        i_tet = clean_text.find('Ditetapkan di')
    i_und = clean_text.find('Diundangkan di', i_tet if i_tet != -1 else mulai)

    blok_tet = blok_und = ''
    if i_tet != -1:
        akhir_tet = i_und if i_und > i_tet else i_tet + 600
        blok_tet = clean_text[i_tet:min(akhir_tet, i_tet + 800)]
    if i_und != -1:
        blok_und = clean_text[i_und:i_und + 800]
        m_akhir = re.search(r'NEGARA\s+REPUBLIK\s+INDONESIA\s+TAHUN[^\n]*', blok_und, re.IGNORECASE)
        if m_akhir:
            blok_und = blok_und[:m_akhir.end()]
    return blok_tet, blok_und


def ekstrak_pejabat(blok):
    """Ambil nama pejabat: baris huruf kapital pertama setelah baris '... REPUBLIK INDONESIA,'.
    Baris 'ttd', 'Ditandatangani secara elektronik', baris jabatan (berakhiran koma), dan
    baris glyph/QR yang terbaca sebagai karakter aneh (mis. Ѽ) dilewati."""
    m = re.search(r'REPUBLIK\s+INDONESIA,?\s*\n', blok)
    if not m:
        return None
    for ln in blok[m.end():].split('\n'):
        ln = ln.strip()
        if len(ln) < 3:
            continue
        if ln.endswith(','):
            continue   # baris jabatan (mis. 'DIREKTUR JENDERAL PAJAK,') bukan nama
        if re.fullmatch(r"[A-Z][A-Z\s.']+", ln):
            return ln.strip()
    return None


# ==========================================
# FUNGSI DOWNLOAD DRIVE TANGGUH
# ==========================================
def download_from_gdrive(url, output_path):
    match = re.search(r'(?:file/d/|id=)([-\w]{25,})', str(url))
    if not match:
        return False

    file_id = match.group(1)

    try:
        gdown.download(id=file_id, output=output_path, quiet=True)
        if os.path.exists(output_path) and os.path.getsize(output_path) > 1000:
            return True
    except Exception:
        pass

    try:
        session = requests.Session()
        download_url = f"https://drive.google.com/uc?export=download&confirm=t&id={file_id}"
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        response = session.get(download_url, headers=headers, stream=True, timeout=30, verify=False)

        if response.status_code == 200 and 'text/html' not in response.headers.get('Content-Type', ''):
            with open(output_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            if os.path.exists(output_path) and os.path.getsize(output_path) > 1000:
                return True
    except Exception:
        pass

    return False

# ==========================================
# BAGIAN PARSE LEGAL DOCUMENT
# ==========================================
def parse_legal_document(text, metadata):
    parsed_data = []

    c_buku = c_bab = c_bagian = c_paragraf = None
    c_pasal_no = c_isi_pasal = None
    c_no_ayat = c_isi_ayat = None
    c_rp1 = c_rp2 = c_rp3 = c_rp4 = None
    c_ra1 = c_ra2 = c_ra3 = c_ra4 = None

    regex_buku = re.compile(r'^BUKU\s+(KE[A-Z]+)\s*$', re.IGNORECASE)
    regex_bab = re.compile(r'^BAB\s+([IXV]+)\s*$', re.IGNORECASE)
    regex_bagian = re.compile(r'^Bagian\s+(Ke[a-zA-Z]+)\s*$', re.IGNORECASE)
    regex_paragraf = re.compile(r'^Paragraf\s+(\d+)\s*$', re.IGNORECASE)
    regex_pasal = re.compile(r'^Pasal\s+(\d+)\s*$', re.IGNORECASE)

    regex_ayat = re.compile(r'^\((\d+)\)\s*(.*)')

    # Deteksi rincian huruf ganda dan triple (aa. bb. aaa.) dengan ^(([a-z])\2*)
    regex_r1 = re.compile(r'^(([a-z])\2*)\.(?![a-zA-Z])\s+(.*)')
    regex_r2 = re.compile(r'^(\d+)\.(?!\d)\s+(.*)')
    regex_r3 = re.compile(r'^(([a-z])\2*)\)(?![a-zA-Z])\s+(.*)')
    regex_r4 = re.compile(r'^(\d+)\)(?!\d)\s+(.*)')

    lines = text.split('\n')

    def get_current_row():
        row = metadata.copy()
        row.update({
            'BUKU': c_buku, 'BAB': c_bab, 'BAGIAN': c_bagian, 'PARAGRAF': c_paragraf,
            'NO_PASAL': c_pasal_no, 'ISI_PASAL': c_isi_pasal,
            'NO_AYAT': c_no_ayat, 'ISI_AYAT': c_isi_ayat,
            'RINCIAN_PASAL_LEVEL_1': c_rp1, 'RINCIAN_PASAL_LEVEL_2': c_rp2,
            'RINCIAN_PASAL_LEVEL_3': c_rp3, 'RINCIAN_PASAL_LEVEL_4': c_rp4,
            'RINCIAN_AYAT_LEVEL_1': c_ra1, 'RINCIAN_AYAT_LEVEL_2': c_ra2,
            'RINCIAN_AYAT_LEVEL_3': c_ra3, 'RINCIAN_AYAT_LEVEL_4': c_ra4
        })
        for k, v in row.items():
            if pd.isna(v) or str(v).strip() == "":
                row[k] = None
        return row

    in_pasal_section = False
    suspend_structure_parsing = False
    prev_line_ends_with_terminal = True
    prev_line = ""
    bab_baris = []          # P15: baris-baris di bawah judul BAB yang sedang aktif (sebelum ada Pasal)
    bab_ada_pasal = True    # P15: True bila BAB aktif sudah memuat >= 1 Pasal (atau belum ada BAB)

    def p15_simpan_isi_bab_tanpa_pasal():
        """P15 (ID 32168): BAB tanpa judul 'Pasal n' sama sekali (penulis lupa menulis 'Pasal 100' di antara
        Pasal 99 dan 101) - isi di bawah judul BAB dulu tertimpa BAB berikutnya dan hilang. Bila ada kalimat isi
        (>= 8 kata, berakhir . ; :), simpan sebagai pasal bernomor pasal sebelumnya + 1.
        Baris judul BAB (huruf kapital semua) tetap menjadi judul BAB."""
        nonlocal c_bab, c_pasal_no, c_isi_pasal, c_no_ayat, c_isi_ayat
        nonlocal c_rp1, c_rp2, c_rp3, c_rp4, c_ra1, c_ra2, c_ra3, c_ra4
        if bab_ada_pasal or not bab_baris or c_pasal_no is None or not str(c_pasal_no).isdigit():
            return
        k = 0
        while k < len(bab_baris) and not re.search(r'[a-z]', bab_baris[k]):
            k += 1                                   # baris judul BAB: tanpa huruf kecil
        isi = ' '.join(bab_baris[k:]).strip()
        if len(isi.split()) < 8 or not re.search(r'[.;:]\s*$', isi):
            return
        c_bab = ' '.join([c_bab.split(' ')[0] + ' ' + c_bab.split(' ')[1]] + bab_baris[:k]) if c_bab else c_bab
        c_pasal_no = str(int(c_pasal_no) + 1)
        c_isi_pasal = isi
        c_no_ayat = c_isi_ayat = None
        c_rp1 = c_rp2 = c_rp3 = c_rp4 = c_ra1 = c_ra2 = c_ra3 = c_ra4 = None
        parsed_data.append(get_current_row())

    for line in lines:
        line = line.strip()
        if not line: continue

        match_buku = regex_buku.match(line)
        match_bab = regex_bab.match(line)
        match_bagian = regex_bagian.match(line)
        match_paragraf = regex_paragraf.match(line)
        match_pasal = regex_pasal.match(line)

        if match_pasal or match_bab or match_bagian or match_buku:
            suspend_structure_parsing = False

        if in_pasal_section and c_no_ayat is None:
            if re.search(r'^(susunan\s+keanggotaan|susunan\s+panitia|anggota\s+terdiri\s+atas)', line, re.IGNORECASE):
                suspend_structure_parsing = True

        if c_pasal_no is None or suspend_structure_parsing:
            match_ayat = match_r1 = match_r2 = match_r3 = match_r4 = None
            is_struct = bool(match_buku or match_bab or match_bagian or match_paragraf or match_pasal)
        else:
            match_ayat = regex_ayat.match(line)
            match_r1 = regex_r1.match(line)
            match_r2 = regex_r2.match(line)
            match_r3 = regex_r3.match(line)
            match_r4 = regex_r4.match(line)
            is_struct = bool(match_buku or match_bab or match_bagian or match_paragraf or
                             match_pasal or match_ayat or match_r1 or match_r2 or match_r3 or match_r4)

        is_prev_header = bool(regex_buku.match(prev_line) or regex_bab.match(prev_line) or
                              regex_bagian.match(prev_line) or regex_paragraf.match(prev_line) or
                              regex_pasal.match(prev_line))

        # v3 (P9): pengecualian "baris sebelumnya berakhir ayat/pasal/huruf/angka" (agar "...pada ayat⏎(1)"
        #     tidak dibaca sebagai ayat baru) kini (a) memakai batas kata \b dan (b) HANYA berlaku untuk
        #     penanda ayat/rincian. Versi v2 tanpa \b dan berlaku juga untuk judul, sehingga judul Pasal sesudah
        #     baris berakhiran "Ulayat", "Tersangka", "Jangka Waktu", "dalam rangka", "Ukuran Huruf" tertelan ke
        #     judul Paragraf/Bagian (ID 35748, 35192, 35571). Judul Pasal/BAB/Bagian selalu satu baris penuh.
        is_judul = bool(match_buku or match_bab or match_bagian or match_paragraf or match_pasal)
        if is_struct and prev_line and not is_judul:
            if re.search(r'\b(ayat|pasal|huruf|angka)\s*$', prev_line, re.IGNORECASE):
                is_struct = False

        is_continuation = (not prev_line_ends_with_terminal) and (not is_prev_header) and (not is_struct)

        prev_line_ends_with_terminal = bool(re.search(r'[.:;,](\s*(dan|atau))?\s*$', line, re.IGNORECASE))

        if is_continuation and in_pasal_section:
            if parsed_data:
                last_row = parsed_data[-1]
                if c_ra4 is not None:
                    c_ra4 += " " + line; last_row['RINCIAN_AYAT_LEVEL_4'] = c_ra4
                elif c_ra3 is not None:
                    c_ra3 += " " + line; last_row['RINCIAN_AYAT_LEVEL_3'] = c_ra3
                elif c_ra2 is not None:
                    c_ra2 += " " + line; last_row['RINCIAN_AYAT_LEVEL_2'] = c_ra2
                elif c_ra1 is not None:
                    c_ra1 += " " + line; last_row['RINCIAN_AYAT_LEVEL_1'] = c_ra1
                elif c_no_ayat is not None:
                    c_isi_ayat = (str(c_isi_ayat) + " " + line) if c_isi_ayat else line
                    last_row['ISI_AYAT'] = c_isi_ayat
                elif c_rp4 is not None:
                    c_rp4 += " " + line; last_row['RINCIAN_PASAL_LEVEL_4'] = c_rp4
                elif c_rp3 is not None:
                    c_rp3 += " " + line; last_row['RINCIAN_PASAL_LEVEL_3'] = c_rp3
                elif c_rp2 is not None:
                    c_rp2 += " " + line; last_row['RINCIAN_PASAL_LEVEL_2'] = c_rp2
                elif c_rp1 is not None:
                    c_rp1 += " " + line; last_row['RINCIAN_PASAL_LEVEL_1'] = c_rp1
                elif c_pasal_no is not None:
                    separator = "\n" if suspend_structure_parsing else " "
                    c_isi_pasal = (str(c_isi_pasal) + separator + line) if c_isi_pasal else line
                    last_row['ISI_PASAL'] = c_isi_pasal
            prev_line = line
            continue

        if is_struct:
            if match_buku or match_bab:
                p15_simpan_isi_bab_tanpa_pasal()      # P15
            if match_buku:
                c_buku = line; in_pasal_section = False
                bab_baris, bab_ada_pasal = [], True
            elif match_bab:
                c_bab = line; c_bagian = c_paragraf = None; in_pasal_section = False
                bab_baris, bab_ada_pasal = [], False
            elif match_bagian:
                c_bagian = line; c_paragraf = None; in_pasal_section = False
                bab_ada_pasal = True                  # P15: hanya BAB langsung tanpa Bagian/Pasal
            elif match_paragraf:
                c_paragraf = line; in_pasal_section = False
            elif match_pasal:
                bab_ada_pasal = True                  # P15
                in_pasal_section = True
                c_pasal_no = match_pasal.group(1)
                c_isi_pasal = c_no_ayat = c_isi_ayat = None
                c_rp1 = c_rp2 = c_rp3 = c_rp4 = None
                c_ra1 = c_ra2 = c_ra3 = c_ra4 = None
                parsed_data.append(get_current_row())
            elif match_ayat:
                c_no_ayat = match_ayat.group(1)
                c_isi_ayat = match_ayat.group(2).strip()
                c_rp1 = c_rp2 = c_rp3 = c_rp4 = None
                c_ra1 = c_ra2 = c_ra3 = c_ra4 = None
                if parsed_data and parsed_data[-1]['NO_AYAT'] is None and parsed_data[-1]['RINCIAN_PASAL_LEVEL_1'] is None and parsed_data[-1]['RINCIAN_PASAL_LEVEL_2'] is None:
                    parsed_data[-1]['NO_AYAT'] = c_no_ayat
                    parsed_data[-1]['ISI_AYAT'] = c_isi_ayat
                else:
                    parsed_data.append(get_current_row())
            elif match_r1:
                if c_no_ayat:
                    c_ra1 = line; c_ra2 = c_ra3 = c_ra4 = None
                    if parsed_data and parsed_data[-1]['RINCIAN_AYAT_LEVEL_1'] is None and parsed_data[-1]['RINCIAN_AYAT_LEVEL_2'] is None:
                        parsed_data[-1]['RINCIAN_AYAT_LEVEL_1'] = c_ra1
                    else: parsed_data.append(get_current_row())
                else:
                    c_rp1 = line; c_rp2 = c_rp3 = c_rp4 = None
                    if parsed_data and parsed_data[-1]['RINCIAN_PASAL_LEVEL_1'] is None and parsed_data[-1]['RINCIAN_PASAL_LEVEL_2'] is None:
                        parsed_data[-1]['RINCIAN_PASAL_LEVEL_1'] = c_rp1
                    else: parsed_data.append(get_current_row())
            elif match_r2:
                if c_no_ayat:
                    c_ra2 = line; c_ra3 = c_ra4 = None
                    if parsed_data and parsed_data[-1]['RINCIAN_AYAT_LEVEL_2'] is None:
                        parsed_data[-1]['RINCIAN_AYAT_LEVEL_2'] = c_ra2
                    else: parsed_data.append(get_current_row())
                else:
                    c_rp2 = line; c_rp3 = c_rp4 = None
                    if parsed_data and parsed_data[-1]['RINCIAN_PASAL_LEVEL_2'] is None:
                        parsed_data[-1]['RINCIAN_PASAL_LEVEL_2'] = c_rp2
                    else: parsed_data.append(get_current_row())
            elif match_r3:
                if c_no_ayat: c_ra3 = line; c_ra4 = None
                else: c_rp3 = line; c_rp4 = None
                parsed_data.append(get_current_row())
            elif match_r4:
                if c_no_ayat: c_ra4 = line
                else: c_rp4 = line
                parsed_data.append(get_current_row())

        else:
            if not in_pasal_section:
                if c_paragraf: c_paragraf += " " + line
                elif c_bagian: c_bagian += " " + line
                elif c_bab:
                    c_bab += " " + line
                    bab_baris.append(line)            # P15
                elif c_buku: c_buku += " " + line
            else:
                if suspend_structure_parsing:
                    c_isi_pasal = (str(c_isi_pasal) + "\n" + line) if c_isi_pasal else line
                    if parsed_data: parsed_data[-1]['ISI_PASAL'] = c_isi_pasal
                elif c_isi_pasal is None and c_no_ayat is None and c_rp1 is None and c_rp2 is None:
                    c_isi_pasal = line
                    if parsed_data and parsed_data[-1]['ISI_PASAL'] is None:
                        parsed_data[-1]['ISI_PASAL'] = c_isi_pasal
                    else:
                        parsed_data.append(get_current_row())
                elif parsed_data:
                    last_row = parsed_data[-1]
                    if c_ra4 is not None:
                        c_ra4 += " " + line; last_row['RINCIAN_AYAT_LEVEL_4'] = c_ra4
                    elif c_ra3 is not None:
                        c_ra3 += " " + line; last_row['RINCIAN_AYAT_LEVEL_3'] = c_ra3
                    elif c_ra2 is not None:
                        c_ra2 += " " + line; last_row['RINCIAN_AYAT_LEVEL_2'] = c_ra2
                    elif c_ra1 is not None:
                        c_ra1 += " " + line; last_row['RINCIAN_AYAT_LEVEL_1'] = c_ra1
                    elif c_no_ayat is not None:
                        c_isi_ayat = (str(c_isi_ayat) + " " + line) if c_isi_ayat else line
                        last_row['ISI_AYAT'] = c_isi_ayat
                    elif c_rp4 is not None:
                        c_rp4 += " " + line; last_row['RINCIAN_PASAL_LEVEL_4'] = c_rp4
                    elif c_rp3 is not None:
                        c_rp3 += " " + line; last_row['RINCIAN_PASAL_LEVEL_3'] = c_rp3
                    elif c_rp2 is not None:
                        c_rp2 += " " + line; last_row['RINCIAN_PASAL_LEVEL_2'] = c_rp2
                    elif c_rp1 is not None:
                        c_rp1 += " " + line; last_row['RINCIAN_PASAL_LEVEL_1'] = c_rp1
                    elif c_pasal_no is not None:
                        c_isi_pasal = (str(c_isi_pasal) + " " + line) if c_isi_pasal else line
                        last_row['ISI_PASAL'] = c_isi_pasal

        prev_line = line

    return pd.DataFrame(parsed_data, columns=COLUMNS)


def baca_filter_id(f):
    """FILTER_ID_FILE boleh berupa:
       - satu ID            : 10108  atau '10108'
       - daftar ID          : [10108, 9446]  atau '10108, 9446'
       - path file .csv     : kolom 'ID' atau 'ID_Dokumen'
       - path file .txt     : satu ID per baris
    Nilai float bulat (10108.0) dinormalkan menjadi '10108'."""
    def norm(x):
        s = str(x).strip()
        return s[:-2] if s.endswith('.0') else s
    if isinstance(f, (int, float)):
        return {norm(int(f))}
    if isinstance(f, (list, tuple, set)):
        return {norm(x) for x in f if str(x).strip()}
    f = str(f).strip()
    if os.path.isfile(f):
        if f.lower().endswith('.csv'):
            _f = pd.read_csv(f, dtype=str, keep_default_na=False)
            _kol = 'ID' if 'ID' in _f.columns else 'ID_Dokumen'
            return {norm(x) for x in _f[_kol] if x.strip()}
        return {norm(l) for l in open(f, encoding='utf-8') if l.strip()}
    if re.fullmatch(r'[\d\s,;]+', f):
        return {norm(x) for x in re.split(r'[\s,;]+', f) if x}
    raise FileNotFoundError(f"FILTER_ID_FILE '{f}' bukan ID dan file tidak ditemukan.")


def _unduh_pdf(row, pdf_filename):
    """Unduh PDF satu baris crawling (Drive, lalu Link Download PDF) - sama dengan main()."""
    drive_link = val(row, 'Link Google Drive')
    alt_link = val(row, 'Link Download PDF')
    if drive_link and 'drive.google.com' in drive_link:
        time.sleep(1)
        if download_from_gdrive(drive_link, pdf_filename):
            return True
    if alt_link and 'http' in alt_link:
        try:
            headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
            r = requests.get(alt_link, stream=True, timeout=30, headers=headers, verify=False)
            if r.status_code == 200:
                with open(pdf_filename, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)
                return os.path.exists(pdf_filename) and os.path.getsize(pdf_filename) > 1000
        except Exception as e:
            print(f"  --> [HTTP Error]: {e}")
    return False


def _baca_halaman(pdf_filename):
    """Teks per halaman untuk T_ref, dengan aturan berhenti dini yang sama dengan main()."""
    halaman_teks, agar_found, hal_pengesahan = [], False, None
    with pdfplumber.open(pdf_filename) as pdf:
        for i, page in enumerate(pdf.pages):
            t = buang_nomor_halaman(extract_text_halaman(page, []))
            halaman_teks.append(t or '')
            page.flush_cache()
            if t:
                if not agar_found and re.search(r'Agar\s+setiap\s+orang\W*\s*m+engetahuinya', t):
                    agar_found = True
                if agar_found and hal_pengesahan is None and re.search(r'Diundangkan\s+di', t):
                    hal_pengesahan = i
            if hal_pengesahan is not None and i > hal_pengesahan:
                break
    return halaman_teks


def crawl_identitas(row):
    """Kolom crawling yang dipakai P17 sebagai cadangan/pembanding."""
    return {'Pemrakarsa': val(row, 'Lembaga / Instansi Pembuat', 'Pemrakarsa'), 'Tentang': val(row, 'Tentang'),
            'Nomor': val(row, 'Nomor'), 'Tahun': val(row, 'Tahun'), 'no_uu': val(row, 'NO UU', 'No UU'),
            'judul_nomor': val(row, 'Judul / Nomor'), 'Jenis': val(row, 'Tipe Dokumen', 'Jenis/Bentuk Peraturan')}


def tulis_identitas_ke_csv(csv_path, idt):
    """P17: timpa kolom identitas pada CSV lama; kolom lain (pasal, ayat, rincian) tidak berubah."""
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    for k in KOLOM_IDENTITAS:
        df[k] = str(idt.get(k, '')) or 'nan'          # sama dengan fillna('nan') pada parsing biasa
    urut = [c for c in COLUMNS if c in df.columns] + [c for c in df.columns if c not in COLUMNS]
    df[urut].to_csv(csv_path, index=False, encoding='utf-8')


def perbaiki_metadata_dokumen(row, id_tabel, csv_path, pdf_filename):
    """MODE_PERBAIKI_METADATA. Return dict baris laporan_metadata.csv."""
    baris = {'ID': id_tabel, 'csv': os.path.relpath(csv_path, OUTPUT_FOLDER)}
    if not _unduh_pdf(row, pdf_filename):
        baris['status'] = 'PDF gagal diunduh (CSV tidak diubah)'
        return baris
    try:
        dok = siapkan_dokumen('\n'.join(_baca_halaman(pdf_filename)), val(row, 'Tentang'))
        idt = tetapkan_identitas(dok['clean_text'], dok['body'], crawl_identitas(row))
        tulis_identitas_ke_csv(csv_path, idt)
        baris.update({k: idt[k] for k in KOLOM_IDENTITAS})
        baris['status'] = 'ok'
    except DocTimeout:
        raise
    except Exception as e:
        baris['status'] = f'error: {e} (CSV tidak diubah)'
    finally:
        if os.path.exists(pdf_filename):
            os.remove(pdf_filename)
    return baris


def periksa_ulang_dokumen(row, id_tabel, csv_path, pdf_filename):
    """MODE_PERIKSA_ULANG: G2/G4/P16 untuk CSV yang sudah ada. Return dict baris laporan."""
    baris = {'ID': id_tabel, 'folder': os.path.relpath(csv_path, OUTPUT_FOLDER).split(os.sep)[0]}
    if not _unduh_pdf(row, pdf_filename):
        baris['status_periksa'] = 'PDF gagal diunduh'
        return baris
    try:
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        t_ref, pasti = bangun_teks_pembanding(_baca_halaman(pdf_filename))
        baris.update(periksa_kecocokan(t_ref, df))
        baris['batas_akhir_tidak_pasti'] = not pasti
        baris['status_periksa'] = 'ok'
    except DocTimeout:
        raise
    except Exception as e:
        baris['status_periksa'] = f'error: {e}'
    finally:
        if os.path.exists(pdf_filename):
            os.remove(pdf_filename)
    return baris


def main():
    if MODE_PERBAIKI_METADATA and MODE_PERIKSA_ULANG:
        print("❌ MODE_PERBAIKI_METADATA dan MODE_PERIKSA_ULANG tidak boleh True bersamaan.")
        return
    # v3: pastikan OCR siap sebelum memproses apa pun
    if TESSERACT:
        print(f"OCR penanda gambar: aktif (tesseract: {TESSERACT})")
    elif WAJIB_OCR:
        print("❌ tesseract TIDAK ditemukan. Proses dihentikan agar dokumen seperti 10108 tidak terbaca salah.\n"
              f"   {petunjuk_tesseract()}\n"
              "   (Untuk uji tanpa OCR, set WAJIB_OCR = False.)")
        return
    else:
        print("⚠️ tesseract tidak ditemukan; WAJIB_OCR=False -> lanjut tanpa OCR. Dokumen terdampak ditandai "
              "'penanda_gambar_TIDAK_diproses(n)' di catatan_parsing.")

    # File dokumen gagal: kolom & isi SAMA dengan CSV sumber (bisa dipakai lagi sebagai input).
    # Alasan kegagalan disimpan terpisah di gagal_parsing_alasan.csv (kolom ID, Keterangan_Gagal).
    gagal_dir = '/kaggle/working' if os.path.exists('/kaggle/working') else '.'
    failed_csv_path = os.path.join(gagal_dir, 'gagal_parsing.csv')
    alasan_csv_path = os.path.join(gagal_dir, 'gagal_parsing_alasan.csv')
    sudah_gagal = set()
    if os.path.exists(failed_csv_path):
        try:
            sudah_gagal = set(pd.read_csv(failed_csv_path, encoding='utf-8-sig', dtype=str,
                                          keep_default_na=False)['ID'])
        except Exception:
            pass

    def log_failed(row, alasan):
        id_gagal = str(row.get('ID', '')).strip()
        if id_gagal and id_gagal in sudah_gagal:      # jangan gandakan baris bila dijalankan ulang
            return
        pd.DataFrame([row.to_dict()], columns=list(row.index)).to_csv(
            failed_csv_path, mode='a', index=False,
            header=not os.path.exists(failed_csv_path), encoding='utf-8-sig')
        pd.DataFrame([{'ID': id_gagal, 'Keterangan_Gagal': alasan}]).to_csv(
            alasan_csv_path, mode='a', index=False,
            header=not os.path.exists(alasan_csv_path), encoding='utf-8-sig')
        if id_gagal:
            sudah_gagal.add(id_gagal)

    if not os.path.exists(INPUT_DIR):
        print(f"Error: folder input '{INPUT_DIR}' tidak ditemukan.")
        if os.path.exists('/kaggle/input'):
            print("Isi /kaggle/input:", os.listdir('/kaggle/input'))
        return

    csv_files = glob.glob(os.path.join(INPUT_DIR, "*.csv"))
    if not csv_files:
        print(f"Tidak ada file CSV yang ditemukan di folder '{INPUT_DIR}'.")
        return

    print(f"Ditemukan {len(csv_files)} file CSV di '{INPUT_DIR}'. Membaca seluruh file...")

    list_df = []
    for f in csv_files:
        try:
            df_temp = pd.read_csv(f, encoding='utf-8-sig', dtype=str, keep_default_na=False)
            # bersihkan BOM / spasi pada nama kolom
            df_temp.columns = [str(c).replace('\ufeff', '').strip() for c in df_temp.columns]
            list_df.append(df_temp)
        except Exception as e:
            print(f"  --> Gagal membaca file {f}: {e}")

    if not list_df:
        print("Tidak ada data CSV yang berhasil dibaca.")
        return

    df_crawling = pd.concat(list_df, ignore_index=True)
    total_all = len(df_crawling)
    print(f"Kolom CSV: {list(df_crawling.columns)}")

    # Batch: iloc mempertahankan label indeks asli sehingga nama file sementara tetap unik
    df_crawling = df_crawling.iloc[START_IDX:END_IDX]
    if FILTER_ID_FILE not in (None, '', []):
        ids = baca_filter_id(FILTER_ID_FILE)
        df_crawling = df_crawling[df_crawling['ID'].astype(str).str.strip().isin(ids)]
        print(f"FILTER_ID_FILE aktif: {len(df_crawling)} dokumen dari {len(ids)} ID yang diminta.")
    print(f"Batch ini memproses baris {START_IDX} s.d. {START_IDX + len(df_crawling)} dari total {total_all}.")

    n_gagal = n_ok = n_skip = 0
    n_status = {}

    def catat_laporan(nama, baris):
        path = os.path.join(OUTPUT_FOLDER, nama)
        pd.DataFrame([baris]).to_csv(path, mode='a', index=False, header=not os.path.exists(path),
                                     encoding='utf-8-sig')
    t_mulai = time.time()
    waktu_unduh = 0.0
    t_doc_start = None
    info_tahap = ''
    list_durasi = []

    pakai_alarm = bool(TIMEOUT_DOKUMEN) and hasattr(signal, 'SIGALRM')
    if pakai_alarm:
        try:
            signal.signal(signal.SIGALRM, _on_alarm)
        except ValueError:          # bukan main thread -> timeout dinonaktifkan
            pakai_alarm = False
    print(f"Timeout per dokumen: {TIMEOUT_DOKUMEN} dtk ({'aktif' if pakai_alarm else 'nonaktif'})")

    def catat_durasi():
        nonlocal t_doc_start
        if t_doc_start is not None:
            d = time.time() - t_doc_start
            list_durasi.append(d)
            print(f"  --> waktu: {d:.1f} dtk" + (f"  ({info_tahap})" if info_tahap else ""))
            t_doc_start = None

    for index, row in df_crawling.iterrows():
        catat_durasi()
        jenis_peraturan = val(row, 'Tipe Dokumen', 'Jenis/Bentuk Peraturan') or 'PERATURAN'

        folder_tipe_safe = re.sub(r'[\\/*?:"<>|]', "_", jenis_peraturan.strip()) or "Lainnya"

        # v2: folder tujuan ditentukan SETELAH klasifikasi (induk / perubahan / cek_manual)

        pemrakarsa = val(row, 'Lembaga / Instansi Pembuat', 'Pemrakarsa').upper()
        no_uu = val(row, 'NO UU', 'No UU')
        judul_nomor = val(row, 'Judul / Nomor')
        tentang = val(row, 'Tentang')

        id_tabel = val(row, 'ID', 'ID_Dokumen') or f'DOC_{index+1}'
        id_dokumen_metadata = id_tabel

        safe_filename = re.sub(r'[\\/*?:"<>|]', "_", id_tabel)
        sudah_ada = [os.path.join(OUTPUT_FOLDER, st, folder_tipe_safe, f"{safe_filename}.csv")
                     for st in (FOLDER_INDUK, FOLDER_PERUBAHAN, FOLDER_CEK)]
        sudah_ada = [p for p in sudah_ada if os.path.exists(p)]
        if MODE_PERBAIKI_METADATA and not sudah_ada:  # P17: folder hasil boleh berstruktur lain (mis. datar)
            sudah_ada = sorted(glob.glob(os.path.join(OUTPUT_FOLDER, '**', f"{safe_filename}.csv"), recursive=True))[:1]
        output_file_name = None
        if sudah_ada and MODE_PERBAIKI_METADATA:      # P17: tulis ulang kolom identitas saja
            print(f"[{index+1}/{total_all}] Perbaiki metadata {safe_filename}")
            t_doc_start = time.time(); info_tahap = ''
            if pakai_alarm:
                signal.alarm(TIMEOUT_DOKUMEN)
            try:
                b = perbaiki_metadata_dokumen(row, id_tabel, sudah_ada[0], f"temp_doc_{index}.pdf")
            except DocTimeout:
                b = {'ID': id_tabel, 'status': f'Timeout >{TIMEOUT_DOKUMEN} dtk (CSV tidak diubah)'}
            finally:
                if pakai_alarm:
                    signal.alarm(0)
            catat_laporan('laporan_metadata.csv', b)
            print(f"  --> {b.get('status')} | {b.get('judul_peraturan', '')[:110]}"
                  + (f"\n      validasi: {b['validasi_metadata']}" if b.get('validasi_metadata') else ''))
            n_ok += 1
            continue
        if MODE_PERBAIKI_METADATA:
            n_skip += 1
            continue
        if sudah_ada and MODE_PERIKSA_ULANG:          # P13/P16: periksa ulang tanpa parsing ulang
            print(f"[{index+1}/{total_all}] Periksa ulang {safe_filename} ({os.path.relpath(sudah_ada[0], OUTPUT_FOLDER)})")
            t_doc_start = time.time(); info_tahap = ''
            if pakai_alarm:
                signal.alarm(TIMEOUT_DOKUMEN)
            try:
                b = periksa_ulang_dokumen(row, id_tabel, sudah_ada[0], f"temp_doc_{index}.pdf")
            except DocTimeout:
                b = {'ID': id_tabel, 'status_periksa': f'Timeout >{TIMEOUT_DOKUMEN} dtk'}
            finally:
                if pakai_alarm:
                    signal.alarm(0)
            catat_laporan('laporan_periksa_ulang.csv', b)
            print(f"  --> {b.get('status_periksa')} | G2={b.get('n_pasal_tidak_tertangkap', '-')} "
                  f"G4={b.get('kata_hilang', '-')} judul_pasal_rusak={b.get('n_judul_pasal_rusak', '-')}")
            n_ok += 1
            continue
        if MODE_PERIKSA_ULANG:
            n_skip += 1                               # belum pernah diparsing -> tidak diproses di mode ini
            continue
        if sudah_ada:
            print(f"[{index+1}/{total_all}] Dokumen {safe_filename} sudah ada ({os.path.relpath(sudah_ada[0], OUTPUT_FOLDER)}), melewati...")
            n_skip += 1
            continue

        # P17: nomor/tahun/bentuk/tentang final ditetapkan dari kepala PDF (tetapkan_identitas) setelah PDF
        # terbaca; crawling hanya cadangan. (Bug lama 'NOMOR\s+([^\s]+)' -> 'PM' sudah dihapus.)

        drive_link = val(row, 'Link Google Drive')
        alt_download_link = val(row, 'Link Download PDF')

        pdf_filename = f"temp_doc_{index}.pdf"
        file_downloaded = False

        t_doc_start = time.time()
        info_tahap = ''
        tahap = 'unduh'
        n_hlm_baca = n_hlm_total = 0
        print(f"\n[{index+1}/{total_all}] Memproses: {safe_filename} (Folder Target: {folder_tipe_safe})...")

        t_dl = time.time()
        if drive_link and 'drive.google.com' in drive_link:
            time.sleep(1)
            file_downloaded = download_from_gdrive(drive_link, pdf_filename)
            if not file_downloaded:
                print("  --> [Drive Warning]: File Drive privat/dibatasi atau tidak merespons.")

        if not file_downloaded and alt_download_link and 'http' in alt_download_link:
            try:
                headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
                response = requests.get(alt_download_link, stream=True, timeout=30, headers=headers, verify=False)
                if response.status_code == 200:
                    with open(pdf_filename, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=8192):
                            f.write(chunk)
                    if os.path.exists(pdf_filename) and os.path.getsize(pdf_filename) > 1000:
                        file_downloaded = True
                else:
                    print(f"  --> [HTTP Status Error]: Status {response.status_code}")
            except Exception as e:
                print(f"  --> [HTTP Error]: {e}")

        dt_dl = time.time() - t_dl
        waktu_unduh += dt_dl
        info_tahap = f"unduh {dt_dl:.1f}"

        if not file_downloaded:
            print("  --> [SKIPPED] PDF gagal diunduh dari seluruh sumber.")
            log_failed(row, 'Gagal unduh PDF')
            n_gagal += 1
            continue

        try:
            if pakai_alarm:
                signal.alarm(TIMEOUT_DOKUMEN)

            tahap = 'pdf'
            t_pdf = time.time()
            raw_text = ""
            log_penanda = []                 # v3: penanda gambar yang dipulihkan
            halaman_teks = []                # v3: teks per halaman untuk T_ref
            n_gambar_penanda = 0             # v3: jumlah gambar penanda di halaman yang dibaca
            agar_found = False
            halaman_pengesahan = None
            with pdfplumber.open(pdf_filename) as pdf:
                n_hlm_total = len(pdf.pages)
                for i, page in enumerate(pdf.pages):
                    # v3: pengganti page.extract_text() -> memulihkan penanda ayat berupa gambar
                    n_gambar_penanda += len(gambar_penanda(page))
                    extracted = extract_text_halaman(page, log_penanda)
                    extracted = buang_nomor_halaman(extracted)      # v3 (P1)
                    halaman_teks.append(extracted or '')            # v3: bahan T_ref (G2/G4)
                    if extracted: raw_text += extracted + "\n"
                    page.flush_cache()
                    n_hlm_baca = i + 1

                    # Berhenti dini: lampiran tidak dipakai (teks dipotong di 'Agar setiap orang
                    # mengetahuinya'). Baca sampai 1 halaman setelah blok 'Diundangkan di'.
                    # Tanpa kalimat penanda tersebut, semua halaman tetap dibaca (aman).
                    if extracted:
                        if not agar_found and re.search(r'Agar\s+setiap\s+orang\W*\s*m+engetahuinya', extracted):
                            agar_found = True
                        if agar_found and halaman_pengesahan is None and re.search(r'Diundangkan\s+di', extracted):
                            halaman_pengesahan = i
                    if halaman_pengesahan is not None and i > halaman_pengesahan:
                        break
            info_tahap += f" | pdf {time.time() - t_pdf:.1f} ({n_hlm_baca}/{n_hlm_total} hlm)"

            tahap = 'olah'
            t_olah = time.time()
            dok = siapkan_dokumen(raw_text, tentang)        # v2: normalisasi + judul + klasifikasi + batang tubuh
            n_lewat = sum(1 for x in log_penanda if x[3] == 'DILEWATI')
            if n_lewat:                                      # v3: halaman bagan/tabel gambar tidak di-OCR
                dok['catatan'].append(f'halaman_banyak_gambar_dilewati({n_lewat})')
            if n_gambar_penanda:                             # v3: jejak audit penanda gambar
                n_sisip = sum(1 for x in log_penanda if x[3] not in ('TIDAK DISISIPKAN', 'DILEWATI'))
                if OCR_TERSEDIA:
                    dok['catatan'].append(f'penanda_gambar_dipulihkan({n_sisip}/{n_gambar_penanda})')
                else:
                    dok['catatan'].append(f'penanda_gambar_TIDAK_diproses({n_gambar_penanda})')
            clean_text = dok['clean_text']

            # Blok pengesahan dibatasi pada batang tubuh (bukan lampiran)
            blok_tet, blok_und = cari_blok_pengesahan(clean_text)

            # ---- Penetapan ----
            tgl_penetapan_iso, tgl_penetapan = parse_tanggal(row.get('Tanggal Penetapan', row.get('tanggal_penetapan', '')))
            tmpt_penetapan = val(row, 'Tempat Penetapan', 'tempat_penetapan')
            if (not tgl_penetapan_iso or not tmpt_penetapan) and blok_tet:
                m_tgl_penetapan = re.search(
                    r'Ditetapkan\s+di\s+([^\n]*)\n?pada\s+tanggal\s*\n?([0-9]+\s+[A-Za-z]+\s+[0-9]{4})',
                    blok_tet, re.IGNORECASE)
                if m_tgl_penetapan:
                    if not tmpt_penetapan:
                        tmpt_penetapan = m_tgl_penetapan.group(1).strip()
                    if not tgl_penetapan_iso:
                        tgl_penetapan_iso, tgl_penetapan = parse_tanggal(m_tgl_penetapan.group(2).strip())

            # ---- Pengundangan ----
            tgl_pengundangan_iso, tgl_pengundangan = parse_tanggal(row.get('Tanggal Pengundangan', row.get('tanggal_pengundangan', '')))
            if not tgl_pengundangan_iso and blok_und:
                m_tgl_pengundangan = re.search(
                    r'Diundangkan\s+di\s+[^\n]*\n?pada\s+tanggal\s*\n?([0-9]+\s+[A-Za-z]+\s+[0-9]{4})',
                    blok_und, re.IGNORECASE)
                if m_tgl_pengundangan:
                    tgl_pengundangan_iso, tgl_pengundangan = parse_tanggal(m_tgl_pengundangan.group(1).strip())

            # ---- Pejabat penetapan ----
            pjbt_menetapkan = val(row, 'Pejabat yang Menetapkan', 'pejabat_yang_menetapkan')
            if not pjbt_menetapkan and blok_tet:
                pjbt_menetapkan = ekstrak_pejabat(blok_tet)

            # ---- Nomor pengundangan (val() sudah menormalkan 123.0 -> '123') ----
            no_pengundangan = val(row, 'Nomor Pengundangan', 'nomor_pengundangan')
            if not no_pengundangan and blok_und:
                m_no_peng = re.search(r'(?:BERITA|LEMBARAN)\s+NEGARA\s+REPUBLIK\s+INDONESIA\s+TAHUN\s+\d+\s+NOMOR\s+(\d+)', blok_und, re.IGNORECASE)
                no_pengundangan = m_no_peng.group(1).strip() if m_no_peng else None

            # ---- Pejabat pengundangan ----
            pjbt_pengundangan = val(row, 'Pejabat Pengundangan', 'pejabat_pengundangan')
            if not pjbt_pengundangan and blok_und:
                pjbt_pengundangan = ekstrak_pejabat(blok_und)

            klas = dok['klas']

            idt = tetapkan_identitas(clean_text, dok['body'], crawl_identitas(row))     # P17
            metadata = {
                'ID_Dokumen': id_dokumen_metadata, 'Jenis/Bentuk Peraturan': idt['Jenis/Bentuk Peraturan'],
                'Pemrakarsa': pemrakarsa, 'Nomor': idt['Nomor'], 'Tahun': idt['Tahun'], 'Tentang': idt['Tentang'],
                'judul_peraturan': idt['judul_peraturan'], 'jabatan_penetap': idt['jabatan_penetap'],
                'sumber_identitas': idt['sumber_identitas'], 'validasi_metadata': idt['validasi_metadata'] or None,
                'judul_perlu_cek': idt['judul_perlu_cek'],
                'Menimbang': dok['menimbang'] or None,
                'Mengingat': dok['mengingat'] or None,
                # Tanpa awalan apostrof: apostrof akan menjadi bagian data di CSV
                'tanggal_penetapan': tgl_penetapan or None,
                'tanggal_penetapan_iso': tgl_penetapan_iso or None,
                'tanggal_pengundangan': tgl_pengundangan or None,
                'tanggal_pengundangan_iso': tgl_pengundangan_iso or None,
                'tempat_penetapan': tmpt_penetapan or None,
                'pejabat_yang_menetapkan': pjbt_menetapkan or None,
                'nomor_pengundangan': no_pengundangan or None,
                'pejabat_pengundangan': pjbt_pengundangan or None,
                'judul_dokumen': dok['judul'] or None,
                'status_regulasi': klas['jenis'],
                'catatan_parsing': '; '.join(dok['catatan']) or None,
            }

            df_parsed = parse_legal_document(dok['body'], metadata)

            # v3: kecocokan PDF vs CSV (G2, G4, penomoran_tidak_urut) -> laporan_klasifikasi.csv
            t_ref, batas_pasti = bangun_teks_pembanding(halaman_teks)
            cocok = periksa_kecocokan(t_ref, df_parsed) if not df_parsed.empty else {}
            cocok['batas_akhir_tidak_pasti'] = not batas_pasti

            # v2: folder tujuan per status
            status_folder = klas['status']
            alasan_cek = [klas['alasan']] if status_folder == FOLDER_CEK else []
            if status_folder == FOLDER_INDUK and dok['pasal1_implisit'] and PASAL1_IMPLISIT_KE_CEK_MANUAL:
                status_folder = FOLDER_CEK
                alasan_cek.append('Pasal 1 tidak tertulis di sumber; teks disisipkan sebagai Pasal 1')
            elif dok['pasal1_implisit']:
                alasan_cek.append('Pasal 1 tidak tertulis di sumber; teks disisipkan sebagai Pasal 1 (tetap di induk)')
            target_folder = os.path.join(OUTPUT_FOLDER, status_folder, folder_tipe_safe)
            os.makedirs(target_folder, exist_ok=True)
            output_file_name = os.path.join(target_folder, f"{safe_filename}.csv")
            info_tahap += f" | olah {time.time() - t_olah:.1f}"

            if not df_parsed.empty:
                df_parsed = df_parsed[[col for col in COLUMNS if col in df_parsed.columns]]
                df_parsed = df_parsed.fillna('nan')
                df_parsed.to_csv(output_file_name, index=False, encoding='utf-8')
                print(f"  --> Terekstrak: {len(df_parsed)} baris hierarki -> {status_folder}/ ({klas['alasan']})")
                catat_laporan('laporan_metadata.csv', {'ID': id_tabel, 'csv': os.path.relpath(output_file_name, OUTPUT_FOLDER),
                              **{k: idt[k] for k in KOLOM_IDENTITAS}, 'status': 'ok'})
                if idt['validasi_metadata']:
                    print(f"      validasi metadata: {idt['validasi_metadata']}")
                n_ok += 1
                n_status[status_folder] = n_status.get(status_folder, 0) + 1
                pasal_list = list(dict.fromkeys(p for p in df_parsed['NO_PASAL'].tolist() if p not in (None, 'nan')))
                catat_laporan('laporan_klasifikasi.csv', {
                    'ID': id_tabel, 'folder': status_folder, 'status_regulasi': klas['jenis'],
                    'alasan': klas['alasan'], 'judul_dokumen': dok['judul'], 'Tentang_metadata': tentang,
                    'catatan_metadata': klas['catatan_metadata'], 'klausa_menimbang': klas['klausa_menimbang'],
                    'pasal_1_implisit': dok['pasal1_implisit'], 'n_pasal': len(set(pasal_list)),
                    'pasal_pertama': pasal_list[0] if pasal_list else '',
                    'catatan_parsing': '; '.join(dok['catatan']),
                    'pasal_disisipkan': ','.join(map(str, dok['pasal_disisipkan'])),   # P15
                    **cocok})
                if alasan_cek:
                    catat_laporan('laporan_cek_manual.csv', {
                        'ID': id_tabel, 'folder': status_folder, 'alasan_cek': ' | '.join(alasan_cek),
                        'judul_dokumen': dok['judul'], 'klausa_menimbang': klas['klausa_menimbang'],
                        'Tentang_metadata': tentang, 'pasal_pertama_asli': '' if not dok['pasal1_implisit'] else
                        (pasal_list[1] if len(pasal_list) > 1 else ''),
                        'hasil_cek_manual': '', 'catatan_pemeriksa': ''})
            else:
                print("  --> [WARNING] Ekstraksi selesai namun menghasilkan 0 baris.")
                log_failed(row, 'Hasil ekstraksi 0 baris')
                n_gagal += 1

        except DocTimeout:
            print(f"  --> [TIMEOUT] melebihi {TIMEOUT_DOKUMEN} dtk pada tahap '{tahap}' "
                  f"(halaman terbaca {n_hlm_baca}/{n_hlm_total}); dicatat sebagai gagal.")
            if output_file_name and os.path.exists(output_file_name):   # buang file setengah jadi
                os.remove(output_file_name)
            log_failed(row, f"Timeout >{TIMEOUT_DOKUMEN} dtk (tahap {tahap}, hlm {n_hlm_baca}/{n_hlm_total})")
            n_gagal += 1
        except Exception as e:
            print(f"  --> [ERROR PDF] Parsing gagal: {e}")
            log_failed(row, f'Error parsing: {str(e)}')
            n_gagal += 1
        finally:
            if pakai_alarm:
                signal.alarm(0)
            if os.path.exists(pdf_filename): os.remove(pdf_filename)

    catat_durasi()

    print(f"\nRingkasan batch {START_IDX}-{END_IDX}: berhasil={n_ok}, gagal={n_gagal}, dilewati={n_skip}")
    print("Per folder: " + ", ".join(f"{k}={v}" for k, v in sorted(n_status.items())))
    print(f"Laporan: {os.path.join(OUTPUT_FOLDER, 'laporan_klasifikasi.csv')} dan laporan_cek_manual.csv")
    waktu_total = time.time() - t_mulai
    n_proses = n_ok + n_gagal
    if n_proses and waktu_total > 0 and list_durasi:
        rata = waktu_total / n_proses
        med = statistics.median(list_durasi)
        lambat = [d for d in list_durasi if d > 60]
        print(f"⏱ Loop {waktu_total/60:.1f} menit untuk {n_proses} dokumen | rata-rata {rata:.1f} dtk | "
              f"median {med:.1f} dtk | unduh {100*waktu_unduh/waktu_total:.0f}% dari waktu")
        print(f"⏱ Dokumen lambat (>60 dtk): {len(lambat)} dari {len(list_durasi)}"
              + (f" (total {sum(lambat)/60:.1f} menit)" if lambat else ""))
        per_10jam = int(36000 / rata)
        print(f"⏱ Perkiraan (rata-rata, termasuk yang lambat): ±{per_10jam} dokumen per 10 jam; "
              f"untuk {total_all} dokumen ≈ {-(-total_all // max(1, int(per_10jam * 0.9)))} batch (margin 10%)")
        print("   Contoh kecil (<100 dokumen) kurang andal untuk perkiraan ini; ulangi pada batch lebih besar.")

    if n_gagal:
        print(f"⚠️ Dokumen gagal tercatat di '{failed_csv_path}' (alasan: '{alasan_csv_path}').")

    if MODE_PERBAIKI_METADATA:
        p = os.path.join(OUTPUT_FOLDER, 'laporan_metadata.csv')
        if os.path.exists(p):
            r = pd.read_csv(p, dtype=str, keep_default_na=False)
            print(f"\nPerbaiki metadata: {len(r)} dokumen | ok: {(r['status'] == 'ok').sum()} | "
                  f"selisih PDF vs crawling: {(r.get('validasi_metadata', '') != '').sum()} | "
                  f"judul_perlu_cek: {(r.get('judul_perlu_cek', '') == 'True').sum()} | "
                  f"bentuk bukan PERATURAN MENTERI: {(r.get('Jenis/Bentuk Peraturan', '') != 'PERATURAN MENTERI').sum()}")
            print(f"Laporan: {p}")
    elif MODE_PERIKSA_ULANG:
        p = os.path.join(OUTPUT_FOLDER, 'laporan_periksa_ulang.csv')
        if os.path.exists(p):
            r = pd.read_csv(p)
            for k in ('n_pasal_tidak_tertangkap', 'kata_hilang', 'n_judul_pasal_rusak'):
                if k in r:
                    r[k] = pd.to_numeric(r[k], errors='coerce')
            print(f"\nPeriksa ulang: {len(r)} dokumen | G2>=1: {(r.get('n_pasal_tidak_tertangkap', 0) >= 1).sum()} | "
                  f"G4>=5: {(r.get('kata_hilang', 0) >= 5).sum()} | judul_pasal_rusak>=1: "
                  f"{(r.get('n_judul_pasal_rusak', 0) >= 1).sum()} | bukan ok: {(r['status_periksa'] != 'ok').sum()}")
            print(f"Laporan: {p}")
    elif ZIP_AT_END and os.path.isdir(OUTPUT_FOLDER):
        zip_base = os.path.join(os.path.dirname(OUTPUT_FOLDER.rstrip('/')) or '.', f"hasil_permen_{START_IDX}_{END_IDX}")
        shutil.make_archive(zip_base, 'zip', OUTPUT_FOLDER)
        shutil.rmtree(OUTPUT_FOLDER)
        print(f"📦 Output di-zip ke '{zip_base}.zip' dan folder aslinya dihapus.")

    print("\n✅ Seluruh proses Iterasi Selesai!")

if __name__ == "__main__":
    main()