# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------------------------------
# English summary (comments, settings and messages below are in Indonesian; see GLOSSARY.md)
# Purpose: audit the extracted principal regulations and keep those fit for the corpus; remove parsing
#   failures, amendments, non-ministerial rules, short documents, duplicates and templates (codes G0-G10).
# Modes: none. Input: extraction CSVs (FOLDER_CSV) and laporan_klasifikasi.csv (FILE_LAPORAN).
# Output: audit_tahap4/lolos/<ID>.csv (1,050 kept), tidak_lolos/<code>/, hasil_audit.csv, tabel1_korpus.csv,
#   ringkasan_audit.txt.
# ----------------------------------------------------------------------------------------------------
"""
TAHAP 1 — LANGKAH 1: AUDIT & PEMISAHAN CSV HASIL EKSTRAK PERMEN (ekstrak_permen_v3.py)

Masukan
  FOLDER_CSV            : folder CSV dokumen induk hasil ekstrak (mis. 'PERATURAN MENTERI HASIL EKSTRAK')
  FILE_LAPORAN          : satu/lebih laporan_klasifikasi.csv dari ekstrak_permen_v3.py. Bila satu ID muncul di
                          beberapa laporan, baris dari file yang DISEBUT BELAKANGAN yang dipakai
                          (mis. hasil perbaikan P14 / P15 menggantikan hasil run utama).
  FILE_DAFTAR_ID        : daftar ID kerja (satu ID per baris), mis. ids_1072.txt. None = semua CSV di FOLDER_CSV.

Prinsip: kesalahan penulisan di naskah sumber TIDAK menggugurkan dokumen; dokumen gugur hanya bila isi
hilang/salah tempat karena parser, atau bila dokumen tidak sesuai ruang lingkup korpus (bukan induk, duplikat).

Kriteria GUGUR (semua dicek; kolom 'kode' = kode pertama menurut urutan di bawah, 'kode_semua' = seluruhnya)
  G0  gagal parsing       : CSV tidak ada / tidak terbaca / tanpa pasal
  G7  bukan induk         : folder laporan != induk, ATAU judul diawali "Perubahan ... atas", ATAU isi pasal
                            memuat kalimat perubahan ("diubah sehingga berbunyi", "diubah sebagai berikut",
                            "diubah dan ditambah", "disisipkan n pasal/ayat/...") -> dokumen yang mengubah
                            peraturan lain (mis. ID 31583, 31323, 11895)
  G10 bukan Peraturan Menteri : kolom 'Jenis/Bentuk Peraturan' hasil P17 (dibaca parser dari kepala PDF,
                            sumber_identitas = PDF) bukan "PERATURAN MENTERI". Untuk CSV lama tanpa kolom
                            P17: pemrakarsa (metadata CSV) tidak memuat kata "KEMENTERIAN" -> peraturan
                            lembaga/badan non-kementerian yang di data crawling ikut berlabel "PERATURAN MENTERI"
                            (mis. 21846 Peraturan LAN, 22592 Peraturan BNP2TKI, 23118 Peraturan BRIN,
                            32708 Peraturan LIPI). Pemrakarsa ganda "KEMENTERIAN .../BADAN ..." tetap Peraturan
                            Menteri (menteri merangkap kepala badan). Saklar: WAJIB_PERATURAN_MENTERI.
  G8  penanda gambar      : catatan 'penanda_gambar_TIDAK_diproses' (OCR tidak tersedia saat parsing)
  G1  dokumen pendek      : unit < MIN_UNIT   (unit = ayat; pasal tanpa ayat = 1 unit; rincian digabung)
  G2  pasal tidak tertangkap : n_pasal_tidak_tertangkap >= 1 (judul "Pasal n" di PDF tidak ada di CSV)
  G4  kata hilang         : kata_hilang >= MIN_KATA_HILANG, KECUALI ID di PENGECUALIAN_G4 (sudah dicek manual:
                            selisih berasal dari naskah sumber, isi utuh)
  G9  laporan tidak sesuai : jumlah pasal di laporan_klasifikasi != di CSV (CSV sudah diganti hasil perbaikan
                            tetapi laporan run perbaikannya belum dimasukkan ke FILE_LAPORAN) -> G2/G4 tidak
                            bisa dipercaya; perbaiki FILE_LAPORAN lalu jalankan ulang
  G6a duplikat crawling   : judul, tahun & nomor sama + isi >= AMBANG_MIRIP sama -> dokumen sama tercatat 2x
  G6b templat             : judul/tahun/nomor beda, isi >= AMBANG_MIRIP sama (mis. Statuta UIN seragam)
      Pada G6a/G6b disisakan 1 wakil: kata_hilang terkecil -> unit terbanyak -> ID terkecil.

PENANDA (tidak menggugurkan; dipakai saat membangun knowledge corpus / sampling / query)
  penomoran_tidak_urut, pasal_ganda, pasal_1_implisit, pasal_disisipkan, judul_pasal_rusak,
  dok_besar (> DOK_BESAR unit), g4_dikecualikan, batas_akhir_tidak_pasti, kedalaman struktur.

Keluaran (FOLDER_OUT)
  lolos/<ID>.csv                    -> masukan Langkah 2 (knowledge corpus)
  tidak_lolos/<kode>/<ID>.csv
  hasil_audit.csv                   1 baris per dokumen (alasan, penanda, statistik)
  daftar_id_lolos.txt
  tabel1_korpus.csv + ringkasan_audit.txt   (Tabel 1 artikel: alur seleksi & deskripsi korpus)
"""
import glob, hashlib, os, re, shutil
import pandas as pd

# ==========================================
# KONFIGURASI
# ==========================================
# Run parser terakhir (hasil_ekstrak_permen_v3_1). Run ulang 32410/32399 ke folder yang sama menambah baris
# ke laporan_klasifikasi.csv yang sama, jadi cukup satu laporan.
FOLDER_CSV = 'hasil_ekstrak_permen_v3_2/induk'
FILE_LAPORAN = [
    'hasil_ekstrak_permen_v3_2/laporan_klasifikasi.csv',
]
FILE_DAFTAR_ID = None                # None = pakai semua CSV di FOLDER_CSV
FOLDER_OUT = 'audit_tahap4'

WAJIB_PERATURAN_MENTERI = True     # G10; False = peraturan lembaga/badan non-kementerian ikut diaudit
MIN_UNIT = 5
MIN_KATA_HILANG = 5
AMBANG_MIRIP = 0.80
DOK_BESAR = 800

# Sudah diperiksa manual: kata "hilang" berasal dari naskah sumber, isi utuh -> tidak digugurkan G4
PENGECUALIAN_G4 = {
    22975: 'naskah memuat Pasal 35 dua kali dengan judul Bagian/Paragraf yang sama (hlm. 30-31); semua teks ada di CSV',
    35370: "naskah memuat judul 'Bagian Ketiga ...' tanpa pasal sebelum BAB XIX; tidak ada isi yang hilang",
}

URUTAN_KODE = ['G0', 'G9', 'G7', 'G10', 'G8', 'G1', 'G2', 'G4', 'G6a', 'G6b']
NAMA_KODE = {
    'G0': 'G0_gagal_parsing', 'G9': 'G9_laporan_tidak_sesuai_csv', 'G7': 'G7_bukan_induk', 'G10': 'G10_bukan_peraturan_menteri', 'G8': 'G8_penanda_gambar_tidak_diproses',
    'G1': 'G1_dokumen_pendek', 'G2': 'G2_pasal_tidak_tertangkap', 'G4': 'G4_kata_hilang',
    'G6a': 'G6a_duplikat_crawling', 'G6b': 'G6b_templat',
}

RE_JUDUL_UBAH = re.compile(r'^\s*perubahan\s+(\w+\s+)?atas\b', re.I)
RE_ISI_UBAH = re.compile(
    r'diubah\s+sehingga\s+berbunyi|diubah\s+sebagai\s+berikut|diubah\s+dan\s+ditambah|'
    r'disisipkan\s+(\d+|satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|sepuluh)\s*(\(\s*\w+\s*\)\s*)?'
    r'(pasal|ayat|huruf|angka|bab|bagian|paragraf)', re.I)
KOSONG = {'', 'nan', 'none', 'nat'}
KOL_ISI = ['ISI_PASAL', 'ISI_AYAT'] + [f'RINCIAN_{a}_LEVEL_{i}' for a in ('PASAL', 'AYAT') for i in range(1, 5)]


def bersih(v):
    s = '' if v is None else str(v).strip()
    return '' if s.lower() in KOSONG else s


def norm_judul(t):
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9 ]', ' ', str(t).lower())).strip()


def baca_laporan(files):
    gabung = None
    for f in files:
        if not f or not os.path.exists(f):
            print(f'[PERINGATAN] laporan tidak ditemukan, dilewati: {f}')
            continue
        d = pd.read_csv(f, dtype={'ID': str})
        d['ID'] = pd.to_numeric(d['ID'], errors='coerce').astype('Int64')
        d = d.dropna(subset=['ID']).drop_duplicates('ID', keep='last')
        d['sumber_laporan'] = f
        gabung = d if gabung is None else pd.concat([gabung[~gabung.ID.isin(d.ID)], d], ignore_index=True)
        print(f'Laporan: {f} ({len(d)} baris)')
    if gabung is None:
        raise SystemExit('Tidak ada laporan_klasifikasi.csv yang terbaca.')
    return gabung.set_index('ID')


def kedalaman(d):
    for kol, n in (('PARAGRAF', 4), ('BAGIAN', 3), ('BAB', 2)):
        if kol in d and (d[kol] != '').any():
            return n
    return 1


def blok_pasal(d):
    """Nomor urut kemunculan pasal (1, 2, ...) per baris CSV. Blok baru dimulai bila:
      a. NO_PASAL berubah dari baris sebelumnya (pasal ganda tidak berurutan, mis. ID 34555: 1..15, 1..11);
      b. NO_PASAL sama tetapi pasal "mulai lagi" (pasal ganda berurutan, mis. ID 22975: Pasal 35 dua kali):
         - dari baris berayat pindah ke baris tanpa ayat yang punya ISI_PASAL sendiri, atau
         - ISI_PASAL berganti ke kalimat lain (bukan perpanjangan kalimat sebelumnya).
      Nomor ayat yang turun TIDAK dipakai: itu kesalahan penomoran ayat di naskah (ID 28123 Pasal 101:
      ayat 6 -> 4), bukan pasal baru."""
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


def unit_dan_sidik(d):
    """Unit = ayat (pasal tanpa ayat = 1 unit), rincian digabung ke induknya, dihitung per BLOK pasal
    (lihat blok_pasal) sehingga pasal bernomor ganda di naskah tetap menjadi unit terpisah.
    Sidik = md5 teks unit (angka dibuang) untuk G6."""
    d = d.assign(_blok=blok_pasal(d), _ayat=d['NO_AYAT'])
    kunci = d['_blok'].astype(str) + '|' + d['_ayat']
    d['_unit'] = (kunci != kunci.shift()).cumsum()      # unit baru tiap (blok, ayat) berubah berurutan:
    n, sidik = 0, set()                                   # dua "ayat (4)" berbeda di satu pasal = 2 unit
    for (_, ay), g in d.groupby(['_unit', '_ayat'], sort=False):
        kol = (['ISI_AYAT'] + [c for c in d if c.startswith('RINCIAN_AYAT')]) if ay else \
              (['ISI_PASAL'] + [c for c in d if c.startswith('RINCIAN_PASAL')])
        teks = ' '.join(dict.fromkeys(v for v in g[kol].values.ravel() if v)).lower()
        w = re.sub(r'[^a-z ]+', ' ', re.sub(r'\d+', ' ', teks)).split()
        n += 1
        if len(w) >= 5:
            sidik.add(hashlib.md5(' '.join(w).encode()).hexdigest())
    return n, sidik


def main():
    os.makedirs(FOLDER_OUT, exist_ok=True)
    LAP = baca_laporan(FILE_LAPORAN)

    file_csv = {}
    for f in glob.glob(os.path.join(FOLDER_CSV, '**', '*.csv'), recursive=True):
        m = re.fullmatch(r'(\d+)\.csv', os.path.basename(f))
        if m:
            file_csv.setdefault(int(m.group(1)), f)
    print(f'CSV di {FOLDER_CSV}: {len(file_csv)}')

    if FILE_DAFTAR_ID:
        daftar = [int(x) for x in open(FILE_DAFTAR_ID).read().split() if x.strip().isdigit()]
        print(f'Daftar ID ({FILE_DAFTAR_ID}): {len(daftar)}')
        di_luar = sorted(set(file_csv) - set(daftar))
        if di_luar:
            print(f'  {len(di_luar)} CSV di folder TIDAK ada di daftar (tidak diaudit): {di_luar}')
    else:
        daftar, di_luar = sorted(file_csv), []

    rows, SIDIK = [], {}
    for ID in sorted(set(daftar)):
        r = {'ID': ID, 'file': file_csv.get(ID, '')}
        lap = LAP.loc[ID] if ID in LAP.index else None
        kode = []
        if lap is None:
            r['keterangan_laporan'] = 'tidak ada di laporan_klasifikasi'
        # ---- baca CSV ----
        d = None
        if not r['file']:
            kode.append(('G0', 'CSV tidak ditemukan'))
        else:
            try:
                d = pd.read_csv(r['file'], dtype=str, keep_default_na=False).apply(lambda c: c.map(bersih))
                d = d[d['NO_PASAL'] != ''].reset_index(drop=True)
                if d.empty:
                    kode.append(('G0', 'tanpa pasal'))
                    d = None
            except Exception as e:
                kode.append(('G0', f'gagal baca: {e}'))
                d = None
        if d is not None:
            m = d.iloc[0]
            n_unit, sidik = unit_dan_sidik(d)
            SIDIK[ID] = sidik
            teks = ' '.join(dict.fromkeys(v for v in d[[c for c in KOL_ISI if c in d]].values.ravel() if v))
            ubah = RE_ISI_UBAH.findall(teks)
            bl = pd.Series(blok_pasal(d))
            pas = d['NO_PASAL'][bl != bl.shift()].tolist()        # NO_PASAL per blok (urut kemunculan)
            r.update(Pemrakarsa=m.get('Pemrakarsa', ''), Tahun=m.get('Tahun', ''), Nomor=m.get('Nomor', ''),
                     Tentang=m.get('Tentang', ''), judul_dokumen=m.get('judul_dokumen', ''),
                     judul_peraturan=m.get('judul_peraturan', ''), judul_perlu_cek=m.get('judul_perlu_cek', ''),
                     kedalaman=kedalaman(d), n_pasal=len(set(pas)), n_blok_pasal=len(pas), n_unit=n_unit,
                     n_baris=len(d), n_kalimat_perubahan=len(ubah),
                     pasal_ganda=len(pas) != len(set(pas)), dok_besar=n_unit > DOK_BESAR)
            judul = r['judul_dokumen'] or r['Tentang']
            if RE_JUDUL_UBAH.match(str(judul)):
                kode.append(('G7', "judul diawali 'Perubahan ... atas'"))
            if ubah:
                kode.append(('G7', f'{len(ubah)} kalimat perubahan di isi pasal'))
            pem = str(r['Pemrakarsa'])
            bentuk = str(m.get('Jenis/Bentuk Peraturan', '')).strip().upper()
            if WAJIB_PERATURAN_MENTERI:
                if str(m.get('sumber_identitas', '')).strip() == 'PDF':          # P17: bentuk dari kepala PDF
                    if bentuk != 'PERATURAN MENTERI':
                        kode.append(('G10', f'kepala PDF: {bentuk}'))
                elif pem and 'KEMENTERIAN' not in pem.upper():                 # CSV lama / kepala tak terbaca
                    kode.append(('G10', f'pemrakarsa bukan kementerian: {pem}'))
            if n_unit < MIN_UNIT:
                kode.append(('G1', f'unit={n_unit}'))
        # ---- dari laporan ----
        if lap is not None:
            g = lambda k, dflt='': lap[k] if k in lap.index and pd.notna(lap[k]) else dflt
            r.update(folder_laporan=g('folder'), status_regulasi=g('status_regulasi'),
                     n_pasal_tidak_tertangkap=int(float(g('n_pasal_tidak_tertangkap', 0) or 0)),
                     kata_hilang=int(float(g('kata_hilang', 0) or 0)), kata_ref=g('kata_ref'),
                     n_judul_pasal_rusak=int(float(g('n_judul_pasal_rusak', 0) or 0)),
                     penomoran_tidak_urut=g('penomoran_tidak_urut'), pasal_1_implisit=g('pasal_1_implisit'),
                     pasal_disisipkan=g('pasal_disisipkan'), batas_akhir_tidak_pasti=g('batas_akhir_tidak_pasti'),
                     catatan_parsing=g('catatan_parsing'), sumber_laporan=g('sumber_laporan'))
            n_lap = pd.to_numeric(g('n_pasal'), errors='coerce')
            if 'n_pasal' in r and pd.notna(n_lap) and int(n_lap) != r['n_pasal']:
                kode.append(('G9', f"laporan ({r['sumber_laporan']}) mencatat {int(n_lap)} pasal, CSV berisi "
                                   f"{r['n_pasal']} pasal -> laporan bukan dari CSV ini; tambahkan laporan run "
                                   f"terbarunya ke FILE_LAPORAN"))
            if str(r['folder_laporan']).lower() != 'induk':
                kode.append(('G7', f"folder laporan = {r['folder_laporan']}"))
            if 'penanda_gambar_TIDAK_diproses' in str(r['catatan_parsing']):
                kode.append(('G8', 'penanda gambar tidak di-OCR'))
            if r['n_pasal_tidak_tertangkap'] >= 1:
                kode.append(('G2', f"pasal tidak tertangkap: {g('pasal_tidak_tertangkap')}"))
            if r['kata_hilang'] >= MIN_KATA_HILANG:
                if ID in PENGECUALIAN_G4:
                    r['g4_dikecualikan'] = PENGECUALIAN_G4[ID]
                else:
                    kode.append(('G4', f"{r['kata_hilang']} kata hilang: {g('contoh_kata_hilang')}"[:300]))
        r['_kode'] = kode
        rows.append(r)

    A = pd.DataFrame(rows)
    A['kode'] = A['_kode'].map(lambda k: min((c for c, _ in k), key=URUTAN_KODE.index) if k else '')
    A['kode_semua'] = A['_kode'].map(lambda k: ';'.join(dict.fromkeys(c for c, _ in k)))
    A['keterangan'] = A['_kode'].map(lambda k: ' | '.join(f'{c}: {t}' for c, t in k))
    A['wakil_ID'] = pd.NA

    # ---- G6a / G6b: hanya di antara dokumen yang lolos G0-G4 ----
    ok = A[A.kode == ''].copy()
    ok['_kh'] = ok['kata_hilang'].fillna(0)
    ok = ok.sort_values(['_kh', 'n_unit', 'ID'], ascending=[True, False, True])
    info = ok.set_index('ID')[['judul_dokumen', 'Tentang', 'Tahun', 'Nomor']].to_dict('index')
    wakil = {}
    urut = ok.ID.tolist()
    for x in urut:
        if x in wakil:
            continue
        wakil[x] = x
        kx = SIDIK.get(x, set())
        if not kx:
            continue
        for y in urut:
            if y in wakil:
                continue
            ky = SIDIK.get(y, set())
            if not ky or min(len(kx), len(ky)) / max(len(kx), len(ky)) < AMBANG_MIRIP:
                continue
            if len(kx & ky) / min(len(kx), len(ky)) >= AMBANG_MIRIP:
                wakil[y] = x
    for y, x in wakil.items():
        if y == x:
            continue
        jy = norm_judul(info[y]['judul_dokumen'] or info[y]['Tentang'])
        jx = norm_judul(info[x]['judul_dokumen'] or info[x]['Tentang'])
        sama = (jy == jx and str(info[y]['Tahun']) == str(info[x]['Tahun'])
                and norm_judul(info[y]['Nomor']) == norm_judul(info[x]['Nomor']))
        ov = len(SIDIK[x] & SIDIK[y]) / min(len(SIDIK[x]), len(SIDIK[y]))
        k = 'G6a' if sama else 'G6b'
        i = A.index[A.ID == y][0]
        A.loc[i, ['kode', 'kode_semua', 'wakil_ID']] = [k, k, x]
        A.loc[i, 'keterangan'] = (f"{k}: {'judul, tahun & nomor sama' if sama else 'judul/tahun/nomor beda'} "
                                  f"dengan {x}; isi sama {ov:.0%}")

    A['lolos'] = A.kode == ''
    A['kode_lengkap'] = A.kode.map(NAMA_KODE).fillna('LOLOS')

    # ---- salin file ----
    dst_ok = os.path.join(FOLDER_OUT, 'lolos')
    for sub in [dst_ok, os.path.join(FOLDER_OUT, 'tidak_lolos')]:
        shutil.rmtree(sub, ignore_errors=True)
    os.makedirs(dst_ok, exist_ok=True)
    for r in A.itertuples():
        if not r.file:
            continue
        dst = dst_ok if r.lolos else os.path.join(FOLDER_OUT, 'tidak_lolos', r.kode_lengkap)
        os.makedirs(dst, exist_ok=True)
        shutil.copy2(r.file, os.path.join(dst, f'{r.ID}.csv'))

    kol = ['ID', 'lolos', 'kode_lengkap', 'kode_semua', 'keterangan', 'wakil_ID', 'Pemrakarsa', 'Tahun', 'Nomor',
           'judul_peraturan', 'judul_perlu_cek',
           'judul_dokumen', 'kedalaman', 'n_pasal', 'n_blok_pasal', 'n_unit', 'n_baris', 'dok_besar', 'pasal_ganda',
           'penomoran_tidak_urut', 'pasal_1_implisit', 'pasal_disisipkan', 'n_judul_pasal_rusak',
           'n_pasal_tidak_tertangkap', 'kata_ref', 'kata_hilang', 'g4_dikecualikan', 'n_kalimat_perubahan',
           'batas_akhir_tidak_pasti', 'folder_laporan', 'catatan_parsing', 'sumber_laporan', 'file']
    A[[c for c in kol if c in A]].to_csv(os.path.join(FOLDER_OUT, 'hasil_audit.csv'), index=False)
    L = A[A.lolos]
    open(os.path.join(FOLDER_OUT, 'daftar_id_lolos.txt'), 'w').write('\n'.join(map(str, L.ID)) + '\n')

    # ---- Tabel 1 & ringkasan ----
    t1 = [('Dokumen dalam daftar kerja', len(A))]
    for k in URUTAN_KODE:
        n = int((A.kode == k).sum())
        if n:
            t1.append((f'  dikeluarkan {NAMA_KODE[k]}', -n))
    t1 += [('Dokumen lolos (korpus beku)', len(L)),
           ('Unit (ayat / pasal tanpa ayat)', int(L.n_unit.sum())),
           ('Pasal', int(L.n_pasal.sum())),
           ('Rata-rata unit per dokumen', round(L.n_unit.mean(), 1) if len(L) else 0),
           ('Median unit per dokumen', float(L.n_unit.median()) if len(L) else 0),
           ('Dokumen dangkal (tanpa Bagian; kedalaman <= 2)', int((L.kedalaman <= 2).sum())),
           ('Dokumen dalam (dengan Bagian/Paragraf)', int((L.kedalaman >= 3).sum())),
           ('Kementerian pemrakarsa' if WAJIB_PERATURAN_MENTERI else 'Kementerian/lembaga pemrakarsa',
            int(L.Pemrakarsa.nunique())),
           ('Rentang tahun', f'{L.Tahun.min()}-{L.Tahun.max()}' if len(L) else ''),
           (f'Dokumen besar (> {DOK_BESAR} unit, tetap lolos)', int(L.dok_besar.sum()))]
    pd.DataFrame(t1, columns=['uraian', 'jumlah']).to_csv(os.path.join(FOLDER_OUT, 'tabel1_korpus.csv'), index=False)

    pen = lambda s: int(s.fillna(False).astype(str).str.lower().isin(['true', '1']).sum())
    lines = [f'{u:<52}{j}' for u, j in t1] + [
        '', 'Penanda pada dokumen LOLOS (tidak menggugurkan):',
        f"  penomoran tidak urut di naskah sumber          : {int((L.penomoran_tidak_urut.fillna('') != '').sum())}",
        f'  pasal bernomor ganda di naskah sumber          : {pen(L.pasal_ganda)}',
        f'  Pasal 1 implisit                               : {pen(L.pasal_1_implisit)}',
        f"  pasal disisipkan (P15)                         : {int((L.pasal_disisipkan.fillna('').astype(str) != '').sum())}",
        f'  judul pasal rusak (P16) >= 1                   : {int((L.n_judul_pasal_rusak.fillna(0) > 0).sum())}',
        f"  G4 dikecualikan (cek manual, kesalahan sumber) : {int(L.get('g4_dikecualikan', pd.Series(dtype=str)).notna().sum())}",
    ]
    if di_luar:
        lines.append(f'\n{len(di_luar)} CSV di {FOLDER_CSV} tidak ada di daftar kerja (tidak diaudit): {di_luar}')
    txt = '\n'.join(lines)
    print('\n' + txt)
    open(os.path.join(FOLDER_OUT, 'ringkasan_audit.txt'), 'w').write(txt + '\n')
    print(f'\nKeluaran: {os.path.abspath(FOLDER_OUT)}')


if __name__ == '__main__':
    main()
