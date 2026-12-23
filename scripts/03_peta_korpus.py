# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------------------------------
# English summary (comments, settings and messages below are in Indonesian; see GLOSSARY.md)
# Purpose: corpus statistics (chapters, parts, subparts, articles, paragraphs, units, structural depth) per
#   regulation, per ministry and per ministry group (Online Resource 1).
# Modes: none. Input: audit_tahap4/lolos/*.csv and hasil_audit.csv (for validation).
# Output: peta_korpus/{peta_dokumen,peta_kementerian,peta_rumpun}.csv, peta_korpus.xlsx, ringkasan_peta.txt.
# ----------------------------------------------------------------------------------------------------
"""
PETA KORPUS PERATURAN MENTERI
  Masukan : folder CSV hasil ekstraksi yang lolos audit (audit_tahap4/lolos, 1.050 dokumen)
  Keluaran: jumlah Permen per kementerian + jumlah BAB, Bagian, Paragraf, Pasal, Ayat per dokumen/kementerian

Cara hitung (sama dengan audit_pemisahan.py, sehingga n_pasal dan n_unit bisa dicocokkan dengan hasil_audit.csv)
  BAB       : judul BAB berbeda yang muncul berurutan (BAB ganda di naskah sumber terhitung 2)
  Bagian    : pasangan (BAB, Bagian) berbeda yang berurutan, Bagian tidak kosong
  Paragraf  : (BAB, Bagian, Paragraf) berbeda yang berurutan, Paragraf tidak kosong
  Pasal     : blok pasal (urut kemunculan; pasal bernomor ganda di naskah terhitung 2) -> n_pasal
              n_pasal_unik = nomor pasal berbeda (sama dengan kolom n_pasal di hasil_audit.csv)
  Ayat      : (blok pasal, nomor ayat) berbeda yang berurutan, nomor ayat tidak kosong
  Pasal tanpa ayat, unit (ayat; pasal tanpa ayat = 1 unit) -> sama dengan n_unit di hasil_audit.csv
  kedalaman : 1 tanpa BAB, 2 BAB, 3 BAB+Bagian, 4 +Paragraf (dangkal = kedalaman <= 2)

Kementerian
  nama_kementerian : kolom Pemrakarsa di CSV, apa adanya (nomenklatur saat peraturan ditetapkan)
  rumpun           : nomenklatur lama/baru digabung (mis. Kemendikbud, Kemendikbudristek, Kemenristekdikti,
                     Kemendikdasmen, Kemendiktisaintek -> "Pendidikan, Kebudayaan, Riset & Teknologi").
                     Pemetaannya di RUMPUN (bawah); nama yang tidak tercantum = rumpun sendiri.

Keluaran (FOLDER_OUT)
  peta_dokumen.csv       1 baris per dokumen
  peta_kementerian.csv   1 baris per nama kementerian
  peta_rumpun.csv        1 baris per rumpun kementerian
  peta_korpus.xlsx       ketiga tabel di atas (bila openpyxl tersedia)
  ringkasan_peta.txt
"""
import glob, os, re
import pandas as pd

# ==========================================
# KONFIGURASI
# ==========================================
FOLDER_CSV = 'Audit Hasil Esktrak/audit_tahap4/lolos'
FILE_AUDIT = 'Audit Hasil Esktrak/audit_tahap4/hasil_audit.csv'   # untuk validasi n_pasal & n_unit; None = lewati
FOLDER_OUT = 'peta_korpus'

# Nomenklatur kementerian yang berganti nama/dipecah/digabung -> satu rumpun. Kunci = Pemrakarsa (huruf kapital).
RUMPUN = {
    'Pendidikan, Kebudayaan, Riset & Teknologi': [
        'KEMENTERIAN PENDIDIKAN DAN KEBUDAYAAN',
        'KEMENTERIAN PENDIDIKAN, KEBUDAYAAN, RISET, DAN TEKNOLOGI',
        'KEMENTERIAN RISET, TEKNOLOGI, DAN PENDIDIKAN TINGGI',
        'KEMENTERIAN PENDIDIKAN TINGGI, SAINS, DAN TEKNOLOGI',
        'KEMENTERIAN PENDIDIKAN DASAR DAN MENENGAH',
        'KEMENTERIAN KEBUDAYAAN'],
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
    'Komunikasi, Informatika & Digital': [
        'KEMENTERIAN KOMUNIKASI DAN INFORMATIKA', 'KEMENTERIAN KOMUNIKASI DAN DIGITAL'],
    'Koperasi & UKM': ['KEMENTERIAN KOPERASI, USAHA KECIL DAN MENENGAH', 'KEMENTERIAN KOPERASI'],
    'Pariwisata & Ekonomi Kreatif': ['KEMENTERIAN PARIWISATA', 'KEMENTERIAN PARIWISATA DAN EKONOMI KREATIF'],
    'Kemenko Kemaritiman, Investasi & Infrastruktur': [
        'KEMENTERIAN KOORDINATOR BIDANG KEMARITIMAN DAN INVESTASI',
        'KEMENTERIAN KOORDINATOR BIDANG KEMARITIMAN',
        'KEMENTERIAN KOORDINATOR BIDANG INFRASTRUKTUR DAN PEMBANGUNAN KEWILAYAHAN'],
    'Kemenko Politik & Keamanan': [
        'KEMENTERIAN KOORDINATOR BIDANG POLITIK, HUKUM, DAN KEAMANAN',
        'KEMENTERIAN KOORDINATOR BIDANG POLITIK DAN KEAMANAN'],
    'Kemenko Pembangunan Manusia & Kebudayaan': [
        'KEMENTERIAN KOORDINATOR BIDANG PEMBANGUNAN MANUSIA DAN KEBUDAYAAN',
        'KEMENTERIAN KOORDINATOR BIDANG PEMBERDAYAAN MASYARAKAT'],
}

# ==========================================
KOSONG = {'', 'nan', 'none', 'nat'}


def bersih(v):
    s = '' if v is None else str(v).strip()
    return '' if s.lower() in KOSONG else s


def nama_baku(p):
    """'KEMENTERIAN PEMUDA DAN OLAHRAGA REPUBLIK INDONESIA' -> tanpa 'REPUBLIK INDONESIA'; spasi rapi."""
    p = re.sub(r'\s+', ' ', p.upper()).strip()
    p = re.sub(r'\s*/\s*', '/', p)
    return re.sub(r'\s+REPUBLIK INDONESIA$', '', p)


PETA_RUMPUN = {nama_baku(n): r for r, daftar in RUMPUN.items() for n in daftar}


def blok_pasal(d):
    """IDENTIK dengan audit_pemisahan.py / bangun_korpus.py."""
    blok, b, prev = [], 0, None
    for r in d[['NO_PASAL', 'NO_AYAT', 'ISI_PASAL']].itertuples(index=False):
        baru = prev is None or r.NO_PASAL != prev.NO_PASAL
        if not baru:
            if not r.NO_AYAT and prev.NO_AYAT and r.ISI_PASAL:
                baru = True
            elif r.ISI_PASAL and prev.ISI_PASAL and not (r.ISI_PASAL.startswith(prev.ISI_PASAL)
                                                       or prev.ISI_PASAL.startswith(r.ISI_PASAL)):
                baru = True
        b += baru
        blok.append(b)
        prev = r
    return blok


def n_berurutan(keys, syarat):
    """Jumlah nilai kunci yang berganti berurutan, hanya baris yang memenuhi syarat."""
    k = keys[syarat]
    return int((k != k.shift()).sum()) if len(k) else 0


def hitung_dokumen(path, doc_id):
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    d.columns = [c.replace('\ufeff', '').strip() for c in d.columns]
    for c in ['BUKU', 'BAB', 'BAGIAN', 'PARAGRAF', 'NO_PASAL', 'NO_AYAT', 'ISI_PASAL']:
        d[c] = d[c].map(bersih) if c in d else ''
    m = d.iloc[0]
    d = d[d['NO_PASAL'] != ''].reset_index(drop=True)
    d['_blok'] = blok_pasal(d)
    k_bab = d['BAB']
    k_bag = d['BAB'] + '|' + d['BAGIAN']
    k_par = k_bag + '|' + d['PARAGRAF']
    k_ay = d['_blok'].astype(str) + '|' + d['NO_AYAT']
    blok_berayat = set(d.loc[d['NO_AYAT'] != '', '_blok'])
    n_blok = int(d['_blok'].nunique())
    kd = 4 if (d['PARAGRAF'] != '').any() else 3 if (d['BAGIAN'] != '').any() else 2 if (d['BAB'] != '').any() else 1
    pem = nama_baku(bersih(m.get('Pemrakarsa', '')))
    return {
        'ID': doc_id,
        'nama_kementerian': pem,
        'rumpun': PETA_RUMPUN.get(pem, pem),
        'Tahun': bersih(m.get('Tahun', '')),
        'Nomor': bersih(m.get('Nomor', '')),
        'judul_peraturan': bersih(m.get('judul_peraturan', '')) or bersih(m.get('Tentang', '')),
        'kedalaman': kd,
        'dangkal': kd <= 2,
        'n_buku': n_berurutan(d['BUKU'], d['BUKU'] != ''),
        'n_bab': n_berurutan(k_bab, d['BAB'] != ''),
        'n_bagian': n_berurutan(k_bag, d['BAGIAN'] != ''),
        'n_paragraf': n_berurutan(k_par, d['PARAGRAF'] != ''),
        'n_pasal': n_blok,
        'n_pasal_unik': int(d.loc[d['_blok'].diff().fillna(1) != 0, 'NO_PASAL'].nunique()),
        'n_ayat': n_berurutan(k_ay, d['NO_AYAT'] != ''),
        'n_pasal_tanpa_ayat': n_blok - len(blok_berayat),
        'n_unit': int((k_ay != k_ay.shift()).sum()),
    }


KOL_JUMLAH = ['n_buku', 'n_bab', 'n_bagian', 'n_paragraf', 'n_pasal', 'n_ayat', 'n_pasal_tanpa_ayat', 'n_unit']


def rekap(P, kunci):
    g = P.groupby(kunci)
    R = g[KOL_JUMLAH].sum()
    R.insert(0, 'jumlah_permen', g.size())
    R.insert(1, 'persen_permen', (100 * R['jumlah_permen'] / len(P)).round(2))
    R['dokumen_dangkal'] = g['dangkal'].sum()
    R['persen_dangkal'] = (100 * R['dokumen_dangkal'] / R['jumlah_permen']).round(1)
    R['rerata_pasal'] = (R['n_pasal'] / R['jumlah_permen']).round(1)
    R['rerata_unit'] = (R['n_unit'] / R['jumlah_permen']).round(1)
    R['tahun_min'] = g['Tahun'].min()
    R['tahun_maks'] = g['Tahun'].max()
    if kunci == 'rumpun':
        R['nama_kementerian'] = g['nama_kementerian'].agg(lambda s: '; '.join(sorted(s.unique())))
    R = R.sort_values(['jumlah_permen', 'n_unit'], ascending=False).reset_index()
    total = {kunci: 'TOTAL', 'jumlah_permen': len(P), 'persen_permen': 100.0,
             **{c: int(P[c].sum()) for c in KOL_JUMLAH}, 'dokumen_dangkal': int(P['dangkal'].sum()),
             'persen_dangkal': round(100 * P['dangkal'].mean(), 1),
             'rerata_pasal': round(P['n_pasal'].mean(), 1), 'rerata_unit': round(P['n_unit'].mean(), 1),
             'tahun_min': P['Tahun'].min(), 'tahun_maks': P['Tahun'].max()}
    return pd.concat([R, pd.DataFrame([total])], ignore_index=True)


def main():
    os.makedirs(FOLDER_OUT, exist_ok=True)
    files = {}
    for f in glob.glob(os.path.join(FOLDER_CSV, '**', '*.csv'), recursive=True):
        mm = re.fullmatch(r'(\d+)\.csv', os.path.basename(f))
        if mm:
            files[int(mm.group(1))] = f
    if not files:
        raise SystemExit(f'Tidak ada CSV di {FOLDER_CSV}')
    print(f'CSV: {len(files)} dokumen di {FOLDER_CSV}')

    rows = []
    for i, ID in enumerate(sorted(files), 1):
        rows.append(hitung_dokumen(files[ID], ID))
        if i % 200 == 0:
            print(f'  {i}/{len(files)}')
    P = pd.DataFrame(rows)

    # ---- validasi terhadap hasil audit ----
    cek = ''
    if FILE_AUDIT and os.path.exists(FILE_AUDIT):
        A = pd.read_csv(FILE_AUDIT, dtype={'ID': int}).set_index('ID')
        X = P.set_index('ID').join(A[['n_pasal', 'n_unit']].rename(columns=lambda c: c + '_audit'), how='left')
        bp = X.index[X['n_pasal_unik'] != X['n_pasal_audit']].tolist()
        bu = X.index[X['n_unit'] != X['n_unit_audit']].tolist()
        cek = (f'Validasi vs {FILE_AUDIT}: n_pasal beda {len(bp)} dokumen {bp[:10]}; '
               f'n_unit beda {len(bu)} dokumen {bu[:10]} (harus 0)')
        print(cek)

    K = rekap(P, 'nama_kementerian')
    R = rekap(P, 'rumpun')
    P.sort_values(['nama_kementerian', 'Tahun', 'ID']).to_csv(
        os.path.join(FOLDER_OUT, 'peta_dokumen.csv'), index=False, encoding='utf-8-sig')
    K.to_csv(os.path.join(FOLDER_OUT, 'peta_kementerian.csv'), index=False, encoding='utf-8-sig')
    R.to_csv(os.path.join(FOLDER_OUT, 'peta_rumpun.csv'), index=False, encoding='utf-8-sig')
    try:
        with pd.ExcelWriter(os.path.join(FOLDER_OUT, 'peta_korpus.xlsx')) as xw:
            K.to_excel(xw, sheet_name='per_kementerian', index=False)
            R.to_excel(xw, sheet_name='per_rumpun', index=False)
            P.to_excel(xw, sheet_name='per_dokumen', index=False)
    except Exception as e:
        print(f'[info] xlsx tidak dibuat ({e}); CSV tetap tersedia')

    t = K.iloc[-1]
    L = [f'Dokumen: {len(P)} | nama kementerian: {len(K) - 1} | rumpun: {len(R) - 1}',
         f'BAB {t.n_bab} | Bagian {t.n_bagian} | Paragraf {t.n_paragraf} | Pasal {t.n_pasal} | '
         f'Ayat {t.n_ayat} | Pasal tanpa ayat {t.n_pasal_tanpa_ayat} | Unit {t.n_unit}',
         f'Dokumen dangkal (kedalaman <= 2): {int(P.dangkal.sum())} ({100 * P.dangkal.mean():.1f}%)', cek, '',
         'Per kementerian (jumlah Permen | BAB | Bagian | Paragraf | Pasal | Ayat | Unit):']
    for r in K.iloc[:-1].itertuples():
        L.append(f'  {r.nama_kementerian[:70]:<70} {r.jumlah_permen:>4} | {r.n_bab:>5} | {r.n_bagian:>5} | '
                 f'{r.n_paragraf:>5} | {r.n_pasal:>6} | {r.n_ayat:>6} | {r.n_unit:>6}')
    L += ['', 'Per rumpun:']
    for r in R.iloc[:-1].itertuples():
        L.append(f'  {r.rumpun[:70]:<70} {r.jumlah_permen:>4} ({r.persen_permen:5.1f}%) | unit {r.n_unit:>6}')
    txt = '\n'.join(L)
    print('\n' + txt)
    open(os.path.join(FOLDER_OUT, 'ringkasan_peta.txt'), 'w', encoding='utf-8').write(txt + '\n')
    print(f'\nKeluaran: {os.path.abspath(FOLDER_OUT)}')


if __name__ == '__main__':
    main()
