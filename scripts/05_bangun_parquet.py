# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------------------------------
# English summary (comments, settings and messages below are in Indonesian; see GLOSSARY.md)
# Purpose: freeze the index: merge the per-document unit files into Parquet, run integrity checks
#   (I1-I11) and record SHA-256 hashes of file and content.
# Modes: none. Input: knowledge_corpus_v5/. Output: parquet_v5/{korpus.parquet, dokumen.parquet,
#   manifest_indeks.json, ringkasan_parquet.txt}.
# ----------------------------------------------------------------------------------------------------
"""
TAHAP 3 — PARQUET KNOWLEDGE CORPUS (indeks yang akan di-embedding)
  knowledge_corpus_v5/korpus/<ID>.csv + dokumen_korpus.csv + ringkasan_langkah2.txt  (keluaran bangun_korpus.py)
  -> parquet_v5/korpus.parquet      1 baris = 1 unit (text_s1 … text_s5 + semua penanda)
     parquet_v5/dokumen.parquet     1 baris = 1 dokumen (metadata, statistik, validasi Tahap 2)
     parquet_v5/manifest_indeks.json  hash SHA-256 isi & berkas, jumlah, versi pustaka, hash berkas masukan
     parquet_v5/ringkasan_parquet.txt

SATU FILE: tempel ke satu sel notebook Kaggle, atau  python3 bangun_parquet.py
Hanya CPU; tidak memakai tokenizer, model, query, atau unit sumber (keputusan peneliti 15 Nov 2026:
parquet dibekukan dulu untuk embedding; query dibangun ulang di TAHAP 4 dari indeks ini).

PEMERIKSAAN (semua harus OK; kalau tidak, skrip berhenti dan parquet TIDAK ditulis)
  I1 jumlah unit = HARAPAN_UNIT              I2 jumlah dokumen = HARAPAN_DOKUMEN
  I3 unit_id unik                            I4 tidak ada dokumen G10
  I5 ID di korpus/ = ID di dokumen_korpus.csv
  I6 jumlah unit per dokumen = n_unit_korpus di dokumen_korpus.csv
  I7 kolom wajib lengkap (unit_id, parent_id, ID_Dokumen, text_s1..text_s5, …)
  I8 tidak ada text_s1..text_s5 kosong       I9 setiap parent_id ada di dokumen yang sama
  I10 tidak ada unit text_s5 > 510 token (kolom melebihi_batas_s5)
  I11 validasi Tahap 2 di dokumen_korpus.csv: V1 = V2 = V3 = 0
Hash SHA-256 ISI: baris diurutkan menurut unit_id, kolom menurut nama, nilai -> str (tidak bergantung versi
pyarrow). Hash berkas parquet dicatat sebagai pelengkap. Isi parquet dibaca ulang dan hash-nya dibandingkan.
"""
import glob, hashlib, json, os, platform, re
from datetime import datetime, timezone

import pandas as pd

# ==========================================
# KONFIGURASI
# ==========================================
FOLDER_IN = '/kaggle/input/datasets/nahrunhartono/knowledge-corpus-v5'          # None/tidak ada -> dicari otomatis di /kaggle/input & folder kerja
FOLDER_OUT = '/kaggle/working/parquet_v5'                  # Kaggle: /kaggle/working/<FOLDER_OUT>

HARAPAN_UNIT = 198_815                     # ringkasan_langkah2.txt knowledge_corpus_v5 (run 15 Nov 2026)
HARAPAN_DOKUMEN = 1_050
ID_G10 = {21846, 22592, 23118, 32708}      # bukan Peraturan Menteri, tidak boleh ada di indeks
BATAS_ENCODER = 510

KOLOM_INT = ['ID_Dokumen', 'blok_pasal', 'n_token_awalan_s5', 'anggaran_teks', 'n_token_s1', 'n_token_s2',
             'n_token_s3', 'n_token_s4', 'n_token_s5', 'n_kata_s1']
KOLOM_BOOL = ['melebihi_batas_s5', 'pasal_ganda', 'pencabutan', 'boilerplate', 'penunjuk_lampiran', 'peralihan',
              'ruang_lingkup', 'layak_sumber_query']
KOLOM_WAJIB = ['unit_id', 'parent_id', 'ID_Dokumen', 'unit_level', 'aturan_pecah', 'tag', 'buku', 'bab', 'bagian',
               'paragraf', 'no_pasal', 'no_ayat', 'text_s1', 'text_s2', 'text_s3', 'text_s4', 'text_s5',
               'n_token_s5', 'melebihi_batas_s5', 'layak_sumber_query']


def cari_folder():
    global FOLDER_IN, FOLDER_OUT
    akar = '/kaggle/input' if os.path.isdir('/kaggle/input') else '.'
    if not (FOLDER_IN and os.path.isdir(os.path.join(FOLDER_IN, 'korpus'))):
        nama = os.path.basename(os.path.normpath(FOLDER_IN or ''))
        kand = [os.path.dirname(p) for p in sorted(glob.glob(os.path.join(akar, '**', 'korpus'), recursive=True))
                if os.path.isdir(p) and glob.glob(os.path.join(p, '*.csv'))
                and os.path.isfile(os.path.join(os.path.dirname(p), 'dokumen_korpus.csv'))]
        tepat = [k for k in kand if nama and nama in k.split(os.sep)]
        if not kand:
            raise SystemExit(f'Folder berisi korpus/*.csv dan dokumen_korpus.csv tidak ditemukan di {akar}. '
                             'Tambahkan dataset knowledge_corpus_v5 (ekstrak zip-nya) atau isi FOLDER_IN.')
        if len(kand) > 1 and len(tepat) != 1:
            raise SystemExit('Beberapa knowledge corpus ditemukan:\n  ' + '\n  '.join(kand)
                             + f'\nIsi FOLDER_IN dengan path {nama or "yang benar"}.')
        FOLDER_IN = (tepat or kand)[0]
    if os.path.isdir('/kaggle/working') and not os.path.isabs(FOLDER_OUT):
        FOLDER_OUT = os.path.join('/kaggle/working', FOLDER_OUT)
    os.makedirs(FOLDER_OUT, exist_ok=True)


def ke_bool(s):
    return s.astype(str).str.strip().str.lower().map({'true': True, 'false': False, '1': True, '0': False}) \
        .fillna(False).astype(bool)


def hash_isi(df, kunci):
    d = df.sort_values(kunci, kind='mergesort')[sorted(df.columns)]
    h = hashlib.sha256()
    h.update(('\x1f'.join(d.columns) + '\n').encode('utf-8'))
    teks = pd.DataFrame({c: d[c].map(lambda v: '' if v is None or (not isinstance(v, str) and pd.isna(v))
                                     else str(v)) for c in d.columns})
    for baris in teks.itertuples(index=False, name=None):
        h.update(('\x1f'.join(baris) + '\n').encode('utf-8'))
    return h.hexdigest()


def hash_berkas(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blok in iter(lambda: f.read(1 << 20), b''):
            h.update(blok)
    return h.hexdigest()


def main():
    cari_folder()
    print(f'Masukan : {os.path.abspath(FOLDER_IN)}\nKeluaran: {os.path.abspath(FOLDER_OUT)}')
    files = {}
    for f in glob.glob(os.path.join(FOLDER_IN, 'korpus', '*.csv')):
        m = re.fullmatch(r'(\d+)\.csv', os.path.basename(f))
        if m:
            files[int(m.group(1))] = f
    bag = []
    for i, ID in enumerate(sorted(files), 1):
        d = pd.read_csv(files[ID], dtype=str, keep_default_na=False, encoding='utf-8-sig')
        d.columns = [c.replace('﻿', '').strip() for c in d.columns]
        bag.append(d)
        if i % 200 == 0 or i == len(files):
            print(f'  dibaca {i}/{len(files)} CSV')
    K = pd.concat(bag, ignore_index=True)
    kurang_kolom = [c for c in KOLOM_WAJIB if c not in K]
    for c in KOLOM_INT:
        if c in K:
            K[c] = pd.to_numeric(K[c], errors='coerce').astype('Int64')
    for c in KOLOM_BOOL:
        if c in K:
            K[c] = ke_bool(K[c])

    f_dok = os.path.join(FOLDER_IN, 'dokumen_korpus.csv')
    D = pd.read_csv(f_dok, encoding='utf-8-sig')
    D.columns = [c.replace('﻿', '').strip() for c in D.columns]
    D['ID'] = D['ID'].astype(int)

    id_k, id_d = set(K['ID_Dokumen'].astype(int)), set(D['ID'])
    beda_n = D.set_index('ID')['n_unit_korpus'].sub(K.groupby('ID_Dokumen').size(), fill_value=0)
    kosong = {s: int((K[s].astype(str).str.strip() == '').sum()) for s in
              [f'text_s{i}' for i in range(1, 6)] if s in K}
    # parent_id menunjuk unit asal (<ID>_P…); unit yang dipecah tidak punya baris parent sendiri -> cek prefiks dokumen
    p_ok = pd.Series([str(p).startswith(f'{int(d)}_') for p, d in zip(K['parent_id'], K['ID_Dokumen'])],
                     index=K.index) if 'parent_id' in K else pd.Series(False, index=K.index)
    v = {c: int((D[c].fillna(0) != 0).sum()) for c in ['v1_selisih_unit', 'v2_kata_hilang', 'v3_unit_id_ganda']
         if c in D}
    cek = [
        ('I1 jumlah unit', len(K), HARAPAN_UNIT, HARAPAN_UNIT is None or len(K) == HARAPAN_UNIT),
        ('I2 jumlah dokumen', len(id_k), HARAPAN_DOKUMEN, HARAPAN_DOKUMEN is None or len(id_k) == HARAPAN_DOKUMEN),
        ('I3 unit_id ganda', int(K['unit_id'].duplicated().sum()), 0, not K['unit_id'].duplicated().any()),
        ('I4 dokumen G10', sorted((id_k | id_d) & ID_G10), [], not ((id_k | id_d) & ID_G10)),
        ('I5 ID korpus/ != dokumen_korpus', sorted(id_k ^ id_d)[:10], [], id_k == id_d),
        ('I6 dokumen dgn n_unit_korpus != baris', int((beda_n != 0).sum()), 0, bool((beda_n == 0).all())),
        ('I7 kolom wajib tidak ada', kurang_kolom, [], not kurang_kolom),
        ('I8 teks S1–S5 kosong', kosong, 0, sum(kosong.values()) == 0),
        ('I9 parent_id di luar dokumennya', int((~p_ok).sum()), 0, bool(p_ok.all())),
        (f'I10 unit text_s5 > {BATAS_ENCODER} token', int(K['melebihi_batas_s5'].sum()), 0,
         not K['melebihi_batas_s5'].any()),
        ('I11 dokumen dgn V1/V2/V3 != 0', v, 0, len(v) == 3 and sum(v.values()) == 0),
    ]
    L = [f'TAHAP 3 — PARQUET KNOWLEDGE CORPUS | {datetime.now().strftime("%Y-%m-%d %H:%M")}',
         f'  Masukan: {os.path.abspath(FOLDER_IN)}', '', 'PEMERIKSAAN:']
    for nama, nilai, harap, ok in cek:
        L.append(f'  {"OK   " if ok else "GAGAL"} {nama:<38}: {nilai}' + ('' if ok else f'  (harapan {harap})'))
    print('\n'.join(L))
    if not all(c[3] for c in cek):
        open(os.path.join(FOLDER_OUT, 'ringkasan_parquet.txt'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
        raise SystemExit('Pemeriksaan GAGAL -> parquet TIDAK ditulis. Lihat ringkasan_parquet.txt')

    K = K.sort_values('unit_id', kind='mergesort').reset_index(drop=True)
    D = D.sort_values('ID').reset_index(drop=True)
    for c in D.columns:                                   # kolom teks campuran -> string (pyarrow aman)
        if D[c].dtype == object:
            D[c] = D[c].where(D[c].notna(), None).map(lambda x: x if x is None else str(x))
    p_k, p_d = os.path.join(FOLDER_OUT, 'korpus.parquet'), os.path.join(FOLDER_OUT, 'dokumen.parquet')
    K.to_parquet(p_k, index=False)
    D.to_parquet(p_d, index=False)

    h_k = hash_isi(K, 'unit_id')
    K2 = pd.read_parquet(p_k)
    if hash_isi(K2, 'unit_id') != h_k or len(K2) != len(K):
        raise SystemExit('Isi korpus.parquet setelah dibaca ulang BERBEDA dari yang ditulis')
    h_d = hash_isi(D, 'ID')

    import pyarrow
    masukan = {n: hash_berkas(os.path.join(FOLDER_IN, n))
               for n in ['dokumen_korpus.csv', 'ringkasan_langkah2.txt'] if os.path.isfile(os.path.join(FOLDER_IN, n))}
    man = dict(
        dibuat_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
        masukan=os.path.abspath(FOLDER_IN), sha256_berkas_masukan=masukan,
        korpus=dict(berkas='korpus.parquet', n_baris=len(K), n_dokumen=int(K['ID_Dokumen'].nunique()),
                    kolom=list(K.columns), urutan='unit_id', sha256_isi=h_k, sha256_berkas=hash_berkas(p_k)),
        dokumen=dict(berkas='dokumen.parquet', n_baris=len(D), kolom=list(D.columns), urutan='ID',
                     sha256_isi=h_d, sha256_berkas=hash_berkas(p_d)),
        cara_hash_isi='SHA-256; baris urut kunci, kolom urut nama, nilai str() (kosong/NA = ""), pemisah \\x1f, baris \\n',
        versi=dict(python=platform.python_version(), pandas=pd.__version__, pyarrow=pyarrow.__version__),
    )
    json.dump(man, open(os.path.join(FOLDER_OUT, 'manifest_indeks.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)

    tok = lambda s: K[s].describe(percentiles=[.5, .95])
    L += ['', 'INDEKS (beku untuk embedding):',
          f'  korpus.parquet  : {len(K)} unit, {K["ID_Dokumen"].nunique()} dokumen, '
          f'{os.path.getsize(p_k) / 1e6:.1f} MB',
          f'    sha256 isi    : {h_k}',
          f'  dokumen.parquet : {len(D)} dokumen',
          f'    sha256 isi    : {h_d}',
          f'  unit_level      : ' + ', '.join(f'{k}={n}' for k, n in K['unit_level'].value_counts().items()),
          f'  layak sumber query (untuk TAHAP 4): {int(K["layak_sumber_query"].sum())}',
          '  token S1–S5 median / p95 / maks: ' + ' | '.join(
              f'S{i} {tok(f"n_token_s{i}")["50%"]:.0f}/{tok(f"n_token_s{i}")["95%"]:.0f}/{K[f"n_token_s{i}"].max()}'
              for i in range(1, 6)),
          f'  pyarrow {pyarrow.__version__}, pandas {pd.__version__}, python {platform.python_version()}']
    txt = '\n'.join(L)
    print('\n'.join(L[-10:]))
    open(os.path.join(FOLDER_OUT, 'ringkasan_parquet.txt'), 'w', encoding='utf-8').write(txt + '\n')
    print(f'\nSELESAI. Kirim ringkasan_parquet.txt dan manifest_indeks.json; korpus.parquet siap di-embedding.')


if __name__ == '__main__':
    main()