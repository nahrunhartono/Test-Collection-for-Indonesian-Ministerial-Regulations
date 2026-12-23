# Glossary (Indonesian → English)

Code comments, configuration names, console messages and output file names are in Indonesian. This glossary covers the terms that recur across the scripts. Column definitions of the released data are in the dataset README on Zenodo.

## Legal structure

| Indonesian | English |
|---|---|
| Peraturan Menteri (Permen) | Ministerial Regulation |
| peraturan induk | principal regulation (not an amendment) |
| perubahan, pencabutan | amendment, repeal |
| BUKU, BAB, Bagian, Paragraf | Book, Chapter, Part, Subpart |
| Pasal, ayat | Article, paragraph |
| rincian (huruf, angka) | item (lettered, numbered) |
| judul, tentang | title, subject |
| pemrakarsa, kementerian, rumpun | issuing body, ministry, ministry group |
| Menimbang, Mengingat, konsideran | considerations, legal basis, preamble |
| ketentuan peralihan / penutup | transitional / closing provisions |
| ruang lingkup | scope |
| lampiran | annex |
| kedalaman; dangkal / dalam | structural depth; shallow (depth ≤ 2) / deep |

## Corpus and retrieval

| Indonesian | English |
|---|---|
| korpus, dokumen | corpus, document (regulation) |
| unit, unit dasar | retrieval unit, base unit (before splitting) |
| pecah, potongan | split, part of a split unit |
| jalur | path (chain of structural headings) |
| penanda, tag | structural marker (e.g. "Pasal 5 ayat (2)") |
| skenario | representation scenario (S1–S5) |
| plasebo, donor | placebo, donor (regulation whose title is borrowed) |
| kueri, topik, kartu topik | query, topic, topic card |
| pembangkit | (query) generator |
| saringan, lolos saringan | filter, passed the filters |
| cadangan | reserve query |
| sistem, run, beku | system, run, frozen |
| tingkat unit / tingkat pasal | unit level / article level |
| kondensasi | condensed list (nDCG′, unjudged units removed) |

## Judging and evaluation

| Indonesian | English |
|---|---|
| penilai (P1, P2, P3) | assessor |
| penilaian, lembar penilaian | judgment, assessment sheet |
| relevansi (0/1/2) | relevance grade |
| catatan | note |
| putaran | judging round |
| adjudikasi, nilai akhir | adjudication, final grade |
| pedoman, petunjuk | guidelines, instructions |
| kunci | key (pair identifier) |
| penggantian, menggantikan | replacement, replaces |
| uji acak berpasangan | paired randomization test |
| rerata, selisih | mean, difference |
| menang / kalah | queries improved / worsened |
| tertil | tertile |
| ketahanan | robustness |

## Program messages and outputs

| Indonesian | English |
|---|---|
| BERHENTI | STOP (a check failed; nothing further is written) |
| PERINGATAN, PERHATIAN | warning, attention |
| gagal / lolos | failed / passed |
| cocok / tidak cocok | matches / does not match |
| ditemukan / tidak ditemukan | found / not found |
| SELESAI | done |
| masukan / keluaran | input / output |
| ringkasan | summary (text file of all reported numbers) |
| hasil | results (output folder prefix, e.g. `hasil_tahap7`) |
| gambar, tabel | figures, tables (output subfolders) |
| tahap | stage (the project's internal stage numbering) |

## `MODE` values

| Script | Value | Meaning |
|---|---|---|
| 06 | `PILIH` | select topics and build topic cards only (CPU) |
| 06 | `RINTIS` | pilot run on 10 topics |
| 06 | `PENUH` | full run on all topics |
| 07 | `SESI` `A`–`D`, `SEMUA` | embedding session (groups of encoders); all |
| 08 | `KUERI`, `KUERI_JINA` | embed queries (five encoders; jina-v3 in a fresh kernel) |
| 08 | `POOL` | retrieval (35 runs) and round-1 pool |
| 09 | `PUTARAN2` | round-2 pool for replacement queries |
| 09 | `QRELS` | build the final relevance judgments |
| 09 | `EVAL` | compute metrics and significance tests |
| 10 | `HASIL` | figures and analyses that need no embeddings |
| 10 | `EMBEDDING` | analyses that need the corpus vectors |
| 10, 11 | `SEMUA` | all of the above |
| 12 | `UTAMA` | main placebo run (BM25, BGE-M3) |
| 12 | `JINA` | jina-v3 placebo run (fresh kernel) |
| 12 | `GAMBAR` | figures only |
| 01 | `MODE_PERIKSA_ULANG` | re-check existing CSVs against the PDFs |
| 01 | `MODE_PERBAIKI_METADATA` | rewrite identity columns from the PDF header |
| 06, 08, 10–12 | `UJI` | test mode on synthetic or mock data; needs no input |
