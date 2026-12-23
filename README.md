# Indonesian Ministerial Regulations: a paragraph-level test collection

Code for the article:

> Hartono, N., Prasetya, D. D., & Widiyaningtyas, T. *A Paragraph-Level Test Collection for Indonesian Ministerial Regulations: Measuring the Contribution of Document Structure to Zero-Shot Retrieval.*

The repository holds every script used to build the corpus and the test collection, run the 35 retrieval runs, and produce the figures and tables in the article. The data (corpus, queries, relevance judgments, runs) are archived separately; 

## What the pipeline produces

| Quantity | Value |
|---|---|
| Ministerial regulations (*Peraturan Menteri*, principal only) | 1,050 |
| Retrieval units (paragraph / *ayat* level, after splitting long units) | 198,815 |
| Representation scenarios | S1 text · S2 marker + text · S3 path + marker + text · S4 title + marker + text · S5 title + path + marker + text |
| Systems | BM25 + 6 zero-shot encoders (BGE-M3, jina-embeddings-v3, IndoGovBERT-SC-C1/C2, cahya BERT, mBERT) |
| Runs | 35 (7 systems × 5 scenarios), top 100, frozen |
| Pool | 16 runs × depth 5 |
| Final queries / topics | 154 / 79 |
| Graded relevance judgments (0/1/2) | 7,205 |
| Inter-assessor agreement (Cohen's κ, rounds 1/2) | 0.791 / 0.871 |

## Pipeline

Each script is self-contained and was run as **one Kaggle notebook cell** (or `python3 <script>.py`). Settings are at the top of each file under `KONFIGURASI`; most scripts have a `MODE` switch, and modes must be run in the order listed. Each script opens with a short English summary (purpose, modes and their order, input, output); code comments and console messages are in Indonesian, and `GLOSSARY.md` translates the recurring terms and `MODE` values.

| # | Script | Stage | Hardware | Main output |
|---|---|---|---|---|
| 01 | `01_ekstrak_permen_v3.py` | Download PDFs listed in the crawl file, extract text (with OCR for image-based paragraph markers), parse the BAB–Bagian–Paragraf–Pasal–ayat hierarchy into one CSV per regulation, read identity from the PDF header, and check the CSV against the PDF text | CPU + tesseract | `induk/<ID>.csv`, `laporan_klasifikasi.csv` |
| 02 | `02_audit_pemisahan.py` | Audit and selection: remove amendments, non-ministerial rules, duplicates, templates and parsing failures (codes G0–G10) | CPU | `audit_tahap4/lolos/` (1,050 documents), `hasil_audit.csv` |
| 03 | `03_peta_korpus.py` | Corpus statistics per regulation and per ministry (Online Resource 1) | CPU | `peta_korpus/*.csv` |
| 04 | `04_bangun_korpus.py` | Build retrieval units, split long units at item boundaries, build the five scenario texts S1–S5 | CPU (tokenizers only) | `knowledge_corpus_v5/` |
| 05 | `05_bangun_parquet.py` | Freeze the index as Parquet with content hashes | CPU | `parquet_v5/korpus.parquet`, `dokumen.parquet`, `manifest_indeks.json` |
| 06 | `06_tahap4_query_v2.py` | Topic selection and topic cards, query generation with Qwen3-14B (4-bit), automatic filters. Modes: `PILIH` → `RINTIS` → `PENUH` | GPU (Colab/Kaggle) | `query_kandidat.csv`, `kandidat_mentah.jsonl` |
| 07 | `07_embed_korpus.py` | Embed all units for the 6 encoders × 5 scenarios. Sessions `A`, `B`, `C`, then `D` (jina-v3, fresh kernel) | GPU (T4/P100) | `emb/<encoder>/S1..S5.npy` |
| 08 | `08_tahap6_pooling.py` | Embed queries, run BM25 and dense retrieval (35 runs), build the round-1 pool and assessment sheets. Modes: `KUERI` → `KUERI_JINA` (fresh kernel) → `POOL` | GPU | `hasil_pool_v2/runs/*.trec`, `pool/` |
| 09 | `09_tahap7_evaluasi.py` | Round-2 pool for replacement queries, final qrels, evaluation and significance tests. Modes: `PUTARAN2` → `QRELS` → `EVAL` | CPU | `hasil_tahap7/qrels/`, `eval/` |
| 10 | `10_tahap8_visualisasi.py` | Figures 2–7, Shapley attribution under nDCG@10 and nDCG′@10 (`shapley_ik.csv`, `shapley_ik_kondensasi.csv`), overlap/strata analyses, margin and geometry analyses, case study | CPU (≥ 13 GB RAM for `EMBEDDING`) | `hasil_tahap8/gambar/`, `tabel/` |
| 11 | `11_tahap9_ketahanan.py` | Topic-level tests and pool reusability (leave-one-run-out, leave-one-group-out) | CPU | `hasil_tahap9/` |
| 12 | `12_tahap10_plasebo.py` | Title placebo control (S4p). Modes: `UTAMA` → `JINA` (fresh kernel) → `EVAL` | GPU, then CPU | `hasil_tahap10_<mode>/` |

Scripts 06, 08 and 10–12 also have a `UJI` mode that builds a small synthetic dataset and runs the whole stage without any input, to test the code path.

Original file names (used in cross-references inside the code) are the names without the numeric prefix, e.g. `07_embed_korpus.py` = `embed_korpus.py`; `tahap4`…`tahap10` refer to the project's internal stage numbers.

### Inputs between stages

On Kaggle each stage reads the outputs of earlier stages as attached datasets under `/kaggle/input`; files are located by name, and each script stops if it finds no copy or several copies with different content. Locally, put the inputs under `input/` and outputs go to `working/` (scripts 08–12), or edit the paths under `KONFIGURASI` (scripts 01–07).

## Reproducibility

- **Frozen artifacts.** The index, the 35 runs and the qrels are frozen. Every later stage checks SHA-256 hashes of the index (`686950bc…eaf4` file, `e17d3b63…7649` content) and of the query prompt (`4d5c00f2…6e0a`), and rebuilds the round-1 pool from the frozen runs to confirm it is identical before computing anything. Runs are never recomputed: fp16 inference on GPU can reorder units with nearly tied scores.
- **Query generation** uses sampling on GPU, so a rerun is not guaranteed to give identical text. The raw model output (`kandidat_mentah.jsonl`) is archived with the data and is the reference.
- **jina-embeddings-v3** needs `transformers==4.46.3` in a fresh kernel (its remote code does not load under transformers 5). Scripts 07, 08 and 12 install it themselves in the jina mode.
- **Seeds.** All random choices (topic sampling, pool order, assessor-2 subset, bootstrap, randomization tests, placebo donors) use seed 42.
- **Environment.** Each stage writes the Python, library and GPU versions it ran with into its `meta*.json` or `ringkasan*.txt`. `requirements.txt` lists the libraries used.

## Data

The corpus, queries, relevance judgments, runs, assessment guidelines and raw query-generation output are available at: **[DOI to be added]**.

The source regulations are official public documents obtained from the government legal portal; under Article 42 of Indonesian Law No. 28 of 2014 on Copyright, statutory regulations are not subject to copyright.

## Licences

- Code: MIT (see `LICENSE`).
- Models are used under their own licences. jina-embeddings-v3 is licensed CC BY-NC 4.0; the released runs are model outputs, not model weights. Qwen3-14B is licensed Apache 2.0.

## Citation

See `CITATION.cff`. Please cite the article once published.
