# Sentiment Analysis of Arabic Tweets on the AJGT Corpus

Code, data splits, per-tweet predictions and analysis scripts for the revised paper

> Hamed, Zayet, Duridi and Zaidkilani. *Sentiment Analysis of Arabic Tweets on the AJGT Corpus: A Repeated Cross-Validation Benchmark of Model Families and LoRA Fine-Tuning.* Frontiers in Artificial Intelligence (under revision).

Archived release: <https://doi.org/10.5281/zenodo.25612300>

Every number in the tables and figures of the paper can be regenerated with `python 08_analysis.py`, without re-training any model, from the saved per-run outputs. These outputs (more than 1,400 small CSV and JSON files) are not stored in git; they are in the archived release (see [Results archive](#results-archive)).

## Protocol (the same for every model)

* **Data:** AJGT, 1,800 tweets (900 positive, 900 negative). No duplicates or empty tweets.
* **Folds:** 3 seeds (42, 123, 2026) × stratified 5-fold cross-validation = **15 test folds of 360 tweets**. Every tweet is in a test fold once per seed.
* **Validation:** inside each training part, a stratified 10% validation part (1,296 train / 144 validation / 360 test). No model is trained or early-stopped on its own test fold; see Section 3.3 of the paper for the overlap in hyperparameter selection.
* **Fold file:** `data/splits_AJGT.csv` (columns `ID, seed, fold, role`). All models read this file.
* **Tuning budget:** 4 configurations per model (`config.py`).
  * Classical and ensemble models: inner stratified 5-fold grid search on each training part (macro-F1).
  * Neural models: the configuration with the highest mean validation macro-F1 over the 5 folds of seed 42 is used for all 15 folds. LoRA ranks 16 and 32 are selected the same way.
* **Metrics:** accuracy and macro precision, recall and F1 (primary), mean ± SD over the 15 folds, computed from the saved per-tweet predictions.
* **Significance:** corrected repeated k-fold t-test (Nadeau and Bengio, 2003; Bouckaert and Frank, 2004), Holm-adjusted; exact McNemar test per seed as a secondary analysis.

## Models

| Family | Model | Input text | Checkpoint / implementation |
|---|---|---|---|
| Classical ML | Logistic Regression, Naive Bayes, linear SVM | `text_norm` | scikit-learn, TF-IDF 1-2-grams |
| Ensemble | Random Forest, XGBoost | `text_norm` | scikit-learn, xgboost |
| Deep learning | BiLSTM, CNN-BiLSTM | `text_norm` | PyTorch, FastText `cc.ar.300` |
| Transformer | AraBERT v0.1, AraBERT v02, MARBERT, CAMeLBERT-mix | `text_clean` | `aubmindlab/bert-base-arabertv01`, `aubmindlab/bert-base-arabertv02`, `UBC-NLP/MARBERT`, `CAMeL-Lab/bert-base-arabic-camelbert-mix` |
| Transformer (PEFT) | MARBERT + LoRA (r = 16, 32) | `text_clean` | PEFT, query and value projections |
| Text-to-text | AraT5 | `text_clean` | `UBC-NLP/AraT5v2-base-1024`; prediction = label word (إيجابي / سلبي) with the higher likelihood |

## Text variants (`src/prep.py`)

| Variant | Processing | Used for |
|---|---|---|
| `text_clean` | URLs and mentions removed | transformers, AraT5 |
| `text_norm` | + letter normalisation, diacritics, tatweel and punctuation removed | TF-IDF models, BiLSTM, CNN-BiLSTM |
| `text_norm_stop_keepneg` | + Arabic NLTK stopwords removed, 26 negation words kept | ablation |
| `text_norm_stop_all` | + NLTK stopwords of all languages removed (pipeline of the submitted version; removes negations) | ablation |

The stopword lists are in `data/stopwords_*.txt`; the negation list is `NEGATIONS` in `src/prep.py`.

## Repository layout

| Path | Content |
|---|---|
| `config.py` | all settings, grids and checkpoints |
| `src/prep.py` | text cleaning, normalisation, stopword and negation lists |
| `src/common.py` | data loading, splits, seeds, metrics, saving of every run |
| `01_prepare_data.py` | builds `data/*.csv` from `data/raw/AJGT.xlsx` and writes the fold file |
| `02_classical.py` | LR, NB, SVM, RF, XGBoost (`--ablation` for the text variants) |
| `03_dl.py` | BiLSTM and CNN-BiLSTM |
| `04_transformers.py` | AraBERT v0.1/v02, MARBERT, CAMeLBERT (`--lora`, `--ablation`) |
| `05_arat5.py` | AraT5 |
| `06_dialect_lexicon.py` | dialect marker words in all tweets (Table 5) and results by marker group (Section 4.4) |
| `07_dialect.py` | automatic dialect identification (exploratory; not used in the paper) |
| `08_analysis.py` | all tables (`results/tables/`) and figures (`results/figures/`) |
| `09_llm.py` | ALLaM-7B and Qwen2.5-7B by prompting, zero-shot and 8-shot (`requirements_llm.txt`) |
| `00_status.py` | lists the finished runs per model |
| `notebooks/session_*.ipynb` | the Google Colab sessions used to run the experiments (`*_no_drive` versions for sessions 05-08) |
| `notebooks/AJGT_dialect_share_CAMeL.ipynb` | draws the 150-tweet language-variety sample (Section 3.1.2; seed 42, after setting aside 150 tweets used to develop the detection rules). The CAMeL Tools dialect share it also prints is exploratory and not used in the paper |
| `data/annotation/` | the 150-tweet language-variety sample, labelled by two annotators (D = dialectal, M = MSA): `hand_check_annotated_150-TD.xlsx` (first annotator, used in the analyses) and `hand_check_annotated_150-AS.xlsx` (second annotator) |
| `results/preds/<dataset>/<model>/<variant>/seed*_fold*.csv` | per-tweet test predictions (`ID, y_true, y_pred, score_pos`) of every run, with a `.json` of metrics, time, GPU memory and configuration (**archive only**) |
| `results/tuning/` | validation results of every tuning configuration (**archive only**) |
| `results/tables/` | all result tables as CSV, plus `all_tables.xlsx` |
| `results/figures/` | figures of the paper |
| `results/environment/` | Python, GPU and `pip freeze` of every Colab session (**archive only**) |
| `results/llm_cache/` | zero-shot LLM scores per tweet (**archive only**) |
| `results/errors_AJGT_MARBERT_coded.xlsx` | tweets misclassified by MARBERT, with error types |

## Paper element → file

| Paper | File |
|---|---|
| Table 5 (dialect markers) | `results/tables/T_variety_lexicon_AJGT.csv` |
| Table 8 (grids and selection) | `config.py`, `results/tables/T_tuning_AJGT.csv` |
| Table 9 and Figure 4 (main results, including the LLMs) | `results/tables/T_main_AJGT.csv`, `results/figures/F_main_AJGT.png` |
| Table 10 (significance) | `results/tables/T_significance_AJGT.csv` |
| Table 11 (LoRA) | `results/tables/T_lora_AJGT.csv`, `T_lora_vs_full_AJGT.csv` |
| Table 12 (preprocessing) and its tests | `results/tables/T_ablation_AJGT.csv`, `T_ablation_tests_AJGT.csv` |
| Section 4.3, tweets with negation | `results/tables/T_negation_AJGT.csv` |
| Section 4.4, tweets with dialect markers | `results/tables/T_variety_lexicon_F1_AJGT.csv` (from `06_dialect_lexicon.py`) |
| Table 13 (error types; coding, see `errors_AJGT_MARBERT_coded.xlsx`) | `results/tables/T_errors_AJGT.csv` |
| Language-variety sample (Section 3.1.2, 4.4) | `results/tables/T_variety_sample_AJGT.csv`, `T_variety_sample_accuracy_AJGT.csv` (from `06_dialect_lexicon.py`) |
| LLM prompt and settings | `config.py` (`LLM`, `LLMS`), `results/llm_cache/` (zero-shot scores per tweet) |
| Supplementary Tables S1-S3 | `T_tuning_AJGT.csv`, `T_significance_AJGT.csv`, `T_top_group_tests_AJGT.csv` |

## Results archive

The raw outputs of every run are kept out of git and published as one zip file, `results.zip`, in the archived release ([10.5281/zenodo.25612300](https://doi.org/10.5281/zenodo.25612300)). The zip contains:

| Folder | Files | Content |
|---|---|---|
| `results/preds/` | 1,260 (630 CSV + 630 JSON) | per-tweet test predictions and run metadata, 15 folds per model and text variant |
| `results/tuning/` | 316 (158 CSV + 158 JSON) | validation results of every tuning configuration |
| `results/environment/` | 16 (8 JSON + 8 TXT) | Python, GPU and `pip freeze` of every Colab session |
| `results/llm_cache/` | 2 CSV | zero-shot LLM scores per tweet |

Download it and unzip it in the repository root, so that the folders above end up inside `results/`:

```bash
unzip results.zip -d .
python 00_status.py                  # should list every model as finished
```

The scripts read and write these folders through `RESULTS_DIR` in `config.py`. If you re-run the experiments instead of downloading the archive, they are created again.

## Reproducing the results

Regenerate all tables and figures from the saved predictions (CPU, a few seconds). First download and unzip the [results archive](#results-archive), then:

```bash
pip install -r requirements.txt
python 06_dialect_lexicon.py
python 08_analysis.py
```

Re-run the experiments (GPU needed for 03-05; we used free Google Colab with a Tesla T4):

```bash
python 01_prepare_data.py            # data files and fold file
python 02_classical.py               # + --ablation
python 03_dl.py
python 04_transformers.py            # + --lora, --ablation
python 05_arat5.py
python 09_llm.py                     # needs requirements_llm.txt
python 08_analysis.py
```

Note on AraBERT v02: it was run in session 03 when `config.py` still pointed the name `AraBERT` to the v02 checkpoint, and its results were then moved to `results/preds/AJGT/AraBERT-v02/`. Its `.json` files therefore say `"model": "AraBERT"` but `"hf_model": "aubmindlab/bert-base-arabertv02"`. `08_analysis.py` takes the model name from the folder. To re-run it, use `python 04_transformers.py --models AraBERT-v02`.

Sessions 05-08 were run with the `*_no_drive` notebooks (upload the code as a zip, download the results), because Google Drive could not be mounted on the second Colab account.

Each script saves every seed × fold immediately and skips runs that already exist, so an interrupted session can be continued. `python 00_status.py` shows what is finished. Results on a different GPU or library version can differ slightly.

## Data and licence

AJGT was published by Alomari, ElSherif and Shaalan (2017), *Arabic Tweets Sentimental Analysis Using Machine Learning*, IEA/AIE 2017, and is available at <https://github.com/komari6/Arabic-twitter-corpus-AJGT>. Please cite the original paper when you use the data.

**Licence of this repository: to be decided by the authors** (for example MIT for the code). The AJGT tweets keep the terms of the original release.
