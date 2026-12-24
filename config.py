"""Central configuration for the revision experiments.

Every script reads its settings from here, so the paper can cite one place
for all hyperparameters. Change values here, not inside the scripts.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RESULTS_DIR = ROOT / "results"
CACHE_DIR = ROOT / "cache"          # embeddings, temporary checkpoints

# ---------------------------------------------------------------------------
# Evaluation protocol (answers Reviewer 1: several seeds / k-fold, mean +- SD)
# ---------------------------------------------------------------------------
SEEDS = [42, 123, 2026]   # 3 repetitions of 5-fold CV -> 15 test folds per model
N_FOLDS = 5               # stratified outer folds; every tweet is tested once per seed
VAL_FRACTION = 0.10       # stratified validation part taken from each training part
TUNING_SEED = 42          # hyperparameter selection uses this seed's VALIDATION parts only

# Dataset: AJGT only (the corpus of the paper)
DATASETS = {"AJGT": {"description": "Arabic Jordanian General Tweets (Jordanian dialect + MSA), binary"}}

# Which text column each family reads (see data/*_preprocessed.csv)
#   text_clean : URLs/mentions/extra spaces removed, nothing else changed (transformers, AraT5)
#   text_norm  : + letter normalisation, diacritics/tatweel/punctuation/digits/Latin removed, ALL words kept
#   text_norm_stop_keepneg : + Arabic NLTK stopwords removed EXCEPT negation words
#   text_norm_stop_all     : original pipeline of the submitted paper (stopwords of ALL NLTK languages,
#                            negations deleted). Used ONLY in the preprocessing ablation.
MAIN_TEXT = {
    "classical": "text_norm",
    "dl": "text_norm",
    "transformer": "text_clean",
    "arat5": "text_clean",
}
ABLATION_VARIANTS = ["text_clean", "text_norm", "text_norm_stop_keepneg", "text_norm_stop_all"]

# ---------------------------------------------------------------------------
# Equal tuning budget: every model gets 4 candidate configurations (LoRA: the paper's 2 ranks).
# Classical models: chosen by inner 5-fold CV on the training part (macro-F1).
# Neural models: chosen by mean validation macro-F1 over the 5 folds of TUNING_SEED.
# The test folds are never used for selection.
# ---------------------------------------------------------------------------
TFIDF = {"ngram_range": (1, 2), "max_features": 50_000, "min_df": 2, "sublinear_tf": True}

CLASSICAL_GRIDS = {
    "LR":  {"C": [0.1, 1, 10, 100]},
    "NB":  {"alpha": [0.01, 0.1, 0.5, 1.0]},
    "SVM": {"C": [0.01, 0.1, 1, 10]},
    "RF":  {"n_estimators": [200, 500], "max_features": ["sqrt", "log2"]},
    "XGB": {"max_depth": [4, 6], "learning_rate": [0.1, 0.3]},   # n_estimators fixed at 500
}

DL = {
    "max_len": 128, "batch_size": 32, "max_epochs": 20, "patience": 3, "dropout": 0.5,   # as in the paper
    "grid": [{"lr": 1e-3, "hidden": 64}, {"lr": 1e-3, "hidden": 128},
             {"lr": 5e-4, "hidden": 64}, {"lr": 5e-4, "hidden": 128}],
    # FastText Arabic vectors (Bojanowski et al.). Downloaded once to CACHE_DIR.
    "fasttext_url": "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.ar.300.vec.gz",
}

TRANSFORMERS = {
    "AraBERT": "aubmindlab/bert-base-arabertv01",       # AraBERT v0.1
    "AraBERT-v02": "aubmindlab/bert-base-arabertv02",   # AraBERT v02 (reported as a second AraBERT row)
    "MARBERT": "UBC-NLP/MARBERT",
    "CAMeLBERT": "CAMeL-Lab/bert-base-arabic-camelbert-mix",
}
TRANSFORMER_TRAIN = {
    "max_len": 128, "batch_size": 16, "max_epochs": 10, "patience": 2,
    "weight_decay": 0.01, "warmup_ratio": 0.1, "grad_clip": 1.0,
    "grid": [{"lr": 1e-5}, {"lr": 2e-5}, {"lr": 3e-5}, {"lr": 5e-5}],
}
LORA = {
    "base_model": "MARBERT",          # LoRA is applied to this model
    "target_modules": ["query", "value"],
    "lora_dropout": 0.1, "lr": 2e-4,
    "max_epochs": 20, "patience": 3,
    "grid": [{"r": 16}, {"r": 32}],   # the two ranks of the paper; alpha = 2r; chosen on VALIDATION
}

ARAT5 = {
    "model": "UBC-NLP/AraT5v2-base-1024",
    "prefix": "صنف المشاعر: ",
    "label_words": {0: "سلبي", 1: "إيجابي"},   # prediction = label word with the higher likelihood
    "max_len": 128, "batch_size": 16, "max_epochs": 10, "patience": 2,
    "grid": [{"lr": 1e-4}, {"lr": 3e-4}, {"lr": 5e-4}, {"lr": 1e-3}],
}

DIALECT_ID_MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-mix-did-madar-corpus26"

# Instruction-tuned LLMs used through prompting (no training), 4-bit on one T4 GPU.
# Prediction = label word with the higher likelihood after the prompt (as for AraT5), so every
# tweet gets a valid label. The prompt and k were fixed in advance; nothing is tuned on test data.
LLMS = {
    "ALLaM": "ALLaM-AI/ALLaM-7B-Instruct-preview",
    "Qwen": "Qwen/Qwen2.5-7B-Instruct",
}
LLM_ALTERNATIVE_IDS = {"ALLaM": ["humain-ai/ALLaM-7B-Instruct-preview"]}   # same model, other org name
LLM = {
    "label_words": {0: "سلبي", 1: "إيجابي"},
    "instruction": ("صنّف المشاعر في التغريدة التالية إلى إيجابي أو سلبي. "
                    "أجب بكلمة واحدة فقط: إيجابي أو سلبي."),
    "k_shot": 8,                    # few-shot: 4 positive + 4 negative tweets from the fold's TRAINING part
    "batch_zero": 8, "batch_few": 4,
    "max_tweet_tokens": 128,
}
