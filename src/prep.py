"""Arabic text preprocessing variants.

text_clean             : remove URLs, @mentions, the 'RT' marker, line breaks and repeated spaces.
text_norm              : text_clean + remove diacritics and tatweel, unify Alef/Ya/Hamza/Ta-Marbuta,
                         remove punctuation, digits and Latin letters. All words are kept.
text_norm_stop_keepneg : text_norm + remove Arabic NLTK stopwords, but keep negation words.
text_norm_stop_all     : the pipeline used in the submitted paper: text_norm + remove the stopwords of
                         ALL languages in NLTK (nltk.corpus.stopwords.words() without a language),
                         which also deletes negation particles such as لا / ما / لم / لن / ليس.
"""
import re
import string

from config import DATA_DIR

# Negation words that must never be removed (MSA + Levantine/Jordanian forms)
NEGATIONS = {
    "لا", "ما", "لم", "لن", "ليس", "ليست", "لست", "لسنا", "ليسوا", "لستم", "غير", "بدون", "دون",
    "ولا", "وما", "ولم", "ولن", "وليس", "مش", "مو", "مب", "ماني", "مافي", "مفيش", "ماكو", "بلا",
}

PUNCTUATION = '''`÷×؛<>_()*&^%][ـ،/:"؟.,'{}~¦+|!”…“–«»''' + string.punctuation
_PUNCT_TABLE = str.maketrans({c: " " for c in PUNCTUATION})
_DIACRITICS = re.compile("[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_URL = re.compile(r"(https?://\S+|www\.\S+)")
_MENTION = re.compile(r"@\w+")
_LATIN_DIGITS = re.compile(r"[A-Za-z0-9\u0660-\u0669\u06F0-\u06F9]")
_SPACES = re.compile(r"\s+")


def _read_list(path):
    with open(path, encoding="utf-8") as f:
        return {w.strip() for w in f if w.strip()}


def normalise_letters(text):
    text = re.sub("[إأآا]", "ا", text)
    text = text.replace("ى", "ي").replace("ؤ", "ء").replace("ئ", "ء")
    text = text.replace("ة", "ه").replace("گ", "ك")
    return text


def clean(text):
    text = str(text)
    text = _URL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = re.sub(r"\bRT\b", " ", text)
    return _SPACES.sub(" ", text).strip()


def norm(text):
    text = clean(text)
    text = _DIACRITICS.sub("", text)
    text = text.translate(_PUNCT_TABLE)
    text = _LATIN_DIGITS.sub(" ", text)
    text = normalise_letters(text)
    return _SPACES.sub(" ", text).strip()


def build_stopword_sets():
    """Return (arabic_keep_negations, all_languages_like_the_paper), both normalised like the text."""
    arabic = _read_list(DATA_DIR / "stopwords_nltk_arabic.txt")
    all_lang = _read_list(DATA_DIR / "stopwords_nltk_all_languages.txt")
    neg_norm = {normalise_letters(w) for w in NEGATIONS}
    arabic_keepneg = {normalise_letters(w) for w in arabic} - neg_norm
    # The paper's code compared the normalised text against the raw (un-normalised) NLTK list;
    # this is reproduced as it was, so the ablation shows the effect of the original pipeline.
    return arabic_keepneg, all_lang


def remove_words(text, words):
    return " ".join(w for w in text.split() if w not in words)


def add_all_variants(df, text_col="text"):
    arabic_keepneg, all_lang = build_stopword_sets()
    df["text_clean"] = df[text_col].map(clean)
    df["text_norm"] = df[text_col].map(norm)
    df["text_norm_stop_keepneg"] = df["text_norm"].map(lambda t: remove_words(t, arabic_keepneg))
    df["text_norm_stop_all"] = df["text_norm"].map(lambda t: remove_words(t, all_lang))
    return df
