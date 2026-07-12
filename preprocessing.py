"""
preprocessing.py
-----------------
Handles PDF text extraction and full text preprocessing pipeline:
lowercasing, URL/email/number/punctuation removal, space normalization,
tokenization, stopword removal, short-word removal, lemmatization,
and unigram/bigram/trigram corpus generation.
"""

import os
import re
import string
import pandas as pd
import fitz  # PyMuPDF
from tqdm import tqdm
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

URL_PATTERN = re.compile(r"http\S+|www\.\S+")
EMAIL_PATTERN = re.compile(r"\S+@\S+")
NUMBER_PATTERN = re.compile(r"\d+")
MULTI_SPACE_PATTERN = re.compile(r"\s+")


# --------------------------------------------------------------------------
# PDF EXTRACTION
# --------------------------------------------------------------------------
def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract raw text from a single PDF file using PyMuPDF."""
    text_chunks = []
    try:
        with fitz.open(pdf_path) as doc:
            for page in doc:
                text_chunks.append(page.get_text())
    except Exception as exc:
        print(f"[WARN] Failed to read {pdf_path}: {exc}")
        return ""
    return "\n".join(text_chunks)


def build_dataset_from_folder(dataset_dir: str) -> pd.DataFrame:
    """
    Walk a category-organized folder of PDFs and build a DataFrame with
    columns: Filename, Category, Raw_Text.
    Folder structure expected:
        dataset_dir/
            Category1/file1.pdf
            Category2/file2.pdf
    """
    records = []
    categories = sorted(
        [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]
    )
    for category in categories:
        cat_path = os.path.join(dataset_dir, category)
        pdf_files = sorted([f for f in os.listdir(cat_path) if f.lower().endswith(".pdf")])
        for fname in tqdm(pdf_files, desc=f"Extracting [{category}]"):
            full_path = os.path.join(cat_path, fname)
            raw_text = extract_text_from_pdf(full_path)
            records.append({"Filename": fname, "Category": category, "Raw_Text": raw_text})
    df = pd.DataFrame(records)
    return df


# --------------------------------------------------------------------------
# TEXT CLEANING
# --------------------------------------------------------------------------
def clean_text(text: str, min_token_len: int = 3) -> str:
    """
    Full cleaning pipeline applied to a single raw text string:
    lowercase -> remove URLs -> remove emails -> remove numbers ->
    remove punctuation -> normalize spaces -> tokenize -> stopword removal ->
    remove short tokens -> lemmatize -> rejoin.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    text = text.lower()
    text = URL_PATTERN.sub(" ", text)
    text = EMAIL_PATTERN.sub(" ", text)
    text = NUMBER_PATTERN.sub(" ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = MULTI_SPACE_PATTERN.sub(" ", text).strip()

    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t.isalpha()]
    tokens = [t for t in tokens if t not in STOPWORDS]
    tokens = [t for t in tokens if len(t) >= min_token_len]
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]

    return " ".join(tokens)


def add_clean_text_column(df: pd.DataFrame) -> pd.DataFrame:
    tqdm.pandas(desc="Cleaning text")
    df["Clean_Text"] = df["Raw_Text"].progress_apply(clean_text)
    return df


# --------------------------------------------------------------------------
# N-GRAM CORPUS GENERATION
# --------------------------------------------------------------------------
def tokens_from_clean_text(clean_text_str: str):
    return clean_text_str.split() if isinstance(clean_text_str, str) else []


def make_ngrams(tokens, n: int):
    """Return list of n-gram strings (space joined) for a token list."""
    if len(tokens) < n:
        return []
    return [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def build_ngram_corpora(df: pd.DataFrame):
    """
    Build unigram, bigram, trigram token-lists per document (used for
    Word2Vec training) and return them as three lists-of-lists.
    """
    unigram_corpus, bigram_corpus, trigram_corpus = [], [], []
    for clean in df["Clean_Text"]:
        tokens = tokens_from_clean_text(clean)
        unigram_corpus.append(tokens)
        bigram_corpus.append(make_ngrams(tokens, 2))
        trigram_corpus.append(make_ngrams(tokens, 3))
    return unigram_corpus, bigram_corpus, trigram_corpus


if __name__ == "__main__":
    # Quick standalone test
    df = build_dataset_from_folder("dataset")
    df = add_clean_text_column(df)
    os.makedirs("output", exist_ok=True)
    df.to_csv("output/dataset.csv", index=False)
    print(df.head())
    print(f"Total documents processed: {len(df)}")
