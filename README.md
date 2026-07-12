# PDF-Based NLP Pipeline: Next Word Prediction & Text Classification

**Course:** Natural Language Processing Lab — Assignment 04
**Institution:** Shifa Tameer-e-Millat University, Islamabad — Faculty of Computing
**Instructor:** Mr. Sultan Haider

## 1. Project Overview

This project implements a complete NLP pipeline that:

1. Extracts text from a self-collected corpus of 50 category-organized PDF documents.
2. Cleans and preprocesses the text (lowercasing, URL/email/number/punctuation removal,
   tokenization, stopword removal, short-token removal, lemmatization).
3. Builds unigram, bigram, and trigram versions of the corpus.
4. **Part A — Next Word Prediction:** trains 6 Word2Vec models (CBOW and Skip-Gram, each
   on unigrams/bigrams/trigrams) and predicts likely next words for a given phrase.
5. **Part B — Text Classification:** builds TF-IDF features (unigram/bigram/trigram) and
   trains Naive Bayes and Logistic Regression classifiers, plus KMeans clustering compared
   against the true category labels.
6. Generates all required evaluation metrics and visualizations.

> **Note on the dataset used in this repository:** a genuine, self-collected 50-PDF corpus
> was not available in the build environment, so `generate_sample_dataset.py` creates a
> **synthetic** 50-PDF sample corpus (5 categories × 10 files) purely so the pipeline can be
> demonstrated end-to-end and every script/notebook cell can be verified to run. **Before
> submitting, replace the contents of `dataset/<Category>/` with your own real, collected PDF
> files and re-run `main.py`** — the code itself needs no changes. Because the synthetic
> corpus uses cleanly separated vocabulary per category, the sample classification results
> are close to perfect; expect more realistic (lower, more varied) accuracy once you run this
> on genuine, overlapping real-world text.

## 2. Folder Structure

```
Project/
├── dataset/                     # PDF corpus, organized as dataset/<Category>/*.pdf
│   ├── Sports/
│   ├── Technology/
│   ├── Health/
│   ├── Business/
│   └── Politics/
├── output/
│   ├── dataset.csv              # Filename, Category, Raw_Text, Clean_Text
│   ├── classification_results.csv
│   ├── best_model_report.txt
│   ├── next_word_predictions.json
│   └── kmeans_results.json
├── models/                      # Saved Word2Vec (.model), TF-IDF/classifier (.joblib) models
├── figures/                     # All generated graphs (01-08, see below)
├── report/                      # Assignment_04_Report.docx
├── generate_sample_dataset.py   # Creates the synthetic demo PDF corpus (see note above)
├── preprocessing.py             # PDF extraction + text cleaning + n-gram building
├── word2vec_models.py           # CBOW / Skip-Gram training + next-word prediction
├── classification.py            # TF-IDF, Naive Bayes, Logistic Regression, KMeans
├── visualization.py             # All required plots
├── main.py                      # Runs the full pipeline end-to-end
├── Assignment_04_NLP_Pipeline.ipynb  # Notebook version of the full pipeline
├── requirements.txt
└── README.md
```

## 3. Installation

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The first run will also need a couple of NLTK data packages (only required once):

```python
import nltk
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")
nltk.download("punkt")
nltk.download("punkt_tab")
```

## 4. Required Packages

PyMuPDF, pandas, numpy, re (stdlib), nltk, gensim, scikit-learn, matplotlib, seaborn,
wordcloud, collections (stdlib), joblib, tqdm, reportlab (sample-dataset generation only).

## 5. Running Instructions

```bash
# 1. (Optional) generate the synthetic demo dataset — skip this if you already have your
#    own real dataset/<Category>/*.pdf folders in place.
python generate_sample_dataset.py

# 2. Run the full pipeline
python main.py

# 3. Or step through interactively
jupyter notebook Assignment_04_NLP_Pipeline.ipynb
```

## 6. Expected Outputs

- `output/dataset.csv` — Filename, Category, Raw_Text, Clean_Text for every document.
- `models/` — 6 Word2Vec models (`CBOW-*.model`, `SkipGram-*.model`) and 3 TF-IDF vectorizers
  plus 6 trained classifiers (`NaiveBayes_*`, `LogisticRegression_*`) and `KMeans.joblib`.
- `output/classification_results.csv` — Accuracy/Precision/Recall/F1 for every model × n-gram
  combination.
- `output/best_model_report.txt` — full classification report for the best-performing model.
- `output/next_word_predictions.json` — top-10 predicted next words for 5 example phrases
  across all 6 Word2Vec models.
- `output/kmeans_results.json` — Adjusted Rand Index comparing KMeans clusters to true labels.
- `figures/01_top_word_frequency.png` ... `08_pca_kmeans_clusters.png` — the 8 required plots.
- `report/Assignment_04_Report.docx` — the full written report.

## 7. Screenshots Section

See `figures/` for all rendered plots (frequency distributions, CBOW vs Skip-Gram comparison,
classification model comparison, confusion matrix, and PCA cluster visualization). Each plot
is also embedded and discussed in `report/Assignment_04_Report.docx`.

## 8. Reproducing With Your Real Dataset

1. Collect 50 real PDF files (news articles, reports, blog posts, etc.) across 5 categories.
2. Place them into `dataset/<CategoryName>/*.pdf` (folder name = class label).
3. Delete the synthetic files first if reusing this folder structure.
4. Run `python main.py` — no code changes required.
5. Re-open the report and swap in the newly generated figures/tables if you want updated
   numbers reflected in the write-up.
