import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("""# Assignment 04 — PDF-Based NLP Pipeline
## Next Word Prediction and Text Classification

**Course:** Natural Language Processing Lab
**Institution:** Shifa Tameer-e-Millat University, Islamabad — Faculty of Computing
**Instructor:** Mr. Sultan Haider

This notebook builds a complete pipeline from a 50-PDF category-organized corpus:
1. PDF text extraction
2. Text preprocessing (cleaning, tokenization, lemmatization)
3. Unigram / Bigram / Trigram corpus construction
4. **Part A:** CBOW & Skip-Gram Word2Vec models + next-word prediction
5. **Part B:** TF-IDF + Naive Bayes / Logistic Regression / KMeans clustering
6. Evaluation metrics and required visualizations

> **Dataset note:** `generate_sample_dataset.py` creates a synthetic 50-PDF demo corpus so
> this notebook runs end-to-end. Replace `dataset/<Category>/` with your real collected PDFs
> before final submission — no code changes are required.
""")

code("""# (Run once) Generate the synthetic sample PDF corpus if you don't yet have a real dataset/ folder
# !python generate_sample_dataset.py
""")

code("""import nltk
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
print('NLTK data ready')
""")

code("""import os
import json
import numpy as np
import pandas as pd

from preprocessing import (
    build_dataset_from_folder, add_clean_text_column, build_ngram_corpora, clean_text
)
from word2vec_models import train_all_models, predict_next_words
from classification import (
    build_tfidf_features, train_test_split_data, evaluate_classifier,
    run_classification_experiment, run_kmeans_clustering
)
import visualization as viz

DATASET_DIR = 'dataset'
OUTPUT_DIR = 'output'
MODEL_DIR = 'models'
FIG_DIR = 'figures'

for d in [OUTPUT_DIR, MODEL_DIR, FIG_DIR]:
    os.makedirs(d, exist_ok=True)
""")

md("## Step 1 — Extract Text From the PDF Corpus")
code("""df = build_dataset_from_folder(DATASET_DIR)
print(f"Documents found: {len(df)}")
print(df['Category'].value_counts())
df.head()
""")

md("## Step 2 — Text Preprocessing (Cleaning + Lemmatization)")
code("""df = add_clean_text_column(df)
df.to_csv(os.path.join(OUTPUT_DIR, 'dataset.csv'), index=False)
df[['Filename', 'Category', 'Clean_Text']].head()
""")

md("""### Example of a single cleaning pass
Demonstrates each transformation described in the assignment: lowercase, URL/email/number
removal, punctuation stripping, space normalization, tokenization, stopword removal, short-word
removal, and lemmatization.""")

code("""sample_raw = "Visit https://example.com or email me at test@example.com! Call 12345 NOW... " \\
             "The Teams are Running quickly through the fields."
print("RAW:  ", sample_raw)
print("CLEAN:", clean_text(sample_raw))
""")

md("## Step 3 — Build Unigram / Bigram / Trigram Corpora + Frequency Plots")
code("""unigram_corpus, bigram_corpus, trigram_corpus = build_ngram_corpora(df)
all_unigrams = [t for doc in unigram_corpus for t in doc]
all_bigrams = [t for doc in bigram_corpus for t in doc]
all_trigrams = [t for doc in trigram_corpus for t in doc]

print(f"Total unigrams: {len(all_unigrams)} | bigrams: {len(all_bigrams)} | trigrams: {len(all_trigrams)}")

viz.plot_top_word_frequency(all_unigrams, top_n=20)
viz.plot_ngram_frequency(all_unigrams, 'Unigram', filename='02_unigram_frequency.png')
viz.plot_ngram_frequency(all_bigrams, 'Bigram', filename='03_bigram_frequency.png')
viz.plot_ngram_frequency(all_trigrams, 'Trigram', filename='04_trigram_frequency.png')
print('Saved frequency plots to figures/')
""")

code("""from IPython.display import Image, display
display(Image(filename='figures/01_top_word_frequency.png'))
""")

md("## Part A — Next Word Prediction (CBOW & Skip-Gram Word2Vec)")
code("""w2v_models = train_all_models(unigram_corpus, bigram_corpus, trigram_corpus, save_dir=MODEL_DIR)
print('Trained models:', list(w2v_models.keys()))
""")

code("""example_queries = ['artificial intelligence', 'company', 'government', 'health', 'team']
prediction_log = {}
for query in example_queries:
    prediction_log[query] = {}
    for key, model in w2v_models.items():
        prediction_log[query][key] = predict_next_words(model, query, top_n=10)

with open(os.path.join(OUTPUT_DIR, 'next_word_predictions.json'), 'w') as f:
    json.dump(prediction_log, f, indent=2)

# Display predictions for one example query
import pprint
pprint.pprint(prediction_log['artificial intelligence'])
""")

md("""### Comparing CBOW vs Skip-Gram
CBOW predicts a target word from its surrounding context, averaging context vectors — this
makes it faster to train and tends to work well on frequent words, but can smooth over rarer
word relationships. Skip-Gram instead predicts context words from a target word, training on
many more (target, context) pairs per sentence; this generally produces better representations
for rarer words and captures more nuanced semantic relationships, at the cost of longer
training time. Below we compare their average top-3 similarity confidence across unigram,
bigram, and trigram corpora on the example queries.""")

code("""comparison_dict = {}
for gram in ['Unigram', 'Bigram', 'Trigram']:
    cbow_model = w2v_models[f'CBOW-{gram}']
    sg_model = w2v_models[f'SkipGram-{gram}']
    cbow_scores, sg_scores = [], []
    for query in example_queries:
        tok = query.split()[0]
        if tok in cbow_model.wv.key_to_index:
            sims = cbow_model.wv.most_similar(tok, topn=3)
            cbow_scores.append(np.mean([s for _, s in sims]))
        if tok in sg_model.wv.key_to_index:
            sims = sg_model.wv.most_similar(tok, topn=3)
            sg_scores.append(np.mean([s for _, s in sims]))
    comparison_dict[gram] = {
        'CBOW': float(np.mean(cbow_scores)) if cbow_scores else 0.0,
        'SkipGram': float(np.mean(sg_scores)) if sg_scores else 0.0,
    }

viz.plot_cbow_vs_skipgram(comparison_dict)
comparison_dict
""")

md("## Part B — Text Classification (TF-IDF + Naive Bayes / Logistic Regression)")
code("""ngram_settings = {'Unigram': (1, 1), 'Bigram': (1, 2), 'Trigram': (1, 3)}
labels = df['Category'].values
texts = df['Clean_Text'].values

results_table = []
best_model_info = {'f1': -1}

for gram_name, ngram_range in ngram_settings.items():
    results, vectorizer, split_data = run_classification_experiment(
        texts, labels, gram_name, ngram_range, save_dir=MODEL_DIR
    )
    for model_name, res in results.items():
        results_table.append({
            'Model': model_name, 'Ngram': gram_name,
            'Accuracy': res['accuracy'], 'Precision': res['precision'],
            'Recall': res['recall'], 'F1': res['f1'],
        })
        if res['f1'] > best_model_info['f1']:
            best_model_info = {
                'f1': res['f1'], 'model': model_name, 'ngram': gram_name,
                'confusion_matrix': res['confusion_matrix'], 'report': res['report'],
            }

results_df = pd.DataFrame(results_table)
results_df.to_csv(os.path.join(OUTPUT_DIR, 'classification_results.csv'), index=False)
results_df
""")

code("""viz.plot_classification_comparison(results_table)

class_labels = sorted(df['Category'].unique())
viz.plot_confusion_matrix(
    best_model_info['confusion_matrix'], class_labels,
    f"{best_model_info['model']} ({best_model_info['ngram']})"
)

print(f"Best model: {best_model_info['model']} ({best_model_info['ngram']}) -- F1={best_model_info['f1']:.4f}\\n")
print(best_model_info['report'])
""")

md("## KMeans Clustering + PCA Visualization")
code("""X_uni, _ = build_tfidf_features(texts, ngram_range=(1, 1))
n_clusters = len(class_labels)
km_results = run_kmeans_clustering(X_uni, labels, n_clusters=n_clusters, save_dir=MODEL_DIR)

print(f"Adjusted Rand Index (KMeans vs true category labels): {km_results['adjusted_rand_index']:.4f}")
viz.plot_pca_clusters(km_results['pca_coords'], km_results['cluster_labels'], labels)
""")

code("""from IPython.display import Image, display
for fig in sorted(os.listdir('figures')):
    print(fig)
    display(Image(filename=os.path.join('figures', fig)))
""")

md("""## Discussion & Conclusion

See `report/Assignment_04_Report.docx` for the full written discussion, comparison tables,
and conclusions. In summary:

- All 6 Word2Vec models (CBOW/Skip-Gram × Unigram/Bigram/Trigram) trained successfully;
  Skip-Gram tends to surface more diverse, semantically related candidate words for the
  example queries, while CBOW converges faster on frequent terms.
- Naive Bayes and Logistic Regression were evaluated across unigram/bigram/trigram TF-IDF
  features using an 80/20 train-test split (random_state=42); the best-performing
  configuration is reported above with a full confusion matrix and classification report.
- KMeans clustering (k = number of categories) was compared to the true category labels
  using the Adjusted Rand Index and visualized via PCA in 2D.
- **Remember:** these results were produced on a synthetic demo corpus. Re-run this notebook
  with your real 50-PDF dataset before final submission.
""")

nb['cells'] = cells
with open('Assignment_04_NLP_Pipeline.ipynb', 'w') as f:
    nbf.write(nb, f)

print("Notebook written.")
