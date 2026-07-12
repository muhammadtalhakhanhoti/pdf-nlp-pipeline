"""
main.py
-------
End-to-end pipeline runner:
1. Extract text from PDFs -> build dataset.csv
2. Clean text, build unigram/bigram/trigram corpora
3. Train CBOW & Skip-Gram Word2Vec models (6 total) + next-word predictions
4. Train Naive Bayes & Logistic Regression on TF-IDF (unigram/bigram/trigram)
5. Run KMeans clustering + PCA visualization
6. Generate all required plots
7. Save a results summary (JSON + CSV) for use in the report
"""

import os
import json
import numpy as np
import pandas as pd

from preprocessing import (
    build_dataset_from_folder, add_clean_text_column, build_ngram_corpora,
)
from word2vec_models import train_all_models, predict_next_words
from classification import (
    build_tfidf_features, train_test_split_data, evaluate_classifier,
    run_classification_experiment, run_kmeans_clustering,
)
import visualization as viz

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

DATASET_DIR = "dataset"
OUTPUT_DIR = "output"
MODEL_DIR = "models"
FIG_DIR = "figures"


def main():
    for d in [OUTPUT_DIR, MODEL_DIR, FIG_DIR]:
        os.makedirs(d, exist_ok=True)

    # ---------------------------------------------------------------
    # STEP 1: Extract text from PDFs
    # ---------------------------------------------------------------
    print("\n=== STEP 1: Extracting text from PDF corpus ===")
    df = build_dataset_from_folder(DATASET_DIR)
    print(f"Documents found: {len(df)} across categories: {sorted(df['Category'].unique())}")

    # ---------------------------------------------------------------
    # STEP 2: Clean text
    # ---------------------------------------------------------------
    print("\n=== STEP 2: Cleaning text ===")
    df = add_clean_text_column(df)
    df.to_csv(os.path.join(OUTPUT_DIR, "dataset.csv"), index=False)
    print(f"Saved cleaned dataset -> {OUTPUT_DIR}/dataset.csv")

    # ---------------------------------------------------------------
    # STEP 3: Build n-gram corpora
    # ---------------------------------------------------------------
    print("\n=== STEP 3: Building n-gram corpora ===")
    unigram_corpus, bigram_corpus, trigram_corpus = build_ngram_corpora(df)
    all_unigram_tokens = [tok for doc in unigram_corpus for tok in doc]
    all_bigram_tokens = [tok for doc in bigram_corpus for tok in doc]
    all_trigram_tokens = [tok for doc in trigram_corpus for tok in doc]
    print(f"Total unigrams: {len(all_unigram_tokens)}, bigrams: {len(all_bigram_tokens)}, "
          f"trigrams: {len(all_trigram_tokens)}")

    # Frequency plots
    viz.plot_top_word_frequency(all_unigram_tokens, top_n=20)
    viz.plot_ngram_frequency(all_unigram_tokens, "Unigram", filename="02_unigram_frequency.png")
    viz.plot_ngram_frequency(all_bigram_tokens, "Bigram", filename="03_bigram_frequency.png")
    viz.plot_ngram_frequency(all_trigram_tokens, "Trigram", filename="04_trigram_frequency.png")

    # ---------------------------------------------------------------
    # STEP 4 (PART A): Train Word2Vec models (CBOW + Skip-Gram)
    # ---------------------------------------------------------------
    print("\n=== STEP 4: Training Word2Vec models (CBOW & Skip-Gram) ===")
    w2v_models = train_all_models(unigram_corpus, bigram_corpus, trigram_corpus, save_dir=MODEL_DIR)

    example_queries = ["artificial intelligence", "company", "government", "health", "team"]
    prediction_log = {}
    for query in example_queries:
        prediction_log[query] = {}
        for key, model in w2v_models.items():
            preds = predict_next_words(model, query, top_n=10)
            prediction_log[query][key] = preds

    with open(os.path.join(OUTPUT_DIR, "next_word_predictions.json"), "w") as f:
        json.dump(prediction_log, f, indent=2)

    # CBOW vs SkipGram comparison metric: average similarity score of top-3 predictions
    comparison_dict = {}
    for gram in ["Unigram", "Bigram", "Trigram"]:
        cbow_model = w2v_models[f"CBOW-{gram}"]
        sg_model = w2v_models[f"SkipGram-{gram}"]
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
            "CBOW": float(np.mean(cbow_scores)) if cbow_scores else 0.0,
            "SkipGram": float(np.mean(sg_scores)) if sg_scores else 0.0,
        }
    viz.plot_cbow_vs_skipgram(comparison_dict)

    # ---------------------------------------------------------------
    # STEP 5 (PART B): Text Classification with TF-IDF
    # ---------------------------------------------------------------
    print("\n=== STEP 5: Text classification (Naive Bayes & Logistic Regression) ===")
    ngram_settings = {"Unigram": (1, 1), "Bigram": (1, 2), "Trigram": (1, 3)}
    labels = df["Category"].values
    texts = df["Clean_Text"].values

    results_table = []
    all_results = {}
    best_model_info = {"f1": -1}

    for gram_name, ngram_range in ngram_settings.items():
        results, vectorizer, split_data = run_classification_experiment(
            texts, labels, gram_name, ngram_range, save_dir=MODEL_DIR
        )
        all_results[gram_name] = results
        for model_name, res in results.items():
            results_table.append({
                "Model": model_name,
                "Ngram": gram_name,
                "Accuracy": res["accuracy"],
                "Precision": res["precision"],
                "Recall": res["recall"],
                "F1": res["f1"],
            })
            if res["f1"] > best_model_info["f1"]:
                best_model_info = {
                    "f1": res["f1"], "model": model_name, "ngram": gram_name,
                    "confusion_matrix": res["confusion_matrix"], "report": res["report"],
                }

    results_df = pd.DataFrame(results_table)
    results_df.to_csv(os.path.join(OUTPUT_DIR, "classification_results.csv"), index=False)
    print(results_df)

    viz.plot_classification_comparison(results_table)

    class_labels = sorted(df["Category"].unique())
    viz.plot_confusion_matrix(
        best_model_info["confusion_matrix"], class_labels,
        f"{best_model_info['model']} ({best_model_info['ngram']})"
    )

    with open(os.path.join(OUTPUT_DIR, "best_model_report.txt"), "w") as f:
        f.write(f"Best Model: {best_model_info['model']} ({best_model_info['ngram']})\n")
        f.write(f"F1-score: {best_model_info['f1']:.4f}\n\n")
        f.write(best_model_info["report"])

    # ---------------------------------------------------------------
    # STEP 6: KMeans Clustering
    # ---------------------------------------------------------------
    print("\n=== STEP 6: KMeans clustering ===")
    X_uni, _ = build_tfidf_features(texts, ngram_range=(1, 1))
    n_clusters = len(class_labels)
    km_results = run_kmeans_clustering(X_uni, labels, n_clusters=n_clusters, save_dir=MODEL_DIR)
    print(f"Adjusted Rand Index (KMeans vs true labels): {km_results['adjusted_rand_index']:.4f}")

    viz.plot_pca_clusters(km_results["pca_coords"], km_results["cluster_labels"], labels)

    with open(os.path.join(OUTPUT_DIR, "kmeans_results.json"), "w") as f:
        json.dump({"adjusted_rand_index": km_results["adjusted_rand_index"],
                    "n_clusters": n_clusters}, f, indent=2)

    # ---------------------------------------------------------------
    # STEP 7: Summary
    # ---------------------------------------------------------------
    print("\n=== PIPELINE COMPLETE ===")
    print(f"Best classifier: {best_model_info['model']} on {best_model_info['ngram']} "
          f"features (F1={best_model_info['f1']:.4f})")
    print(f"KMeans Adjusted Rand Index: {km_results['adjusted_rand_index']:.4f}")
    print(f"All outputs saved under: {OUTPUT_DIR}/, {MODEL_DIR}/, {FIG_DIR}/")


if __name__ == "__main__":
    main()
