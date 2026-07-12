"""
visualization.py
-----------------
All required plots: top-word frequency, unigram/bigram/trigram frequency,
CBOW vs Skip-Gram comparison, classification model comparison, confusion
matrix, and PCA visualization of KMeans clusters.
"""

import os
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

sns.set_theme(style="whitegrid")
FIG_DIR = "figures"


def _ensure_dir():
    os.makedirs(FIG_DIR, exist_ok=True)


def plot_top_word_frequency(all_tokens, top_n=20, filename="01_top_word_frequency.png"):
    _ensure_dir()
    counter = Counter(all_tokens)
    common = counter.most_common(top_n)
    words, counts = zip(*common) if common else ([], [])
    plt.figure(figsize=(10, 6))
    sns.barplot(x=list(counts), y=list(words), hue=list(words), palette="viridis", legend=False)
    plt.title(f"Top {top_n} Word Frequency (After Preprocessing)")
    plt.xlabel("Frequency")
    plt.ylabel("Word")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, filename), dpi=150)
    plt.close()


def plot_ngram_frequency(ngram_list, n_label, top_n=15, filename=None):
    _ensure_dir()
    counter = Counter(ngram_list)
    common = counter.most_common(top_n)
    grams, counts = zip(*common) if common else ([], [])
    plt.figure(figsize=(10, 6))
    sns.barplot(x=list(counts), y=list(grams), hue=list(grams), palette="mako", legend=False)
    plt.title(f"Top {top_n} {n_label} Frequency")
    plt.xlabel("Frequency")
    plt.ylabel(n_label)
    plt.tight_layout()
    fname = filename or f"{n_label.lower()}_frequency.png"
    plt.savefig(os.path.join(FIG_DIR, fname), dpi=150)
    plt.close()


def plot_cbow_vs_skipgram(comparison_dict, filename="05_cbow_vs_skipgram.png"):
    """
    comparison_dict: { 'Unigram': {'CBOW': score, 'SkipGram': score}, ... }
    'score' here = average similarity score of top predictions (proxy metric).
    """
    _ensure_dir()
    labels = list(comparison_dict.keys())
    cbow_scores = [comparison_dict[k]["CBOW"] for k in labels]
    sg_scores = [comparison_dict[k]["SkipGram"] for k in labels]

    x = np.arange(len(labels))
    width = 0.35
    plt.figure(figsize=(8, 6))
    plt.bar(x - width / 2, cbow_scores, width, label="CBOW", color="#4C72B0")
    plt.bar(x + width / 2, sg_scores, width, label="Skip-Gram", color="#DD8452")
    plt.xticks(x, labels)
    plt.ylabel("Avg. Top-N Similarity Score")
    plt.title("CBOW vs Skip-Gram: Average Prediction Confidence")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, filename), dpi=150)
    plt.close()


def plot_classification_comparison(results_table, filename="06_classification_comparison.png"):
    """
    results_table: list of dicts with keys Model, Ngram, Accuracy, Precision, Recall, F1
    """
    _ensure_dir()
    import pandas as pd
    df = pd.DataFrame(results_table)
    df["Setting"] = df["Model"] + " (" + df["Ngram"] + ")"
    plt.figure(figsize=(11, 6))
    df_melt = df.melt(id_vars="Setting", value_vars=["Accuracy", "Precision", "Recall", "F1"],
                       var_name="Metric", value_name="Score")
    sns.barplot(data=df_melt, x="Setting", y="Score", hue="Metric")
    plt.xticks(rotation=30, ha="right")
    plt.title("Classification Model Comparison (Accuracy / Precision / Recall / F1)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, filename), dpi=150)
    plt.close()


def plot_confusion_matrix(cm, class_labels, model_name, filename="07_confusion_matrix.png"):
    _ensure_dir()
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_labels, yticklabels=class_labels)
    plt.title(f"Confusion Matrix - {model_name} (Best Model)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, filename), dpi=150)
    plt.close()


def plot_pca_clusters(coords, cluster_labels, true_labels, filename="08_pca_kmeans_clusters.png"):
    _ensure_dir()
    import pandas as pd
    df = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1],
                        "Cluster": cluster_labels.astype(str), "TrueLabel": true_labels})
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sns.scatterplot(data=df, x="PC1", y="PC2", hue="Cluster", palette="tab10", ax=axes[0], s=70)
    axes[0].set_title("PCA Projection - KMeans Predicted Clusters")
    sns.scatterplot(data=df, x="PC1", y="PC2", hue="TrueLabel", palette="tab10", ax=axes[1], s=70)
    axes[1].set_title("PCA Projection - True Category Labels")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, filename), dpi=150)
    plt.close()
