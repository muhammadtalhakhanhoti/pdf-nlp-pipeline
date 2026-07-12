"""
classification.py
------------------
TF-IDF feature generation (unigram/bigram/trigram), Naive Bayes,
Logistic Regression classifiers, and KMeans clustering, with full
evaluation (accuracy, precision, recall, F1, confusion matrix).
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, adjusted_rand_score
)
from sklearn.decomposition import PCA

MODEL_DIR = "models"
OUTPUT_DIR = "output"


def build_tfidf_features(texts, ngram_range=(1, 1), max_features: int = 3000):
    vectorizer = TfidfVectorizer(ngram_range=ngram_range, max_features=max_features)
    X = vectorizer.fit_transform(texts)
    return X, vectorizer


def train_test_split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def evaluate_classifier(y_true, y_pred, average="macro"):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=average, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "report": classification_report(y_true, y_pred, zero_division=0),
    }


def run_classification_experiment(texts, labels, ngram_name: str, ngram_range,
                                   save_dir: str = MODEL_DIR):
    """
    Runs TF-IDF -> {NaiveBayes, LogisticRegression} -> evaluation for one
    n-gram setting. Returns a results dict.
    """
    os.makedirs(save_dir, exist_ok=True)
    X, vectorizer = build_tfidf_features(texts, ngram_range=ngram_range)
    X_train, X_test, y_train, y_test = train_test_split_data(X, labels)

    results = {}

    nb = MultinomialNB()
    nb.fit(X_train, y_train)
    nb_pred = nb.predict(X_test)
    results["NaiveBayes"] = evaluate_classifier(y_test, nb_pred)
    joblib.dump(nb, os.path.join(save_dir, f"NaiveBayes_{ngram_name}.joblib"))

    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    results["LogisticRegression"] = evaluate_classifier(y_test, lr_pred)
    joblib.dump(lr, os.path.join(save_dir, f"LogisticRegression_{ngram_name}.joblib"))

    joblib.dump(vectorizer, os.path.join(save_dir, f"TFIDF_{ngram_name}.joblib"))

    return results, vectorizer, (X_train, X_test, y_train, y_test)


def run_kmeans_clustering(X, true_labels, n_clusters: int, save_dir: str = MODEL_DIR):
    """
    Fits KMeans on TF-IDF features, compares to true labels via Adjusted
    Rand Index, and returns cluster assignments plus a 2D PCA projection
    for visualization.
    """
    os.makedirs(save_dir, exist_ok=True)
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = km.fit_predict(X)
    ari = adjusted_rand_score(true_labels, cluster_labels)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X.toarray())

    joblib.dump(km, os.path.join(save_dir, "KMeans.joblib"))

    return {
        "cluster_labels": cluster_labels,
        "adjusted_rand_index": ari,
        "pca_coords": coords,
    }
