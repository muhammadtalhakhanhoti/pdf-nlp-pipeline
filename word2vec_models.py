"""
word2vec_models.py
-------------------
Trains CBOW and Skip-Gram Word2Vec models on unigram, bigram, and trigram
corpora (6 models total) and provides a next-word prediction function.
"""

import os
import joblib
from gensim.models import Word2Vec

MODEL_DIR = "models"


def train_word2vec(corpus, sg: int, vector_size: int = 100, window: int = 5,
                    min_count: int = 1, epochs: int = 50, workers: int = 2) -> Word2Vec:
    """
    Train a Word2Vec model.
    sg = 0 -> CBOW, sg = 1 -> Skip-Gram
    """
    model = Word2Vec(
        sentences=corpus,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=sg,
        epochs=epochs,
        workers=workers,
        seed=42,
    )
    return model


def train_all_models(unigram_corpus, bigram_corpus, trigram_corpus, save_dir: str = MODEL_DIR):
    """
    Trains and saves all 6 required models:
    CBOW-Unigram, CBOW-Bigram, CBOW-Trigram,
    SkipGram-Unigram, SkipGram-Bigram, SkipGram-Trigram
    """
    os.makedirs(save_dir, exist_ok=True)
    corpora = {"Unigram": unigram_corpus, "Bigram": bigram_corpus, "Trigram": trigram_corpus}
    architectures = {"CBOW": 0, "SkipGram": 1}

    models = {}
    for arch_name, sg_flag in architectures.items():
        for gram_name, corpus in corpora.items():
            # filter out empty documents
            filtered_corpus = [doc for doc in corpus if len(doc) > 0]
            key = f"{arch_name}-{gram_name}"
            print(f"Training {key} ...")
            model = train_word2vec(filtered_corpus, sg=sg_flag)
            model.save(os.path.join(save_dir, f"{key}.model"))
            models[key] = model
    return models


def load_all_models(save_dir: str = MODEL_DIR):
    models = {}
    for arch_name in ["CBOW", "SkipGram"]:
        for gram_name in ["Unigram", "Bigram", "Trigram"]:
            key = f"{arch_name}-{gram_name}"
            path = os.path.join(save_dir, f"{key}.model")
            if os.path.exists(path):
                models[key] = Word2Vec.load(path)
    return models


def predict_next_words(model: Word2Vec, text: str, top_n: int = 10):
    """
    Given a trained Word2Vec model and an input phrase, return the top_n
    most similar / likely next words.

    For a phrase, we look at the last known word(s) present in the model's
    vocabulary and use most_similar() to approximate "next word" prediction.
    This is the standard approach for embedding-based next-word suggestion
    since Word2Vec itself does not model sequence order beyond the context
    window used at training time.
    """
    tokens = text.lower().split()
    known_tokens = [t for t in tokens if t in model.wv.key_to_index]

    if not known_tokens:
        return []

    try:
        if len(known_tokens) == 1:
            similar = model.wv.most_similar(known_tokens[0], topn=top_n)
        else:
            similar = model.wv.most_similar(positive=known_tokens, topn=top_n)
        return [word for word, score in similar]
    except KeyError:
        return []


if __name__ == "__main__":
    from preprocessing import build_dataset_from_folder, add_clean_text_column, build_ngram_corpora

    df = build_dataset_from_folder("dataset")
    df = add_clean_text_column(df)
    uni, bi, tri = build_ngram_corpora(df)
    models = train_all_models(uni, bi, tri)

    example = "artificial intelligence" if "artificial" in models["CBOW-Unigram"].wv.key_to_index else "technology"
    print(f"\nNext word predictions for '{example}':")
    for key, model in models.items():
        preds = predict_next_words(model, example, top_n=5)
        print(f"  {key}: {preds}")
