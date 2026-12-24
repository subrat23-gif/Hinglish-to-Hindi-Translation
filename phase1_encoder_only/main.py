#!/usr/bin/env python3
"""Phase I Hinglish-to-Hindi: TF-IDF, LaBSE retrieval, and BERT tagging."""

import argparse
import json
import random
import re
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_csv(path, training=False):
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    aliases = {c.strip().lower(): c for c in data.columns}
    source = next((aliases[x] for x in ("text", "hinglish", "source", "input") if x in aliases), None)
    target = next((aliases[x] for x in ("transliteration", "hindi", "target", "translation") if x in aliases), None)
    if source is None or (training and target is None):
        raise ValueError("Expected text/transliteration or hinglish/hindi CSV columns.")
    data = data.rename(columns={source: "text", **({target: "transliteration"} if target else {})})
    data = data[["text"] + (["transliteration"] if target else [])].copy()
    data["text"] = data["text"].map(lambda x: " ".join(x.lower().split()))
    if target:
        data["transliteration"] = data["transliteration"].str.strip()
    if training:
        data = data[(data.text != "") & (data.transliteration != "")].drop_duplicates("text")
    if data.empty:
        raise ValueError("No usable rows in CSV.")
    return data.reset_index(drop=True)


def evaluate(references, predictions, title):
    """Corpus BLEU, corpus WER, chrF, and BLEU after Roman transliteration."""
    import jiwer
    from sacrebleu.metrics import BLEU, CHRF
    print(f"\n{title}")
    print(f"BLEU:            {BLEU().corpus_score(predictions, [references]).score:.4f}")
    print(f"WER:             {jiwer.wer(references, predictions):.4f} (lower is better)")
    print(f"chrF:            {CHRF().corpus_score(predictions, [references]).score:.4f}")
    try:
        from indic_transliteration.sanscript import transliterate, DEVANAGARI, ITRANS
        def roman(x):
            return " ".join(re.sub(r"[^\w\s]", " ", transliterate(x, DEVANAGARI, ITRANS).lower()).split())
        roman_refs = [roman(x) for x in references]
        roman_preds = [roman(x) for x in predictions]
        score = BLEU().corpus_score(roman_preds, [roman_refs]).score
        print(f"Normalized BLEU: {score:.4f}")
    except ImportError:
        print("Normalized BLEU: unavailable; install indic-transliteration")


def save_predictions(folder, inputs, references, predictions, filename):
    folder.mkdir(parents=True, exist_ok=True)
    result = {"input": inputs, "prediction": predictions}
    if references is not None:
        result["reference"] = references
    pd.DataFrame(result).to_csv(folder / filename, index=False)


# TASK 1: TF-IDF + 1-NN

def make_vectorizer():
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", min_df=1,
                                 sublinear_tf=True, max_features=150000)),
        ("char", TfidfVectorizer(analyzer="char", ngram_range=(1, 5),
                                 min_df=1, sublinear_tf=True, max_features=250000)),
    ])


def train_tfidf(train, valid, output_dir):
    print("\n[TASK 1] TF-IDF + 1-nearest-neighbour")
    vectorizer = make_vectorizer()
    train_x = vectorizer.fit_transform(train.text)
    valid_x = vectorizer.transform(valid.text)
    model = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute").fit(train_x)
    nearest = model.kneighbors(valid_x, return_distance=False).ravel()
    predictions = train.iloc[nearest].transliteration.tolist()
    references = valid.transliteration.tolist()
    evaluate(references, predictions, "Task 1 — TF-IDF + 1-NN")

    folder = Path(output_dir) / "task1_tfidf"
    folder.mkdir(parents=True, exist_ok=True)
    dump(vectorizer, folder / "vectorizer.joblib")
    dump(model, folder / "nearest_neighbours.joblib")
    train[["text", "transliteration"]].to_csv(folder / "training_pairs.csv", index=False)
    save_predictions(folder, valid.text.tolist(), references, predictions,
                     "validation_predictions.csv")


def predict_tfidf(test, output_dir):
    folder = Path(output_dir) / "task1_tfidf"
    vectorizer = load(folder / "vectorizer.joblib")
    model = load(folder / "nearest_neighbours.joblib")
    train = pd.read_csv(folder / "training_pairs.csv", dtype=str, keep_default_na=False)
    nearest = model.kneighbors(vectorizer.transform(test.text), return_distance=False).ravel()
    predictions = train.iloc[nearest].transliteration.tolist()
    refs = test.transliteration.tolist() if "transliteration" in test and test.transliteration.ne("").all() else None
    if refs is not None:
        evaluate(refs, predictions, "Task 1 — test evaluation")
    save_predictions(folder, test.text.tolist(), refs, predictions, "test_predictions.csv")
    return predictions


# OPTIONAL: lexical BM25 retrieval (not a substitute for LaBSE).
def bm25_tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def build_bm25(texts):
    index = defaultdict(list)
    lengths = []
    for i, text in enumerate(texts):
        counts = Counter(bm25_tokens(text))
        lengths.append(sum(counts.values()))
        for token, count in counts.items():
            index[token].append((i, count))
    n = len(lengths)
    idf = {token: math.log(1 + (n - len(postings) + .5) / (len(postings) + .5))
           for token, postings in index.items()}
    return dict(index), lengths, idf


def bm25_predict(texts, artifact):
    index, lengths, idf, targets = artifact
    avg = max(1e-12, sum(lengths) / len(lengths))
    predictions = []
    for text in texts:
        scores = defaultdict(float)
        for token in sorted(set(bm25_tokens(text))):
            for i, tf in index.get(token, []):
                norm = 1.5 * (.25 + .75 * lengths[i] / avg)
                scores[i] += idf[token] * tf * 2.5 / (tf + norm)
        best = max(scores, key=lambda i: (scores[i], -i)) if scores else 0
        predictions.append(targets[best])
    return predictions


def train_bm25(train, valid, output_dir):
    folder = Path(output_dir) / "bm25"
    folder.mkdir(parents=True, exist_ok=True)
    artifact = (*build_bm25(train.text), train.transliteration.tolist())
    dump(artifact, folder / "index.joblib")
    preds = bm25_predict(valid.text, artifact)
    refs = valid.transliteration.tolist()
    evaluate(refs, preds, "Optional BM25 retrieval")
    save_predictions(folder, valid.text.tolist(), refs, preds, "validation_predictions.csv")


def predict_bm25(test, output_dir):
    folder = Path(output_dir) / "bm25"
    preds = bm25_predict(test.text, load(folder / "index.joblib"))
    refs = test.transliteration.tolist() if "transliteration" in test and test.transliteration.ne("").all() else None
    if refs is not None:
        evaluate(refs, preds, "BM25 test evaluation")
    save_predictions(folder, test.text.tolist(), refs, preds, "test_predictions.csv")
    return preds


# TASK 2: LaBSE sentence retrieval

def load_labse(path, device):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(str(path), device=device)


def nearest_embeddings(queries, corpus):
    # Process small batches instead of allocating the whole similarity matrix.
    return np.concatenate([(queries[i:i+128] @ corpus.T).argmax(axis=1)
                           for i in range(0, len(queries), 128)])


def train_retrieval(train, valid, model_path, output_dir, batch_size):
    print("\n[TASK 2] LaBSE sentence retrieval")
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    encoder = load_labse(model_path, device)
    train_emb = encoder.encode(train.text.tolist(), batch_size=batch_size,
                               convert_to_numpy=True, normalize_embeddings=True,
                               show_progress_bar=True)
    valid_emb = encoder.encode(valid.text.tolist(), batch_size=batch_size,
                               convert_to_numpy=True, normalize_embeddings=True,
                               show_progress_bar=True)
    nearest = nearest_embeddings(valid_emb, train_emb)
    predictions = train.iloc[nearest].transliteration.tolist()
    references = valid.transliteration.tolist()
    evaluate(references, predictions, "Task 2 — LaBSE cosine retrieval")

    folder = Path(output_dir) / "task2_retrieval"
    folder.mkdir(parents=True, exist_ok=True)
    encoder.save(str(folder / "encoder"))
    np.save(folder / "train_embeddings.npy", train_emb)
    train[["text", "transliteration"]].to_csv(folder / "training_pairs.csv", index=False)
    save_predictions(folder, valid.text.tolist(), references, predictions,
                     "validation_predictions.csv")


def predict_retrieval(test, model_path, output_dir, batch_size):
    folder = Path(output_dir) / "task2_retrieval"
    train = pd.read_csv(folder / "training_pairs.csv", dtype=str, keep_default_na=False)
    train_emb = np.load(folder / "train_embeddings.npy")
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = load_labse(folder / "encoder" if (folder / "encoder").exists() else model_path, device)
    test_emb = encoder.encode(test.text.tolist(), batch_size=batch_size,
                              convert_to_numpy=True, normalize_embeddings=True,
                              show_progress_bar=True)
    nearest = nearest_embeddings(test_emb, train_emb)
    predictions = train.iloc[nearest].transliteration.tolist()
    refs = test.transliteration.tolist() if "transliteration" in test and test.transliteration.ne("").all() else None
    if refs is not None:
        evaluate(refs, predictions, "Task 2 — test evaluation")
    save_predictions(folder, test.text.tolist(), refs, predictions, "test_predictions.csv")
    return predictions


# TASK 3: BERT token classification

def align_words(source, target, target_vocab):
    """Simple proportional alignment; the corpus has no word-alignment labels."""
    src, tgt = source.split(), target.split()
    if not src:
        return []
    if not tgt:
        return [target_vocab["[UNK]"]] * len(src)
    labels = []
    for i in range(len(src)):
        j = round(i * (len(tgt) - 1) / max(1, len(src) - 1))
        labels.append(target_vocab.get(tgt[j], target_vocab["[UNK]"]))
    return labels


def predict_bert_rows(texts, model, tokenizer, id_to_word, device):
    import torch
    model.eval()
    predictions = []
    with torch.no_grad():
        for text in texts:
            words = text.split()
            if not words:
                predictions.append("")
                continue
            enc = tokenizer(words, is_split_into_words=True, truncation=True,
                            max_length=128, return_tensors="pt")
            word_ids = enc.word_ids()
            inputs = {key: value.to(device) for key, value in enc.items()}
            token_ids = model(**inputs).logits.argmax(-1)[0].cpu().tolist()
            output, seen = [], set()
            for pos, word_id in enumerate(word_ids):
                if word_id is None or word_id in seen:
                    continue
                seen.add(word_id)
                output.append(id_to_word.get(int(token_ids[pos]), "[UNK]"))
            predictions.append(" ".join(output))
    return predictions


def train_bert(train, valid, model_path, output_dir, epochs, batch_size):
    print("\n[TASK 3] BERT token-level classification")
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import AutoTokenizer, AutoModelForTokenClassification

    target_words = sorted({w for s in train.transliteration for w in s.split()})
    target_vocab = {"[UNK]": 0}
    for word in target_words:
        if word not in target_vocab:
            target_vocab[word] = len(target_vocab)
    id_to_word = {i: w for w, i in target_vocab.items()}
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("Task 3 requires a fast tokenizer.")

    class PairDataset(Dataset):
        def __init__(self, frame):
            self.items = []
            for _, row in frame.iterrows():
                words = row.text.split()
                enc = tokenizer(words, is_split_into_words=True,
                                truncation=True, max_length=128)
                word_labels = align_words(row.text, row.transliteration, target_vocab)
                labels, previous = [], None
                for word_id in enc.word_ids():
                    if word_id is None or word_id == previous:
                        labels.append(-100)
                    elif word_id < len(word_labels):
                        labels.append(word_labels[word_id])
                    else:
                        labels.append(-100)
                    previous = word_id
                self.items.append((dict(enc), labels))
        def __len__(self):
            return len(self.items)
        def __getitem__(self, index):
            return self.items[index]

    def collate(items):
        encodings, label_rows = zip(*items)
        batch = tokenizer.pad(list(encodings), padding=True, return_tensors="pt")
        labels = torch.full(batch["input_ids"].shape, -100, dtype=torch.long)
        for i, row in enumerate(label_rows):
            labels[i, :len(row)] = torch.tensor(row, dtype=torch.long)
        batch["labels"] = labels
        return batch

    loader = DataLoader(PairDataset(train), batch_size=batch_size,
                        shuffle=True, collate_fn=collate)
    model = AutoModelForTokenClassification.from_pretrained(
        model_path, num_labels=len(target_vocab), ignore_mismatched_sizes=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}/{epochs} — loss: {total_loss / max(1, len(loader)):.4f}")

    predictions = predict_bert_rows(valid.text.tolist(), model, tokenizer,
                                    id_to_word, device)
    references = valid.transliteration.tolist()
    evaluate(references, predictions, "Task 3 — BERT token classification")
    folder = Path(output_dir) / "task3_bert"
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(folder / "model")
    tokenizer.save_pretrained(folder / "model")
    with open(folder / "target_vocab.json", "w", encoding="utf-8") as f:
        json.dump(target_vocab, f, ensure_ascii=False)
    save_predictions(folder, valid.text.tolist(), references, predictions,
                     "validation_predictions.csv")


def predict_bert(test, output_dir):
    import torch
    from transformers import AutoTokenizer, AutoModelForTokenClassification
    folder = Path(output_dir) / "task3_bert"
    model_dir = folder / "model"
    with open(folder / "target_vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)
    id_to_word = {int(i): word for word, i in vocab.items()}
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        model_dir, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    predictions = predict_bert_rows(test.text.tolist(), model, tokenizer,
                                    id_to_word, device)
    refs = test.transliteration.tolist() if "transliteration" in test and test.transliteration.ne("").all() else None
    if refs is not None:
        evaluate(refs, predictions, "Task 3 — test evaluation")
    save_predictions(folder, test.text.tolist(), refs, predictions, "test_predictions.csv")
    return predictions


def main():
    parser = argparse.ArgumentParser(description="Phase I Hinglish-to-Hindi system")
    parser.add_argument("--mode", choices=["train", "predict"], default="train")
    parser.add_argument("--data", default="data/transliteration_train.csv",
                        help="Training CSV: text, transliteration")
    parser.add_argument("--test-csv", default="data/test_phase1.csv",
                        help="Test CSV: text column; transliteration optional")
    parser.add_argument("--task", choices=["all", "tfidf", "retrieval", "bert", "bm25"],
                        default="all")
    parser.add_argument("--labse-path",
                        default="sentence-transformers/LaBSE")
    parser.add_argument("--bert-path",
                        default="bert-base-multilingual-cased")
    parser.add_argument("--output-dir", default="outputs/phase1")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    set_seed(args.seed)

    if args.mode == "train":
        data = read_csv(args.data, training=True)
        train, valid = train_test_split(data, test_size=0.20,
                                        random_state=args.seed, shuffle=True)
        train, valid = train.reset_index(drop=True), valid.reset_index(drop=True)
        print(f"Rows: {len(data)} | Train: {len(train)} | Validation: {len(valid)}")
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        if args.task == "bm25":
            train_bm25(train, valid, args.output_dir)
        if args.task in ("all", "tfidf"):
            train_tfidf(train, valid, args.output_dir)
        if args.task in ("all", "retrieval"):
            train_retrieval(train, valid, args.labse_path,
                            args.output_dir, args.batch_size)
        if args.task in ("all", "bert"):
            train_bert(train, valid, args.bert_path, args.output_dir,
                       args.epochs, args.batch_size)
        print("\nTraining and validation completed. Models saved.")
    else:
        test = read_csv(args.test_csv, training=False)
        print(f"Test rows: {len(test)}. Loading saved models; no training performed.")
        results = {"input": test.text.tolist()}
        if args.task == "bm25":
            results["bm25_prediction"] = predict_bm25(test, args.output_dir)
        if args.task in ("all", "tfidf"):
            results["tfidf_prediction"] = predict_tfidf(test, args.output_dir)
        if args.task in ("all", "retrieval"):
            results["labse_prediction"] = predict_retrieval(
                test, args.labse_path, args.output_dir, args.batch_size)
        if args.task in ("all", "bert"):
            results["bert_prediction"] = predict_bert(test, args.output_dir)
        output = Path(args.output_dir) / f"test_predictions_{args.task}.csv"
        pd.DataFrame(results).to_csv(output, index=False)
        print("\nAll test predictions saved to:", output)


if __name__ == "__main__":
    main()
