"""Metrics from the revised Phase II assignment."""
import argparse
import re


def roman(text):
    from indic_transliteration.sanscript import transliterate, DEVANAGARI, ITRANS
    text = transliterate(text, DEVANAGARI, ITRANS).lower()
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


class NoWordNet:
    # English WordNet synonym lookup is not appropriate for Hindi.
    def synsets(self, word):
        return []


class IdentityStemmer:
    def stem(self, word):
        return word


def evaluate(refs, preds, title="Evaluation"):
    import sacrebleu
    from nltk.translate.meteor_score import meteor_score
    from bert_score import score
    from statistics import mean

    if not refs or len(refs) != len(preds):
        raise ValueError("Expected equally sized, nonempty prediction and reference lists.")
    bleu = sacrebleu.corpus_bleu(preds, [refs]).score
    normalized = sacrebleu.corpus_bleu([roman(p) for p in preds], [[roman(r) for r in refs]]).score
    meteor = mean(meteor_score([r.split()], p.split(), wordnet=NoWordNet(), stemmer=IdentityStemmer())
                  for r, p in zip(refs, preds)) * 100
    _, _, f1 = score(preds, refs, lang="hi", verbose=False)
    print(f"\n{title}\nBLEU: {bleu:.4f}\nNormalized BLEU: {normalized:.4f}\n"
          f"METEOR: {meteor:.4f}\nFBERT (F1): {f1.mean().item() * 100:.4f}")


if __name__ == "__main__":
    import pandas as pd
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="Prediction CSV with reference and prediction columns")
    args = parser.parse_args()
    df = pd.read_csv(args.csv, dtype=str, keep_default_na=False)
    evaluate(df.reference.tolist(), df.prediction.tolist())
