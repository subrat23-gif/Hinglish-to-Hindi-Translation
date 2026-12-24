# Hinglish to Hindi Machine Translation

A two-phase Advanced NLP course project exploring how encoder-only approaches compare with generative encoder-decoder models for Roman-script Hinglish to Hindi (Devanagari).

## Models

| Phase | Method | Approach |
| --- | --- | --- |
| I | TF-IDF + 1-NN | Retrieve a Hindi sentence using word and character n-grams |
| I | LaBSE | Retrieve the nearest training sentence by embedding cosine similarity |
| I | Multilingual BERT | Predict a Hindi word for each Hinglish word using token classification |
| I (optional) | BM25 | Lexical sentence retrieval |
| II | mBART-50 | Fine-tune a multilingual encoder-decoder model |
| II | BERT2BERT | Fine-tune a BERT encoder plus a BERT decoder with cross-attention |
| II | NLLB-200 (600M) | Fine-tune an alternative multilingual sequence-to-sequence model |

Phase I does not perform autoregressive generation. Phase II uses teacher-forced training and beam-search decoding.

## Repository structure

```text
phase1/main.py       Encoder-only training and inference
phase2/main.py       Encoder-decoder training and inference
phase2/evaluate.py   Phase II evaluation
data/example.csv    Tiny illustrative dataset (not the course corpus)
requirements.txt
README.md
.gitignore
```

## Setup

Python 3.10 or 3.11 is recommended. From the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The transformer models download from Hugging Face on first use. Local pretrained model directories can also be supplied via the model-path flags. A CUDA GPU is strongly recommended for BERT and especially for Phase II. Reduce batch size if GPU memory is limited.

## Dataset

Place your authorized course CSV files inside `data/`. Both phases accept either `text,transliteration` or `hinglish,hindi` columns. Labeled data is cleaned, deduplicated by normalized source, and split 80:20 for training and validation (seed 42). A separate labeled validation CSV can also be supplied to Phase II. Prediction accepts a source-only CSV and preserves rows, including blank input rows.

The course dataset and original weights are not distributed here. Obtain the course corpus from the instructor-provided link if you have permission to access it. The public [L3Cube code-mixed NLP repository](https://github.com/l3cube-pune/code-mixed-nlp) is an additional reference listed in the assignment; any corpus must be converted to the expected paired format and used under its license.

## Phase I

Train all three required models:
```bash
python phase1/main.py --mode train --data data/transliteration_train.csv
```

Predict a separate test file using the trained models:
```bash
python phase1/main.py --mode predict --test-csv data/test_phase1.csv
```

Run one task independently (choose `tfidf`, `retrieval`, `bert`, or optional `bm25`):
```bash
python phase1/main.py --task tfidf --data data/transliteration_train.csv
python phase1/main.py --task bm25 --data data/transliteration_train.csv
```

Metrics: BLEU, WER (fraction, lower is better), chrF and normalized BLEU. Validation metrics are printed during training; test metrics are printed when test references are present. The outputs, fitted models and prediction CSVs are saved to `outputs/phase1/`.

## Phase II

Train all three models on the same split:
```bash
python phase2/main.py --mode train --data data/transliteration_training_data_phase2.csv
```

Alternatively, train each independently:
```bash
python phase2/main.py --model mbart --data data/transliteration_training_data_phase2.csv
python phase2/main.py --model bert --data data/transliteration_training_data_phase2.csv
python phase2/main.py --model nllb --data data/transliteration_training_data_phase2.csv
```

Generate test translations (all three checkpoints must exist; use `--model` for a single one):
```bash
python phase2/main.py --mode predict --test-csv data/test_phase2.csv
```

The models, validation and test prediction CSVs are saved to `outputs/phase2/`. For individual evaluation:
```bash
python phase2/evaluate.py outputs/phase2/mbart/validation_predictions.csv
```

Metrics follow the revised Phase II problem statement: BLEU, normalized BLEU, METEOR and BERTScore F1 (FBERT), reported on a 0–100 scale. METEOR uses Hindi exact-token matching without English stemming/WordNet. Both hypotheses and references are back-transliterated and normalized for normalized BLEU. No classification confusion matrix is applicable to whole-sentence translation.

## Limitations and reconstruction

- The Phase I source was recovered from the matching train/predict versions of the original scripts. Optional BM25 was adapted from a separate experimental version. The original LaBSE/TF-IDF hybrid experiment is not included; the required pure LaBSE method is retained.
- Phase I word alignment is proportional rather than manually annotated; the tagging model can only predict one vocabulary item per source word, cannot freely reorder words, and truncates long sequences at 128 subword tokens.
- Retrieval returns training sentences rather than generating unseen translations.
- mBART uses `hi_IN` for both sides as required; NLLB uses `hin_Deva` for both sides, as in the original training script. Roman Hinglish is noisy input and is not a separate supported language tag in these models.
- Phase II consolidates the original standalone fine-tuning and generation scripts, correcting API typos, model paths, language tags and full-dataset prediction. The original Phase II preprocessing used an 80:10:10 split; this version uses 80:20 validation and accepts a separate external test set.
- Original weights, datasets and evaluated results were not supplied, so no historical scores are claimed. This reconstruction requires training and evaluation before results can be reported.
- The project is intended for source publication, not a reproduction of the exam submission archive. Publish course datasets or checkpoints only if permitted. The included example is for format demonstration and pipeline checks, not meaningful model evaluation.
