# Hinglish to Hindi Machine Translation

Hinglish is Hindi written in the Roman alphabet, often mixed with English words. This NLP project explores two approaches to converting informal Hinglish sentences into Hindi written in Devanagari.

**Example**

| Input (Hinglish) | Target (Hindi) |
| --- | --- |
| aap kaise hain | आप कैसे हैं |
| mujhe kitab pasand hai | मुझे किताब पसंद है |
| kal milte hain | कल मिलते हैं |

The objective is to compare translation without an autoregressive decoder against neural sequence-to-sequence translation with a decoder, using the same kind of parallel Hinglish–Hindi data.

## Phase 1 — Encoder-Only Translation and Retrieval

This phase explores how Hindi translations can be produced without an autoregressive decoder. It compares statistical text-retrieval methods, dense sentence embeddings, and contextual token classification.

| Method | How it works |
| --- | --- |
| **TF-IDF + 1-Nearest Neighbour** | Represents Hinglish sentences using word and character n-grams, finds the closest training sentence using cosine distance, and returns its paired Hindi translation. |
| **LaBSE Sentence Retrieval** | Encodes Hinglish sentences into multilingual dense embeddings, retrieves the nearest training sentence by cosine similarity, and returns its Hindi translation. |
| **Multilingual BERT Token Classification** | Aligns source and target words using proportional alignment, fine-tunes a BERT encoder with a Hindi vocabulary classification head, and combines the predicted Hindi words. |
| **BM25 (additional experiment)** | Retrieves the closest training sentence using lexical relevance scores based on token frequency and document length. |

### Workflow

1. Load and clean the parallel Hinglish–Hindi corpus.
2. Split the data into training and validation sets.
3. Fit the TF-IDF and retrieval systems, or train the BERT token classifier.
4. Predict Hindi translations without generating tokens autoregressively.
5. Evaluate the translations against reference sentences and save predictions and model artifacts.

## Phase 2 — Encoder-Decoder Neural Machine Translation

This phase fine-tunes generative sequence-to-sequence transformers. In contrast to Phase 1, these models use an encoder to represent the source sentence and a decoder to generate Hindi tokens sequentially.

| Model | How it works |
| --- | --- |
| **mBART-50** | Fine-tunes a pretrained multilingual encoder-decoder transformer with Hindi language tokens (`hi_IN`) on paired Hinglish–Hindi sentences. |
| **BERT2BERT** | Combines a multilingual BERT encoder and BERT decoder through Hugging Face's EncoderDecoderModel. Decoder cross-attention connects the output generation to the source representation. |
| **NLLB-200 Distilled 600M** | Fine-tunes an alternative multilingual encoder-decoder translation model with the Hindi language tag `hin_Deva`. |

### Workflow

1. Tokenize Hinglish inputs and Hindi reference sentences.
2. Fine-tune each pretrained model using teacher forcing: the decoder receives shifted target tokens during training.
3. Select the checkpoint with the best validation loss and save it with its tokenizer.
4. Generate Hindi translations using beam-search decoding.
5. Compare the generated sentences with the reference translations using standard NLP metrics.

## Evaluation

| Metric | Phase 1 | Phase 2 | What it measures |
| --- | :---: | :---: | --- |
| BLEU | Yes | Yes | Overlap of word n-grams with the reference |
| Normalized BLEU | Yes | Yes | BLEU after Roman transliteration and normalization |
| WER | Yes | — | Word-level edit errors; lower is better |
| chrF | Yes | — | Character-level overlap |
| METEOR | — | Yes | Token-level precision and recall with a word-order penalty |
| BERTScore F1 (FBERT) | — | Yes | Contextual similarity between predictions and references |

Phase 1 reports BLEU and chrF on a 0–100 scale and WER as a fraction. Phase 2 reports its metrics on a 0–100 scale. Hindi METEOR uses exact-token matching without English stemming or WordNet.

## Repository structure

```text
Hinglish-to-Hindi-Translation/
├── phase1_encoder_only/
│   └── main.py            # TF-IDF, LaBSE, BERT tagging, optional BM25
├── phase2_encoder_decoder/
│   ├── main.py            # mBART, BERT2BERT and NLLB training/generation
│   └── evaluate.py        # Phase 2 translation metrics
├── data/
│   └── example.csv        # Illustrative input and reference pairs
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Python 3.10 or 3.11 is recommended.

From the repository root, create and activate a virtual environment:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Pretrained transformer models are downloaded from Hugging Face on first use. Local model directories can also be provided using the model-path arguments. A CUDA-enabled GPU is recommended for neural-model training.

## Dataset

Place the parallel training CSV and separate test CSV in the `data/` directory. Both implementations accept either of these column formats:

```csv
text,transliteration
aap kaise hain,आप कैसे हैं
```

```csv
hinglish,hindi
aap kaise hain,आप कैसे हैं
```

Training uses an 80:20 training/validation split with random seed 42 after cleaning and deduplicating the source sentences. Phase 2 also accepts a separate labeled validation CSV. Test files can contain only the source column; if Hindi references are supplied, scores are printed during evaluation.

The repository contains an illustrative CSV for format reference. Supply an authorized parallel corpus and train the models to create checkpoints and evaluation results. The [L3Cube code-mixed NLP repository](https://github.com/l3cube-pune/code-mixed-nlp) is a dataset reference listed in the course assignment.

## Running Phase 1 — Encoder-Only Translation

Train the three main methods:

```bash
python phase1_encoder_only/main.py --mode train --data data/transliteration_train.csv
```

Train individual methods using the `--task` argument:

```bash
python phase1_encoder_only/main.py --task tfidf --data data/transliteration_train.csv
python phase1_encoder_only/main.py --task retrieval --data data/transliteration_train.csv
python phase1_encoder_only/main.py --task bert --data data/transliteration_train.csv
python phase1_encoder_only/main.py --task bm25 --data data/transliteration_train.csv
```

Generate translations for a separate test set using saved models:

```bash
python phase1_encoder_only/main.py --mode predict --test-csv data/test_phase1.csv
```

Select an individual saved model by adding its `--task` argument. Model artifacts and prediction CSVs are saved in `outputs/phase1/`.

## Running Phase 2 — Encoder-Decoder Translation

Train mBART, BERT2BERT and NLLB on the same data split:

```bash
python phase2_encoder_decoder/main.py --mode train --data data/transliteration_training_data_phase2.csv
```

Train individual models:

```bash
python phase2_encoder_decoder/main.py --model mbart --data data/transliteration_training_data_phase2.csv
python phase2_encoder_decoder/main.py --model bert --data data/transliteration_training_data_phase2.csv
python phase2_encoder_decoder/main.py --model nllb --data data/transliteration_training_data_phase2.csv
```

Generate translations from the saved models:

```bash
python phase2_encoder_decoder/main.py --mode predict --test-csv data/test_phase2.csv
```

Use `--model` to predict with a single model. Saved checkpoints and prediction CSVs are written to `outputs/phase2/`. To evaluate a saved prediction CSV:

```bash
python phase2_encoder_decoder/evaluate.py outputs/phase2/mbart/validation_predictions.csv
```

## Technologies

Python, PyTorch, Hugging Face Transformers, Sentence Transformers, scikit-learn, pandas, SacreBLEU, NLTK, JiWER, and BERTScore.

