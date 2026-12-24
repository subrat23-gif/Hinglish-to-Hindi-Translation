"""Phase II: fine-tune and compare mBART, BERT2BERT and NLLB."""
import argparse
import gc
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

MODELS = {
    "mbart": "facebook/mbart-large-50-many-to-many-mmt",
    "bert": "bert-base-multilingual-cased",
    "nllb": "facebook/nllb-200-distilled-600M",
}
LANGUAGES = {"mbart": "hi_IN", "nllb": "hin_Deva"}


def read_csv(path, training=False):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    cols = {c.strip().lower(): c for c in frame.columns}
    src = next((cols[x] for x in ("text", "hinglish", "source", "input") if x in cols), None)
    tgt = next((cols[x] for x in ("transliteration", "hindi", "target", "translation") if x in cols), None)
    if src is None or (training and tgt is None):
        raise ValueError("Expected text/transliteration or hinglish/hindi columns.")
    data = pd.DataFrame({"hinglish": frame[src].map(lambda x: " ".join(x.lower().split()))})
    if tgt:
        data["hindi"] = frame[tgt].str.strip()
    if training:
        data = data[(data.hinglish != "") & (data.hindi != "")].drop_duplicates("hinglish")
    if data.empty:
        raise ValueError("No usable CSV rows.")
    return data.reset_index(drop=True)


def load_model(name, path, training=False):
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, EncoderDecoderModel
    lang = LANGUAGES.get(name)
    tokenizer = AutoTokenizer.from_pretrained(path, **({"src_lang": lang, "tgt_lang": lang} if lang else {}))
    if name == "bert":
        if training:
            model = EncoderDecoderModel.from_encoder_decoder_pretrained(path, path)
        else:
            model = EncoderDecoderModel.from_pretrained(path)
        for cfg in (model.config, model.generation_config):
            cfg.decoder_start_token_id = tokenizer.cls_token_id
            cfg.eos_token_id = tokenizer.sep_token_id
            cfg.pad_token_id = tokenizer.pad_token_id
        model.config.vocab_size = model.config.decoder.vocab_size
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(path)
        lang_id = tokenizer.convert_tokens_to_ids(lang)
        if lang_id == tokenizer.unk_token_id:
            raise ValueError(f"Tokenizer does not recognize {lang}")
        model.generation_config.forced_bos_token_id = lang_id
    return tokenizer, model


def make_dataset(frame, tokenizer, name, max_length):
    from datasets import Dataset
    encoded = tokenizer(frame.hinglish.tolist(), text_target=frame.hindi.tolist(),
                        truncation=True, max_length=max_length)
    if name == "bert":
        # Decoder adds [CLS] when it shifts the labels for teacher forcing.
        encoded["labels"] = [labels[1:] for labels in encoded["labels"]]
    return Dataset.from_dict(dict(encoded))


def train_model(name, train, valid, args):
    import torch
    from transformers import DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments
    tokenizer, model = load_model(name, getattr(args, name + "_path"), training=True)
    folder = Path(args.output_dir) / name
    train_ds = make_dataset(train, tokenizer, name, args.max_length)
    valid_ds = make_dataset(valid, tokenizer, name, args.max_length)
    model.config.use_cache = False
    config = Seq2SeqTrainingArguments(
        output_dir=str(folder),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.accumulation,
        learning_rate=5e-5 if name == "bert" else 3e-5,
        num_train_epochs=args.epochs,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        logging_steps=10,
        report_to="none",
        seed=args.seed,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=config,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        processing_class=tokenizer,
    )
    trainer.train()
    model.config.use_cache = True
    trainer.save_model(str(folder / "best"))
    tokenizer.save_pretrained(folder / "best")
    del trainer, model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def generate(name, data, args):
    import torch
    folder = Path(args.output_dir) / name / "best"
    if not args.checkpoint and not folder.exists():
        raise FileNotFoundError(f"Train {name} first, or provide its saved model with --checkpoint.")
    path = args.checkpoint or str(folder)
    tokenizer, model = load_model(name, path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    preds = []
    for i in range(0, len(data), args.batch_size):
        texts = data.hinglish.iloc[i:i + args.batch_size].tolist()
        batch = tokenizer(texts, return_tensors="pt", padding=True,
                          truncation=True, max_length=args.max_length,
                          return_token_type_ids=False).to(device)
        with torch.inference_mode():
            ids = model.generate(**batch, num_beams=args.beams,
                                 max_new_tokens=args.max_length)
        preds.extend(tokenizer.batch_decode(ids, skip_special_tokens=True))
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds


def run_predictions(name, data, args, split):
    from evaluate import evaluate
    preds = generate(name, data, args)
    folder = Path(args.output_dir) / name
    folder.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame({"hinglish": data.hinglish, "prediction": preds})
    if "hindi" in data:
        result["reference"] = data.hindi
    result.to_csv(folder / (split + "_predictions.csv"), index=False)
    if "hindi" in data and data.hindi.ne("").all():
        evaluate(data.hindi.tolist(), preds, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["train", "predict"], default="train")
    parser.add_argument("--model", choices=["all", *MODELS], default="all")
    parser.add_argument("--data", default="data/transliteration_training_data_phase2.csv")
    parser.add_argument("--validation-csv", help="Optional separate labeled validation CSV")
    parser.add_argument("--test-csv", default="data/test_phase2.csv")
    parser.add_argument("--output-dir", default="outputs/phase2")
    parser.add_argument("--checkpoint", help="Existing fine-tuned directory for one model in predict mode")
    for name, path in MODELS.items():
        parser.add_argument("--" + name + "-path", default=path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--beams", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.checkpoint and (args.model == "all" or args.mode != "predict"):
        parser.error("--checkpoint requires predict mode and one model")
    if min(args.batch_size, args.accumulation, args.epochs, args.max_length, args.beams) < 1:
        parser.error("Training and generation sizes must be positive.")
    names = list(MODELS) if args.model == "all" else [args.model]
    if args.mode == "train":
        data = read_csv(args.data, training=True)
        if args.validation_csv:
            train, valid = data, read_csv(args.validation_csv, training=True)
            if set(train.hinglish) & set(valid.hinglish):
                raise ValueError("Training and validation sources overlap.")
        else:
            train, valid = train_test_split(data, test_size=.2, random_state=args.seed)
        print(f"Training rows: {len(train)} | Validation rows: {len(valid)}")
        for name in names:
            train_model(name, train, valid, args)
            run_predictions(name, valid, args, "validation")
    else:
        data = read_csv(args.test_csv)
        for name in names:
            run_predictions(name, data, args, "test")


if __name__ == "__main__":
    main()
