import argparse
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import evaluate


def main():
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned model on Persian news")
    parser.add_argument("--ckpt", required=True, help="Checkpoint directory")
    parser.add_argument(
        "--max_len", type=int, default=256, help="Maximum sequence length"
    )
    args = parser.parse_args()

    # Load dataset
    dataset = load_dataset("RohanAiLab/persian_news_dataset")

    # Load tokenizer and model from checkpoint
    tokenizer = AutoTokenizer.from_pretrained(args.ckpt, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.ckpt)

    # Metrics
    acc = evaluate.load("accuracy")
    f1 = evaluate.load("f1")

    # Evaluate on a subset for speed
    texts = dataset["train"]["text"][:100000]
    labels = dataset["train"]["category"][:100000]

    # Batch processing
    batch_size = 64
    predictions = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        enc = tokenizer(
            batch_texts,
            truncation=True,
            max_length=args.max_len,
            padding=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = model(**enc).logits.cpu().numpy()
        predictions.extend(np.argmax(logits, axis=1))

    # Compute metrics
    acc_result = acc.compute(
        references=labels[: len(predictions)], predictions=predictions
    )["accuracy"]
    f1_result = f1.compute(
        references=labels[: len(predictions)],
        predictions=predictions,
        average="macro",
    )["f1"]

    print(
        {
            "accuracy": acc_result,
            "f1_macro": f1_result,
        }
    )


if __name__ == "__main__":
    main()
