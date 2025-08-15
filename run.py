import argparse
import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def main():
    parser = argparse.ArgumentParser(
        description="Run inference on a fine-tuned Persian news classifier"
    )
    parser.add_argument("--ckpt", required=True, help="Checkpoint directory")
    parser.add_argument("--text", required=True, help="Input text")
    parser.add_argument(
        "--max_len", type=int, default=256, help="Maximum sequence length"
    )
    args = parser.parse_args()

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(args.ckpt, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.ckpt)

    # Tokenize input text
    enc = tokenizer(
        args.text, truncation=True, max_length=args.max_len, return_tensors="pt"
    )
    # Predict
    logits = model(**enc).logits
    pred_id = int(torch.argmax(logits, dim=-1).item())

    # Retrieve label name from the model config
    id2label = model.config.id2label
    label_name = id2label[str(pred_id)]

    print(
        json.dumps(
            {"label_id": pred_id, "label": label_name},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
