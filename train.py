import os
import argparse
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
)
import evaluate


def get_data(model_name: str, max_len: int):
    """
    Load and tokenize the Persian news dataset.

    The dataset `RohanAiLab/persian_news_dataset` contains news articles in Persian
    and a `category` field representing the target label. This function loads
    the train split, tokenizes the text, and sets up the label mapping.
    """
    # Load the dataset; it comes with a train split only.
    dataset = load_dataset("RohanAiLab/persian_news_dataset")

    # Extract the label names and create id2label/label2id dicts.
    labels = dataset["train"].features["category"]
    id2label = {i: labels.names[i] for i in range(len(labels.names))}
    label2id = {v: k for k, v in id2label.items()}

    # Initialize the tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    # Tokenization function
    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_len,
        )

    # Tokenize the dataset. Remove unused columns for efficiency.
    tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=["text", "title"])
    # Convert the categorical label to a numeric id.
    tokenized = tokenized.class_encode_column("category")

    collator = DataCollatorWithPadding(tokenizer)
    return tokenized, collator, id2label, label2id, tokenizer


def main():
    parser = argparse.ArgumentParser(description="Fine-tune mDeBERTa on Persian news data")
    parser.add_argument("--model_name", default="microsoft/mdeberta-v3-base", help="Base model name")
    parser.add_argument("--output_dir", default="ckpt", help="Directory to save checkpoints")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size per device")
    parser.add_argument("--max_len", type=int, default=256, help="Maximum sequence length")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="Warmup ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--eval_steps", type=int, default=2000, help="Evaluation steps")
    args = parser.parse_args()

    # Load data and tokenizer
    dataset, collator, id2label, label2id, tokenizer = get_data(
        args.model_name, args.max_len
    )

    num_labels = len(id2label)

    # Load pre-trained model with classification head
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )

    # Metrics
    metric_acc = evaluate.load("accuracy")
    metric_f1 = evaluate.load("f1")

    def compute_metrics(pred):
        preds = np.argmax(pred.predictions, axis=1)
        acc = metric_acc.compute(
            references=pred.label_ids, predictions=preds
        )["accuracy"]
        f1m = metric_f1.compute(
            references=pred.label_ids, predictions=preds, average="macro"
        )["f1"]
        return {"accuracy": acc, "f1_macro": f1m}

    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        num_train_epochs=args.epochs,
        warmup_ratio=args.warmup_ratio,
        evaluation_strategy="steps",
        save_strategy="steps",
        save_total_limit=2,
        logging_steps=100,
        eval_steps=args.eval_steps,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        seed=args.seed,
        report_to="none",
    )

    # Instantiate the Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"].shuffle(seed=args.seed).select(
            range(min(800000, len(dataset["train"])))
        ),
        eval_dataset=dataset["train"].select(range(50000)),
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    # Train
    trainer.train()

    # Save the model and tokenizer
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
