# Persian News Classification (mDeBERTa‑v3)

This repository provides a simple example of fine‑tuning a multilingual DeBERTa model on a Persian news dataset for text classification.  The base model is **microsoft/mdeberta‑v3‑base**, which is pre‑trained on a multilingual corpus that includes Persian.  The training dataset `RohanAiLab/persian_news_dataset` contains 19 news categories.

## Files

| File         | Description |
|--------------|-------------|
| `train.py`   | Script to fine‑tune a pretrained model on the dataset. |
| `eval.py`    | Evaluate a trained model on a held‑out subset and report accuracy and macro‑F1. |
| `run.py`     | Run inference on a single input text using a saved checkpoint. |
| `requirements.txt` | List of Python dependencies. |
| `README.md`  | This file. |

## Usage

Install the dependencies in a Python environment:

```bash
pip install -r requirements.txt
```

### Training

```bash
python train.py --model_name microsoft/mdeberta-v3-base --epochs 2 --batch 16 --max_len 256 --output_dir ckpt-mdeberta
```

The script downloads the dataset, fine‑tunes the model, and saves the best checkpoint to `ckpt-mdeberta`.

### Evaluation

```bash
python eval.py --ckpt ckpt-mdeberta
```

This prints the accuracy and macro‑F1 scores on a subset of the training data.

### Inference

```bash
python run.py --ckpt ckpt-mdeberta --text "قیمت دلار امروز با افت همراه شد و بورس تهران سبزپوش بود."
```

The script outputs a JSON object containing the predicted label ID and its human‑readable name.

## Notes

* The dataset `persian_daily_news` referred to in the prompt does not include labels and is thus unsuitable for a supervised classification task.  The `persian_news_dataset` is used instead because it contains labeled examples.
* The training and evaluation scripts use a subset of the data and a small number of epochs to keep runtime reasonable on limited hardware.
