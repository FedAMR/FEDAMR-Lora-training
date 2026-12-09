"""Step 3: compare BEFORE (base) vs AFTER (base + LoRA adapter) on the same test set.

Loads the base model once; the base result is produced with the adapter
switched off, so both numbers come from the identical weights + quantization.

Run:  python medgemma/evaluate.py
"""
import json
import os

import pandas as pd
import torch
from peft import PeftModel
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import (
    AutoModelForImageTextToText,
    AutoTokenizer,
    BitsAndBytesConfig,
)

BASE_ID = "google/medgemma-4b-it"
ADAPTER_DIR = "outputs/medgemma-amr-lora"
TEST_PATH = "medgemma_data/test.jsonl"
RESULTS_DIR = "results"
BATCH = 16

tokenizer = AutoTokenizer.from_pretrained(BASE_ID)
tokenizer.padding_side = "left"


def parse(text):
    t = text.strip().lower()
    if t.startswith("resistant"):
        return 1
    if t.startswith("susceptible"):
        return 0
    return -1  # invalid / off-format


@torch.no_grad()
def predict(model, prompts):
    preds, raws = [], []
    for i in range(0, len(prompts), BATCH):
        chunk = prompts[i : i + BATCH]
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in chunk
        ]
        enc = tokenizer(
            texts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(model.device)
        out = model.generate(**enc, max_new_tokens=5, do_sample=False)
        gen = out[:, enc["input_ids"].shape[1] :]
        for g in gen:
            raw = tokenizer.decode(g, skip_special_tokens=True)
            raws.append(raw)
            preds.append(parse(raw))
        print(f"  {min(i + BATCH, len(prompts))}/{len(prompts)}", end="\r")
    print()
    return preds, raws


def metrics(y_true, y_pred):
    invalid = sum(p == -1 for p in y_pred)
    # invalid answers count as wrong: map them to the opposite class
    fixed = [(1 - t) if p == -1 else p for t, p in zip(y_true, y_pred)]
    return {
        "accuracy": accuracy_score(y_true, fixed),
        "macro_f1": f1_score(y_true, fixed, average="macro"),
        "precision_resistant": precision_score(y_true, fixed, zero_division=0),
        "recall_resistant": recall_score(y_true, fixed, zero_division=0),
        "invalid_rate": invalid / len(y_true),
        "confusion_matrix [[TN,FP],[FN,TP]]": confusion_matrix(
            y_true, fixed, labels=[0, 1]
        ).tolist(),
    }


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = [json.loads(l) for l in open(TEST_PATH, encoding="utf-8")]
    prompts = [r["prompt"] for r in rows]
    y_true = [r["label"] for r in rows]

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = AutoModelForImageTextToText.from_pretrained(
        BASE_ID,
        quantization_config=bnb,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="eager",
    )
    model = PeftModel.from_pretrained(base, ADAPTER_DIR)
    model.eval()

    print("BEFORE fine-tuning (adapter disabled)")
    with model.disable_adapter():
        pred_b, raw_b = predict(model, prompts)

    print("AFTER fine-tuning (adapter enabled)")
    pred_a, raw_a = predict(model, prompts)

    results = {
        "n_test": len(rows),
        "before": metrics(y_true, pred_b),
        "after": metrics(y_true, pred_a),
    }
    with open(f"{RESULTS_DIR}/comparison.json", "w") as f:
        json.dump(results, f, indent=2)

    pd.DataFrame(
        {
            "prompt": prompts,
            "true": y_true,
            "before_pred": pred_b,
            "before_raw": raw_b,
            "after_pred": pred_a,
            "after_raw": raw_a,
        }
    ).to_csv(f"{RESULTS_DIR}/predictions.csv", index=False)

    print("\n=== RESULTS ===")
    for k in ["accuracy", "macro_f1", "precision_resistant", "recall_resistant", "invalid_rate"]:
        print(f"{k:22s} before={results['before'][k]:.4f}  after={results['after'][k]:.4f}")
    print("Saved results/comparison.json and results/predictions.csv")


if __name__ == "__main__":
    main()
