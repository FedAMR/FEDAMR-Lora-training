"""Step 1: turn the AMR table into text prompts for MedGemma.

Run from the project root:  python medgemma/prepare_data.py
"""
import json
import os

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "data/amr_dataset.xls"
OUT_DIR = "medgemma_data"
SEED = 42

# Fast on a 12 GB GPU. Raise MAX_TRAIN for a longer run.
MAX_TRAIN = 12000
N_VAL = 500
N_TEST = 1000

PROMPT = (
    "You are a clinical microbiology assistant. Given a bacterial organism "
    "(NCBI Taxon ID) and an antibiotic, predict the resistance phenotype.\n"
    "Taxon ID: {taxon}\n"
    "Antibiotic: {antibiotic}\n"
    "Answer with exactly one word: Resistant or Susceptible."
)


def load():
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    df = df[["Taxon ID", "Antibiotic", "Resistant Phenotype"]].dropna()
    df["Resistant Phenotype"] = (
        df["Resistant Phenotype"].astype(str).str.strip().str.lower()
    )
    mapping = {"susceptible": 0, "resistant": 1, "non-susceptible": 1}
    df["label"] = df["Resistant Phenotype"].map(mapping)
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df["Taxon ID"] = df["Taxon ID"].astype(str)
    df["Antibiotic"] = df["Antibiotic"].astype(str).str.strip()
    return df.reset_index(drop=True)


def to_records(df):
    recs = []
    for _, r in df.iterrows():
        recs.append(
            {
                "prompt": PROMPT.format(
                    taxon=r["Taxon ID"], antibiotic=r["Antibiotic"]
                ),
                "answer": "Resistant" if r["label"] == 1 else "Susceptible",
                "label": int(r["label"]),
            }
        )
    return recs


def write(path, recs):
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def subsample(df, n):
    if len(df) <= n:
        return df
    sub, _ = train_test_split(
        df, train_size=n, random_state=SEED, stratify=df["label"]
    )
    return sub


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load()
    print("Rows:", len(df), "| class counts:", df["label"].value_counts().to_dict())

    train, rest = train_test_split(
        df, test_size=0.2, random_state=SEED, stratify=df["label"]
    )
    val, test = train_test_split(
        rest, test_size=0.5, random_state=SEED, stratify=rest["label"]
    )

    train = subsample(train, MAX_TRAIN)
    val = subsample(val, N_VAL)
    test = subsample(test, N_TEST)

    write(f"{OUT_DIR}/train.jsonl", to_records(train))
    write(f"{OUT_DIR}/val.jsonl", to_records(val))
    write(f"{OUT_DIR}/test.jsonl", to_records(test))
    print(f"train={len(train)} val={len(val)} test={len(test)} -> {OUT_DIR}/")


if __name__ == "__main__":
    main()
