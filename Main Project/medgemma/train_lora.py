"""Step 2: QLoRA fine-tune MedGemma-4B on the AMR prompts.

The base model is never modified. Only the small adapter in
outputs/medgemma-amr-lora is saved, so you keep BOTH models:
  before = base model, after = base model + adapter.

Run:  python medgemma/train_lora.py
"""
import json

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoModelForImageTextToText,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

BASE_ID = "google/medgemma-4b-it"
DATA_DIR = "medgemma_data"
OUT_DIR = "outputs/medgemma-amr-lora"
MAX_LEN = 256

tokenizer = AutoTokenizer.from_pretrained(BASE_ID)
tokenizer.padding_side = "right"


class AMRDataset(Dataset):
    def __init__(self, path):
        self.items = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                prompt_text = tokenizer.apply_chat_template(
                    [{"role": "user", "content": r["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                answer_text = r["answer"] + "<end_of_turn>\n"
                p_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
                a_ids = tokenizer(answer_text, add_special_tokens=False)["input_ids"]
                ids = (p_ids + a_ids)[:MAX_LEN]
                labels = ([-100] * len(p_ids) + a_ids)[:MAX_LEN]
                self.items.append({"input_ids": ids, "labels": labels})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch):
    n = max(len(b["input_ids"]) for b in batch)
    pad = tokenizer.pad_token_id
    ids, labels, mask = [], [], []
    for b in batch:
        k = n - len(b["input_ids"])
        ids.append(b["input_ids"] + [pad] * k)
        labels.append(b["labels"] + [-100] * k)
        mask.append([1] * len(b["input_ids"]) + [0] * k)
    ids = torch.tensor(ids)
    return {
        "input_ids": ids,
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(mask),
        # Gemma3 multimodal wrapper wants this during training
        "token_type_ids": torch.zeros_like(ids),
    }


def main():
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_ID,
        quantization_config=bnb,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="eager",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        # language model only (skips the vision tower)
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_ds = AMRDataset(f"{DATA_DIR}/train.jsonl")
    val_ds = AMRDataset(f"{DATA_DIR}/val.jsonl")

    args = TrainingArguments(
        output_dir="outputs/checkpoints",
        num_train_epochs=2,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,  # effective batch 16
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=45,
        weight_decay=0.01,
        optim="paged_adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=200,
        save_steps=200,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate,
    )
    trainer.train()

    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    print("Adapter saved to", OUT_DIR)


if __name__ == "__main__":
    main()
