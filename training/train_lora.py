# training/train_lora.py

import os
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DATA_PATH = "data/support_data.csv"
OUTPUT_DIR = "lora_out"


def load_dataset(csv_path: str) -> Dataset:
    """Load the CSV and convert it into a Hugging Face Dataset with a 'text' column."""
    df = pd.read_csv(csv_path)

    def make_prompt(row):
        return (
            "### Instruction:\n"
            + row["instruction"]
            + "\n\n### Response:\n"
            + row["response"]
        )

    df["text"] = df.apply(make_prompt, axis=1)
    return Dataset.from_pandas(df[["text"]])


def print_trainable_parameters(model):
    trainable = 0
    total = 0
    for _, param in model.named_parameters():
        num = param.numel()
        if param.requires_grad:
            trainable += num
        total += num
    percent = 100 * trainable / total if total > 0 else 0
    print(f"Trainable params: {trainable} / {total} ({percent:.2f}%)")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1) Dataset
    print("Loading dataset...")
    dataset = load_dataset(DATA_PATH)
    print("Number of samples:", len(dataset))
    print("\nExample sample:\n", dataset[0]["text"])

    # 2) Tokenizer
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=256,
            padding="max_length",
        )

    print("\nTokenizing dataset...")
    tokenized_dataset = dataset.map(tokenize_function, batched=True)
    # Tiny train/validation split
    tokenized_dataset = tokenized_dataset.train_test_split(test_size=0.2)

    # 3) Base model
    print("\nLoading base model (TinyLlama)...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        low_cpu_mem_usage=True,
        torch_dtype="auto"
    )
    model.resize_token_embeddings(len(tokenizer))

    # 4) Attach LoRA
    print("Attaching LoRA adapter...")
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    print_trainable_parameters(model)

    # 5) Data collator (causal LM)
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # 6) TrainingArguments – very small, so it runs on CPU
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        num_train_epochs=1,
        learning_rate=2e-4,
        logging_steps=1,
        save_strategy="epoch",
        eval_strategy="epoch",
        report_to="none",
    )

    # 7) Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["test"],
        data_collator=data_collator,
    )

    print("\n🚀 Starting tiny training run (1 epoch)...")
    trainer.train()

    # 8) Save adapter + tokenizer
    print("\nSaving LoRA adapter and tokenizer...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"✅ Finished training. Adapter saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
