from pathlib import Path
import random

import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "google/flan-t5-small"

TRAIN_FILE = "data/train.jsonl"
VALIDATION_FILE = "data/validation.jsonl"

OUTPUT_DIR = "./flan-market-research"
FINAL_DIR = "./flan-market-research-final"

MAX_INPUT_LENGTH = 384
MAX_TARGET_LENGTH = 160

LEARNING_RATE = 5e-5
TRAIN_BATCH_SIZE = 2
EVAL_BATCH_SIZE = 2
NUM_EPOCHS = 3

SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
set_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# CHECK REQUIRED FILES
# ============================================================

required_files = [
    Path(TRAIN_FILE),
    Path(VALIDATION_FILE),
]

for file_path in required_files:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Required training file not found: {file_path}"
        )


# ============================================================
# DEVICE INFORMATION
# ============================================================

device_name = "CUDA GPU" if torch.cuda.is_available() else "CPU"

print("=" * 70)
print("SBA 928 - FLAN-T5-SMALL FINE-TUNING")
print("=" * 70)
print(f"Base model: {MODEL_NAME}")
print(f"Device: {device_name}")
print(f"Training file: {TRAIN_FILE}")
print(f"Validation file: {VALIDATION_FILE}")
print(f"Final model directory: {FINAL_DIR}")
print("=" * 70)


# ============================================================
# LOAD TOKENIZER AND BASE MODEL
# ============================================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Loading base FLAN-T5-small model...")

model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)


# ============================================================
# LOAD DATASET
# ============================================================

print("\nLoading training and validation datasets...")

dataset = load_dataset(
    "json",
    data_files={
        "train": TRAIN_FILE,
        "validation": VALIDATION_FILE,
    },
)

print(f"Training examples: {len(dataset['train'])}")
print(f"Validation examples: {len(dataset['validation'])}")


# ============================================================
# PREPROCESSING
# ============================================================

def preprocess(batch):
    """
    Convert market-research instruction/context examples
    into FLAN-T5 input and target token sequences.
    """

    inputs = [
        (
            f"Instruction: {instruction}\n"
            f"Context: {context}"
        )
        for instruction, context in zip(
            batch["instruction"],
            batch["context"],
        )
    ]

    model_inputs = tokenizer(
        inputs,
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
    )

    labels = tokenizer(
        text_target=batch["target"],
        max_length=MAX_TARGET_LENGTH,
        truncation=True,
    )

    model_inputs["labels"] = labels["input_ids"]

    return model_inputs


print("\nTokenizing datasets...")

tokenized = dataset.map(
    preprocess,
    batched=True,
    remove_columns=dataset["train"].column_names,
)

print("Tokenization complete.")


# ============================================================
# DATA COLLATOR
# ============================================================

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
)


# ============================================================
# TRAINING ARGUMENTS
# ============================================================

training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,

    learning_rate=LEARNING_RATE,

    per_device_train_batch_size=TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=EVAL_BATCH_SIZE,

    num_train_epochs=NUM_EPOCHS,

    eval_strategy="epoch",
    save_strategy="epoch",

    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,

    save_total_limit=2,

    predict_with_generate=True,

    logging_strategy="steps",
    logging_steps=50,

    seed=SEED,
    data_seed=SEED,

    report_to="none",

    fp16=False,
    bf16=False,
)


# ============================================================
# TRAINER
# ============================================================

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    data_collator=data_collator,
    processing_class=tokenizer,
)


# ============================================================
# TRAIN MODEL
# ============================================================

print("\n" + "=" * 70)
print("STARTING FINE-TUNING")
print("=" * 70)

train_result = trainer.train()


# ============================================================
# FINAL VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL VALIDATION")
print("=" * 70)

eval_metrics = trainer.evaluate()

print("\nValidation metrics:")

for key, value in eval_metrics.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")


# ============================================================
# SAVE FINAL MODEL
# ============================================================

print("\nSaving fine-tuned model...")

Path(FINAL_DIR).mkdir(parents=True, exist_ok=True)

trainer.save_model(FINAL_DIR)
tokenizer.save_pretrained(FINAL_DIR)


# ============================================================
# SAVE TRAINING METRICS
# ============================================================

trainer.log_metrics(
    "train",
    train_result.metrics,
)

trainer.save_metrics(
    "train",
    train_result.metrics,
)

trainer.log_metrics(
    "eval",
    eval_metrics,
)

trainer.save_metrics(
    "eval",
    eval_metrics,
)

trainer.save_state()


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINE-TUNING COMPLETE")
print("=" * 70)

print(f"Base model: {MODEL_NAME}")
print(f"Training examples: {len(dataset['train'])}")
print(f"Validation examples: {len(dataset['validation'])}")
print(f"Epochs: {NUM_EPOCHS}")
print(f"Train batch size: {TRAIN_BATCH_SIZE}")
print(f"Validation batch size: {EVAL_BATCH_SIZE}")
print(f"Learning rate: {LEARNING_RATE}")
print(f"Max input length: {MAX_INPUT_LENGTH}")
print(f"Max target length: {MAX_TARGET_LENGTH}")
print(f"Random seed: {SEED}")

if "eval_loss" in eval_metrics:
    print(f"Final validation loss: {eval_metrics['eval_loss']:.4f}")

print(f"\nFine-tuned model saved to:")
print(FINAL_DIR)

print("\nHeld-out evaluation data was NOT used during training.")
print("Use compare_models.py to compare the base model")
print("against the fine-tuned model on data/evaluation.jsonl.")

print("=" * 70)