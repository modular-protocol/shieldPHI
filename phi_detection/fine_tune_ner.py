import json
import random
import logging
import numpy as np
import os  # Import os for output directory creation
from typing import List, Dict
import torch
import evaluate
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    Trainer,
    TrainingArguments,
    DataCollatorForTokenClassification,
)
from data_generation.constants import LABEL_TO_ID, ID_TO_LABEL, LABEL_LIST

# ------------------------
# CONFIGURABLE PARAMETERS
# ------------------------

DATA_JSON_PATH = "../output/generated_notes/all_synthetic_notes.json"  # JSON dataset path
MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"
MAX_SEQ_LENGTH = 512
TRAIN_FRAC = 0.7
VAL_FRAC = 0.15
TEST_FRAC = 0.15
SEED = 42
BATCH_SIZE = 16
NUM_EPOCHS = 10  # Increased epochs slightly, can be tuned
LEARNING_RATE = 2e-5  # Slightly reduced learning rate for finer tuning
WEIGHT_DECAY = 0.01
LOGGING_STEPS = 200


# Ensure output directory exists
OUTPUT_DIR = "models/bio_clinical_bert_ner"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ---------------------
# Utilities
# ---------------------

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_json_data(filename: str) -> List[Dict]:
    with open(filename, "r", encoding="utf-8") as f:
        data = json.load(f)
    logger.info(f"Loaded {len(data)} examples from {filename}")
    return data


def get_token_labels(text: str, spans: List[Dict], tokenizer) -> List[int]:
    """
    Assigns BIO labels to subword tokens based on character-level spans.
    Correctly handles -100 for special tokens and non-first subwords.
    """
    encodings = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=MAX_SEQ_LENGTH)
    offset_mapping = encodings.offset_mapping
    word_ids = encodings.word_ids()  # Get word IDs for each token

    # Initialize labels for each token with "O"
    labels = ["O"] * len(offset_mapping)

    # Process each PHI span
    for span in spans:
        start_char = span['start_offset']
        end_char = span['end_offset']
        label_type = span['phi_type']

        # Find all token indices that overlap with the current span
        token_indices = []
        for i, (start, end) in enumerate(offset_mapping):
            # Skip special tokens ([CLS], [SEP], padding)
            if start is None or end is None:
                continue

            # Check for overlap: [token_start, token_end) intersects [span_start, span_end)
            if max(start, start_char) < min(end, end_char):
                token_indices.append(i)

        if not token_indices:  # No tokens found for this span, skip
            continue

        # Assign B- and I- tags based on word_ids
        previous_word_idx = None
        for token_idx in token_indices:
            current_word_idx = word_ids[token_idx]

            # Assign -100 for special tokens and subword tokens that are not the first part of a word
            # DataCollatorForTokenClassification handles -100 for padding.
            # We explicitly handle special tokens and internal word pieces here.
            if current_word_idx is None:  # Special tokens
                labels[token_idx] = -100
                continue

            token_is_first_subword = (previous_word_idx != current_word_idx)

            if token_is_first_subword:
                # This is the first token of a word.
                # Check if it's the beginning of the entire entity OR
                # if the previous word was an "O" or a different entity type.
                # In strict BIO, any new word in an entity that is not the *very first* word
                # should be I-. Only the first word gets B-.
                # However, for subword tokenization, the *first subword of the first word* gets B-
                # and the *first subword of subsequent words* gets I-.
                # All other subwords (e.g., '##rade', '##ac') get -100.

                # Let's verify if the token's character span truly starts within the PHI span
                # This is crucial for distinguishing B- from I- on the *first token of a word*
                token_start_char = offset_mapping[token_idx][0]

                # Check if this is the very first token for this entity
                is_first_token_of_entity = (token_idx == token_indices[0])

                if is_first_token_of_entity:
                    labels[token_idx] = f"B-{label_type}"
                else:
                    # It's the first subword of a *subsequent* word within the same entity
                    labels[token_idx] = f"I-{label_type}"
            else:
                # This is a subsequent subword token of the *same word*
                labels[token_idx] = -100  # Mark as -100 to be ignored by loss

            previous_word_idx = current_word_idx

    # Convert string labels to numerical IDs, handling -100
    # This loop is now simplified because the `labels` list should already contain -100 where needed
    final_label_ids = []
    for label in labels:
        if label == -100:
            final_label_ids.append(-100)
        else:
            final_label_ids.append(LABEL_TO_ID.get(label, LABEL_TO_ID["O"]))  # Default to "O" if label not found

    return final_label_ids


def prepare_dataset(data: List[Dict], tokenizer) -> Dataset:
    input_ids_list, attention_mask_list, labels_list = [], [], []
    for example in data:
        text = example['raw_text']
        spans = example.get('phi_spans', [])

        # Get the token-level labels using the revised function
        labels = get_token_labels(text, spans, tokenizer)

        # Tokenize the text again for input_ids and attention_mask
        # Use return_tensors='pt' and truncation/padding here for consistency
        enc = tokenizer(text, truncation=True, padding='max_length', max_length=MAX_SEQ_LENGTH, return_tensors='pt')

        # Ensure labels list matches the tokenized input length after truncation/padding
        # This is CRITICAL if padding='max_length' is used.
        # We need to extend or truncate labels to match MAX_SEQ_LENGTH
        if len(labels) > MAX_SEQ_LENGTH:
            labels = labels[:MAX_SEQ_LENGTH]
        elif len(labels) < MAX_SEQ_LENGTH:
            # Pad labels with -100 to match MAX_SEQ_LENGTH
            labels.extend([-100] * (MAX_SEQ_LENGTH - len(labels)))

        input_ids_list.append(enc['input_ids'].squeeze().tolist())
        attention_mask_list.append(enc['attention_mask'].squeeze().tolist())
        labels_list.append(labels)

    ds = Dataset.from_dict({
        "input_ids": input_ids_list,
        "attention_mask": attention_mask_list,
        "labels": labels_list
    })
    return ds


def get_train_val_test_split(data: List[Dict], train_frac=TRAIN_FRAC, val_frac=VAL_FRAC, test_frac=TEST_FRAC,
                             seed=SEED):
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6, "Fractions must sum to 1"
    random.Random(seed).shuffle(data)
    n = len(data)
    train_end = int(n * train_frac)
    val_end = train_end + int(n * val_frac)
    train_set = data[:train_end]
    val_set = data[train_end:val_end]
    test_set = data[val_end:]
    logger.info(f"Data split: train={len(train_set)}, val={len(val_set)}, test={len(test_set)}")
    return train_set, val_set, test_set


# ------------------------
# Metrics
# ------------------------

def compute_metrics(p):
    metric = evaluate.load("seqeval")
    logits, labels = p
    predictions = logits.argmax(axis=-1)

    # Remove ignored index (special tokens and -100 for subwords)
    true_labels = [
        [ID_TO_LABEL[l] for l_idx, l in enumerate(label_seq) if label_seq[l_idx] != -100]
        for label_seq in labels
    ]
    pred_labels = [
        [ID_TO_LABEL[p] for p_idx, (p, l) in enumerate(zip(pred_seq, label_seq)) if label_seq[p_idx] != -100]
        for pred_seq, label_seq in zip(predictions, labels)
    ]

    # Filter out empty lists that can cause issues with seqeval
    true_labels = [tl for tl in true_labels if tl]
    pred_labels = [pl for pl in pred_labels if pl]

    if not true_labels or not pred_labels:
        logger.warning(
            "No non-ignored labels found for metric computation in this batch. Returning 0.0 for all metrics.")
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0}

    results = metric.compute(predictions=pred_labels, references=true_labels)

    # Seqeval returns a dictionary with overall_precision, overall_recall, overall_f1, overall_accuracy
    # Make sure to return these specific keys.
    return {
        "precision": results.get("overall_precision"),
        "recall": results.get("overall_recall"),
        "f1": results.get("overall_f1"),
        "accuracy": results.get("overall_accuracy", 0.0)
    }


# ------------------------
# Main Function
# ------------------------

def main():
    set_seed()

    raw_data = read_json_data(DATA_JSON_PATH)
    train_data, val_data, test_data = get_train_val_test_split(raw_data)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    train_dataset = prepare_dataset(train_data, tokenizer)
    val_dataset = prepare_dataset(val_data, tokenizer)
    test_dataset = prepare_dataset(test_data, tokenizer)

    logger.info(f"Train dataset size: {len(train_dataset)}")
    logger.info(f"Validation dataset size: {len(val_dataset)}")
    logger.info(f"Test dataset size: {len(test_dataset)}")

    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL_LIST),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID
    )

    data_collator = DataCollatorForTokenClassification(tokenizer)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=NUM_EPOCHS,
        weight_decay=WEIGHT_DECAY,
        logging_dir="./logs",
        logging_steps=LOGGING_STEPS,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        save_total_limit=3,  # Keeps only the best 3 models
        gradient_accumulation_steps=2,
        fp16=torch.cuda.is_available(),  # Enable mixed precision training if CUDA is available
        dataloader_num_workers=os.cpu_count() // 2 if os.cpu_count() else 0,  # Use half of available CPU cores
        report_to="tensorboard"  # Optional: report metrics to TensorBoard
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        # Pass tokenizer here for DataCollatorForTokenClassification (though not strictly needed if data_collator is used)
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    logger.info("Starting model training...")
    trainer.train()

    logger.info("Training finished, saving model")
    trainer.save_model()

    logger.info("Evaluating on the test set...")
    test_metrics = trainer.evaluate(test_dataset)
    logger.info(f"Test metrics: {test_metrics}")


if __name__ == "__main__":
    main()
