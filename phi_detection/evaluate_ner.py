import json
from pathlib import Path
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForTokenClassification, Trainer, DataCollatorForTokenClassification
import torch
import evaluate
import numpy as np
from typing import List, Dict


# PARAMETERS - adjust paths accordingly
MODEL_DIR = "models/bio_clinical_bert_ner_old_old"
TOKENIZER_NAME = "emilyalsentzer/Bio_ClinicalBERT"
TEST_DATA_PATH = "../output/all_synthetic_notes.json"  # your held-out test set
MAX_SEQ_LENGTH = 512

# Use the same label list as for training
LABEL_LIST = [
    "O",
    "B-PATIENT_NAME", "I-PATIENT_NAME",
    "B-PROVIDER", "I-PROVIDER",
    "B-FACILITY", "I-FACILITY",
    "B-RELATIVE", "I-RELATIVE",
    "B-DIAGNOSIS", "I-DIAGNOSIS",
    "B-MEDICATION", "I-MEDICATION",
    "B-PHONE", "I-PHONE",
    "B-SSN", "I-SSN",
    "B-FOLLOWUP_INSTRUCTION", "I-FOLLOWUP_INSTRUCTION",
    "B-ADDRESS", "I-ADDRESS",
    "B-ZIP_CODE", "I-ZIP_CODE",
    "B-SURGICAL_FINDINGS", "I-SURGICAL_FINDINGS",
    "B-SURGICAL_OUTCOME", "I-SURGICAL_OUTCOME",
]
LABEL_TO_ID = {l: i for i, l in enumerate(LABEL_LIST)}
ID_TO_LABEL = {i: l for l, i in LABEL_TO_ID.items()}


# Load model and tokenizer
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR)

data_collator = DataCollatorForTokenClassification(tokenizer)


def normalize_text(text: str) -> str:
    """Lowercase and strip for simple normalization."""
    return text.lower().strip()


def encode_and_label(example: Dict) -> Dict:
    """
    Encode text and produce aligned BIO token labels for evaluation.
    Shared logic with training; reuse if possible.
    """
    text = example['raw_text']
    spans = example.get('phi_spans', [])

    encodings = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=MAX_SEQ_LENGTH)
    offset_mapping = encodings['offset_mapping']

    labels = ["O"] * len(offset_mapping)

    for span in spans:
        start_char = span['start_offset']
        end_char = span['end_offset']
        phi_type = span['phi_type']

        for idx, (start, end) in enumerate(offset_mapping):
            # Filter out special tokens (offsets 0,0), skip if outside span range
            if end == 0 and start == 0:
                continue
            if end <= start_char:
                continue
            if start >= end_char:
                continue

            prefix = "B" if labels[idx] == "O" else "I"
            labels[idx] = f"{prefix}-{phi_type}"

    label_ids = []
    for idx, label in enumerate(labels):
        token = tokenizer.convert_ids_to_tokens(encodings['input_ids'][idx])
        if token.startswith("##") or offset_mapping[idx] == (0, 0):
            label_ids.append(-100)
        else:
            label_ids.append(LABEL_TO_ID.get(label, 0))  # default O

    example['input_ids'] = encodings['input_ids']
    example['attention_mask'] = encodings['attention_mask']
    example['labels'] = label_ids
    return example


def load_test_dataset(path: str) -> Dataset:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Fix mixed typed qid_tuple elements here:
    for example in data:
        qid = example.get('metadata', {}).get('qid_tuple')
        if qid:
            example['metadata']['qid_tuple'] = [str(e) for e in qid]

    ds = Dataset.from_list(data)
    ds = ds.map(encode_and_label, batched=False)
    return ds


def compute_metrics(p):
    metric = evaluate.load("seqeval")
    preds, labels = p
    preds = np.argmax(preds, axis=2)

    true_labels = [
        [ID_TO_LABEL[l] for l in label if l != -100]
        for label in labels
    ]

    pred_labels = [
        [ID_TO_LABEL[p] for (p, l) in zip(pred, label) if l != -100]
        for pred, label in zip(preds, labels)
    ]

    results = metric.compute(predictions=pred_labels, references=true_labels)
    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results.get("overall_accuracy", 0),
        "per_entity": results.get("entity_level", {})
    }


def main():
    test_dataset = load_test_dataset(TEST_DATA_PATH)

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    logger = logging.getLogger()
    logger.info(f"Evaluating on {len(test_dataset)} examples...")

    metrics = trainer.evaluate(test_dataset)

    print("Evaluation results:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    import logging
    main()
