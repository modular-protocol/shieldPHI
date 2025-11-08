import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import numpy as np  # Import numpy for np.float32


def load_ner_pipeline(model_path: str, device: int = None):
    """
    Loads a pre-trained tokenizer and model for token classification,
    and initializes a Hugging Face NER pipeline.
    """
    device = device if device is not None else (0 if torch.cuda.is_available() else -1)

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(model_path)

    ner_pipeline = pipeline(
        "ner",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple",  # This is the key for combining sub-word tokens
        device=device
    )
    return ner_pipeline


def infer_ner(ner_pipeline, text: str):
    """
    Performs NER inference on the given text using the provided pipeline.
    """
    results = ner_pipeline(text)
    # Output is a list of dicts with keys: entity_group, word, start, end, score
    return results


def print_results(results):
    """
    Prints the detected PHI entities in a readable format.
    """
    print(f"Detected {len(results)} PHI entities:")
    if not results:
        print("No entities found.")
        return

    for entity in results:
        # Ensure scores are formatted nicely
        score_val = entity['score'] if isinstance(entity['score'], (float, np.float32)) else float(entity['score'])
        print(
            f"Entity: {entity['entity_group']}, "
            f"Text: '{entity['word']}', "
            f"Start: {entity['start']}, End: {entity['end']}, "
            f"Score: {score_val:.3f}"
        )


if __name__ == "__main__":
    # --- IMPORTANT: PATH TO YOUR FINE-TUNED MODEL DIRECTORY ---
    # This should be the same as the `output_dir` in your TrainingArguments.
    # For example: "models/bio_clinical_bert_ner"
    model_path = "../phi_detection-gaveerror-testforflask/models/bio_clinical_bert_ner_9_7_2025"  # Adjust this path if different

    print(f"Loading NER pipeline from: {model_path}")
    # Load pipeline
    ner_pipe = load_ner_pipeline(model_path)
    print("NER pipeline loaded successfully.")

    # --- EXAMPLE CLINICAL TEXTS FOR INFERENCE ---
    # Use diverse examples, including some that test multi-word entities

    clinical_text_1 = (
        "Patient Alice Smith was seen by Dr. John Doe at General Hospital on 2023-01-04. "
        "Medication includes aspirin and metformin."
    )
    clinical_text_2 = (
        "Consultation Note\n\nConsultant: Dr. Walker\n\nDate of consultation: 2023-01-10\n\n"
        "Patient Islam Siddique referred for evaluation of Migraine and Crohn's disease.\n\n"
        "Summary: Reviewed patient's MRI scans; no abnormalities detected.\n\n"
        "Recommendations: Physical therapy and routine monitoring.\n\n"
        "Dr. Walker expects follow-up in 1 month.\n\n"
        "Continue medications as prescribed."
    )
    clinical_text_3 = (
        "Mr. David Lee, DOB 1975-03-15, visited St. Jude's Clinic in London. "
        "His phone number is +44-20-7946-0958. He resides at 123 Baker St, NW1 6XE."
    )

    print("\n--- Inference on Clinical Text 1 ---")
    ner_results_1 = infer_ner(ner_pipe, clinical_text_1)
    print_results(ner_results_1)

    print("\n--- Inference on Clinical Text 2 (from your sample) ---")
    ner_results_2 = infer_ner(ner_pipe, clinical_text_2)
    print_results(ner_results_2)

    print("\n--- Inference on Clinical Text 3 ---")
    ner_results_3 = infer_ner(ner_pipe, clinical_text_3)
    print_results(ner_results_3)
