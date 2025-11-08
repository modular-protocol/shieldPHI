import json
import evaluate
import os
import random
from typing import List, Dict

# --- IMPORTANT: Ensure this path is correct for your project structure ---
# This assumes 'constants.py' is in a 'data_generation' folder relative to your script.
# Adjust the import path if your constants.py is located elsewhere.
try:
    from data_generation.constants import LABEL_LIST, LABEL_TO_ID, ID_TO_LABEL
except ImportError:
    print("WARNING: Could not import LABEL_TO_ID, ID_TO_LABEL, LABEL_LIST from data_generation.constants.")
    print("Please ensure constants.py exists in data_generation/ or adjust the import path.")
    print("Using a placeholder LABEL_LIST for debugging. This might not reflect your actual generated data.")
    # Fallback LABEL_LIST if constants.py is not found or accessible.
    # It's crucial this list contains all B- and I- tags that your generator can produce.
    LABEL_LIST = [
        "O", "B-PATIENT_NAME", "I-PATIENT_NAME", "B-PROVIDER", "I-PROVIDER",
        "B-FACILITY", "I-FACILITY", "B-ADDRESS", "I-ADDRESS", "B-PHONE", "I-PHONE",
        "B-DATE", "I-DATE", "B-GEOGRAPHIC_LOCATION", "I-GEOGRAPHIC_LOCATION",
        "B-ZIP_CODE", "I-ZIP_CODE", "B-FOLLOWUP_PERIOD", "I-FOLLOWUP_PERIOD",
        "B-FOLLOWUP_INSTRUCTION", "I-FOLLOWUP_INSTRUCTION",
        "B-RELATIVE", "I-RELATIVE", "B-DIAGNOSIS", "I-DIAGNOSIS", "B-MEDICATION", "I-MEDICATION",
        "B-SSN", "I-SSN", "B-SURGICAL_FINDINGS", "I-SURGICAL_FINDINGS", "B-SURGICAL_OUTCOME", "I-SURGICAL_OUTCOME",
        "B-LICENSE", "I-LICENSE", "B-IDENTIFIER", "I-IDENTIFIER", "B-AGE", "I-AGE",
        "B-EMAIL", "I-EMAIL", "B-FAX", "I-FAX", "B-MEDICAL_RECORD_NUMBER", "I-MEDICAL_RECORD_NUMBER",
        "B-HEALTH_PLAN_ID", "I-HEALTH_PLAN_ID", "B-ACCOUNT", "I-ACCOUNT",
        "B-DEVICE", "I-DEVICE", "B-WEB_URL", "I-WEB_URL", "B-IP_ADDRESS", "I-IP_ADDRESS",
        "B-BIO_ID", "I-BIO_ID", "B-VEHICLE_ID", "I-VEHICLE_ID",
    ]
    LABEL_TO_ID = {label: idx for idx, label in enumerate(LABEL_LIST)}
    ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}

# --- CONFIGURABLE PARAMETERS ---
GENERATED_DATA_JSON_PATH = "../output/generated_notes/all_synthetic_notes.json"
NUM_SAMPLES_TO_VISUALIZE = 5  # Number of random notes to display visually


def load_generated_notes(filepath: str) -> List[Dict]:
    """Loads the generated notes from a JSON file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Generated notes file not found at: {filepath}")
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"Loaded {len(data)} generated notes from {filepath}")
    return data


def visualize_phi_spans(raw_text: str, phi_spans: List[Dict], note_id: str = None):
    """
    Prints the raw text and highlights PHI entities based on their spans.
    Provides a simple ASCII-based visual representation.
    """
    print(f"\n--- Visualization for Note ID: {note_id if note_id else 'N/A'} ---")
    print("Raw Text:")
    print(raw_text)
    print("\nDetected PHI Annotations (from phi_spans):")

    if not phi_spans:
        print("  (No PHI entities in this note according to phi_spans)")
        return

    # Sort spans by start_offset for cleaner display
    sorted_spans = sorted(phi_spans, key=lambda x: x['start_offset'])

    for span in sorted_spans:
        start = span['start_offset']
        end = span['end_offset']
        phi_type = span['phi_type']
        entity_text = raw_text[start:end]

        # Simple highlighting for the entity text and its type
        print(f"  - Text: '{entity_text}'")
        print(f"    Type: {phi_type}, Span: [{start}:{end}]")

    print("-" * 50)


def evaluate_ground_truth_labels(notes_data: List[Dict]):
    """
    Evaluates the consistency and well-formedness of the ground truth BIO labels
    stored in the generated notes.
    """
    metric = evaluate.load("seqeval")

    all_true_labels_str = []
    all_predicted_labels_str = []  # Identical to true_labels for this consistency check

    print("\n--- Starting Ground Truth Label Consistency Evaluation ---")
    for i, note in enumerate(notes_data):
        raw_bio_labels = note.get('bio_labels', [])
        patient_id = note.get('patient_id', f'idx_{i}')

        current_note_true_labels_str = []
        for label_id in raw_bio_labels:
            if label_id == -100:
                continue  # Skip ignored tokens
            # Ensure label_id is within valid range for ID_TO_LABEL
            if label_id in ID_TO_LABEL:
                current_note_true_labels_str.append(ID_TO_LABEL[label_id])
            else:
                # This warning helps identify if LABEL_LIST is out of sync with generated data
                print(f"Warning: Note {patient_id} contains unknown label ID: {label_id}. Defaulting to 'O'.")
                current_note_true_labels_str.append("O")

        if current_note_true_labels_str:
            all_true_labels_str.append(current_note_true_labels_str)
            all_predicted_labels_str.append(current_note_true_labels_str)

    if not all_true_labels_str:
        print("No valid labels found across all notes for evaluation. Cannot compute metrics.")
        return

    print("\nComputing overall and per-type label consistency metrics...")
    results = metric.compute(predictions=all_predicted_labels_str, references=all_true_labels_str)

    print("\n--- Quantitative Evaluation Results (Ground Truth Consistency) ---")
    print(f"Overall Precision: {results.get('overall_precision', 0.0):.4f}")
    print(f"Overall Recall:    {results.get('overall_recall', 0.0):.4f}")
    print(f"Overall F1-Score:  {results.get('overall_f1', 0.0):.4f}")
    print(f"Overall Accuracy:  {results.get('overall_accuracy', 0.0):.4f}")
    print(
        "\nNote: For perfectly consistent and well-formed ground truth labels (according to seqeval), all metrics should be 1.0.")
    print(
        "If metrics are less than 1.0, it indicates inconsistencies or malformations in the BIO tagging within your *generated data*.")

    # Print per-type metrics if available and if overall F1 is not perfect (indicating issues)
    if 'overall_f1' in results and results['overall_f1'] < 1.0:
        print("\n--- Per-Entity Type Metrics (for types with F1 < 1.0) ---")
        found_non_perfect_type = False
        for key, value in results.items():
            if isinstance(value, dict) and 'f1' in value:
                # Filter for actual entity types (not overall metrics)
                if key not in ['overall_precision', 'overall_recall', 'overall_f1', 'overall_accuracy']:
                    if value['f1'] < 1.0:  # Only print if not perfect
                        print(
                            f"  {key.replace('_', ' ').title()}: P={value['precision']:.4f}, R={value['recall']:.4f}, F1={value['f1']:.4f}")
                        found_non_perfect_type = True
        if not found_non_perfect_type:
            print("  All individual entity types have perfect F1-scores of 1.0 (despite overall issue).")
    else:
        print("\n--- All individual entity types have perfect F1-Scores of 1.0 ---")


if __name__ == "__main__":
    notes_data = load_generated_notes(GENERATED_DATA_JSON_PATH)

    # Run quantitative evaluation
    evaluate_ground_truth_labels(notes_data)

    # Run qualitative visualization for a few random samples
    print(f"\n\n--- Visualizing {min(NUM_SAMPLES_TO_VISUALIZE, len(notes_data))} Random Notes ---")

    # Ensure there are enough notes to sample
    if len(notes_data) > 0:
        random_notes = random.sample(notes_data, min(NUM_SAMPLES_TO_VISUALIZE, len(notes_data)))
        for note in random_notes:
            visualize_phi_spans(
                raw_text=note['raw_text'],
                phi_spans=note['phi_spans'],
                note_id=note.get('patient_id')
            )
    else:
        print("No notes loaded to visualize.")
