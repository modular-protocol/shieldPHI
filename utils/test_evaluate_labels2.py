import json
from typing import List, Dict
from colorama import init, Fore, Style
from transformers import AutoTokenizer

try:
    from tabulate import tabulate
except ImportError:
    print("tabulate not installed. Falling back to simple formatted output.")
    tabulate = None

# Initialize colorama for colored output
init()

# Assuming the LABEL_LIST, ID_TO_LABEL, and LABEL_TO_ID from your original code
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
    "B-DATE", "I-DATE",
    "B-AGE", "I-AGE",
    "B-EMAIL", "I-EMAIL",
    "B-FAX", "I-FAX",
    "B-MEDICAL_RECORD_NUMBER", "I-MEDICAL_RECORD_NUMBER",
    "B-HEALTH_PLAN_ID", "I-HEALTH_PLAN_ID",
    "B-ACCOUNT", "I-ACCOUNT",
    "B-LICENSE", "I-LICENSE",
    "B-DEVICE", "I-DEVICE",
    "B-WEB_URL", "I-WEB_URL",
    "B-IP_ADDRESS", "I-IP_ADDRESS",
    "B-BIO_ID", "I-BIO_ID",
    "B-VEHICLE_ID", "I-VEHICLE_ID",
    "B-GEOGRAPHIC_LOCATION", "I-GEOGRAPHIC_LOCATION",
    "B-FOLLOWUP_PERIOD", "I-FOLLOWUP_PERIOD"
]
LABEL_TO_ID = {label: idx for idx, label in enumerate(LABEL_LIST)}
ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}


def load_clinical_notes(json_file_path: str) -> List[Dict]:
    """Load the clinical notes from a JSON file, handling both single dict and list of dicts."""
    try:
        with open(json_file_path, 'r') as f:
            data = json.load(f)
            if isinstance(data, dict):
                return [data]
            elif isinstance(data, list):
                return data
            else:
                print(f"Error: JSON content in {json_file_path} is neither a dict nor a list.")
                return []
    except FileNotFoundError:
        print(f"Error: File {json_file_path} not found.")
        return []
    except json.JSONDecodeError:
        print(f"Error: File {json_file_path} is not a valid JSON.")
        return []


def extract_text_segment(raw_text: str, start_offset: int, end_offset: int) -> str:
    """Extract the text segment corresponding to the given character offsets."""
    if 0 <= start_offset < len(raw_text) and start_offset < end_offset <= len(raw_text):
        return raw_text[start_offset:end_offset].strip()
    return "<Invalid Offset>"


def find_tokens_for_span(tokens: List[str], bio_labels: List[int], start_offset: int, end_offset: int,
                         offset_mapping: List[tuple]) -> List[tuple]:
    """Find tokens and their labels that fall within the given character span using offset_mapping."""
    token_info = []
    for i, (token, label, (start_char, end_char)) in enumerate(zip(tokens, bio_labels, offset_mapping)):
        # Check if token's character range overlaps with the span
        if start_char < end_offset and end_char > start_offset and start_char != end_char:
            readable_label = ID_TO_LABEL.get(label, str(label)) if label != -100 else "-100 (Ignored)"
            token_info.append((token, readable_label, i))
    return token_info


def evaluate_phi_labels(data: Dict, tokenizer) -> List[Dict]:
    """Evaluate if PHI spans are correctly labeled in bio_labels for a single note."""
    raw_text = data.get("raw_text", "")
    tokens = data.get("tokens", [])
    bio_labels = data.get("bio_labels", [])
    phi_spans = data.get("phi_spans", [])

    # Regenerate offset_mapping using the tokenizer
    MAX_SEQ_LENGTH = 512
    encodings = tokenizer(raw_text, return_offsets_mapping=True, truncation=True, max_length=MAX_SEQ_LENGTH)
    offset_mapping = encodings.offset_mapping

    evaluation_results = []
    for span in phi_spans:
        start_offset = span["start_offset"]
        end_offset = span["end_offset"]
        phi_type = span["phi_type"]
        text_segment = extract_text_segment(raw_text, start_offset, end_offset)

        # Find tokens in this span
        token_info = find_tokens_for_span(tokens, bio_labels, start_offset, end_offset, offset_mapping)

        # Check if BIO labels match the expected phi_type
        expected_b_label = f"B-{phi_type}"
        expected_i_label = f"I-{phi_type}"
        is_correct = False
        label_details = []
        if token_info:
            first_label = token_info[0][1]
            if first_label == expected_b_label or (
                    len(token_info) > 1 and any(t[1] == expected_b_label for t in token_info)):
                is_correct = True
                label_details = [f"{t[0]} ({t[1]})" for t in token_info]
            else:
                label_details = [f"{t[0]} ({t[1]})" for t in token_info]
        else:
            label_details = ["No tokens found in span"]

        evaluation_results.append({
            "phi_type": phi_type,
            "text_segment": text_segment,
            "is_correct": is_correct,
            "token_details": ", ".join(label_details) if label_details[
                                                             0] != "No tokens found in span" else "No tokens found",
            "start_offset": start_offset,
            "end_offset": end_offset
        })

    return evaluation_results


def display_evaluation_results(note_results: List[Dict], note_index: int, patient_id: str, note_type: str):
    """Display the evaluation results for a single note in a formatted, color-coded table or text output."""
    print("\n" + "=" * 60)
    print(f"Evaluation for Note {note_index + 1} - Patient ID: {patient_id} (Type: {note_type})".center(60))
    print("=" * 60 + "\n")

    if tabulate:
        table_data = []
        for res in note_results:
            status = "Correct" if res["is_correct"] else "Incorrect"
            color = Fore.GREEN if res["is_correct"] else Fore.RED
            row = [
                res["phi_type"],
                res["text_segment"],
                f"{color}{status}{Style.RESET_ALL}",
                res["token_details"]
            ]
            table_data.append(row)
        headers = ["PHI Type", "Text Segment", "Status", "Token Details"]
        print(tabulate(table_data, headers=headers, tablefmt="fancy_grid"))
    else:
        for res in note_results:
            status = "Correct" if res["is_correct"] else "Incorrect"
            color = Fore.GREEN if res["is_correct"] else Fore.RED
            print(f"PHI Type: {res['phi_type']}")
            print(f"Text Segment: {res['text_segment']}")
            print(f"Status: {color}{status}{Style.RESET_ALL}")
            print(f"Token Details: {res['token_details']}")
            print("-" * 30)
    print("\n" + "=" * 60)


def summarize_results(all_results: List[List[Dict]]):
    """Summarize the evaluation results across all notes."""
    total_notes = len(all_results)
    total_phi_entries = sum(len(results) for results in all_results)
    total_correct = sum(sum(1 for res in results if res["is_correct"]) for results in all_results)
    accuracy = (total_correct / total_phi_entries * 100) if total_phi_entries > 0 else 0.0

    print("\n" + "=" * 50)
    print("Summary of PHI Label Evaluation Across All Notes".center(50))
    print("=" * 50 + "\n")
    print(f"Total Notes Evaluated: {total_notes}")
    print(f"Total PHI Entries: {total_phi_entries}")
    print(f"Correctly Labeled PHI Entries: {total_correct}")
    print(f"Accuracy: {accuracy:.2f}%")
    print("\n" + "=" * 50)


def main(json_file_path: str):
    """Main function to load and evaluate a list of clinical notes from a JSON file."""
    # Initialize tokenizer for regenerating offset_mapping
    tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT", use_fast=True)

    notes_data = load_clinical_notes(json_file_path)
    if not notes_data:
        return

    print(f"Loaded {len(notes_data)} clinical note(s) from {json_file_path}")

    all_results = []
    for i, note_data in enumerate(notes_data):
        patient_id = note_data.get("patient_id", f"Unknown-{i + 1}")
        note_type = note_data.get("note_type", "N/A")
        note_results = evaluate_phi_labels(note_data, tokenizer)
        display_evaluation_results(note_results, i, patient_id, note_type)
        all_results.append(note_results)

    summarize_results(all_results)


if __name__ == "__main__":
    # Replace with the path to your generated JSON file
    JSON_FILE_PATH = "../output/generated_notes/all_synthetic_notes.json"
    main(JSON_FILE_PATH)
