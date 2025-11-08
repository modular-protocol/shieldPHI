import json
from transformers import AutoTokenizer
from typing import List, Dict

# --- IMPORTANT: Ensure this path is correct for your project structure ---
# You might need to adjust this based on where 'constants.py' is relative to this script
# Assuming 'constants.py' is in 'data_generation' for now.
try:
    from data_generation.constants import LABEL_TO_ID, ID_TO_LABEL, LABEL_LIST
except ImportError:
    print("WARNING: Could not import LABEL_TO_ID, ID_TO_LABEL, LABEL_LIST from data_generation.constants.")
    print("Please ensure constants.py exists in data_generation/ or adjust the import path.")
    print("Using a placeholder LABEL_LIST for debugging. This might not reflect your actual training labels.")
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
        "B-DATE", "I-DATE",  # Added common PHI type if you have it
        "B-AGE", "I-AGE",  # Added common PHI type if you have it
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
        "B-FOLLOWUP_PERIOD", "I-FOLLOWUP_PERIOD"  # Added this as it was in your sample output
    ]

    LABEL_TO_ID = {label: idx for idx, label in enumerate(LABEL_LIST)}
    ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}


def create_bio_labels(text: str, spans: List[Dict], tokenizer: AutoTokenizer) -> tuple[List[str], List[int]]:
    MAX_SEQ_LENGTH = 512
    encodings = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=MAX_SEQ_LENGTH)
    offset_mapping = encodings.offset_mapping
    word_ids = encodings.word_ids()
    input_ids_tokens = tokenizer.convert_ids_to_tokens(encodings.input_ids)
    token_labels_str = ["O"] * len(offset_mapping)

    # Create a character-to-PHI-type mapping
    char_to_phi_type = {}
    for span in spans:
        for char_idx in range(span['start_offset'], span['end_offset']):
            char_to_phi_type[char_idx] = span['phi_type']

    previous_token_phi_type = None
    previous_word_id = None
    for token_idx in range(len(offset_mapping)):
        start_char, end_char = offset_mapping[token_idx]
        current_word_id = word_ids[token_idx]

        if current_word_id is None:  # Special tokens like [CLS], [SEP]
            token_labels_str[token_idx] = -100
            previous_token_phi_type = None
            previous_word_id = None
            continue

        # Determine phi_type with majority overlap
        current_token_phi_type = None
        char_counts = {}
        for char_idx_in_token in range(start_char, end_char):
            if char_idx_in_token in char_to_phi_type:
                phi = char_to_phi_type[char_idx_in_token]
                char_counts[phi] = char_counts.get(phi, 0) + 1
        if char_counts:
            current_token_phi_type = max(char_counts.items(), key=lambda x: x[1])[0]

        if input_ids_tokens[token_idx].startswith(
                "##") and previous_word_id is not None and current_word_id == previous_word_id:
            token_labels_str[token_idx] = -100
        elif current_token_phi_type:
            is_new_word = (previous_word_id is None or current_word_id != previous_word_id)
            if previous_token_phi_type != current_token_phi_type:
                token_labels_str[token_idx] = f"B-{current_token_phi_type}"
            else:
                token_labels_str[token_idx] = f"I-{current_token_phi_type}" if is_new_word else -100
        else:
            token_labels_str[token_idx] = "O"

        # Update state for next iteration
        if token_labels_str[token_idx] != -100:
            if isinstance(token_labels_str[token_idx], str) and token_labels_str[token_idx].startswith(('B-', 'I-')):
                previous_token_phi_type = token_labels_str[token_idx].split('-')[1]
            else:
                previous_token_phi_type = None
        previous_word_id = current_word_id

    final_labels_ids = [LABEL_TO_ID.get(label, LABEL_TO_ID["O"]) if label != -100 else -100 for label in
                        token_labels_str]
    return input_ids_tokens, final_labels_ids


# --- Main execution for testing ---

if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT", use_fast=True)

    # --- Test Case 1: Alice Smith ---
    print("\n--- Test Case 1: Alice Smith ---")
    text1 = "Patient Alice Smith was seen by Dr. John Doe at General Hospital."
    spans1 = [
        {"start_offset": 8, "end_offset": 19, "phi_type": "PATIENT_NAME"},  # Alice Smith
        {"start_offset": 32, "end_offset": 44, "phi_type": "PROVIDER"},  # John Doe
        {"start_offset": 48, "end_offset": 64, "phi_type": "FACILITY"}  # General Hospital
    ]
    tokens1, bio_labels1 = create_bio_labels(text1, spans1, tokenizer)

    print("Tokens and BIO Labels for Text 1:")
    for i, (token, label_id) in enumerate(zip(tokens1, bio_labels1)):
        # Convert label ID back to string for readability
        readable_label = ID_TO_LABEL.get(label_id, str(label_id)) if label_id != -100 else -100
        print(f"{i:3d} | {token:<15} | {readable_label}")

    # --- Test Case 2: Pradeep Delacruz (from your working example) ---
    print("\n--- Test Case 2: Pradeep Delacruz ---")
    text2 = "Patient Pradeep Delacruz referred for evaluation."
    spans2 = [
        {"start_offset": 8, "end_offset": 24, "phi_type": "PATIENT_NAME"}  # Pradeep Delacruz
    ]
    tokens2, bio_labels2 = create_bio_labels(text2, spans2, tokenizer)

    print("Tokens and BIO Labels for Text 2:")
    for i, (token, label_id) in enumerate(zip(tokens2, bio_labels2)):
        readable_label = ID_TO_LABEL.get(label_id, str(label_id)) if label_id != -100 else -100
        print(f"{i:3d} | {token:<15} | {readable_label}")

    # --- Test Case 3: Phone Number & Address ---
    print("\n--- Test Case 3: Phone Number & Address ---")
    text3 = "His phone is +44-20-7946-0958. He lives at 123 Baker Street, London, NW1 6XE."
    spans3 = [
        {"start_offset": 13, "end_offset": 30, "phi_type": "PHONE"},  # +44-20-7946-0958
        {"start_offset": 43, "end_offset": 59, "phi_type": "ADDRESS"},  # 123 Baker Street
        {"start_offset": 61, "end_offset": 67, "phi_type": "GEOGRAPHIC_LOCATION"},  # London
        {"start_offset": 69, "end_offset": 70, "phi_type": "ZIP_CODE"}  # NW1 6XE
    ]
    tokens3, bio_labels3 = create_bio_labels(text3, spans3, tokenizer)

    print("Tokens and BIO Labels for Text 3:")
    for i, (token, label_id) in enumerate(zip(tokens3, bio_labels3)):
        readable_label = ID_TO_LABEL.get(label_id, str(label_id)) if label_id != -100 else -100
        print(f"{i:3d} | {token:<15} | {readable_label}")