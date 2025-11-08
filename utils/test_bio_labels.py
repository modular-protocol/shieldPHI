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


# --- IMPORTANT: This is the create_bio_labels function from your note_generator.py ---
# Copy-paste the current version of this function directly from your note_generator.py
# to ensure you're testing the exact logic being used for data generation.
def create_bio_labels(text: str, spans: List[Dict], tokenizer: AutoTokenizer) -> tuple[List[str], List[int]]:
    """
    Convert character-offset spans to token-level BIO labels using a robust word_ids and span mapping approach.
    This version aims to fix the persistent B/I tagging issues.
    """
    MAX_SEQ_LENGTH = 512  # Ensure this matches your training script's MAX_SEQ_LENGTH
    encodings = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=MAX_SEQ_LENGTH)
    offset_mapping = encodings.offset_mapping
    word_ids = encodings.word_ids()  # Get word IDs for each token
    input_ids_tokens = tokenizer.convert_ids_to_tokens(encodings.input_ids)

    # Initialize token-level labels with "O" (Outside) as strings for easier logic
    token_labels_str = ["O"] * len(offset_mapping)

    # Map character indices to the PHI type they belong to
    # This helps resolve which PHI type covers a given character position.
    char_to_phi_type = {}
    for span in spans:
        for char_idx in range(span['start_offset'], span['end_offset']):
            char_to_phi_type[char_idx] = span['phi_type']

    # --- Core Logic for BIO Tagging ---
    # We iterate through each token and decide its B/I/O tag based on its character span
    # and the preceding token's label.

    # Track the entity type of the previous *meaningful* token (not -100)
    # This helps determine I- vs B- for contiguous entities.
    previous_token_phi_type = None
    previous_word_id = None  # Track word_id to detect start of a new word

    for token_idx in range(len(offset_mapping)):
        start_char, end_char = offset_mapping[token_idx]
        current_word_id = word_ids[token_idx]

        # 1. Handle Special Tokens ([CLS], [SEP], padding)
        if current_word_id is None:
            token_labels_str[token_idx] = -100  # Mark as ignored
            previous_token_phi_type = None  # Reset state
            previous_word_id = None
            continue

        # 2. Determine the ground truth PHI type for the current token based on character overlap
        # Check if any part of the token's character span falls within a PHI span
        current_token_phi_type = None
        for char_idx_in_token in range(start_char, end_char):
            if char_idx_in_token in char_to_phi_type:
                current_token_phi_type = char_to_phi_type[char_idx_in_token]
                break  # Found the PHI type for this character

        # If the token starts with '##' and is *not* the first subword of its word
        # (meaning the previous subword of the same word was processed), it's also -100
        # This covers cases like "Washington" -> ['Wash', '##ington'], '##ington' should be -100.
        if input_ids_tokens[token_idx].startswith("##") and (current_word_id == previous_word_id):
            token_labels_str[token_idx] = -100
        elif current_token_phi_type:  # This token is part of an entity
            # Check if this token is the *first subword* of a *new word*
            is_new_word = (current_word_id != previous_word_id)

            if is_new_word:  # This is the first subword of a word
                # If the previous word (that was part of an entity) had the *same* entity type,
                # then this new word is a continuation (I-tag).
                if previous_token_phi_type == current_token_phi_type:
                    token_labels_str[token_idx] = f"I-{current_token_phi_type}"
                else:
                    # Otherwise, this is the beginning of a new entity (B-tag).
                    token_labels_str[token_idx] = f"B-{current_token_phi_type}"
            else:
                # This case should ideally be handled by the startswith("##") check above
                # but as a fallback, ensure internal subwords are -100
                token_labels_str[token_idx] = -100  # Redundant if ## check works, but safe.
        else:  # This token is not part of any PHI entity
            token_labels_str[token_idx] = "O"

        # Update state for the next iteration
        # Only update `previous_token_phi_type` if the current token wasn't ignored (-100)
        if token_labels_str[token_idx] != -100:
            if isinstance(token_labels_str[token_idx], str) and token_labels_str[token_idx].startswith(('B-', 'I-')):
                previous_token_phi_type = token_labels_str[token_idx].split('-')[1]
            else:  # It's 'O'
                previous_token_phi_type = None

        previous_word_id = current_word_id

    # Final conversion to numerical IDs, handling -100 already assigned
    final_labels_ids = []
    for label_str in token_labels_str:
        if label_str == -100:
            final_labels_ids.append(-100)
        else:
            final_labels_ids.append(LABEL_TO_ID.get(label_str, LABEL_TO_ID["O"]))

    # DEBUGGING: Print the generated string labels before conversion to IDs for detailed review
    # print("\n--- DEBUG: Generated String Labels ---")
    # for i, (token, label_str) in enumerate(zip(input_ids_tokens, token_labels_str)):
    #     print(f"{i:3d} | {token:<15} | {label_str}")
    # print("--------------------------------------\n")

    return input_ids_tokens, final_labels_ids


# --- Main execution for testing ---
if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT", use_fast=True)

    # --- Test Case 1: Alice Smith ---
    print("\n--- Test Case 1: Alice Smith ---")
    text1 = "Patient Alice Smith was seen by Dr. John Doe at General Hospital."
    spans1 = [
        {"start_offset": 8, "end_offset": 19, "phi_type": "PATIENT_NAME"},  # Alice Smith
        {"start_offset": 32, "end_offset": 40, "phi_type": "PROVIDER"},  # John Doe
        {"start_offset": 44, "end_offset": 60, "phi_type": "FACILITY"}  # General Hospital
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
        {"start_offset": 16, "end_offset": 31, "phi_type": "PHONE"},  # +44-20-7946-0958
        {"start_offset": 45, "end_offset": 62, "phi_type": "ADDRESS"},  # 123 Baker Street
        {"start_offset": 64, "end_offset": 70, "phi_type": "GEOGRAPHIC_LOCATION"},  # London
        {"start_offset": 72, "end_offset": 79, "phi_type": "ZIP_CODE"}  # NW1 6XE
    ]
    tokens3, bio_labels3 = create_bio_labels(text3, spans3, tokenizer)

    print("Tokens and BIO Labels for Text 3:")
    for i, (token, label_id) in enumerate(zip(tokens3, bio_labels3)):
        readable_label = ID_TO_LABEL.get(label_id, str(label_id)) if label_id != -100 else -100
        print(f"{i:3d} | {token:<15} | {readable_label}")
