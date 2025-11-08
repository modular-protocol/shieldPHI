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
    """
    Convert character-offset spans to token-level BIO labels with improved accuracy.
    """
    MAX_SEQ_LENGTH = 512
    encodings = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=MAX_SEQ_LENGTH)
    offset_mapping = encodings.offset_mapping
    word_ids = encodings.word_ids()
    input_ids_tokens = tokenizer.convert_ids_to_tokens(encodings.input_ids)

    # Initialize all labels as "O"
    token_labels_str = ["O"] * len(offset_mapping)

    # Create a more robust character-to-entity mapping
    char_to_entity = {}
    for span in spans:
        for char_idx in range(span['start_offset'], span['end_offset']):
            char_to_entity[char_idx] = span['phi_type']

    # Track entity transitions
    previous_entity = None
    previous_word_id = None

    for token_idx in range(len(offset_mapping)):
        start_char, end_char = offset_mapping[token_idx]
        current_word_id = word_ids[token_idx]

        # Handle special tokens
        if current_word_id is None:
            token_labels_str[token_idx] = -100
            previous_entity = None
            previous_word_id = None
            continue

        # Handle subword tokens (##)
        if input_ids_tokens[token_idx].startswith("##"):
            token_labels_str[token_idx] = -100
            previous_word_id = current_word_id
            continue

        # Find the dominant entity for this token
        # Check if majority of token's characters belong to an entity
        entity_chars = {}
        total_chars = end_char - start_char

        for char_idx in range(start_char, end_char):
            if char_idx in char_to_entity:
                entity = char_to_entity[char_idx]
                entity_chars[entity] = entity_chars.get(entity, 0) + 1

        # Determine current entity (must cover majority of token)
        current_entity = None
        if entity_chars:
            max_entity = max(entity_chars.items(), key=lambda x: x[1])
            # Only assign entity if it covers majority of characters
            if max_entity[1] >= (total_chars * 0.5):  # At least 50% of token
                current_entity = max_entity[0]

        # Assign BIO tag
        if current_entity:
            # Check if this is a new word starting a new entity or continuing
            is_new_word = (current_word_id != previous_word_id)

            if is_new_word:
                if previous_entity == current_entity:
                    token_labels_str[token_idx] = f"I-{current_entity}"
                else:
                    token_labels_str[token_idx] = f"B-{current_entity}"
            else:
                # Same word continuation - this shouldn't happen with proper ## handling
                token_labels_str[token_idx] = -100
        else:
            token_labels_str[token_idx] = "O"
            current_entity = None

        # Update tracking variables only for non-ignored tokens
        if token_labels_str[token_idx] != -100:
            previous_entity = current_entity
        previous_word_id = current_word_id

    # Convert to IDs
    final_labels_ids = []
    for label_str in token_labels_str:
        if label_str == -100:
            final_labels_ids.append(-100)
        else:
            final_labels_ids.append(LABEL_TO_ID.get(label_str, LABEL_TO_ID["O"]))

    return input_ids_tokens, final_labels_ids


 #--- Main execution for testing ---
 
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
