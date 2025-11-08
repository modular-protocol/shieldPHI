# evaluation_framework/compute_privacy_metrics.py

import logging
from typing import List, Dict, Any, Tuple
import evaluate
from transformers import AutoTokenizer

from data_generation.constants import ID_TO_LABEL, LABEL_TO_ID, LABEL_LIST

logger = logging.getLogger(__name__)

# Cache tokenizer for efficiency
_tokenizer_cache = None


def get_tokenizer(model_name: str = "emilyalsentzer/Bio_ClinicalBERT"):
    """Initializes and caches the tokenizer for consistent evaluation tokenization."""
    global _tokenizer_cache
    if _tokenizer_cache is None:
        _tokenizer_cache = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    return _tokenizer_cache


class PrivacyMetricsCalculator:
    def __init__(self, tokenizer: AutoTokenizer):
        self.seqeval_metric = evaluate.load("seqeval")
        self.LABEL_TO_ID = LABEL_TO_ID
        self.ID_TO_LABEL = ID_TO_LABEL
        self.tokenizer = tokenizer  # Store the tokenizer for internal use

    def _char_spans_to_token_bio(self, text: str, spans: List[Dict]) -> List[str]:  # Removed tokenizer from signature
        """
        Converts character-offset spans to token-level BIO labels (strings) for seqeval.
        This function mirrors the core logic of create_bio_labels in note_generator.py
        to ensure tokenization and label assignment consistency for evaluation metrics.
        """
        logger.debug(f"[_char_spans_to_token_bio] Processing text length {len(text)} with {len(spans)} spans.")  # LOG A

        MAX_SEQ_LENGTH_EVAL = 512  # Consistent max length for evaluation tokenization

        encodings = self.tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=MAX_SEQ_LENGTH_EVAL)
        offset_mapping = encodings.offset_mapping
        word_ids = encodings.word_ids()
        input_ids_tokens = self.tokenizer.convert_ids_to_tokens(encodings.input_ids)

        token_labels_str = ["O"] * len(offset_mapping)  # Initialize all with 'O'

        previous_phi_type = None
        previous_word_id = None

        if not spans:
            logger.debug(
                f"[_char_spans_to_token_bio] No spans provided. Returning all 'O' labels ({len(token_labels_str)}).")  # LOG B
            return token_labels_str

            # Harmonize span key names (assumes consistency within the list of spans)
        span_start_key = 'start_offset' if 'start_offset' in spans[0] else 'start'
        span_end_key = 'end_offset' if 'end_offset' in spans[0] else 'end'
        span_label_key = 'phi_type' if 'phi_type' in spans[0] else 'label'

        logger.debug(
            f"[_char_spans_to_token_bio] Using span keys: start={span_start_key}, end={span_end_key}, label={span_label_key}")  # LOG C

        for token_idx in range(len(offset_mapping)):
            start_char, end_char = offset_mapping[token_idx]
            current_word_id = word_ids[token_idx]

            if current_word_id is None:
                token_labels_str[token_idx] = "O"
                previous_phi_type = None
                previous_word_id = None
                logger.debug(
                    f"[_char_spans_to_token_bio] Token {token_idx} ('{input_ids_tokens[token_idx]}'): Special/Padding. Label 'O'.")  # LOG D
                continue

            is_first_subword_of_current_word = (current_word_id != previous_word_id)

            current_token_phi_type = None
            for span in spans:
                if max(start_char, span[span_start_key]) < min(end_char, span[span_end_key]):
                    current_token_phi_type = span[span_label_key]
                    break

            if current_token_phi_type:
                # Check if label is known, otherwise it defaults to 'O' and breaks seqeval comparison.
                if f"B-{current_token_phi_type}" not in self.LABEL_TO_ID and f"I-{current_token_phi_type}" not in self.LABEL_TO_ID:
                    logger.warning(
                        f"[_char_spans_to_token_bio] Label '{current_token_phi_type}' not in LABEL_LIST for token '{input_ids_tokens[token_idx]}'. Defaulting to 'O'.")  # LOG E (CRITICAL WARNING)
                    token_labels_str[token_idx] = "O"
                    previous_phi_type = None  # Reset state on unknown label
                elif is_first_subword_of_current_word:
                    if current_token_phi_type == previous_phi_type:
                        token_labels_str[token_idx] = f"I-{current_token_phi_type}"
                        logger.debug(
                            f"[_char_spans_to_token_bio] Token {token_idx} ('{input_ids_tokens[token_idx]}'): I-{current_token_phi_type} (Continuation).")  # LOG F
                    else:
                        token_labels_str[token_idx] = f"B-{current_token_phi_type}"
                        logger.debug(
                            f"[_char_spans_to_token_bio] Token {token_idx} ('{input_ids_tokens[token_idx]}'): B-{current_token_phi_type} (New Entity).")  # LOG G

                    previous_phi_type = current_token_phi_type
                else:
                    token_labels_str[token_idx] = f"I-{current_token_phi_type}"
                    logger.debug(
                        f"[_char_spans_to_token_bio] Token {token_idx} ('{input_ids_tokens[token_idx]}'): I-{current_token_phi_type} (Subword).")  # LOG H
            else:
                token_labels_str[token_idx] = "O"
                previous_phi_type = None
                logger.debug(
                    f"[_char_spans_to_token_bio] Token {token_idx} ('{input_ids_tokens[token_idx]}'): O (Outside).")  # LOG I

            previous_word_id = current_word_id

        logger.debug(f"[_char_spans_to_token_bio] Exiting. Generated {len(token_labels_str)} labels.")  # LOG J
        return token_labels_str

    def calculate_phi_metrics(self,
                              original_note_data: Dict,
                              detected_spans: List[Dict]) -> Dict:
        logger.info(f"Calculating privacy metrics for note: {original_note_data.get('patient_id', 'N/A')}")  # LOG 1

        seqeval_metric = evaluate.load("seqeval")
        tokenizer = self.tokenizer  # Use the tokenizer stored in the instance

        if 'raw_text' not in original_note_data or 'bio_labels' not in original_note_data:
            logger.warning(
                f"[calculate_phi_metrics] Original note {original_note_data.get('patient_id', 'N/A')} missing 'raw_text' or 'bio_labels'. Skipping privacy metrics.")  # LOG 2
            return {"phi_recall": 0.0, "phi_precision": 0.0, "phi_f1": 0.0, "phi_accuracy": 0.0}

        # Prepare References (Ground Truth)
        true_labels_for_seqeval = []
        for label_id in original_note_data['bio_labels']:
            if label_id != -100:
                true_labels_for_seqeval.append(self.ID_TO_LABEL[label_id])

        logger.debug(
            f"[calculate_phi_metrics] True Labels for seqeval (first 20): {true_labels_for_seqeval[:20]}")  # LOG 3
        logger.debug(f"[calculate_phi_metrics] True Labels count: {len(true_labels_for_seqeval)}")  # LOG 4

        # Prepare Predictions (from detected_spans)
        predicted_labels_str_list = self._char_spans_to_token_bio(original_note_data['raw_text'],
                                                                  detected_spans)  # Removed tokenizer argument

        logger.debug(f"[calculate_phi_metrics] Predicted Labels (first 20): {predicted_labels_str_list[:20]}")  # LOG 5
        logger.debug(f"[calculate_phi_metrics] Predicted Labels count: {len(predicted_labels_str_list)}")  # LOG 6

        # --- CRITICAL ALIGNMENT STEP FOR SEQEVAL ---
        min_len = min(len(true_labels_for_seqeval), len(predicted_labels_str_list))

        final_references = true_labels_for_seqeval[:min_len]
        final_predictions = predicted_labels_str_list[:min_len]

        logger.debug(
            f"[calculate_phi_metrics] Aligned Reference count: {len(final_references)}, Aligned Prediction count: {len(final_predictions)}")  # LOG 7
        logger.debug(f"[calculate_phi_metrics] Aligned References (first 20): {final_references[:20]}")  # LOG 8
        logger.debug(f"[calculate_phi_metrics] Aligned Predictions (first 20): {final_predictions[:20]}")  # LOG 9

        if not final_references:
            logger.warning(
                f"[calculate_phi_metrics] No auditable ground truth labels found for note {original_note_data.get('patient_id')}. Returning 0.0 for privacy metrics.")  # LOG 10
            return {"phi_recall": 0.0, "phi_precision": 0.0, "phi_f1": 0.0, "phi_accuracy": 0.0}

        results = seqeval_metric.compute(
            predictions=[final_predictions],
            references=[final_references],
            mode='strict',
            scheme='IOB2'
        )

        logger.info(f"Privacy metrics for {original_note_data.get('patient_id')}: {results}")  # LOG 11

        return {
            "phi_recall": results.get("overall_recall", 0.0),
            "phi_precision": results.get("overall_precision", 0.0),
            "phi_f1": results.get("overall_f1", 0.0),
            "phi_accuracy": results.get("overall_accuracy", 0.0)
        }
