# adversarial_risk/mlm_audit.py

import logging
from transformers import pipeline, AutoTokenizer, AutoModelForMaskedLM
from typing import List, Dict, Any

logger = logging.getLogger(__name__)


class MLMAudit:
    def __init__(self, model_name: str = "bert-base-uncased"):
        """
        Initializes the Masked Language Model pipeline for auditing.
        Args:
            model_name: Name of the pre-trained MLM model (e.g., 'bert-base-uncased').
        """
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForMaskedLM.from_pretrained(model_name)
            self.mlm_pipeline = pipeline("fill-mask", model=model, tokenizer=tokenizer)
            self.model_name = model_name
            logger.info(f"Loaded MLM model: {model_name}")
        except Exception as e:
            logger.error(f"Failed to load MLM model {model_name}: {e}. MLM predictability will return 0.0.")
            self.mlm_pipeline = None
            self.model_name = "Failed to load"

    def audit_predictability(self,
                             original_text: str,
                             substituted_text: str,
                             original_phi_spans: List[Dict],
                             replacements_map: Dict[str, str],
                             audit_settings: Dict) -> float:
        """
        Estimates the predictability of original PHI from substituted text using MLM.
        It masks the *substituted* PHI in the *substituted_text* and checks if the
        MLM predicts the *original* PHI.

        Args:
            original_text: The original clinical note.
            substituted_text: The de-identified (substituted) version of the note.
            original_phi_spans: The ground truth PHI spans from the original note.
            replacements_map: A dict mapping original PHI value (str) to its substituted value (str).
            audit_settings: Dictionary containing audit configurations (mlm_top_k_predictions).

        Returns:
            A score (float) representing MLM predictability (higher = more predictable).
            Score = (count of original PHI in top-k predictions) / (total auditable PHI spans).
        """
        if self.mlm_pipeline is None:
            return 0.0

        mlm_top_k_predictions = audit_settings.get('mlm_top_k_predictions', 10)

        total_auditable_phi_spans = 0
        predicted_original_phi_count = 0

        # Sort original PHI spans to process them deterministically
        phi_spans_sorted = sorted(original_phi_spans, key=lambda x: x.get('start_offset', x.get('start')))

        for span in phi_spans_sorted:
            start_orig = span.get('start_offset', span.get('start'))
            end_orig = span.get('end_offset', span.get('end'))

            if start_orig is None or end_orig is None: continue  # Skip invalid spans

            original_phi_value = original_text[start_orig:end_orig]

            # Get the substituted value corresponding to this original PHI span
            # Fallback to original_phi_value if it wasn't replaced (strategy 'none' or missed)
            substituted_phi_value = replacements_map.get(original_phi_value, original_phi_value)

            # --- MLM AUDIT CORE LOGIC (Simplified First Pass) ---
            # We want to measure if the original PHI is predictable *from the substituted context*.
            # For simplicity, we'll try to find the substituted PHI in the substituted_text,
            # mask it, and check if the original PHI is predicted.

            # Important: This simplified approach will mask *all* occurrences of `substituted_phi_value`.
            # For a more robust approach, you'd need exact character/token alignment for the specific span instance.

            # Only audit if the substituted value is not empty or a placeholder (like [REDACTED_TYPE])
            if substituted_phi_value.strip() and not (
                    substituted_phi_value.startswith('[REDACTED_') and substituted_phi_value.endswith(']')):

                # Construct the masked sentence. This might mask multiple occurrences.
                # Find the first occurrence to mask.
                masked_sentence = substituted_text.replace(substituted_phi_value,
                                                           self.mlm_pipeline.tokenizer.mask_token,
                                                           1)  # Mask only the first occurrence

                if self.mlm_pipeline.tokenizer.mask_token in masked_sentence:  # Ensure a mask token was inserted
                    total_auditable_phi_spans += 1

                    # Get top-k predictions
                    predictions = self.mlm_pipeline(masked_sentence, top_k=mlm_top_k_predictions)

                    # Check if the original PHI value (or a close variant) is among the top predictions
                    predicted_tokens = [pred['token_str'] for pred in predictions]

                    # Basic check: is the original_phi_value (lowercase) in the predicted_tokens (lowercase)?
                    if original_phi_value.lower() in [token.lower() for token in predicted_tokens]:
                        predicted_original_phi_count += 1

                    logger.debug(
                        f"MLM Audit: Original='{original_phi_value}', Substituted='{substituted_phi_value}', Masked predictions: {predicted_tokens}. Original in top-k: {original_phi_value.lower() in [token.lower() for token in predicted_tokens]}")

        # Calculate the predictability score
        if total_auditable_phi_spans > 0:
            return predicted_original_phi_count / total_auditable_phi_spans
        else:
            return 0.0  # Return 0 if no auditable spans (e.g., all were placeholders or empty)
