# evaluation_framework/compute_utility_metrics.py

import logging
from typing import Dict, List
from transformers import AutoTokenizer  # Needed for tokenizer

logger = logging.getLogger(__name__)

# Cache tokenizer for efficiency
_tokenizer_cache_utility = None


def get_tokenizer_utility(model_name: str = "emilyalsentzer/Bio_ClinicalBERT"):
    """Initializes and caches the tokenizer for consistent utility evaluation tokenization."""
    global _tokenizer_cache_utility
    if _tokenizer_cache_utility is None:
        _tokenizer_cache_utility = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    return _tokenizer_cache_utility


class UtilityMetrics:
    def __init__(self):
        self.tokenizer = get_tokenizer_utility()

    def calculate_token_count_delta(self, original_text: str, substituted_text: str) -> int:
        """
        Calculates the absolute difference in token count between original and substituted text.
        A larger delta flags structural drift.
        """
        if not original_text or not substituted_text:
            return 0

        original_tokens = self.tokenizer.tokenize(original_text)
        substituted_tokens = self.tokenizer.tokenize(substituted_text)

        delta = abs(len(original_tokens) - len(substituted_tokens))
        logger.debug(
            f"Token count delta: {delta} (Original: {len(original_tokens)}, Substituted: {len(substituted_tokens)})")
        return delta

    def calculate_clinical_concept_retention(self, original_text: str, substituted_text: str,
                                             original_phi_spans: List[Dict]) -> float:
        """
        Measures how well clinical concepts (e.g., diagnoses, medications) survive substitution.

        Args:
            original_text: The original note.
            substituted_text: The de-identified note.
            original_phi_spans: Ground truth PHI spans from the original note (to identify concept types).

        Returns:
            A score (float) for concept retention (higher = better).

        Note: This is a placeholder for a more complex implementation.
        It currently checks if *original strings* of specific concept types (Diagnosis, Medication)
        are still present in the substituted text.
        A robust implementation would require:
        1. A clinical concept extraction tool (e.g., UMLS Metathesaurus, ClinicalBERT concept tagger).
        2. Extracting concepts from both texts.
        3. Comparing the sets of concepts, accounting for generalization/perturbation/masking.
        """
        retained_concept_count = 0
        total_concept_count = 0

        # Filter original_phi_spans to only include relevant concept types for this metric
        concepts_to_track = ['DIAGNOSIS', 'MEDICATION', 'PROCEDURE']

        for span in original_phi_spans:
            phi_type = span.get('phi_type', '').upper()
            if phi_type in concepts_to_track:
                total_concept_count += 1
                original_concept_value = original_text[span['start_offset']:span['end_offset']]

                # Simplified check for retention: if original string (case-insensitive) is found in substituted text.
                # This will give a 1.0 score if strategy is "none" or dummy substitutes with original.
                if original_concept_value.lower() in substituted_text.lower():
                    retained_concept_count += 1
                # To be more accurate, you'd need to check the `replacements_map` for the substituted value
                # and verify if that substituted value still represents the original concept.
                # For example, if "Hypertension" -> "Cardiovascular Disease" (generalization), it's retained.

        if total_concept_count > 0:
            score = retained_concept_count / total_concept_count
            logger.debug(
                f"Clinical Concept Retention: {score:.4f} ({retained_concept_count}/{total_concept_count} concepts retained).")
            return score
        else:
            logger.debug(
                "No trackable clinical concepts (Diagnosis, Medication, Procedure) found for retention calculation in this note.")
            return 1.0  # Perfect retention if no concepts to lose (or 0.0 if you prefer to signify no data)
