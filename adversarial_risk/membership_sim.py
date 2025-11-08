# adversarial_risk/membership_sim.py

import logging
from collections import Counter
import re  # Make sure re is imported
from typing import List, Dict, Any

logger = logging.getLogger(__name__)


class MembershipInferenceSim:
    def __init__(self, original_notes_corpus: List[Dict]):
        self.unique_non_phi_vocabulary = set()

        self.stop_words = set(
            "a an the and but or for nor on at to from by with of in is was were are be been being have has had do does did not no yes patient male female child adult doctor dr mr mrs ms prof hospital clinic center health any this that these those here there when where how why what which who whom whose etc"
            .split()
        )

        for note in original_notes_corpus:
            raw_text = note.get('raw_text', '')
            phi_spans = note.get('phi_spans', [])

            phi_chars = set()
            for span in phi_spans:
                start = span.get('start_offset', span.get('start'))
                end = span.get('end_offset', span.get('end'))
                if start is not None and end is not None:
                    for i in range(start, end):
                        phi_chars.add(i)

            non_phi_segments = []
            current_segment = []
            for i, char in enumerate(raw_text):
                if i not in phi_chars:
                    current_segment.append(char)
                else:
                    if current_segment:
                        non_phi_segments.append("".join(current_segment))
                        current_segment = []
            if current_segment:
                non_phi_segments.append("".join(current_segment))

            for segment in non_phi_segments:
                words = re.findall(r'\b\w+\b', segment.lower())
                for word in words:
                    if word not in self.stop_words and len(word) > 2:
                        self.unique_non_phi_vocabulary.add(word)

        logger.info(
            f"Initialized Membership Inference Sim with {len(self.unique_non_phi_vocabulary)} unique non-PHI words from corpus.")

    # --- MODIFIED: Added replacements_map to the signature ---
    def estimate_membership_risk(self,
                                 original_text: str,
                                 substituted_text: str,
                                 original_phi_spans: List[Dict],
                                 replacements_map: Dict[str, str],  # <--- ADDED THIS ARGUMENT
                                 audit_settings: Dict) -> float:
        """
        Estimates the risk of membership inference.
        A simple heuristic: measures the proportion of original *non-PHI* words that are
        still present in the *substituted* text and are unique to the original corpus.

        Args:
            original_text: The original clinical note.
            substituted_text: The de-identified note.
            original_phi_spans: Ground truth PHI spans from the original note.
            replacements_map: Dictionary mapping original PHI value to its substituted value (for context).
            audit_settings: Audit configurations.

        Returns:
            A score (float) representing membership inference risk (higher = more risky).
        """
        risk_score = 0.0

        # Extract unique non-PHI words from original_text (for *this* specific note)
        # Ensure consistency with how it was built in __init__
        phi_chars = set()
        for span in original_phi_spans:
            start = span.get('start_offset', span.get('start'))
            end = span.get('end_offset', span.get('end'))
            if start is not None and end is not None:
                for i in range(start, end):
                    phi_chars.add(i)

        original_non_phi_words_in_note = set()
        current_segment_orig = []
        for i, char in enumerate(original_text):
            if i not in phi_chars:
                current_segment_orig.append(char)
            else:
                if current_segment_orig:
                    words = re.findall(r'\b\w+\b', "".join(current_segment_orig).lower())
                    for word in words:
                        if word not in self.stop_words and len(word) > 2:
                            original_non_phi_words_in_note.add(word)
                    current_segment_orig = []
        if current_segment_orig:
            words = re.findall(r'\b\w+\b', "".join(current_segment_orig).lower())
            for word in words:
                if word not in self.stop_words and len(word) > 2:
                    original_non_phi_words_in_note.add(word)

        if not original_non_phi_words_in_note:
            logger.debug("No unique non-PHI words to track for this note. Returning 0.0 for membership inference.")
            return 0.0

        # Count how many of these specific unique non-PHI words from this note
        # are still present in the *substituted text*.
        persisting_unique_non_phi_words_count = 0

        # Extract words from substituted text similarly
        substituted_words_in_note = set()
        # Need to handle substituted PHI. The safest is to ignore anything that was PHI.
        # This requires knowing substituted spans, which is not directly available here.
        # For simplicity, filter common words from substituted text.

        # More accurate approach for `substituted_words_in_note`:
        # Get `detected_spans` from `substituted_note_data` (if passed in audit_settings or from `run_evaluation`).
        # Then, build `phi_chars_substituted` based on `detected_spans` and `substituted_text`.
        # For now, just use general words from substituted_text.

        for word in re.findall(r'\b\w+\b', substituted_text.lower()):
            if word not in self.stop_words and len(word) > 2:
                substituted_words_in_note.add(word)

        for original_unique_non_phi_word in original_non_phi_words_in_note:
            # Check if this word (unique to original) is present in the substituted text.
            # And also check if this word is considered "unique" in the overall corpus vocabulary.
            if original_unique_non_phi_word in substituted_words_in_note:  # Persists in substituted text
                # We also need to check if it's unique in the *overall corpus' non-PHI vocabulary*.
                # This check happens by `self.unique_non_phi_vocabulary`.
                # The score is proportion of *such words* that persist.
                if original_unique_non_phi_word in self.unique_non_phi_vocabulary:
                    persisting_unique_non_phi_words_count += 1

        # Risk score = proportion of unique non-PHI words from original that persist in substituted text.
        risk_score = persisting_unique_non_phi_words_count / len(original_non_phi_words_in_note)

        logger.debug(
            f"Membership inference sim score: {risk_score:.4f} ({persisting_unique_non_phi_words_count}/{len(original_non_phi_words_in_note)} unique non-PHI words retained)")
        return risk_score

