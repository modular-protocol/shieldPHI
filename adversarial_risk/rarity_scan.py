import collections
import re
from typing import List, Dict, Tuple, Any


class RarityScanner:
    def __init__(self, data_samples: List[Dict[str, Any]], min_frequency: int = 5, n_gram_range: Tuple[int, int] = (1, 3)):
        """
        Initializes the RarityScanner to process a list of data samples.

        Args:
            data_samples (List[Dict[str, Any]]): A list of dictionaries, where each dictionary
                                                is a data sample containing 'raw_text' and 'phi_spans'.
            min_frequency (int): The minimum frequency a phrase must have to be considered "common".
                                 Phrases below this are rare.
            n_gram_range (Tuple[int, int]): The range of n-gram lengths to consider (e.g., (1, 3)).
        """
        self.data_samples = data_samples
        self.min_frequency = min_frequency
        self.n_gram_range = n_gram_range
        self.phrase_frequencies = collections.defaultdict(int)
        self._build_frequency_map()

    def _extract_non_phi_text(self, raw_text: str, phi_spans: List[Dict[str, Any]]) -> str:
        """
        Extracts non-PHI text by blanking out identified PHI spans.

        Args:
            raw_text (str): The full raw text of a clinical note.
            phi_spans (List[Dict[str, Any]]): A list of dictionaries, each defining a PHI span
                                             with 'start_offset' and 'end_offset'.

        Returns:
            str: The text with PHI segments replaced by spaces.
        """
        sorted_phi_spans = sorted(phi_spans, key=lambda x: x['start_offset'])
        text_chars = list(raw_text)

        for span in sorted_phi_spans:
            start = span['start_offset']
            end = span['end_offset']
            if end > start:
                for i in range(start, end):
                    text_chars[i] = ' '

        return "".join(text_chars)

    def _tokenize_and_normalize(self, text: str) -> List[str]:
        """Simple tokenization and lowercasing. Strips extra spaces."""
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text.split()

    def _build_frequency_map(self):
        """Builds a frequency map of n-grams from the non-PHI segments of the corpus."""
        print("Building frequency map for non-PHI phrases (rarity scan)...")
        for i, sample in enumerate(self.data_samples):
            raw_text = sample.get('raw_text', '')
            phi_spans = sample.get('phi_spans', []) # These are the ground truth PHI spans for original notes

            non_phi_text = self._extract_non_phi_text(raw_text, phi_spans)
            tokens = self._tokenize_and_normalize(non_phi_text)

            for n in range(self.n_gram_range[0], self.n_gram_range[1] + 1):
                if len(tokens) >= n:
                    for j in range(len(tokens) - n + 1):
                        phrase = " ".join(tokens[j : j + n])
                        self.phrase_frequencies[phrase] += 1
        print(f"Rarity scan frequency map built. Total unique phrases: {len(self.phrase_frequencies)}")

    def get_rare_phrases(self) -> Dict[str, int]:
        """
        Identifies and returns phrases that are below the min_frequency threshold.

        Returns:
            Dict[str, int]: A dictionary of rare phrases and their frequencies.
        """
        # Filter for phrases that appeared less than min_frequency times but at least once
        rare_phrases = {
            phrase: freq
            for phrase, freq in self.phrase_frequencies.items()
            if freq > 0 and freq < self.min_frequency
        }
        print(f"Identified {len(rare_phrases)} rare phrases (frequency < {self.min_frequency}).")
        return rare_phrases

    def flag_notes_with_rare_phrases(self, notes_to_check: List[Dict[str, Any]], rare_phrases: Dict[str, int]) -> Dict[str, List[str]]:
        """
        Checks a list of notes (de-identified samples) for the presence of identified rare phrases.
        This assumes 'raw_text' in notes_to_check is already de-identified.

        Args:
            notes_to_check (List[Dict[str, Any]]): A list of de-identified data samples (dictionaries).
                                                    Assumes 'raw_text' is the de-identified version.
            rare_phrases (Dict[str, int]): A dictionary of rare phrases identified from the original corpus.

        Returns:
            Dict[str, List[str]]: A dictionary where keys are 'patient_id' and values are lists of rare phrases found in that note.
        """
        flagged_notes = collections.defaultdict(list)

        print("Flagging de-identified notes containing rare non-PHI phrases...")
        for i, sample in enumerate(notes_to_check):
            # For de-identified notes, we directly process `substituted_text` as it's the post-deid content.
            # We don't use phi_spans here because they refer to original PHI.
            # If the substituted_note_data dictionary itself contains a 'raw_text' that is the de-id text, use that.
            # Based on your run_risk_audit.py, `substituted_text` is the relevant field.
            text_to_check = sample.get('substituted_text', '')
            patient_id = sample.get('patient_id', f"unknown_id_{i}") # Use patient_id for better tracking

            tokens = self._tokenize_and_normalize(text_to_check)

            for n in range(self.n_gram_range[0], self.n_gram_range[1] + 1):
                if len(tokens) >= n:
                    for j in range(len(tokens) - n + 1):
                        phrase = " ".join(tokens[j : j + n])
                        if phrase in rare_phrases:
                            flagged_notes[patient_id].append(phrase)
            # Remove duplicates from the list of flagged phrases for this note
            flagged_notes[patient_id] = list(set(flagged_notes[patient_id]))

        print("Rarity scan flagging complete for de-identified notes.")
        return flagged_notes
