# adversarial_risk/qid_risk.py

from collections import Counter
from typing import List, Dict, Tuple


class QIDUniquenessScorer:
    def __init__(self, corpus_notes: List[Dict]):
        """
        Initializes the QID uniqueness scorer by pre-calculating QID tuple frequencies.
        Args:
            corpus_notes: A list of original note dictionaries, each containing 'metadata' with 'qid_tuple'.
        """
        self.qid_counts = Counter()
        self.total_qid_tuples = 0

        for note in corpus_notes:
            # Ensure qid_tuple is a hashable type (tuple of values)
            qid_tuple_from_note = tuple(note.get('metadata', {}).get('qid_tuple', ()))
            if qid_tuple_from_note:  # Only count if qid_tuple exists and is not empty
                self.qid_counts[qid_tuple_from_note] += 1
                self.total_qid_tuples += 1

    def score_qid_uniqueness(self, note_qid_tuple: Tuple) -> float:
        """
        Scores the uniqueness of a given QID tuple within the corpus.
        Returns a float between 0.0 and 1.0 (higher is more unique).
        Score is inverse of frequency: 1.0 if unique, 0.5 if it appears twice, etc.
        """
        # Ensure input is a tuple for consistent lookup
        note_qid_tuple = tuple(note_qid_tuple) if isinstance(note_qid_tuple, list) else note_qid_tuple

        count = self.qid_counts.get(note_qid_tuple, 0)
        if count == 0:
            return 0.0  # Should not happen if note_qid_tuple came from corpus_notes
        return 1.0 / count  # Inverse of frequency: 1.0 for unique, 0.5 for count 2, 0.33 for count 3.

    # Evaluation Component:
    def get_uniqueness_distribution(self) -> Dict[str, int]:
        """Returns the distribution of QID counts (e.g., how many QIDs appear once, twice, etc.)."""
        counts_of_counts = Counter(self.qid_counts.values())
        return dict(counts_of_counts)
