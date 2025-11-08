# adversarial_risk/sbert_probe.py

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import logging

logger = logging.getLogger(__name__)


class SBERTLikageProbe:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initializes the SBERT model for semantic similarity calculation.
        Args:
            model_name: Name of the Sentence-BERT model to load.
        """
        try:
            self.model = SentenceTransformer(model_name)
            self.model_name_loaded = model_name  # Store the model name passed during initialization
            logger.info(f"Loaded SBERT model: {model_name}")
        except Exception as e:
            logger.error(f"Failed to load SBERT model {model_name}: {e}. Semantic leakage will return 0.0.")
            self.model = None
            self.model_name_loaded = "Failed to load"  # Store failure status

    def measure_leakage(self, text1: str, text2: str) -> float:
        """
        Measures the semantic similarity (leakage) between two texts using cosine similarity
        of their SBERT embeddings.
        Args:
            text1: Original text.
            text2: Substituted text.
        Returns:
            Cosine similarity score (float between -1.0 and 1.0, typically 0.0-1.0 for similarity).
        """
        if self.model is None:
            return 0.0

        if not text1.strip() or not text2.strip():
            logger.warning("Empty string(s) provided for SBERT leakage measurement. Returning 0.0.")
            return 0.0

        try:
            embeddings = self.model.encode([text1, text2], convert_to_numpy=True)
            similarity = cosine_similarity(embeddings[0].reshape(1, -1), embeddings[1].reshape(1, -1))[0][0]
            logger.debug(f"SBERT similarity for texts: {similarity:.4f}")
            return float(similarity)
        except Exception as e:
            logger.error(f"Error encoding texts or calculating similarity: {e}. Returning 0.0.")
            return 0.0

    # Evaluation Component:
    def get_model_info(self) -> str:
        # Use the stored model_name_loaded attribute, which is directly the string name
        return f"SBERT Model: {self.model_name_loaded}" if self.model else "SBERT Model: Not Loaded"
