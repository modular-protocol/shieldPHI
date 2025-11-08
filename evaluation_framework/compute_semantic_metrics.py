# evaluation_framework/compute_semantic_metrics.py

import logging
from typing import Dict

logger = logging.getLogger(__name__)

class SemanticMetrics:
    def __init__(self):
        # SBERT model and MLM model are loaded and used by SBERTLikageProbe and MLMAudit in adversarial_risk
        # This class just extracts their scores from the audit report JSONs.
        pass

    def get_semantic_similarity(self, audit_report: Dict) -> float:
        """
        Extracts the semantic leakage (SBERT Cosine Similarity) score from the audit report.
        """
        return audit_report.get('semantic_leakage', 0.0)

    def get_mlm_predictability(self, audit_report: Dict) -> float:
        """
        Extracts the MLM predictability score from the audit report.
        """
        return audit_report.get('mlm_predictability', 0.0)
