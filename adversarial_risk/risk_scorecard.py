# adversarial_risk/risk_scorecard.py

from typing import Dict


class RiskScorecard:
    def __init__(self, config_thresholds: Dict):
        """
        Initializes the scorecard with risk thresholds from the audit configuration.
        Args:
            config_thresholds: Dictionary of risk thresholds from audit_config.yaml.
        """
        self.thresholds = config_thresholds

    def assign_risk_tier(self, qid_score: float, semantic_leakage: float,
                         mlm_predictability: float = 0.0, membership_inference_score: float = 0.0) -> str:
        """
        Assigns a risk tier (low, medium, high) based on computed risk scores and configured thresholds.
        Args:
            qid_score: Uniqueness score from QIDUniquenessScorer.
            semantic_leakage: Similarity score from SBERTLikageProbe.
            mlm_predictability: Score from Masked BERT Audit (placeholder for future).
            membership_inference_score: Score from Membership Inference Sim (placeholder for future).
        Returns:
            'low', 'medium', or 'high' risk tier.
        """
        # Default to configured thresholds or sensible defaults
        qid_high = self.thresholds.get('qid_uniqueness_high', 0.8)
        leakage_high = self.thresholds.get('semantic_leakage_high', 0.7)
        mlm_high = self.thresholds.get('mlm_predictability_high', 0.6)
        membership_high = self.thresholds.get('membership_inference_high', 0.7)

        qid_medium = self.thresholds.get('qid_uniqueness_medium', 0.5)
        leakage_medium = self.thresholds.get('semantic_leakage_medium', 0.4)
        mlm_medium = self.thresholds.get('mlm_predictability_medium', 0.3)
        membership_medium = self.thresholds.get('membership_inference_medium', 0.4)

        # High Risk Conditions
        if qid_score > qid_high or \
                semantic_leakage > leakage_high or \
                mlm_predictability > mlm_high or \
                membership_inference_score > membership_high:
            return "high"

        # Medium Risk Conditions (if not High)
        if qid_score > qid_medium or \
                semantic_leakage > leakage_medium or \
                mlm_predictability > mlm_medium or \
                membership_inference_score > membership_medium:
            return "medium"

        # Low Risk (if neither High nor Medium)
        return "low"
