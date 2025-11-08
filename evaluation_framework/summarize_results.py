# evaluation_framework/summarize_results.py

import logging
import pandas as pd
import numpy as np  # Import numpy
from typing import List, Dict, Any

logger = logging.getLogger(__name__)


class EvaluationSummarizer:
    def __init__(self, audit_config: Dict):
        self.risk_thresholds = audit_config.get('audit_settings', {}).get('risk_thresholds', {})

    # Helper function to convert NumPy types to standard Python types for JSON serialization
    def _convert_numpy_types_to_native(self, obj: Any) -> Any:
        """
        Recursively converts numpy.int64, numpy.float64, etc. to standard Python int/float.
        """
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()  # Convert numpy arrays to lists
        elif isinstance(obj, dict):
            return {k: self._convert_numpy_types_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_numpy_types_to_native(elem) for elem in obj]
        else:
            return obj

    def summarize_per_note_evaluations(self, per_note_evals: List[Dict]) -> Dict:
        """
        Creates an aggregate summary from individual note evaluations.
        """
        if not per_note_evals:
            logger.warning("No per-note evaluations provided for summarization.")
            return {}

        df = pd.DataFrame(per_note_evals)

        # Convert relevant columns to numeric, coercing errors to NaN and filling with 0.0
        numeric_cols_to_check = [
            'phi_f1', 'phi_recall', 'phi_precision',
            'semantic_similarity', 'mlm_predictability',
            'token_count_delta', 'concept_retention',
            'qid_score', 'membership_inference_score'
        ]
        for col in numeric_cols_to_check:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

        summary = {
            "overall_phi_f1": df['phi_f1'].mean() if 'phi_f1' in df.columns else 0.0,
            "overall_phi_recall": df['phi_recall'].mean() if 'phi_recall' in df.columns else 0.0,
            "overall_phi_precision": df['phi_precision'].mean() if 'phi_precision' in df.columns else 0.0,
            "avg_sbert_similarity": df['semantic_similarity'].mean() if 'semantic_similarity' in df.columns else 0.0,
            "avg_mlm_predictability": df['mlm_predictability'].mean() if 'mlm_predictability' in df.columns else 0.0,
            "avg_membership_inference_score": df[
                'membership_inference_score'].mean() if 'membership_inference_score' in df.columns else 0.0,
            "avg_token_count_delta": df['token_count_delta'].mean() if 'token_count_delta' in df.columns else 0.0,
            "avg_concept_retention": df['concept_retention'].mean() if 'concept_retention' in df.columns else 0.0,
        }

        # Counts for notes above QID threshold (using thresholds from config)
        if 'qid_score' in df.columns:
            qid_high_threshold = self.risk_thresholds.get('qid_uniqueness_high', 0.8)
            summary["notes_above_qid_high_threshold"] = df[df['qid_score'] > qid_high_threshold].shape[0]

        # Count notes with any residual PHI (from audit report's residual_phi list)
        if 'residual_phi' in df.columns:
            summary["notes_with_residual_phi"] = df['residual_phi'].apply(
                lambda x: isinstance(x, list) and len(x) > 0).sum()

        # Distribution of risk tiers
        if 'risk_tier' in df.columns:
            risk_order = ['low', 'medium', 'high', 'unknown']
            df['risk_tier'] = pd.Categorical(df['risk_tier'], categories=risk_order, ordered=True)

            risk_tier_counts = df['risk_tier'].value_counts(normalize=True).to_dict()
            summary["risk_tier_distribution"] = {str(k): float(v) for k, v in risk_tier_counts.items()}

            # Group scores by template (if template info is available in metadata)
        if 'note_type' in df.columns:
            template_group_cols = ['phi_f1', 'semantic_similarity', 'risk_tier']
            cols_for_grouping = [col for col in template_group_cols if col in df.columns]

            if cols_for_grouping:
                template_summary = {}
                for note_type, group in df.groupby('note_type'):
                    template_metrics = {
                        "phi_f1_avg": group['phi_f1'].mean(),
                        "semantic_similarity_avg": group['semantic_similarity'].mean(),
                        "risk_high_count": group[group['risk_tier'] == 'high'].shape[0],
                        "total_notes_in_template": group.shape[0]
                    }
                    template_summary[note_type] = template_metrics
                summary["template_scores"] = template_summary

        # --- ADDED: Convert all NumPy types to native Python types before returning ---
        return self._convert_numpy_types_to_native(summary)
