# evaluation_framework/run_evaluation.py

import os
import json
import yaml
import logging
from typing import List, Dict, Any
from tqdm import tqdm

# Import audit modules
from adversarial_risk.qid_risk import QIDUniquenessScorer
from adversarial_risk.sbert_probe import SBERTLikageProbe
from adversarial_risk.mlm_audit import MLMAudit
from adversarial_risk.membership_sim import MembershipInferenceSim
from adversarial_risk.risk_scorecard import RiskScorecard

# Import evaluation modules
from evaluation_framework.compute_privacy_metrics import get_tokenizer as get_privacy_tokenizer, \
    PrivacyMetricsCalculator
from evaluation_framework.compute_semantic_metrics import SemanticMetrics
from evaluation_framework.compute_utility_metrics import UtilityMetrics, get_tokenizer_utility as get_utility_tokenizer
from evaluation_framework.summarize_results import EvaluationSummarizer

# Import necessary for PHIDetectorPipeline
from phi_detection.detect_phi import PHIDetectorPipeline

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_yaml_config(path: str) -> Dict:
    """Loads a YAML configuration file."""
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_notes_from_json(filepath: str) -> List[Dict]:
    """Loads notes from a single JSON file where notes are a list of dicts."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Notes file not found at: {filepath}")
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_processed_notes_from_dir(directory: str, suffix: str) -> Dict[str, Dict]:
    """Loads notes (substituted or audit reports) from a directory, indexed by patient_id."""
    processed_notes = {}
    if not os.path.exists(directory):
        logger.warning(f"Directory not found: {directory}. Returning empty.")
        return {}

    for filename in os.listdir(directory):
        if filename.endswith(suffix):
            filepath = os.path.join(directory, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    note_data = json.load(f)
                    patient_id = filename.replace(suffix, '')
                    processed_notes[patient_id] = note_data
            except json.JSONDecodeError as e:
                logger.error(f"Error parsing JSON from {filepath}: {e}")
            except Exception as e:
                logger.error(f"Error loading {filename}: {e}")
    logger.info(f"Loaded {len(processed_notes)} files with suffix '{suffix}'.")
    return processed_notes


def main():
    eval_config_path = 'configs/eval_config.yaml'

    logger.info('Loading evaluation configuration...')
    eval_config = load_yaml_config(eval_config_path)
    eval_settings = eval_config.get('evaluation_settings', {})

    # Input/Output paths
    substituted_notes_dir = eval_settings.get('substituted_notes_dir')
    original_notes_path = eval_settings.get('original_notes_path')
    audit_reports_dir = eval_settings.get('audit_reports_dir')
    evaluation_results_dir = eval_settings.get('evaluation_results_dir')
    os.makedirs(evaluation_results_dir, exist_ok=True)

    # --- Load all necessary raw data ---
    logger.info(f'Loading original notes from {original_notes_path}...')
    original_notes_corpus = load_notes_from_json(original_notes_path)

    # Store original phi_spans per patient_id for easy lookup
    original_phi_spans_map = {note.get('patient_id'): note.get('phi_spans', []) for note in original_notes_corpus}

    logger.info(f'Loading substituted notes from {substituted_notes_dir}...')
    substituted_notes_map = load_processed_notes_from_dir(substituted_notes_dir, '_substituted.json')

    logger.info(f'Loading audit reports from {audit_reports_dir}...')
    audit_reports_map = load_processed_notes_from_dir(audit_reports_dir, '_audit_report.json')

    # --- Initialize Metrics Calculators ---

    detection_config_path = eval_settings.get('detection_config_for_eval')
    if not detection_config_path:
        logger.error(
            "Detection config path not found in eval_config. Cannot initialize detector pipeline for privacy metrics.")
        return

    logger.info(f"Loading detector config from {detection_config_path} for evaluation.")
    detector_config_for_eval = load_yaml_config(detection_config_path)

    detector_pipeline = PHIDetectorPipeline(detector_config_for_eval)
    logger.info("PHIDetectorPipeline initialized for evaluation metrics.")

    # Need ID_TO_LABEL and LABEL_LIST for privacy metrics
    from data_generation.constants import ID_TO_LABEL, LABEL_TO_ID, LABEL_LIST

    # Initialize metric classes
    privacy_metrics_calculator = PrivacyMetricsCalculator(get_privacy_tokenizer())
    semantic_metrics_calculator = SemanticMetrics()
    utility_metrics_calculator = UtilityMetrics()

    # Load audit config separately for the summarizer's risk thresholds
    audit_config_path = eval_settings.get('audit_config_path',
                                          '../adversarial_risk/configs/audit_config.yaml')  # Default path
    audit_config_for_summarizer = load_yaml_config(audit_config_path)  # Load the audit config

    # Pass the loaded audit config to the summarizer
    summarizer = EvaluationSummarizer(audit_config_for_summarizer)  # <--- Corrected summarizer init

    # --- Process Each Note for Evaluation ---
    per_note_evaluations = []

    logger.info('Starting comprehensive evaluation per note...')
    for original_note in tqdm(original_notes_corpus, desc="Evaluating Notes"):
        patient_id = original_note.get('patient_id')
        raw_text = original_note.get('raw_text')
        original_note_type = original_note.get('note_type')
        original_phi_spans = original_phi_spans_map.get(patient_id, [])

        substituted_note_data = substituted_notes_map.get(patient_id)
        audit_report_data = audit_reports_map.get(patient_id)

        if not substituted_note_data or not audit_report_data:
            logger.warning(f"Skipping evaluation for note {patient_id}: Missing substituted note or audit report.")
            continue

        logger.debug(f"Processing note {patient_id}. Type: {original_note_type}. Raw text length: {len(raw_text)}")
        logger.debug(f"Original PHI Spans count: {len(original_phi_spans)}")

        substituted_text = substituted_note_data.get('substituted_text')
        # replacements_map is not directly used in this script's current logic, removed from here
        # detected_spans_from_sub_note is loaded from file, but we will re-run detection for current metrics

        # --- Compute Metrics for Current Note ---

        # Privacy Metrics:
        # Re-run detection using the *current* PHIDetectorPipeline for up-to-date phi_f1, precision, recall
        logger.debug(f"Re-running detection for note {patient_id} to get fresh detected spans for evaluation.")
        current_detected_spans = detector_pipeline.detect(raw_text)
        logger.debug(f"Freshly detected spans count for {patient_id}: {len(current_detected_spans)}")

        privacy_metrics = privacy_metrics_calculator.calculate_phi_metrics(
            original_note,
            current_detected_spans,
        )
        logger.info(f"Privacy metrics for {patient_id}: {privacy_metrics}")

        residual_phi_labels_from_audit = audit_report_data.get('residual_phi', [])

        # Semantic Metrics:
        semantic_similarity = semantic_metrics_calculator.get_semantic_similarity(audit_report_data)
        mlm_predictability = semantic_metrics_calculator.get_mlm_predictability(audit_report_data)

        # Utility Metrics:
        token_count_delta = utility_metrics_calculator.calculate_token_count_delta(raw_text, substituted_text)
        concept_retention = utility_metrics_calculator.calculate_clinical_concept_retention(
            raw_text, substituted_text, original_phi_spans
        )

        # Risk Tier (from audit report)
        risk_tier = audit_report_data.get('risk_tier', 'unknown')

        # Compile per-note evaluation report
        per_note_report = {
            "note_id": patient_id,
            "note_type": original_note_type,
            "phi_recall": privacy_metrics['phi_recall'],
            "phi_precision": privacy_metrics['phi_precision'],
            "phi_f1": privacy_metrics['phi_f1'],
            "semantic_similarity": semantic_similarity,
            "mlm_predictability": mlm_predictability,
            "token_count_delta": token_count_delta,
            "concept_retention": concept_retention,
            "risk_tier": risk_tier,
            "residual_phi": residual_phi_labels_from_audit,
            "qid_score": audit_report_data.get('qid_score', 0.0),
            "membership_inference_score": audit_report_data.get('membership_inference_score', 0.0)
        }
        per_note_evaluations.append(per_note_report)

    logger.info("Generating aggregate evaluation report...")
    aggregate_report = summarizer.summarize_per_note_evaluations(per_note_evaluations)

    per_note_output_path = os.path.join(evaluation_results_dir, 'per_note_evaluations.json')
    with open(per_note_output_path, 'w', encoding='utf-8') as f:
        json.dump(per_note_evaluations, f, indent=2)
    logger.info(f"Per-note evaluations saved to: {per_note_output_path}")

    aggregate_output_path = os.path.join(evaluation_results_dir, 'aggregate_evaluation_report.json')
    with open(aggregate_output_path, 'w', encoding='utf-8') as f:
        json.dump(aggregate_report, f, indent=2)
    logger.info(f"Aggregate evaluation report saved to: {aggregate_output_path}")

    logger.info("Evaluation framework completed successfully.")


if __name__ == "__main__":
    main()
