import os
import json
import yaml
import logging
from typing import List, Dict, Tuple
from tqdm import tqdm  # For progress bar

# Import audit modules
from adversarial_risk.qid_risk import QIDUniquenessScorer
from adversarial_risk.sbert_probe import SBERTLikageProbe
from adversarial_risk.mlm_audit import MLMAudit
from adversarial_risk.membership_sim import MembershipInferenceSim
from adversarial_risk.risk_scorecard import RiskScorecard
from adversarial_risk.rarity_scan import RarityScanner # NEW: Import RarityScanner

# Import substitution config loader to understand substitution strategies for residual_phi
from phi_substitution.substitution_loader import SubstitutionConfigLoader

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_yaml_config(path: str) -> Dict:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_notes_from_json(filepath: str) -> List[Dict]:
    """Loads notes from a single JSON file where notes are a list of dicts."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Notes file not found at: {filepath}")
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_substituted_notes_from_dir(directory: str) -> Dict[str, Dict]:
    """Loads all substituted notes from a directory, indexed by patient_id."""
    substituted_notes = {}
    if not os.path.exists(directory):
        logger.warning(f"Substituted notes directory not found: {directory}. Returning empty.")
        return {}

    for filename in os.listdir(directory):
        if filename.endswith("_substituted.json"):
            filepath = os.path.join(directory, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    note_data = json.load(f)
                    # CORRECTED LINE: Extract patient_id from the filename
                    patient_id = filename.replace('_substituted.json', '')
                    substituted_notes[patient_id] = note_data
            except json.JSONDecodeError as e:
                logger.error(f"Error parsing JSON from {filepath}: {e}")
            except Exception as e:
                logger.error(f"Error loading substituted note from {filepath}: {e}")
    logger.info(f"Loaded {len(substituted_notes)} substituted notes.")
    return substituted_notes


def get_original_phi_spans_map(original_notes: List[Dict]) -> Dict[str, List[Dict]]:
    """Creates a map of patient_id -> list of original phi_spans (ground truth)."""
    phi_spans_map = {}
    for note in original_notes:
        pid = note.get('patient_id')
        if pid:
            phi_spans_map[pid] = note.get('phi_spans', [])
    return phi_spans_map


def main():
    audit_config_path = 'configs/audit_config.yaml'

    logger.info('Loading audit configuration...')
    config = load_yaml_config(audit_config_path)
    audit_settings = config.get('audit_settings', {})

    substituted_notes_dir = audit_settings.get('substituted_notes_dir')
    original_notes_path = audit_settings.get('original_notes_path')
    audit_reports_dir = audit_settings.get('audit_reports_dir')
    os.makedirs(audit_reports_dir, exist_ok=True)

    substitution_config_path = audit_settings.get('substitution_config_path')
    substitution_config_loader = SubstitutionConfigLoader(substitution_config_path)

    logger.info(f'Loading original notes from {original_notes_path}...')
    original_notes_corpus = load_notes_from_json(original_notes_path)
    original_phi_spans_map = get_original_phi_spans_map(original_notes_corpus)

    qid_scorer = QIDUniquenessScorer(original_notes_corpus)

    uniqueness_dist = qid_scorer.get_uniqueness_distribution()
    logger.info(f"QID Uniqueness Distribution: {uniqueness_dist}")

    sbert_probe = SBERTLikageProbe(audit_settings.get('sbert_model_name'))
    logger.info(sbert_probe.get_model_info())

    mlm_audit = MLMAudit(audit_settings.get('mlm_model_name'))
    membership_sim = MembershipInferenceSim(original_notes_corpus)
    risk_scorecard = RiskScorecard(audit_settings.get('risk_thresholds', {}))

    # NEW: Initialize RarityScanner
    rarity_scan_settings = audit_settings.get('rarity_scan', {})
    rarity_scanner = RarityScanner(
        data_samples=original_notes_corpus, # Train rarity on original notes
        min_frequency=rarity_scan_settings.get('min_frequency', 5),
        n_gram_range=tuple(rarity_scan_settings.get('n_gram_range', [1, 3]))
    )
    # Get the rare phrases once for efficiency
    rare_non_phi_phrases_map = rarity_scanner.get_rare_phrases()

    logger.info(f'Loading substituted notes from {substituted_notes_dir}...')
    substituted_notes_map = load_substituted_notes_from_dir(substituted_notes_dir)

    audit_reports = []

    logger.info('Starting adversarial risk audit...')
    # Pass the full original_notes_corpus to tqdm as it's the primary iteration source
    for original_note in tqdm(original_notes_corpus, desc="Auditing Notes"):
        patient_id = original_note.get('patient_id')
        raw_text = original_note.get('raw_text')
        original_qid_tuple = original_note.get('metadata', {}).get('qid_tuple', ())
        original_gt_phi_spans = original_phi_spans_map.get(patient_id, [])

        substituted_note_data = substituted_notes_map.get(patient_id)

        if not substituted_note_data:
            logger.warning(f"Skipping audit for patient {patient_id}: Substituted note not found in directory.")
            continue

        # The 'raw_text' in substituted_note_data should be the de-identified text for most audits
        substituted_text = substituted_note_data.get('substituted_text', '') # Use 'substituted_text' field

        replacements_map = substituted_note_data.get('replacements', {})

        # --- Simulate Adversarial Inference Attacks & Evaluate Risks ---

        # 1. QID Uniqueness Score
        qid_score = qid_scorer.score_qid_uniqueness(original_qid_tuple)

        # 2. SBERT Leakage Probe
        semantic_leakage = sbert_probe.measure_leakage(raw_text, substituted_text)

        # 3. Masked BERT Audit
        mlm_predictability = mlm_audit.audit_predictability(
            raw_text, substituted_text, original_gt_phi_spans, replacements_map, audit_settings
        )

        # 4. Membership Inference Sim
        membership_inference_score = membership_sim.estimate_membership_risk(
            raw_text, substituted_text, original_gt_phi_spans, replacements_map, audit_settings
        )

        # 5. Residual PHI Detection
        residual_phi_labels_found = []

        for gt_span in original_gt_phi_spans:
            gt_label = gt_span['phi_type'].upper()
            gt_original_value = original_note['raw_text'][gt_span['start_offset']: gt_span['end_offset']]

            strategy_for_gt_label_cfg = substitution_config_loader.get_strategy(gt_label)

            if strategy_for_gt_label_cfg and strategy_for_gt_label_cfg.get('strategy') == 'none':
                continue

            # Check if the original value was not replaced, or replaced with itself
            # This logic assumes 'replacements_map' keys are original values
            if gt_original_value not in replacements_map:
                # If the original value is not in the replacements map, it means it wasn't processed by substitution,
                # or it was processed but completely removed (which wouldn't be 'residual').
                # This needs careful interpretation based on your de-identification process.
                # For now, we assume if it's not in replacements_map, it might be residual if it's still in substituted_text.
                # A more robust check would involve comparing string presence, or better, re-running a PHI detector on substituted_text.
                # For this example, we'll focus on the simple check: if original value == substituted value for that span.
                pass # This part of the logic needs refinement if not using a span-by-span comparison post-deid.
            else:
                substituted_value_in_map = replacements_map[gt_original_value]
                if substituted_value_in_map == gt_original_value:
                    residual_phi_labels_found.append(gt_label)

        # NEW: Check for actual residual PHI in the substituted_text by looking for original PHI values
        # This is a basic string match and might need a proper NER model on the substituted_text for robustness
        for gt_span in original_gt_phi_spans:
            original_phi_value = original_note['raw_text'][gt_span['start_offset']: gt_span['end_offset']]
            # A simple check: if the original PHI string is still literally present in the substituted text,
            # and its strategy wasn't 'none' (i.e., it *should* have been handled).
            strategy_for_gt_label_cfg = substitution_config_loader.get_strategy(gt_span['phi_type'].upper())
            if strategy_for_gt_label_cfg and strategy_for_gt_label_cfg.get('strategy') == 'none':
                continue # Skip if the strategy was explicitly to not de-identify this type

            if original_phi_value in substituted_text:
                residual_phi_labels_found.append(gt_span['phi_type'].upper())


        residual_phi_labels = sorted(list(set(residual_phi_labels_found)))


        # 6. Automated Rarity Scan for Non-PHI
        # Create a temporary list for the current substituted note to pass to flag_notes_with_rare_phrases
        current_deid_note_list = [{
            "patient_id": patient_id,
            "substituted_text": substituted_text # Use the de-identified text here
        }]
        flagged_non_phi_rarity = rarity_scanner.flag_notes_with_rare_phrases(
            current_deid_note_list, rare_non_phi_phrases_map
        )
        rare_non_phi_phrases_in_note = flagged_non_phi_rarity.get(patient_id, [])


        # 7. Assign Risk Tier (this logic might need re-evaluation to include rarity score)
        risk_tier = risk_scorecard.assign_risk_tier(qid_score, semantic_leakage, mlm_predictability,
                                                    membership_inference_score)

        # 8. Generate Audit Notes
        audit_notes = []
        if residual_phi_labels:
            audit_notes.append(f"Residual PHI: {', '.join(residual_phi_labels)}.")
        if rare_non_phi_phrases_in_note: # NEW: Add rarity finding to audit notes
             audit_notes.append(f"Rare non-PHI phrases detected: {', '.join(rare_non_phi_phrases_in_note)}.")
        if qid_score > audit_settings.get('risk_thresholds', {}).get('qid_uniqueness_high', 0.8):
            audit_notes.append(f"High QID uniqueness score ({qid_score:.4f}).")
        if semantic_leakage > audit_settings.get('risk_thresholds', {}).get('semantic_leakage_high', 0.7):
            audit_notes.append(f"High semantic leakage ({semantic_leakage:.4f}).")
        if mlm_predictability > audit_settings.get('risk_thresholds', {}).get('mlm_predictability_high', 0.6):
            audit_notes.append(f"High MLM predictability ({mlm_predictability:.4f}).")
        if membership_inference_score > audit_settings.get('risk_thresholds', {}).get('membership_inference_high', 0.7):
            audit_notes.append(f"High membership inference risk ({membership_inference_score:.4f}).")


        audit_notes_str = ". ".join(audit_notes) if audit_notes else "No specific issues identified."

        # 9. Output Format
        audit_report = {
            "note_id": patient_id,
            "residual_phi": residual_phi_labels,
            "qid_score": float(f"{qid_score:.4f}"),
            "semantic_leakage": float(f"{semantic_leakage:.4f}"),
            "mlm_predictability": float(f"{mlm_predictability:.4f}"),
            "membership_inference_score": float(f"{membership_inference_score:.4f}"),
            "rare_non_phi_phrases": rare_non_phi_phrases_in_note, # NEW: Include rare non-PHI phrases
            "risk_tier": risk_tier,
            "audit_notes": audit_notes_str
        }
        audit_reports.append(audit_report)

        # Save individual audit report
        report_output_path = os.path.join(audit_reports_dir, f"{patient_id}_audit_report.json")
        with open(report_output_path, 'w', encoding='utf-8') as outfile:
            json.dump(audit_report, outfile, indent=2)

    logger.info(f"Audit completed for {len(audit_reports)} notes. Reports saved to {audit_reports_dir}.")


if __name__ == "__main__":
    main()
