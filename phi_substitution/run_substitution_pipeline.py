import os
import json
import logging

from phi_detection.detect_phi import PHIDetectorPipeline  # Your detection pipeline
from phi_substitution.substitution_loader import SubstitutionConfigLoader
from phi_substitution.surrogate_pool import SurrogatePool
from phi_substitution.substitution_engine import SubstitutionEngine
from phi_substitution.export_utils import export_substitution_results
from utils.normalize_spans import normalize_spans

import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


logging.basicConfig(level=logging.DEBUG)


def load_yaml_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def main():
    # Configuration file paths (adjust as necessary)
    detection_config_path = "../phi_detection/configs/detection_config.yaml"
    substitution_config_path = "../phi_substitution/substitution_config.yaml"

    surrogate_pools_dir = "../data/dictionaries"
    raw_notes_json = "../output/generated_notes/all_synthetic_notes.json"  # Raw notes prior to detection
    output_dir = "../output/substituted_notes"
    os.makedirs(output_dir, exist_ok=True)

    logger.info("Loading detection config and initializing detector pipeline...")
    detection_config = load_yaml_config(detection_config_path)
    detector = PHIDetectorPipeline(detection_config)

    logger.info("Loading substitution config and surrogate pools...")
    substitution_config_loader = SubstitutionConfigLoader(substitution_config_path)
    surrogate_pool = SurrogatePool(surrogate_pools_dir)

    # Preload surrogate pools (except for 'faker' datasets)
    for phi_type, cfg in substitution_config_loader.config.items():
        dataset_file = cfg.get("dataset")
        if dataset_file and dataset_file.lower() != 'faker':
            try:
                surrogate_pool.load_pool(phi_type, dataset_file)
                logger.info(f"Loaded surrogate pool {dataset_file} for PHI type {phi_type}")
            except Exception as e:
                logger.warning(f"Could not load pool for {phi_type}: {e}")

    sub_engine = SubstitutionEngine(substitution_config_loader, surrogate_pool)

    # Load raw notes (assumed to be a list of dicts with 'patient_id' and 'raw_text')
    with open(raw_notes_json, 'r', encoding='utf-8') as f:
        notes = json.load(f)

    for note in notes:
        patient_id = note.get('patient_id', 'unknown_patient')
        raw_text = note['raw_text']

        # Detect PHI spans
        detected_spans = detector.detect(raw_text)

        detected_spans = normalize_spans(detected_spans)

        # for span in detected_spans:
        #     if 'start' in span and 'start_offset' not in span:
        #         span['start_offset'] = span['start']
        #     if 'end' in span and 'end_offset' not in span:
        #         span['end_offset'] = span['end']

        logger.info(f"Detected {len(detected_spans)} PHI spans in note {patient_id}")

        # Substitution: provide a note-specific id (can use patient_id here)
        substituted_text, replacements = sub_engine.substitute(raw_text, detected_spans, patient_id, note_id=patient_id)

        # Export
        export_path = os.path.join(output_dir, f"{patient_id}_substituted.json")
        export_substitution_results(export_path, raw_text, substituted_text, replacements, note.get('metadata', {}))

        logger.info(f"Processed note {patient_id}. Exported to: {export_path}")

    logger.info("All notes processed successfully.")


if __name__ == "__main__":
    main()
