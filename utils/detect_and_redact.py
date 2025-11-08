import os
import json
from typing import List

import yaml
import logging
import re

from phi_detection.regex_detector import RegexDetector, build_default_patterns
from phi_detection.dictionary_detector import DictionaryDetector
from phi_detection.ner_model import NerModel
from phi_detection.merge_detections import \
    merge_detections  # Assuming merge_adjacent_spans is used inside detect_phi.py
from utils.filter_phone_date_overlaps import filter_phone_date_overlaps

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def preprocess_text(text):
    return ' '.join(text.split())


def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:  # Ensure encoding
        return yaml.safe_load(f)


def log_detector_output(detector_name, spans, raw_text):
    logger.info(f"[{detector_name}] Detected {len(spans)} spans:")
    for idx, span in enumerate(spans[:10]):  # limit to first 10 for clarity
        start = span.get('start', span.get('start_offset'))
        end = span.get('end', span.get('end_offset'))
        label = span.get('label', span.get('phi_type', 'UNKNOWN')).upper()
        snippet = raw_text[start:end]
        logger.info(f"  {idx + 1}. {label} [{start}:{end}]: '{snippet}'")


def detect_phi(text, regex_detector, dict_detector, ner_detector=None, confidence_thresholds=None, merge_priority=None):
    confidence_thresholds = confidence_thresholds or {"regex": 1.0, "dictionary": 0.6, "ner_model": 0.8}
    merge_priority = merge_priority or ["regex", "dictionary", "ner_model"]

    regex_spans = regex_detector.detect(text)
    log_detector_output("Regex detector", regex_spans, text)
    regex_spans = [d for d in regex_spans if d.get("confidence", 0) >= confidence_thresholds.get("regex", 1.0)]
    logger.info(f"Regex detector found {len(regex_spans)} spans.")
    for span in regex_spans[:5]:
        snippet = text[span['start']:span['end']]
        logger.debug(f"  Regex span: {span['label']} [{span['start']}:{span['end']}]: '{snippet}'")

    text_prep = preprocess_text(text)

    dict_spans = dict_detector.detect(text_prep)
    log_detector_output("Dictionary detector", dict_spans, text_prep)
    dict_spans = [d for d in dict_spans if d.get("confidence", 0) >= confidence_thresholds.get("dictionary", 0.8)]
    for span in dict_spans[:5]:
        snippet = text_prep[span['start']:span['end']]
        logger.debug(f"  Dictionary span: {span['label']} [{span['start']}:{span['end']}]: '{snippet}'")

    ner_spans = ner_detector.predict(text_prep) if ner_detector else []
    log_detector_output("NER detector", ner_spans, text_prep)
    ner_spans = [d for d in ner_spans if d.get("confidence", 0) >= confidence_thresholds.get("ner_model", 0.6)]
    for span in ner_spans[:5]:
        snippet = text_prep[span['start']:span['end']]
        logger.debug(f"  NER span: {span['label']} [{span['start']}:{span['end']}]: '{snippet}'")

    all_spans = regex_spans + dict_spans + ner_spans

    priority_map = {src: len(merge_priority) - i for i, src in enumerate(merge_priority)}

    merged_spans = merge_detections(all_spans, confidence_thresholds, priority_map, text)
    logger.info(f"Merged spans count: {len(merged_spans)}")
    for span in merged_spans[:10]:
        snippet = text[span['start']:span['end']]
        logger.debug(f"  Merged span: {span['label']} [{span['start']}:{span['end']}]: '{snippet}'")

    return merged_spans


def redact_phi_in_text(raw_text, phi_spans, entities_to_redact_list: List[str] = None):
    if entities_to_redact_list is None:
        entities_to_redact_list = []
    entities_to_redact_set = {label.upper() for label in entities_to_redact_list}

    sorted_spans = sorted(phi_spans, key=lambda s: s.get('start_offset', s.get('start')), reverse=True)
    chars = list(raw_text)

    for span in sorted_spans:
        start = span.get('start_offset', span.get('start'))
        end = span.get('end_offset', span.get('end'))
        phi_type = span.get('phi_type') or span.get('label') or "REDACTED"

        if entities_to_redact_set and phi_type.upper() not in entities_to_redact_set:
            logger.debug(f"Skipping redaction for {phi_type} at [{start}:{end}] as it's not in the redaction list.")
            continue

        placeholder = f"[REDACTED_{phi_type.upper()}]"
        logger.debug(f"Redacting span {phi_type} at [{start}:{end}] with placeholder '{placeholder}'")

        chars[start:end] = list(placeholder)

    return ''.join(chars)


def main():
    # --- Project Root Definition ---
    # Assuming the project root is one level up from 'phi_detection'
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(base_dir, '..'))  # Adjust if 'phi_detection' is not directly in root

    # --- Path Definitions using project_root ---
    detect_config_path = os.path.join(project_root, 'phi_detection', 'configs', 'detection_config.yaml')
    raw_notes_path = os.path.join(project_root, 'output', 'generated_notes', 'all_synthetic_notes.json')
    redacted_output_dir = os.path.join(project_root, 'output', 'temp_redacted')
    os.makedirs(redacted_output_dir, exist_ok=True)

    logger.info('Loading detection config...')
    config = load_config(detect_config_path)

    # --- Construct absolute paths for detectors' __init__ methods ---
    # Dictionary paths
    abs_dictionary_paths = {}
    for label, file_field_list in config.get('dictionary_paths', {}).items():
        abs_file_field_list = []
        for file_field in file_field_list:
            original_filepath = file_field['file']
            # Convert relative path (e.g., ../data/dictionaries/...) to absolute path from project_root
            abs_filepath = os.path.join(project_root, original_filepath.replace('../', ''))
            abs_file_field_list.append({'file': abs_filepath, 'field': file_field['field']})
        abs_dictionary_paths[label] = abs_file_field_list

    # NER model path
    ner_model_relative_path = config.get('ner_model_path')
    abs_ner_model_path = os.path.join(project_root,
                                      ner_model_relative_path.replace('../', '')) if ner_model_relative_path else None

    logger.info('Building detectors...')
    regex_patterns = config.get('regex_patterns') or build_default_patterns()
    # Pass absolute paths to detectors
    regex_detector = RegexDetector(regex_patterns)  # RegexDetector doesn't use external paths
    dictionary_detector = DictionaryDetector(abs_dictionary_paths)  # Pass absolute paths
    ner_detector = NerModel(abs_ner_model_path) if abs_ner_model_path else None  # Pass absolute path

    confidence_thresholds = config.get('confidence_thresholds', {"regex": 1.0, "dictionary": 0.8, "ner_model": 0.6})
    merge_priority = config.get('merge_priority', ["regex", "dictionary", "ner_model"])

    # Get entities to redact from config ---
    entities_to_redact_list = config.get('redaction_settings', {}).get('entities_to_redact', [])

    logger.info(f'Loading notes from {raw_notes_path}...')
    with open(raw_notes_path, 'r', encoding='utf-8') as f:  # Ensure encoding
        notes = json.load(f)

    for note in notes:
        pid = note.get('patient_id', 'unknown')
        text = note['raw_text']

        logger.info(f'Detecting PHI in note {pid}...')
        spans = detect_phi(text, regex_detector, dictionary_detector, ner_detector, confidence_thresholds,
                           merge_priority)

        # filter out phone spans that overlap dates
        filtered_spans = filter_phone_date_overlaps(spans)

        logger.info(f'Detected {len(filtered_spans)} PHI spans:')
        for sp in filtered_spans:
            start = sp.get('start_offset', sp.get('start'))
            end = sp.get('end_offset', sp.get('end'))
            label = sp.get('phi_type') or sp.get('label') or 'UNKNOWN'
            snippet = text[start:end]
            logger.info(f" - {label} [{start}:{end}]: '{snippet}'")

        # --- MODIFIED: Pass entities_to_redact_list to redact_phi_in_text ---
        redacted_text = redact_phi_in_text(text, filtered_spans, entities_to_redact_list)

        out_path = os.path.join(redacted_output_dir, f"{pid}_redacted.txt")
        with open(out_path, 'w', encoding='utf-8') as out_file:
            out_file.write(redacted_text)

        logger.info(f'Redacted note saved to: {out_path}\n')


if __name__ == "__main__":
    main()