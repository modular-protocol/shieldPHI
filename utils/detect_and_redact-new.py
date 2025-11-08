import os
import json
import yaml
import logging
import re

from phi_detection.regex_detector import RegexDetector, build_default_patterns
from phi_detection.dictionary_detector import DictionaryDetector
from phi_detection.ner_model import NerModel
from phi_detection.merge_detections import merge_detections
from utils.filter_phone_date_overlaps import filter_phone_date_overlaps  # Assuming this utility exists

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def preprocess_text(text):
    return ' '.join(text.split())


def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def log_detector_output(detector_name, spans, raw_text):
    # Re-using the logger already configured at module level
    logger.info(f"{detector_name} detected {len(spans)} spans:")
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

    text_prep = preprocess_text(text)  # Apply preprocessing consistently for dict/NER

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


# --- MODIFIED: redact_phi_in_text now takes a list of entities to redact ---
def redact_phi_in_text(raw_text, phi_spans, entities_to_redact_list):
    """
    Redacts specified PHI entities in the raw text with a placeholder.
    Only redacts spans whose label is in entities_to_redact_list.
    """
    if entities_to_redact_list is None:
        # Default to redacting all if no specific list is provided
        entities_to_redact_list = []  # Will be populated if empty

    # Convert list to a set for faster lookup
    entities_to_redact_set = {label.upper() for label in entities_to_redact_list}

    # Sort spans in reverse order to avoid issues with changing indices during redaction
    sorted_spans = sorted(phi_spans, key=lambda s: s.get('start_offset', s.get('start')), reverse=True)
    chars = list(raw_text)

    for span in sorted_spans:
        start = span.get('start_offset', span.get('start'))
        end = span.get('end_offset', span.get('end'))
        phi_type = span.get('phi_type') or span.get('label') or "REDACTED"

        # --- NEW LOGIC: Check if the PHI type should be redacted ---
        if entities_to_redact_set and phi_type.upper() not in entities_to_redact_set:
            logger.debug(f"Skipping redaction for {phi_type} at [{start}:{end}] as it's not in the redaction list.")
            continue  # Skip this span if its type is not in the list to redact

        placeholder = f"[REDACTED_{phi_type.upper()}]"
        logger.debug(f"Redacting span {phi_type} at [{start}:{end}] with placeholder '{placeholder}'")

        # Apply redaction
        chars[start:end] = list(placeholder)

    return ''.join(chars)


def main():
    detect_config_path = '../phi_detection-gaveerror-testforflask/configs/detection_config.yaml'
    raw_notes_path = '../output/generated_notes/all_synthetic_notes_reduced_100.json'
    redacted_output_dir = '../output/temp_redacted'
    os.makedirs(redacted_output_dir, exist_ok=True)

    logger.info('Loading detection config...')
    config = load_config(detect_config_path)

    # --- NEW: Get the list of entities to redact from config ---
    # Default to an empty list if not specified, which would mean no selective redaction
    entities_to_redact_config = config.get('redaction_settings', {}).get('entities_to_redact', [])
    if not entities_to_redact_config:
        logger.warning("No 'entities_to_redact' list found in config. Redacting all detected PHI by default.")
        # If the list is empty, it implies "redact nothing selectively", so we need to
        # make sure the redact_phi_in_text function understands this or handle it here.
        # Current redact_phi_in_text logic means if set is empty, nothing is redacted.
        # If user wants to redact ALL when list is empty/missing, change this logic.
        # For now, it will redact NOTHING if this list is empty.

        
    # Ensure all labels in the config list are uppercase for consistent matching
    entities_to_redact_list = [label.upper() for label in entities_to_redact_config]

    logger.info('Building detectors...')
    regex_patterns = config.get('regex_patterns') or build_default_patterns()
    regex_detector = RegexDetector(regex_patterns)
    dictionary_detector = DictionaryDetector(config.get('dictionary_paths', {}))
    ner_model_path = config.get('ner_model_path')
    ner_detector = NerModel(ner_model_path) if ner_model_path else None

    # Get confidence thresholds from config, defaulting to general profile values
    confidence_thresholds = config.get('detection_tuning', {
        "regex_confidence_threshold": 1.0,
        "dictionary_confidence_threshold": 0.8,
        "ner_confidence_threshold": 0.6
    })
    # Remap keys for detect_phi function
    confidence_thresholds_mapped = {
        "regex": confidence_thresholds.get('regex_confidence_threshold', 1.0),
        "dictionary": confidence_thresholds.get('dictionary_confidence_threshold', 0.8),
        "ner_model": confidence_thresholds.get('ner_confidence_threshold', 0.6)
    }

    # Get merge priority from config
    merge_priority = config.get('merge_priority', ["regex", "ner_model", "dictionary"])

    logger.info(f'Loading notes from {raw_notes_path}...')
    with open(raw_notes_path, 'r') as f:
        notes = json.load(f)

    for note in notes:
        pid = note.get('patient_id', 'unknown')
        text = note['raw_text']

        logger.info(f'Detecting PHI in note {pid}...')
        # Pass the mapped confidence thresholds to detect_phi
        spans = detect_phi(text, regex_detector, dictionary_detector, ner_detector, confidence_thresholds_mapped,
                           merge_priority)

        # Apply phone/date overlap filter (if this should happen AFTER merging)
        # Ensure 'spans' variable holds the output of detect_phi (merged spans)
        filtered_spans = filter_phone_date_overlaps(spans)

        logger.info(f'Detected {len(filtered_spans)} PHI spans:')
        for sp in filtered_spans:
            start = sp.get('start_offset', sp.get('start'))
            end = sp.get('end_offset', sp.get('end'))
            label = sp.get('phi_type') or sp.get('label') or 'UNKNOWN'
            snippet = text[start:end]
            logger.info(f" - {label} [{start}:{end}]: '{snippet}'")

        # --- MODIFIED: Pass the new list to redact_phi_in_text ---
        redacted_text = redact_phi_in_text(text, filtered_spans, entities_to_redact_list)

        out_path = os.path.join(redacted_output_dir, f"{pid}_redacted.txt")
        with open(out_path, 'w', encoding='utf-8') as out_file:
            out_file.write(redacted_text)

        logger.info(f'Redacted note saved to: {out_path}\n')


if __name__ == "__main__":
    main()
