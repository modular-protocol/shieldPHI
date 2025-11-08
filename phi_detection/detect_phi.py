# phi_detection/detect_phi.py

import logging
from typing import List, Dict, Any
import yaml  # Assuming yaml is used for config
import os  # Assuming os is used for file checks

# Import detector components
from phi_detection.regex_detector import RegexDetector, build_default_patterns
from phi_detection.dictionary_detector import DictionaryDetector
from phi_detection.ner_model import NerModel
from phi_detection.merge_detections import merge_detections
from phi_detection.utils import merge_adjacent_spans, align_spans_to_tokens  # Assuming merge_adjacent_spans is also here
from utils.filter_phone_date_overlaps import filter_phone_date_overlaps  # Assuming this utility exists

logger = logging.getLogger(__name__)


def preprocess_text(text):
    return ' '.join(text.split())


def load_config_for_detect_phi(config_path):  # Helper if needed to load config here
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


# Re-using the log_detector_output utility from detect_and_redact.py
def log_detector_output(detector_name, spans, raw_text):
    logger.info(f"[{detector_name}] Detected {len(spans)} spans:")
    for idx, span in enumerate(spans[:10]):  # limit to first 10 for clarity
        start = span.get('start', span.get('start_offset'))
        end = span.get('end', span.get('end_offset'))
        label = span.get('label', span.get('phi_type', 'UNKNOWN')).upper()
        snippet = raw_text[start:end]
        logger.info(f"  {idx + 1}. {label} [{start}:{end}]: '{snippet}'")


class PHIDetectorPipeline:
    def __init__(self, config: Dict):
        self.config = config

        self.confidence_thresholds = config.get('confidence_thresholds',
                                                {"regex": 1.0, "dictionary": 0.8, "ner_model": 0.6})
        self.merge_priority = config.get('merge_priority', ["regex", "ner_model", "dictionary"])  # Default order

        logger.info("[PHIDetectorPipeline] Initializing Detector Pipeline.")  # LOG A

        # Initialize Regex Detector
        regex_patterns = config.get('regex_patterns') or build_default_patterns()
        self.regex_detector = RegexDetector(regex_patterns)
        logger.debug(f"[PHIDetectorPipeline] Regex Detector initialized with {len(regex_patterns)} patterns.")  # LOG B

        # Initialize Dictionary Detector
        dictionary_paths = config.get('dictionary_paths', {})
        self.dict_detector = DictionaryDetector(dictionary_paths)
        logger.debug(
            f"[PHIDetectorPipeline] Dictionary Detector initialized with {len(dictionary_paths)} paths.")  # LOG C

        # Initialize NER Model
        ner_model_path = config.get('ner_model_path')
        self.ner_detector = NerModel(ner_model_path) if ner_model_path else None
        if self.ner_detector:
            logger.debug(f"[PHIDetectorPipeline] NER Model initialized from {ner_model_path}.")  # LOG D
        else:
            logger.warning("[PHIDetectorPipeline] NER Model not initialized (path not provided or failed).")  # LOG E

        logger.info("[PHIDetectorPipeline] Detector pipeline components loaded.")  # LOG F

    def detect(self, text: str) -> List[Dict]:
        """
        Runs the full PHI detection pipeline: Regex, Dictionary, NER (if active),
        merging, and final filtering.
        """
        logger.debug(f"[PHIDetectorPipeline.detect] Starting detection for text length {len(text)}.")  # LOG G

        # 1. Regex Detection
        regex_spans = self.regex_detector.detect(text)
        log_detector_output("Regex detector", regex_spans, text)
        regex_spans = [d for d in regex_spans if d.get("confidence", 0) >= self.confidence_thresholds.get("regex", 1.0)]
        logger.debug(f"[PHIDetectorPipeline.detect] Regex spans after confidence filter: {len(regex_spans)}")  # LOG H

        # Preprocess text for dictionary and NER consistently
        text_prep = preprocess_text(text)
        logger.debug(f"[PHIDetectorPipeline.detect] Preprocessed text length for Dict/NER: {len(text_prep)}")  # LOG I

        # 2. Dictionary Detection
        dict_spans = self.dict_detector.detect(text_prep)
        log_detector_output("Dictionary detector", dict_spans, text_prep)
        dict_spans = [d for d in dict_spans if
                      d.get("confidence", 0) >= self.confidence_thresholds.get("dictionary", 0.8)]
        logger.debug(
            f"[PHIDetectorPipeline.detect] Dictionary spans after confidence filter: {len(dict_spans)}")  # LOG J

        # 3. NER Detection
        ner_spans = []
        if self.ner_detector:
            ner_spans = self.ner_detector.predict(text_prep)
            log_detector_output("NER detector", ner_spans, text_prep)
            ner_spans = [d for d in ner_spans if
                         d.get("confidence", 0) >= self.confidence_thresholds.get("ner_model", 0.6)]
            logger.debug(f"[PHIDetectorPipeline.detect] NER spans after confidence filter: {len(ner_spans)}")  # LOG K
        else:
            logger.debug("[PHIDetectorPipeline.detect] NER detector is not active.")  # LOG L

        # 4. Combine all spans
        all_spans = regex_spans + dict_spans + ner_spans
        logger.debug(f"[PHIDetectorPipeline.detect] Total spans before merging: {len(all_spans)}")  # LOG M

        # 5. Merge Overlapping Spans by Priority
        source_priority_map = {src: len(self.merge_priority) - i for i, src in enumerate(self.merge_priority)}
        logger.debug(f"[PHIDetectorPipeline.detect] Merge priority map: {source_priority_map}")  # LOG N

        merged_spans = merge_detections(all_spans, self.confidence_thresholds, source_priority_map)
        logger.debug(
            f"[PHIDetectorPipeline.detect] Spans after merge_detections (overlap resolution): {len(merged_spans)}")  # LOG O

        # 6. Apply final filtering (e.g., phone/date overlaps, adjacent merges)
        # As per original detect_and_redact.py, these were applied *after* detect_phi call.
        # So, PHIDetectorPipeline should return just `merged_spans`.
        # `run_evaluation.py` will call filter_phone_date_overlaps and merge_adjacent_spans.

        # Adding a call to merge_adjacent_spans here to provide a more cohesive output
        # for `current_detected_spans` in run_evaluation.py, as discussed previously.
        final_spans_after_adjacency = merge_adjacent_spans(merged_spans,
                                                           max_gap=3)  # max_gap=1 is common for tokens/punctuation
        logger.debug(
            f"[PHIDetectorPipeline.detect] Spans after merge_adjacent_spans: {len(final_spans_after_adjacency)}")  # LOG P

        logger.info(
            f"[PHIDetectorPipeline.detect] Final detected spans returned: {len(final_spans_after_adjacency)}")  # LOG Q
        return final_spans_after_adjacency
