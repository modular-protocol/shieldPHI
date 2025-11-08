from intervaltree import IntervalTree
from typing import List, Dict
import logging  # Import logging

logger = logging.getLogger(__name__)

# These priorities should align with your overall strategy. Higher number means higher priority.
LABEL_PRIORITY = {
    'PATIENT_NAME': 3,
    'PROVIDER': 2,
    'FACILITY': 1,
    'PHONE': 7,  # Often highly specific, may be higher priority
    'ADDRESS': 4,
    'ZIP_CODE': 7,
    'SSN': 7,  # Very specific, often highest priority
    'DATE': 7,  # General DATE
    'DATE_ISO': 7,  # Specific ISO Date
    'DATE_US': 7,  # Specific US Date
    'AGE': 3,
    'GEOGRAPHIC_LOCATION': 1,  # More general, potentially lower priority than specific addresses
    'MEDICATION': 2,
    'DIAGNOSIS': 2,
    'LICENSE': 4,  # General LICENSE
    'DRIVERS_LICENSE': 7,  # Specific Driver's License (higher than general LICENSE)
    'PASSPORT_NUMBER': 7,  # Specific Passport (higher than general IDENTIFIER)
    'IDENTIFIER': 3,  # General Identifier
    'MRN': 4,  # Medical Record Number (high priority)
    # Add other labels as needed
}


def merge_detections(detections: List[Dict], confidence_thresholds: Dict[str, float] = None,
                     source_priority_map: Dict[str, int] = None) -> List[Dict]:
    """
    Merges a list of detected spans, resolving overlaps based on source and label priority.
    This function focuses purely on overlap resolution; adjacency should be handled externally.

    Args:
        detections: A list of dictionaries, each representing a detected span with keys:
                    'label', 'start', 'end', 'confidence', 'source'.
        confidence_thresholds: Dict mapping source ('regex', 'dictionary', 'ner_model') to confidence threshold.
        source_priority_map: Dict mapping source to an integer priority (higher is better).

    Returns:
        A list of non-overlapping, merged span dictionaries, sorted by start position.
    """
    logger.debug(f"[merge_detections] Starting with {len(detections)} raw detections.")  # LOG A
    confidence_thresholds = confidence_thresholds or {'regex': 1.0, 'dictionary': 0.8, 'ner_model': 0.6}
    source_priority_map = source_priority_map or {'regex': 3, 'dictionary': 2, 'ner_model': 1}
    logger.debug(
        f"[merge_detections] Confidence thresholds: {confidence_thresholds}, Source priority: {source_priority_map}")  # LOG B

    # Step 1: Filter by confidence and attach sorting metadata
    candidate_spans_with_meta = []
    for idx, det in enumerate(detections):
        if det['confidence'] >= confidence_thresholds.get(det.get('source', ''), 0):
            det_copy = det.copy()
            det_copy['_original_idx'] = idx  # Store original index for tracking
            det_copy['_source_priority'] = source_priority_map.get(det.get('source', ''), 0)
            det_copy['_label_priority'] = LABEL_PRIORITY.get(det['label'].upper(),
                                                             0)  # Ensure label is uppercase for lookup
            candidate_spans_with_meta.append(det_copy)
        else:
            logger.debug(
                f"[merge_detections] Filtering out detection below confidence: {det['label']} [{det['start']}:{det['end']}] (conf: {det['confidence']:.2f})")  # LOG C

    logger.debug(f"[merge_detections] Spans after confidence filter: {len(candidate_spans_with_meta)}")  # LOG D

    # Step 2: Sort candidates by priority (highest first), then by start position (earliest first),
    # and then by longest end position (longest span wins tie) for deterministic overlap resolution.
    candidate_spans_with_meta.sort(key=lambda d: (d['_source_priority'], d['_label_priority'], d['start'], -d['end']),
                                   reverse=True)

    # Log top few sorted candidates to see priority order
    for i, det in enumerate(candidate_spans_with_meta[:5]):
        logger.debug(
            f"[merge_detections] Sorted candidate {i + 1}: {det['label']} [{det['start']}:{det['end']}] (SrcP: {det['_source_priority']}, LblP: {det['_label_priority']}, Conf: {det['confidence']:.2f})")  # LOG E

    # Step 3: Iterate through sorted candidates and build a tree of selected non-overlapping spans.
    selected_spans_tree = IntervalTree()
    final_resolved_spans_list = []

    for det in candidate_spans_with_meta:
        overlaps_with_selected = selected_spans_tree[det['start']:det['end']]

        if not overlaps_with_selected:
            # If no existing selected span covers this one, add it to the results
            final_resolved_spans_list.append(det)
            selected_spans_tree[det['start']:det['end']] = True  # Mark this region as covered
            logger.debug(
                f"[merge_detections] Selected span: {det['label']} [{det['start']}:{det['end']}] (SrcP: {det['_source_priority']}, LblP: {det['_label_priority']}, Conf: {det['confidence']:.2f})")  # LOG F
        else:
            # This span overlaps with an already-chosen (and thus higher-priority or earlier) span, so it's discarded.
            overlapping_det_info = [str(iv.begin) + ":" + str(iv.end) for iv in overlaps_with_selected]
            logger.debug(
                f"[merge_detections] Discarding overlapping span: {det['label']} [{det['start']}:{det['end']}] (Overlaps with: {overlapping_det_info})")  # LOG G

    # Step 4: Clean up temporary metadata fields and sort by start position for final output.
    cleaned_results = []
    for d in final_resolved_spans_list:
        clean_d = {k: v for k, v in d.items() if not k.startswith('_')}  # Remove temporary fields
        cleaned_results.append(clean_d)

    cleaned_results.sort(key=lambda x: x['start'])  # Ensure final list is sorted by start

    logger.info(f"[merge_detections] Final resolved non-overlapping spans: {len(cleaned_results)}")  # LOG H
    return cleaned_results
