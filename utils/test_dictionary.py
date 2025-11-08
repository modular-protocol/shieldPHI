import os
from phi_detection.dictionary_detector import DictionaryDetector
import pandas as pd

from phi_detection.merge_detections import merge_detections
from phi_detection.utils import contextual_filter, print_span_summary, merge_adjacent_spans


def test_dictionary_loader():
    dictionary_config = {
        'PATIENT_NAME': [
            {'file': '../data/dictionaries/names.csv', 'field': 'Name'},
            # {'file': '../data/dictionaries/forenames.csv', 'field': 'forename'},
        ],
        'FACILITY': [
            {'file': '../data/dictionaries/hospitals.csv', 'field': 'FacilityName'},
            # {'file': '../data/dictionaries/hospitals.csv', 'field': 'FacilityCity'}
        ],
    }

    detector = DictionaryDetector(dictionary_config, enable_fuzzy=True, fuzzy_threshold=85)

    print("Loaded dictionary keys:", list(detector.dictionaries.keys()))
    print("PATIENT_NAME Samples:", detector.dictionaries.get('PATIENT_NAME', [])[:10])

    sample_text = "Patient Alice Smith visited Greenmount General Hospital yesterday with Dr. Findlay."

    initial_results = detector.detect(sample_text)

    print(f"\nDetected {len(initial_results)} spans BEFORE contextual filtering:")
    for d in initial_results:
        print(f"  {d}")

    # Use utils.contextual_filter here
    filtered_results = contextual_filter(sample_text, initial_results, window=75)

    print(f"\nDetected {len(filtered_results)} spans AFTER contextual filtering:")

    print(f"filtered result {filtered_results}")
    # Use merge_detections on filtered results
    merged_results = merge_detections(filtered_results)

    print(f"merged results {merged_results}")

    final_spans = merge_adjacent_spans(merged_results, max_gap=2)
    print(f" final spans {final_spans}")

    print(f"Counts by PHI type after final merging and filtering:")
    from collections import Counter
    count_by_label = Counter([span['label'] for span in merged_results])
    for label, count in count_by_label.items():
        print(f"  {label}: {count}")

    print("Sample spans:")
    for span in final_spans:
        snippet = sample_text[span['start']:span['end']]
        print(f" - {span['label']} [{span['start']}:{span['end']}]: '{snippet}'")


if __name__ == "__main__":
    test_dictionary_loader()

