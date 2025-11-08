from collections import defaultdict
from collections import Counter


def contextual_filter(text, detections, window=75):
    triggers = [
        'patient', 'mr', 'mrs', 'ms', 'dr', 'doctor',
        'hospital', 'clinic', 'center', 'memorial', 'health',
        'nurse', 'physician', 'facility' 'surgeon', 'consultant', 'attending'
    ]
    lowered = text.lower()
    filtered = []

    for det in detections:
        start = det['start']
        begin = max(0, start - window)
        end = min(len(text), start + window)
        context = lowered[begin:end]

        # Debug print for removed spans
        if not any(t in context for t in triggers):
            if det['label'] == "PATIENT_NAME" and text[start:det['end']].lower() == "findlay":
                print(f"Removing span 'Findlay' because context is: '{context}'")

        if any(t in context for t in triggers):
            filtered.append(det)
        else:
            print(f"Filtered out span '{text[det['start']:det['end']]}' - context: '{context}'")
    return filtered



def merge_adjacent_spans(spans, max_gap=3):
    if not spans:
        return []
    spans = sorted(spans, key=lambda s: s['start'])
    merged = []
    current = spans[0]

    for s in spans[1:]:
        if s['label'] == current['label'] and s['start'] - current['end'] <= max_gap:
            current['end'] = s['end']
        else:
            merged.append(current)
            current = s
    merged.append(current)
    return merged


def print_span_summary(text, spans):
    count_by_label = Counter([span['label'] for span in spans])
    print("Counts by PHI type after final merging and filtering:")
    for label, cnt in count_by_label.items():
        print(f"  {label}: {cnt}")

    print("\nSample spans:")
    for span in spans[:10]:
        snippet = text[span['start']:span['end']]
        print(f" - {span['label']} [{span['start']}:{span['end']}]: '{snippet}'")


def align_spans_to_tokens(detected_spans, text, tokenizer):
    encodings = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=512)
    offsets = encodings.offset_mapping
    aligned_spans = []
    for span in detected_spans:
        if span["start"] >= span["end"]:
            continue
        covered_token_ids = [i for i, (s, e) in enumerate(offsets)
                             if s is not None and e is not None and not (e <= span["start"] or s >= span["end"])]
        if not covered_token_ids:
            continue
        new_start = offsets[covered_token_ids[0]][0]
        new_end = offsets[covered_token_ids[-1]][1]
        if new_end > new_start:
            aligned_spans.append({**span, "start": new_start, "end": new_end})
    return aligned_spans


def print_spans(text, spans, name):
    print(f"\n{name} spans:")
    for s in spans:
        # Handle both GT and DET formats
        label = s.get('label', s.get('phi_type', '???'))
        start = s.get('start', s.get('start_offset', None))
        end = s.get('end', s.get('end_offset', None))
        text_snippet = text[start:end] if (start is not None and end is not None) else '[Invalid span]'
        print(f"{label}: [{start}-{end}]: '{text_snippet}'")
