def normalize_spans(spans):
    for span in spans:
        if 'label' in span and 'phi_type' not in span:
            span['phi_type'] = span['label']
        if 'start' in span and 'start_offset' not in span:
            span['start_offset'] = span['start']
        if 'end' in span and 'end_offset' not in span:
            span['end_offset'] = span['end']
    return spans
