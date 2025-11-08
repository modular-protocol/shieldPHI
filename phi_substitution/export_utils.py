import json


def export_substitution_results(file_path, original_text, substituted_text, replacements, metadata):
    output = {
        'original_text': original_text,
        'substituted_text': substituted_text,
        'replacements': replacements,  # {original_value: substituted_value}
        'metadata': metadata
    }
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
