import json
import os


def strip_metadata(input_json_path, output_json_path, max_records=100):
    with open(input_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    stripped_data = []
    for note in data[:max_records]:  # Limit to max_records
        stripped_note = {
            "patient_id": note.get("patient_id", ""),
            "note_type": note.get("note_type", ""),
            "raw_text": note.get("raw_text", "")
        }
        stripped_data.append(stripped_note)

    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(stripped_data, f, indent=2, ensure_ascii=False)

    print(f"Processed {len(stripped_data)} notes. Output saved to {output_json_path}")


if __name__ == "__main__":
    input_path = "../output/generated_notes/all_synthetic_notes.json"  # Update path as needed
    output_path = "../output/generated_notes/all_synthetic_notes_stripped_100.json"  # Output file

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    strip_metadata(input_path, output_path)
