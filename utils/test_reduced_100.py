import json
import os


def strip_metadata(input_json_path, output_json_path, max_records=3):
    with open(input_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    reduced_data = []
    for note in data[:max_records]:  # Limit to max_records
        # stripped_note = {
        #     "patient_id": note.get("patient_id", ""),
        #     "note_type": note.get("note_type", ""),
        #     "raw_text": note.get("raw_text", "")
        # }
        reduced_data.append(note)

    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(reduced_data, f, indent=2, ensure_ascii=False)

    print(f"Processed {len(reduced_data)} notes. Output saved to {output_json_path}")


if __name__ == "__main__":
    input_path = "../output/generated_notes/all_synthetic_notes.json"  # Update path as needed
    output_path = "../output/generated_notes/all_synthetic_notes_reduced_3.json"  # Output file

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    strip_metadata(input_path, output_path)
