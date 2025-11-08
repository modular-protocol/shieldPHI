import os
import json
import random
import logging
from data_generation.synthea_parser import load_synthea_data, get_patient_data
from data_generation.phi_dictionary import PHIDictionaries
from data_generation.note_generator import SyntheticNoteGenerator


# logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    # Filepaths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, '..', 'data', 'synthea')
    dict_dir = os.path.join(base_dir, '..', 'data', 'dictionaries')
    template_dir = os.path.join(base_dir, '..', 'templates')
    output_dir = os.path.join(base_dir, '..', 'output', 'generated_notes')

    os.makedirs(output_dir, exist_ok=True)

    # Load surrogate data dictionaries
    phi_dicts = PHIDictionaries(
        ssa_first_csv=os.path.join(dict_dir, 'forenames.csv'),
        ssa_last_csv=os.path.join(dict_dir, 'surnames.csv'),
        hospitals_csv=os.path.join(dict_dir, 'hospitals.csv'),
        meds_csv=os.path.join(dict_dir, 'medications.csv'),
    )

    # Load Synthea data
    patients_csv = os.path.join(data_dir, 'patients.csv')
    encounters_csv = os.path.join(data_dir, 'encounters.csv')
    conditions_csv = os.path.join(data_dir, 'conditions.csv')

    patients_df, encounters_df, conditions_df = load_synthea_data(patients_csv, encounters_csv, conditions_csv)

    generator = SyntheticNoteGenerator(template_dir, phi_dicts)

    all_notes = []

    num_rotations = 5  # Generate 5x the dataset

    patient_ids = patients_df['ID'].tolist()[:40]

    for rotation in range(num_rotations):
        print(f"Starting generation rotation {rotation + 1} / {num_rotations}")
        for pid in patient_ids:
            patient_info = get_patient_data(pid, patients_df, encounters_df, conditions_df)
            # Optional: add rotation seed to diversify PHI or templates if desired
            # e.g., patient_info['rotation'] = rotation

            raw_text, phi_spans, metadata, tokens, bio_labels = generator.generate_note(patient_info)

            note_id = f"{pid}_rot{rotation + 1}"

            note_json = {
                'patient_id': pid,
                'note_type': metadata['template_id'],
                'raw_text': raw_text,
                'phi_spans': phi_spans,
                'metadata': metadata,
                'tokens': tokens,
                'bio_labels': bio_labels,
            }

            all_notes.append(note_json)

            out_file = os.path.join(output_dir, f'note_{note_id}.json')
            with open(out_file, 'w', encoding='utf-8') as f:
                json.dump(note_json, f, indent=2, ensure_ascii=False)

    batch_fp = os.path.join(output_dir, 'all_synthetic_notes.json')
    with open(batch_fp, 'w', encoding='utf-8') as f:
        json.dump(all_notes, f, indent=2, ensure_ascii=False)

    print(f"Generated total {len(all_notes)} notes with BIO annotations. Output directory: {output_dir}")


if __name__ == '__main__':
    main()
