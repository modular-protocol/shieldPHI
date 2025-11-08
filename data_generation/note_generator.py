import random
import json
import re
from jinja2 import Environment, FileSystemLoader
from data_generation.phi_dictionary import PHIDictionaries  # Assuming this path is correct
from utils.generate_dates import generate_dates_relative  # Assuming this utility exists
from datetime import datetime, timezone, timedelta
from transformers import AutoTokenizer
from typing import List, Dict, Tuple  # Added for type hints
import logging  # Added logging

# Import constants for LABEL_TO_ID, ID_TO_LABEL, LABEL_LIST
from .constants import LABEL_TO_ID, ID_TO_LABEL, LABEL_LIST

logger = logging.getLogger(__name__)  # Initialize logger for this module

# Re-define PHONE_REGEX here for _find_phi_span's use if it's not globally accessible
# It's good practice to ensure all regexes used are defined or imported within the scope.
PHONE_REGEX_LOCAL = re.compile(r"\+?\d[\d\s\-\(\)]{7,}\d") # From your note_generator.py

# Example SNOMED + ICD10 mappings (expand as needed)
SNOMED_MAP = {
        "314529007.0": "Type II diabetes mellitus",
        "224299000.0": "Crohn's disease",
        "73595000.0": "Asthma",
        "65363002.0": "Hypertension",
        "40055000.0": "Migraine",
        "195967001.0": "Pneumonia",
        "254637007.0": "Chronic kidney disease",
        "22298006.0": "Myocardial infarction",
        "56265001.0": "Stroke",
        "73211009.0": "Depressive disorder",
        "72313002.0": "Osteoarthritis",
        "36971009.0": "Urinary tract infection",
        "90860001.0": "Hypothyroidism",
        "233604007.0": "Anemia",
        "11687002.0": "Epilepsy",
        "44054006.0": "Obesity",
        "431855005.0": "COVID-19"
}

ICD10_MAP = {
        "E11": "Type 2 diabetes mellitus",
        "K50": "Crohn's disease",
        "J45": "Asthma",
        "I10": "Essential hypertension",
        "G43": "Migraine",
        "J18.9": "Pneumonia, unspecified organism",
        "N18.9": "Chronic kidney disease, unspecified",
        "I21.9": "Acute myocardial infarction, unspecified",
        "I63.9": "Cerebral infarction, unspecified",
        "F32.9": "Depressive episode, unspecified",
        "M19.90": "Osteoarthritis, unspecified site",
        "N39.0": "Urinary tract infection, site not specified",
        "E03.9": "Hypothyroidism, unspecified",
        "D64.9": "Anemia, unspecified",
        "G40.909": "Epilepsy, unspecified, not intractable",
        "E66.9": "Obesity, unspecified",
        "U07.1": "COVID-19, virus identified"
}

# Map template variables to standardized PHI taxonomy for annotation
PHI_TYPE_MAP = {
        'PATIENT_NAME': 'PATIENT_NAME',
        'PROVIDER': 'PROVIDER',
        'FACILITY': 'FACILITY',
        'RELATIVE': 'RELATIVE',
        'OCCUPATION': 'OCCUPATION',
        'FAMILY_DIAGNOSIS': 'DIAGNOSIS',
        'PRIMARY_CONDITION': 'DIAGNOSIS',
        'SECONDARY_CONDITION': 'DIAGNOSIS',
        'MEDICATION_1': 'MEDICATION',
        'MEDICATION_2': 'MEDICATION',
        'NURSE_NAME': 'PROVIDER',
        'REFERRING_PROVIDER': 'PROVIDER',
        'CONSULTANT_NAME': 'PROVIDER',
        'SURGEON_NAME': 'PROVIDER',
        'CITY': 'GEOGRAPHIC_LOCATION',
        'FACILITY_PHONE': 'PHONE',
        'SSN': 'SSN',
        'BIRTHPLACE': 'GEOGRAPHIC_LOCATION',
        'ADDRESS': 'ADDRESS',
        'ZIP_CODE': 'ZIP_CODE',
        'DRIVERS_LICENSE': 'LICENSE',  # General 'LICENSE', will be more specific below
        'PASSPORT_NUMBER': 'IDENTIFIER',  # General 'IDENTIFIER', will be more specific below
        'FOLLOWUP_PERIOD': 'FOLLOWUP_PERIOD',
        'DISCHARGE_INSTRUCTIONS': 'FOLLOWUP_INSTRUCTION',
        'CLOSING_REMARKS': 'FOLLOWUP_INSTRUCTION',
        'AGE': 'AGE',  # <-- Uncommented
        'EMAIL': 'EMAIL',  # <-- Uncommented
        'FAX': 'FAX',  # <-- Uncommented
        'MEDICAL_RECORD_NUMBER': 'MEDICAL_RECORD_NUMBER',  # <-- Uncommented
        'HEALTH_PLAN_ID': 'HEALTH_PLAN_ID',  # <-- Uncommented
        'ACCOUNT': 'ACCOUNT',  # <-- Uncommented
        'DEVICE': 'DEVICE',  # <-- Uncommented
        'WEB_URL': 'WEB_URL',  # <-- Uncommented
        'IP_ADDRESS': 'IP_ADDRESS',  # <-- Uncommented
        'BIO_ID': 'BIO_ID',  # <-- Uncommented
        'VEHICLE_ID': 'VEHICLE_ID',  # <-- Uncommented

        # --- SPECIFIC DATE MAPPINGS (for exact labels matching regex detector) ---
        'CONSULTATION_DATE': 'DATE_ISO',  # Assuming ISO format in template
        'DATE_OF_ADMISSION': 'DATE_ISO',  # Assuming ISO format in template
        'DISCHARGE_DATE': 'DATE_ISO',  # Assuming ISO format in template
        'SURGERY_DATE': 'DATE_ISO',  # Assuming ISO format in template
        'DATE_OF_BIRTH': 'DATE_ISO',  # Assuming ISO format in template
        'FOLLOWUP_DATE': 'DATE_ISO',
        'REFERRAL_DATE': 'DATE_ISO',
        'NOTE_DATE': 'DATE_ISO',

        # --- Specific ID Mappings (for exact labels matching regex detector) ---
        # These often override general 'LICENSE' or 'IDENTIFIER' if more specific types are used
        'DRIVERS_LICENSE': 'DRIVERS_LICENSE',  # Re-map to itself if specific label is desired
        'PASSPORT_NUMBER': 'PASSPORT_NUMBER',  # Re-map to itself if specific label is desired
}

# Keys to exclude from annotation as PHI spans (internal template variables)
EXCLUDE_PHI_KEYS = {
        'ADDITIONAL_NOTES', 'TEXT', 'normalized_followup_period', 'PRIMARY_CONDITION_CODE',
        'SECONDARY_CONDITION_CODE', 'LAB_RESULT', 'CHIEF_COMPLAINT', 'PAST_MEDICAL_HISTORY',
        'PHYSICAL_EXAM_FINDINGS', 'TREATMENT_PLAN', 'CONSULTATION_SUMMARY', 'RECOMMENDATIONS',
        'FACILITY_SOURCE', 'ADDRESS_SOURCE'
}

# Regex pattern to validate and fix phone spans (used by _regex_phone_fixup)
PHONE_REGEX = re.compile(r"\+?\d[\d\s\-\(\)]{7,}\d")


class SyntheticNoteGenerator:
        def __init__(self, template_dir, phi_dicts: PHIDictionaries):
                self.env = Environment(loader=FileSystemLoader(template_dir))
                self.phi_dicts = phi_dicts
                self.tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT", use_fast=True)
                self.phi_dicts.tokenizer = self.tokenizer

                self.templates = [
                        'admission_note_template_v1.txt', 'progress_note_template.txt',
                        'discharge_summary_template.txt', 'referral_note_template.txt',
                        'history_physical_template.txt', 'consultation_note_template.txt',
                        'operative_report_template.txt'
                ]

                self.closing_variants = [
                        "Patient to follow up as scheduled.", "Further monitoring recommended.",
                        "Patient advised to report any new symptoms immediately.",
                        "No complications observed at this time.", "Continue medications as prescribed."
                ]

                self.followup_map = {'1 week': 'P7D', '2 weeks': 'P14D', '1 month': 'P1M', '3 months': 'P3M'}

        def _sample_phi_values(self, patient_id: str, patient_info: Dict):  # ADDED patient_info as argument
                ids = self.phi_dicts.get_or_generate_ids(patient_id)

                first_name = self.phi_dicts.sample_patient_name()
                last_name = self.phi_dicts.sample_last_name()
                medication_1 = self.phi_dicts.sample_medication()
                medication_2 = self.phi_dicts.sample_medication()
                while medication_1 == medication_2:
                        medication_2 = self.phi_dicts.sample_medication()

                provider = random.choice(['Patel', 'Green', 'Johnson', 'Lee'])
                relative = random.choice(['mother', 'father', 'sister', 'brother'])
                family_diagnosis = random.choice(['diabetes', 'cancer', 'hypertension'])
                nurse_name = random.choice(['Alice Smith', 'Bob Jones', 'Clara White'])
                referring_provider = random.choice(['Adams', 'Clark', 'Evans'])
                consultant_name = random.choice(['Brown', 'Davis', 'Walker'])
                surgeon_name = random.choice(['King', 'Wright', 'Scott'])

                city = ids['BIRTHPLACE']
                facility_phone = ids['PHONE']

                additional_notes = "Patient is stable and responding to treatment."
                discharge_instructions = "Take prescribed medications and schedule follow-up."
                lab_result = "elevated white blood cell count"
                chief_complaint = "persistent headaches"
                past_medical_history = "asthma and eczema"
                occupation = random.choice(['teacher', 'lawyer', 'trader', 'banker'])
                physical_exam_findings = "normal heart sounds, no edema"
                treatment_plan = "continue beta blockers"
                consultation_summary = "Reviewed patient's MRI scans; no abnormalities detected."
                recommendations = "Physical therapy and routine monitoring."
                closing_remarks = random.choice(self.closing_variants)
                followup_period_text = random.choice(list(self.followup_map.keys()))
                surgical_findings_options = [
                        'no abnormalities detected',
                        'significant inflammation observed',
                        'tumor excised successfully',
                        'evidence of mild infection',
                ]
                surgical_outcome_options = [
                        'Patient tolerated procedure well with no complications.',
                        'Postoperative bleeding controlled.',
                        'Recovery complicated by minor infection.',
                        'Discharged in stable condition.'
                ]

                # --- IMPORTANT: Ensure all desired PHI from `ids` and `patient_info` is passed to `phi_values` ---
                # `ids` comes from phi_dictionary, `patient_info` comes from synthea_parser
                return {
                        'PATIENT_NAME': f"{first_name} {last_name}",
                        'PROVIDER': provider,
                        'FACILITY': self.phi_dicts.sample_hospital(),
                        'RELATIVE': relative,
                        'FAMILY_DIAGNOSIS': family_diagnosis,
                        'MEDICATION_1': medication_1,
                        'MEDICATION_2': medication_2,
                        'NURSE_NAME': nurse_name,
                        'REFERRING_PROVIDER': referring_provider,
                        'CONSULTANT_NAME': consultant_name,
                        'SURGEON_NAME': surgeon_name,
                        'CITY': city,
                        'FACILITY_PHONE': facility_phone,
                        'ADDITIONAL_NOTES': additional_notes,
                        'DISCHARGE_INSTRUCTIONS': discharge_instructions,
                        'LAB_RESULT': lab_result,
                        'CHIEF_COMPLAINT': chief_complaint,
                        'PAST_MEDICAL_HISTORY': past_medical_history,
                        'OCCUPATION': occupation,
                        'PHYSICAL_EXAM_FINDINGS': physical_exam_findings,
                        'TREATMENT_PLAN': treatment_plan,
                        'CONSULTATION_SUMMARY': consultation_summary,
                        'RECOMMENDATIONS': recommendations,
                        'FOLLOWUP_PERIOD': followup_period_text,
                        'normalized_followup_period': self.followup_map.get(followup_period_text, None),
                        'SURGICAL_FINDINGS': random.choice(surgical_findings_options),
                        'SURGICAL_OUTCOME': random.choice(surgical_outcome_options),
                        'CLOSING_REMARKS': closing_remarks,
                        'SSN': ids['SSN'],
                        'BIRTHPLACE': ids['BIRTHPLACE'],
                        'ADDRESS': ids['ADDRESS'],
                        'ZIP_CODE': ids['ZIP_CODE'],
                        'DRIVERS_LICENSE': ids['DRIVERS_LICENSE'],  # Now specific DRIVERS_LICENSE in PHI_TYPE_MAP
                        'PASSPORT_NUMBER': ids['PASSPORT_NUMBER'],  # Now specific PASSPORT_NUMBER in PHI_TYPE_MAP
                        'FACILITY_SOURCE': self.phi_dicts.facility_source,
                        'ADDRESS_SOURCE': self.phi_dicts.address_source,
                        'AGE': str(patient_info.get('AGE', '')),  # <-- CHANGED: Get from patient_info and ensure string
                        'EMAIL': ids.get('EMAIL', ''),
                        'FAX': ids.get('FAX', ''),
                        'MEDICAL_RECORD_NUMBER': ids.get('MEDICAL_RECORD_NUMBER', ''),
                        'HEALTH_PLAN_ID': ids.get('HEALTH_PLAN_ID', ''),
                        'ACCOUNT': ids.get('ACCOUNT', ''),
                        'DEVICE': ids.get('DEVICE', ''),
                        'WEB_URL': ids.get('WEB_URL', ''),
                        'IP_ADDRESS': ids.get('IP_ADDRESS', ''),
                        'BIO_ID': ids.get('BIO_ID', ''),
                        'VEHICLE_ID': ids.get('VEHICLE_ID', ''),

                        # --- Primary Dates from Synthea (patient_info) are essential to capture ---
                        # Use specific PHI_TYPE_MAP keys (e.g., DATE_OF_ADMISSION -> DATE_ISO)
                        'ADMISSION_DATE': str(patient_info.get('ADMISSION_DATE', '')) if patient_info.get(
                                'ADMISSION_DATE') else '',  # <-- CHANGED: Get from patient_info
                        'CONSULTATION_DATE': ids.get('CONSULTATION_DATE', ''),
                        # These are from phi_dicts/generated_dates_relative
                        'DISCHARGE_DATE': ids.get('DISCHARGE_DATE', ''),
                        'SURGERY_DATE': ids.get('SURGERY_DATE', ''),
                        'DATE_OF_BIRTH': ids.get('DATE_OF_BIRTH', ''),
                        'FOLLOWUP_DATE': ids.get('FOLLOWUP_DATE', ''),
                        'REFERRAL_DATE': ids.get('REFERRAL_DATE', ''),
                        'NOTE_DATE': ids.get('NOTE_DATE', '')
                }

        # --- UPDATED: _find_phi_span to use phi_type for regex (e.g., for DATE_ISO, AGE) ---
        def _find_phi_span(self, text: str, value: str, start_search: int = 0, phi_type: str = None) -> List[
                Tuple[int, int]]:
                """
                Find ALL occurrences of `value` in `text` after `start_search`.
                Uses regex for specific PHI types like DATE and AGE for robust matching,
                otherwise uses string find.
                Returns a list of (start, end) tuples, or an empty list if none found.
                """
                found_spans = []

                # --- SPECIFIC HANDLING FOR DATE AND AGE TYPES (using regex) ---
                if phi_type and (phi_type.startswith('DATE') or phi_type == 'AGE'):
                        # Define regex patterns for common formats. These should align with your regex_detector.
                        # Ensure these match how dates/ages are generated in templates/ids.
                        patterns_map = {
                                'DATE_ISO': r'\b\d{4}-\d{2}-\d{2}\b',  # e.g., 2023-01-01
                                'DATE_US': r'\b(0?[1-9]|1[0-2])[\/\-](0?[1-9]|[12]\d|3[01])[\/\-](\d{2}|\d{4})\b',
                                # e.g., 01/01/2023 or 01-01-2023
                                'DATE': r'\b\d{4}-\d{2}-\d{2}\b|\b(0?[1-9]|1[0-2])[\/\-](0?[1-9]|[12]\d|3[01])[\/\-](\d{2}|\d{4})\b',
                                # General DATE covers both ISO/US
                                'AGE': r'\b\d{1,3}\b'
                                # Matches 1 to 3 digits as a whole word (e.g., "62", not part of "1620")
                        }
                        # Use the specific pattern if available, or fallback to a general DATE/AGE pattern
                        pattern_str = patterns_map.get(phi_type, None)

                        if pattern_str:  # If a specific regex pattern is defined for this phi_type
                                target_regex = re.compile(pattern_str)

                                search_pos_local = start_search
                                while True:  # Loop to find all occurrences
                                        match = target_regex.search(text, pos=search_pos_local)
                                        if not match:  # No more matches found
                                                break

                                        matched_string = match.group(0)  # Get the exact string matched by the regex
                                        # Crucial: Verify that the regex match is EXACTLY the value we are trying to tag
                                        if matched_string == value:
                                                found_spans.append((match.start(), match.end()))
                                                logger.debug(
                                                        f"[_find_phi_span] Regex matched EXACT value: '{value}' at [{match.start()}:{match.end()}] for type {phi_type}.")
                                        else:
                                                logger.debug(
                                                        f"[_find_phi_span] Regex matched '{matched_string}' but NOT exact value '{value}' for type {phi_type}.")

                                        search_pos_local = match.end()  # Continue searching after this match

                                return found_spans  # Return found spans for date/age

                # --- ORIGINAL STRING FIND LOGIC (for non-DATE, non-AGE types) ---
                # This includes PATIENT_NAME, PROVIDER, FACILITY, SSN, PHONE (as a whole string), etc.
                value_norm = ' '.join(value.split())  # Normalize whitespace in the value to find
                search_pos = start_search

                while True:
                        # text.find() for exact string matches
                        idx = text.find(value_norm, search_pos)
                        if idx == -1:
                                break
                        # Verify the found segment matches the normalized value (for safety)
                        candidate_text = text[idx:idx + len(value_norm)]
                        if candidate_text == value_norm:
                                found_spans.append((idx, idx + len(value_norm)))
                                logger.debug(
                                        f"[_find_phi_span] String find matched EXACT value: '{value_norm}' at [{idx}:{idx + len(value_norm)}].")
                        else:
                                logger.debug(
                                        f"[_find_phi_span] String find matched '{candidate_text}' but NOT exact value '{value_norm}'.")
                        search_pos = idx + 1

                return found_spans

        def remove_consecutive_duplicates(self, text):
                """Remove consecutive duplicate lines in the text."""
                lines = text.split('\n')
                new_lines = []
                prev = None
                for line in lines:
                        if line.strip() != prev:
                                new_lines.append(line)
                        prev = line.strip()
                return '\n'.join(new_lines)

        def merge_adjacent_spans(self, spans, key_field='phi_type'):
                """
                Merge overlapping or adjacent spans of the same PHI type.
                Allows a 1-character gap (e.g., for spaces or single punctuation).
                """
                if not spans:
                        return spans

                merged = []
                spans = sorted(spans, key=lambda x: x['start_offset'])
                current = spans[0].copy()

                for span in spans[1:]:
                        if (span[key_field] == current[key_field] and
                                span['start_offset'] <= current['end_offset'] + 1):
                                current['end_offset'] = max(current['end_offset'], span['end_offset'])
                        else:
                                merged.append(current)
                                current = span.copy()
                merged.append(current)
                return merged

        def _regex_phone_fixup(self, raw_text, phi_spans):
                """Validate and fix PHONE span boundaries with regex."""
                for span in phi_spans:
                        if span['phi_type'] == 'PHONE':
                                snippet = raw_text[span['start_offset']:span['end_offset']]
                                match = PHONE_REGEX_LOCAL.search(snippet)  # Use PHONE_REGEX_LOCAL
                                if match:
                                        start = span['start_offset'] + match.start()
                                        end = start + len(match.group())
                                        span['start_offset'] = start
                                        span['end_offset'] = end
                return phi_spans

        def ensure_diagnosis_variation(self, primary_code, secondary_code, snomed_map):
                if primary_code == secondary_code:
                        alternatives = list(set(snomed_map.keys()) - {primary_code})
                        if alternatives:
                                new_secondary = random.choice(alternatives)
                                return new_secondary, snomed_map[new_secondary]
                return secondary_code, snomed_map.get(secondary_code, "Unknown diagnosis")

        # --- CRITICAL: The create_bio_labels function ---
        def create_bio_labels(self, text, spans):
                # logger.debug("\n--- DEBUG: create_bio_labels IS RUNNING THE NEWEST VERSION ---")

                tokenizer = self.tokenizer
                MAX_SEQ_LENGTH = 512
                encodings = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=MAX_SEQ_LENGTH)
                offset_mapping = encodings.offset_mapping
                word_ids = encodings.word_ids()
                input_ids_tokens = tokenizer.convert_ids_to_tokens(encodings.input_ids)

                labels_ids = [-100] * len(offset_mapping)

                previous_phi_type = None
                previous_word_id = None

                for token_idx in range(len(offset_mapping)):
                        start_char, end_char = offset_mapping[token_idx]
                        current_word_id = word_ids[token_idx]

                        if current_word_id is None:
                                labels_ids[token_idx] = -100
                                previous_phi_type = None
                                previous_word_id = None
                                continue

                        is_first_subword_of_current_word = (current_word_id != previous_word_id)

                        current_token_phi_type = None
                        for span in spans:
                                if max(start_char, span['start_offset']) < min(end_char, span['end_offset']):
                                        current_token_phi_type = span['phi_type']
                                        break

                        if current_token_phi_type:
                                if is_first_subword_of_current_word:
                                        if current_token_phi_type == previous_phi_type:
                                                labels_ids[token_idx] = LABEL_TO_ID.get(f"I-{current_token_phi_type}",
                                                                                        LABEL_TO_ID["O"])
                                        else:
                                                labels_ids[token_idx] = LABEL_TO_ID.get(f"B-{current_token_phi_type}",
                                                                                        LABEL_TO_ID["O"])

                                        previous_phi_type = current_token_phi_type
                                else:
                                        labels_ids[token_idx] = -100
                        else:
                                labels_ids[token_idx] = LABEL_TO_ID["O"]
                                previous_phi_type = None

                        previous_word_id = current_word_id

                return input_ids_tokens, labels_ids

        def generate_note(self, patient_info: Dict) -> Dict:
                patient_id = patient_info.get('patient_id')
                template_name = random.choice(self.templates)
                template = self.env.get_template(template_name)

                # --- UPDATED: Pass patient_info to _sample_phi_values ---
                phi_values = self._sample_phi_values(patient_id, patient_info)

                base_date_str = patient_info.get('ADMISSION_DATE', datetime.now(timezone.utc).isoformat())
                date_fields = generate_dates_relative(base_date_str)

                primary_code = str(patient_info.get('PRIMARY_CONDITION', ''))
                secondary_code = str(patient_info.get('SECONDARY_CONDITION', '')) if patient_info.get(
                        'SECONDARY_CONDITION') else ''

                primary_label = SNOMED_MAP.get(primary_code, "Unknown diagnosis")
                secondary_code_snomed, secondary_label = secondary_code, None
                if secondary_code:
                        secondary_code_snomed, secondary_label = self.ensure_diagnosis_variation(primary_code,
                                                                                                 secondary_code,
                                                                                                 SNOMED_MAP)

                context = {
                        **patient_info, **phi_values, **date_fields,
                        'PRIMARY_CONDITION_CODE': primary_code, 'PRIMARY_CONDITION_LABEL': primary_label,
                        'SECONDARY_CONDITION_CODE': secondary_code_snomed, 'SECONDARY_CONDITION_LABEL': secondary_label,
                }

                # Add generated date values (from date_fields) to phi_values if they are meant to be tagged as PHI
                for date_key, date_val in date_fields.items():
                        if date_key in PHI_TYPE_MAP and PHI_TYPE_MAP[date_key].startswith('DATE') and date_val:
                                phi_values[date_key] = date_val

                # --- NEW DEBUG LOGS FOR DATE/AGE IN GENERATE_NOTE ---
                logger.debug(f"[generate_note] DEBUGGING DATES: date_fields: {date_fields}")
                logger.debug(
                        f"[generate_note] DEBUGGING DATES: phi_values['ADMISSION_DATE'] after _sample_phi_values and date_fields addition: '{phi_values.get('ADMISSION_DATE')}'")
                logger.debug(f"[generate_note] DEBUGGING AGE: phi_values['AGE']: '{phi_values.get('AGE')}'")

                raw_text = template.render(**context)
                raw_text = self.remove_consecutive_duplicates(raw_text)

                logger.debug(
                        f"[generate_note] Raw text for date debug slice: '{raw_text[raw_text.find(str(patient_info.get('ADMISSION_DATE', ''))) - 10:raw_text.find(str(patient_info.get('ADMISSION_DATE', ''))) + 20].replace('\n', '\\n')}'")  # Dynamic slice

                phi_spans_raw = []
                logger.debug(
                        f"[generate_note] Starting phi_spans_raw collection loop with {len(phi_values)} items in phi_values.")
                for key, val in phi_values.items():
                        if key in EXCLUDE_PHI_KEYS:
                                continue
                        if not val or (isinstance(val, str) and not val.strip()):
                                continue

                        values_to_find = [val] if not isinstance(val, list) else val
                        for item in values_to_find:
                                if not isinstance(item, str) or not item.strip(): continue

                                # Call the updated _find_phi_span, passing phi_type
                                item_phi_type = PHI_TYPE_MAP.get(key, key).upper()
                                logger.debug(
                                        f"[generate_note] Attempting _find_phi_span for key '{key}', value '{item}', type '{item_phi_type}'.")
                                found_spans_for_item = self._find_phi_span(raw_text, item, phi_type=item_phi_type)
                                if found_spans_for_item:
                                        for start, end in found_spans_for_item:
                                                phi_spans_raw.append({
                                                        'start_offset': start,
                                                        'end_offset': end,
                                                        'phi_type': item_phi_type
                                                })
                                                logger.debug(
                                                        f"[generate_note] Found span for '{item}': [{start}:{end}] (Type: {item_phi_type}). Current phi_spans_raw count: {len(phi_spans_raw)}")
                                else:
                                        logger.debug(
                                                f"[generate_note] NOT FOUND: Expected to find '{item}' (Type: {item_phi_type}) in raw text.")

                phi_spans = self._regex_phone_fixup(raw_text, phi_spans_raw)
                phi_spans = self.merge_adjacent_spans(phi_spans, key_field='phi_type')

                logger.debug(f"[generate_note] Final phi_spans count after merging/fixup: {len(phi_spans)}")

                qid_tuple = [
                        context.get('CITY', 'unknown'),
                        str(context.get('AGE', 'NA')),
                        context.get('PRIMARY_CONDITION_CODE', 'NA')
                ]

                metadata = {
                        'template_name': template_name.replace('.txt', ''),
                        'template_id': template_name.replace('.txt', ''),
                        'qid_tuple': qid_tuple, 'adversarial_risk': 'qid-medium',
                        'dataset_followup_iso': context.get('normalized_followup_period', None),
                        'facility_source': context.get('FACILITY_SOURCE', 'default_dataset'),
                        'address_source': context.get('ADDRESS_SOURCE', 'default_dataset'),
                        'diagnosis_text': [
                                context.get('PRIMARY_CONDITION_LABEL', ''),
                                context.get('SECONDARY_CONDITION_LABEL', '') if context.get(
                                        'SECONDARY_CONDITION_LABEL') else None
                        ]
                }

                tokens, bio_labels = self.create_bio_labels(raw_text, phi_spans)

                bio_labels = [(LABEL_TO_ID.get(lbl, LABEL_TO_ID["O"]) if isinstance(lbl, str) else lbl) for lbl in
                              bio_labels]

                # return {
                #         "patient_id": patient_id,
                #         "note_type": template_name.replace('.txt', ''),
                #         "raw_text": raw_text,
                #         "phi_spans": phi_spans,
                #         "metadata": metadata,
                #         "tokens": tokens,
                #         "bio_labels": bio_labels
                # }

                return raw_text, phi_spans, metadata, tokens, bio_labels



