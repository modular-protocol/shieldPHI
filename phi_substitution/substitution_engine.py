import hashlib
import random
import logging
from datetime import datetime, timedelta
from typing import List, Dict  # Added for type hints

from phi_substitution.faker_generator import FakerGenerator  # Assuming this exists

logger = logging.getLogger(__name__)

DATE_ISO_FMT = "%Y-%m-%d"
DATE_US_FMT_1 = "%m/%d/%Y"
DATE_US_FMT_2 = "%m-%d-%Y"


class SubstitutionEngine:
    def __init__(self, substitution_config_loader, surrogate_pool):
        self.config_loader = substitution_config_loader
        self.pools = surrogate_pool
        self.faker_gen = FakerGenerator()

        self.ref_cache = {}
        self.patient_date_shift_cache = {}  # Used for date consistency per patient

        # Define a mapping for diagnosis generalization
        # This is a sample mapping; YOU WILL NEED TO EXPAND AND REFINE THIS
        self.diagnosis_generalization_map = {
            # Specific diagnoses -> General categories
            "type ii diabetes mellitus": "metabolic disorder",
            "diabetes": "metabolic disorder",
            "hypertension": "cardiovascular disease",
            "myocardial infarction": "cardiovascular disease",
            "stroke": "cardiovascular disease",
            "asthma": "respiratory disease",
            "pneumonia": "respiratory disease",
            "crohn's disease": "gastrointestinal disorder",
            "urinary tract infection": "infectious disease",
            "hypothyroidism": "endocrine disorder",
            "anemia": "hematologic disorder",
            "epilepsy": "neurological disorder",
            "migraine": "neurological disorder",
            "obesity": "metabolic disorder",
            "cancer": "oncological disease",
            "depressive disorder": "mental health disorder",
            "osteoarthritis": "musculoskeletal disorder",
            "covid-19": "infectious disease",
            # Add more mappings as per your SNOMED_MAP/ICD10_MAP and desired generalization
            # Keys should be normalized (lowercase) for consistent lookup
            "unknown diagnosis": "unspecified medical condition"  # Handle generic diagnosis from templates
        }

    def hash_value(self, value: str, salt: str = '') -> str:
        key = value + salt
        hashed = hashlib.sha256(key.encode('utf-8')).hexdigest()[:10]
        logger.debug(f"Hashed value of '{value}' with salt '{salt}': '{hashed}'")
        return hashed

    def _parse_date(self, date_str: str) -> datetime:
        """Robustly parses common date string formats."""
        fmts = [DATE_ISO_FMT, DATE_US_FMT_1, DATE_US_FMT_2, "%Y/%m/%d"]
        for fmt in fmts:
            try:
                return datetime.strptime(date_str, fmt)
            except ValueError:
                continue
        raise ValueError(f"Could not parse date string: {date_str} with known formats.")

    def shift_date_value(self, date_str: str, patient_id: str, note_id: str, strategy_cfg: Dict) -> str:
        """
        Shifts a date string by a consistent offset for a given patient_id.
        If preserve_temporal_order is true, all dates for a patient shift by the same amount.
        """
        try:
            orig_date = self._parse_date(date_str)
        except ValueError as e:
            logger.warning(f"Failed to parse date string '{date_str}' for shifting: {e}. Returning original.")
            return date_str

        if strategy_cfg.get("preserve_temporal_order", False) and patient_id:
            cache_key = patient_id  # Use patient_id for patient-level consistency
            if cache_key not in self.patient_date_shift_cache:
                max_shift_days = strategy_cfg.get("range_days", 90)
                offset = random.randint(-max_shift_days, max_shift_days)
                self.patient_date_shift_cache[cache_key] = offset
                logger.debug(f"Set new patient-level date shift offset {offset} for patient {patient_id}")
            else:
                offset = self.patient_date_shift_cache[cache_key]
                logger.debug(f"Using cached patient-level date shift offset {offset} for patient {patient_id}")
        else:
            max_shift_days = strategy_cfg.get("range_days", 90)
            offset = random.randint(-max_shift_days, max_shift_days)
            logger.debug(f"Generated new random date shift offset {offset} for single date '{date_str}'")

        shifted_date = orig_date + timedelta(days=offset)
        shifted_str = shifted_date.strftime(DATE_ISO_FMT)  # Always output in a consistent format
        logger.debug(f"Shifted date '{date_str}' by {offset} days to '{shifted_str}' for patient {patient_id}")
        return shifted_str

    def shift_age_value(self, age_str: str, patient_id: str, strategy_cfg: Dict) -> str:
        """
        Perturbs an age value by shifting it within a specified range.
        If 'preserve_patient_consistency' is true in strategy_cfg, age shift will be consistent per patient.
        """
        try:
            original_age = int(age_str)
        except ValueError:
            logger.warning(f"Failed to parse age string '{age_str}' as integer. Returning original.")
            return age_str

        # Consistent age shifting per patient (can use patient_date_shift_cache if linked, or a separate cache)
        # For simplicity and distinctness, let's keep it per-instance for now unless specified.
        # If consistency is desired for AGE, need a patient_age_shift_cache similar to dates.
        # For this implementation, age shift is random per instance as per config `range_years`.

        offset_years = random.randint(-strategy_cfg.get("range_years", 5), strategy_cfg.get("range_years", 5))
        shifted_age = max(0, original_age + offset_years)  # Age cannot be negative
        logger.debug(
            f"Shifted age '{original_age}' by {offset_years} years to '{shifted_age}' for patient {patient_id}")
        return str(shifted_age)

    def _generalize_diagnosis(self, original_value: str, strategy_cfg: Dict) -> str:
        """
        Generalizes a specific diagnosis to a broader category.
        """
        normalized_diagnosis = original_value.lower().strip()

        # Use the pre-defined generalization map
        generalized = self.diagnosis_generalization_map.get(normalized_diagnosis, None)

        if generalized:
            logger.debug(f"Generalized diagnosis '{original_value}' to '{generalized}'")
            return generalized
        else:
            # Fallback if diagnosis is not in map. Mask, or return original.
            # Config could specify fallback, but for now, mask or return original.
            fallback_strategy = strategy_cfg.get('fallback_strategy',
                                                 'mask')  # Example: could mask if not generalizable
            mask_char = strategy_cfg.get('mask_char', '*')  # Get mask char for fallback

            if fallback_strategy == 'mask':
                logger.warning(f"Diagnosis '{original_value}' not found in generalization map. Masking.")
                return mask_char * len(original_value)
            else:  # Default to returning original if not specified, or if fallback is 'none'
                logger.warning(
                    f"Diagnosis '{original_value}' not found in generalization map. Returning original value.")
                return original_value

    def substitute(self, text: str, phi_spans: List[Dict], patient_id: str, note_id: str = None) -> (str, Dict):
        # Initial check for patient_id in ref_cache
        if patient_id not in self.ref_cache:
            self.ref_cache[patient_id] = {}

        logger.debug(
            f"Starting substitution for patient_id={patient_id}, note_id={note_id}. Total PHI spans: {len(phi_spans)}")

        chars = list(text)
        replacements = {}

        # Sort spans by start_offset in reverse order to avoid issues with changing indices during replacement
        phi_spans_sorted_reverse = sorted(phi_spans, key=lambda x: x.get('start_offset', x.get('start')), reverse=True)

        for span_idx, span in enumerate(phi_spans_sorted_reverse):
            start = span.get('start_offset', span.get('start'))
            end = span.get('end_offset', span.get('end'))

            # Robustness checks for span offsets
            if start is None or end is None or not isinstance(start, int) or not isinstance(end, int):
                logger.warning(
                    f"Span {span_idx} skipped due to invalid offsets: {span}. (Original span from list: {phi_spans[len(phi_spans) - 1 - span_idx]})")
                continue

            start = min(max(0, start), len(chars))
            end = min(max(0, end), len(chars))
            if start >= end:
                logger.warning(
                    f"Span {span_idx} skipped due to invalid (empty or reversed) range after bounds check: [{start}:{end}] for original span {span}.")
                continue

            phi_type = span.get('phi_type') or span.get('label')
            if not phi_type:
                logger.warning(
                    f"Span {span_idx} skipped due to missing PHI type: {span}. (Original span from list: {phi_spans[len(phi_spans) - 1 - span_idx]})")
                continue

            original_value_segment = ''.join(chars[start:end])
            if not original_value_segment:
                logger.warning(
                    f"Span {span_idx} skipped due to empty segment at [{start}:{end}] from chars. (Original value: '{text[span.get('start', span.get('start_offset')): span.get('end', span.get('end_offset'))]}')")
                continue

            strategy_cfg = self.config_loader.get_strategy(phi_type)

            cache_key = original_value_segment.lower()

            if patient_id in self.ref_cache and phi_type in self.ref_cache[patient_id] and cache_key in \
                    self.ref_cache[patient_id][phi_type]:
                substitute = self.ref_cache[patient_id][phi_type][cache_key]
                logger.debug(
                    f"Using cached substitution for '{original_value_segment}' -> '{substitute}' (Type: {phi_type})")
            else:
                logger.debug(
                    f"Applying strategy '{strategy_cfg.get('strategy')}' for PHI type '{phi_type}', value '{original_value_segment}'")
                substitute = self._apply_strategy(original_value_segment, phi_type, strategy_cfg, patient_id, note_id)
                self.ref_cache.setdefault(patient_id, {}).setdefault(phi_type, {})[cache_key] = substitute
                logger.debug(f"Substitution result: '{original_value_segment}' -> '{substitute}' (Type: {phi_type})")

            if strategy_cfg.get('strategy') != 'none':  # Only replace if strategy is not 'none'
                chars[start:end] = list(substitute)
            else:
                substitute = original_value_segment
                logger.debug(
                    f"Strategy for '{phi_type}' is 'none', preserving original value '{original_value_segment}'.")

            original_span_text_from_raw_text = text[span.get('start_offset', span.get('start')): span.get('end_offset',
                                                                                                          span.get(
                                                                                                              'end'))]
            replacements[original_span_text_from_raw_text] = substitute

        final_text = "".join(chars)
        logger.debug(f"Substitution complete for patient_id={patient_id}. Replaced {len(replacements)} PHI entities.")
        return final_text, replacements

    def _apply_strategy(self, original_value: str, phi_type: str, strategy_cfg: Dict, patient_id: str,
                        note_id: str) -> str:
        strat = strategy_cfg.get('strategy', 'none')
        dataset = strategy_cfg.get('dataset')
        consistency = strategy_cfg.get('consistency', False)
        casing = strategy_cfg.get('casing', 'preserve')
        mask_char = strategy_cfg.get('mask_char', '*')
        salt = strategy_cfg.get('salt', '')

        logger.debug(
            f"Applying strategy '{strat}' for PHI type '{phi_type}' on value '{original_value}' (casing: {casing})")

        if strat == 'dummy':
            if dataset == 'faker':
                if consistency and patient_id:
                    dummy = self.faker_gen.generate_consistent(patient_id, phi_type, original_value)
                else:
                    dummy = self.faker_gen.generate(phi_type, original_value)
                return self._apply_casing(dummy, casing)

            if dataset:
                try:
                    dummy = self.pools.get_random(phi_type)
                    return self._apply_casing(dummy, casing)
                except Exception as e:
                    logger.error(
                        f"Error retrieving surrogate from pool for PHI type '{phi_type}': {e}. Falling back to original value (strategy 'none').")
                    return original_value

        elif strat == 'shift':
            if phi_type.upper() in ['DATE', 'DATE_ISO', 'DATE_US']:
                return self.shift_date_value(original_value, patient_id, note_id, strategy_cfg)
            elif phi_type.upper() == 'AGE':
                return self.shift_age_value(original_value, patient_id, strategy_cfg)
            else:
                logger.warning(f"Shift strategy not applicable for PHI type '{phi_type}'. Returning original value.")
                return original_value

        elif strat == 'mask':
            if not isinstance(mask_char, str) or len(mask_char) != 1:
                logger.warning(f"Invalid mask_char '{mask_char}' for strategy 'mask'. Defaulting to '*'.")
                mask_char = '*'
            return mask_char * len(original_value)

        elif strat == 'hash':
            effective_salt = salt
            return self.hash_value(original_value, effective_salt)

        elif strat == 'generalize':  # <-- NEW STRATEGY
            return self._generalize_diagnosis(original_value, strategy_cfg)  # Pass original_value and strategy_cfg

        elif strat == 'none':  # <-- Explicitly handle 'none' strategy
            return original_value

        else:  # Unknown strategy
            logger.warning(f"Unknown strategy '{strat}' for PHI type '{phi_type}'; returning original value.")
            return original_value

    def _apply_casing(self, text, casing):
        if casing == 'title':
            return text.title()
        if casing == 'upper':
            return text.upper()
        if casing == 'lower':
            return text.lower()
        return text

