import os
import re
import unicodedata
from typing import List, Dict
import pandas as pd
import logging  # Import logging

logger = logging.getLogger(__name__)

try:
    from rapidfuzz import fuzz
except ImportError:
    fuzz = None


def normalize_text(text: str) -> str:
    text = text.lower()
    text = ''.join(
        c for c in unicodedata.normalize('NFD', text)
        if unicodedata.category(c) != 'Mn'
    )
    text = re.sub(r"[^\w\s'\-]", '', text)  # Keep alphanumeric, space, apostrophe, hyphen
    return text.strip()


def prune_facility_dictionary(entries: List[str], min_length=4, exclude_names: List[str] = None) -> List[str]:
    exclude_names = exclude_names or []
    exclude_set = set(name.lower() for name in exclude_names)
    cleaned = []
    for entry in entries:
        e = entry.strip()
        if len(e) < min_length:
            continue
        if e.lower() in exclude_set:
            continue
        cleaned.append(e)
    return cleaned


class DictionaryDetector:
    def __init__(self, dictionaries: Dict[str, List[Dict]] = None, fuzzy_threshold: int = 90,
                 enable_fuzzy: bool = False):
        self.fuzzy_threshold = fuzzy_threshold
        self.enable_fuzzy = enable_fuzzy
        self.dictionaries = {}

        logger.info("[DictionaryDetector] Initializing Dictionary Detector.")  # LOG A

        if dictionaries:
            for label, file_field_list in dictionaries.items():
                entries_set = set()
                for file_field in file_field_list:
                    filepath = file_field['file']
                    fieldname = file_field['field']
                    try:
                        entries = self.load_field_from_csv(filepath, fieldname)
                        entries = self._clean_dictionary_entries(entries,
                                                                 label=label.upper())  # Pass label for specific cleaning
                        if label.upper() == 'FACILITY':
                            # Ensure PATIENT_NAME dictionary is loaded before pruning facilities
                            patient_names = self.dictionaries.get('PATIENT_NAME', [])
                            entries = prune_facility_dictionary(entries, exclude_names=patient_names)
                        entries_set.update(entries)
                        logger.debug(
                            f"[DictionaryDetector] Loaded {len(entries)} entries for '{label}' from '{filepath}'.")  # LOG B
                    except Exception as e:
                        logger.error(
                            f"[DictionaryDetector] Error loading dictionary for '{label}' from '{filepath}': {e}")  # LOG C

                # Sort by length descending for greedy matching (longer matches first)
                norm_entries = sorted(list(entries_set), key=len, reverse=True)
                self.dictionaries[label.upper()] = norm_entries
                logger.info(
                    f"[DictionaryDetector] Finalized dictionary for '{label}': {len(norm_entries)} entries.")  # LOG D
        else:
            logger.warning("[DictionaryDetector] No dictionary paths provided. Detector will find no spans.")  # LOG E

    def load_field_from_csv(self, filepath: str, field_name: str) -> List[str]:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        df = pd.read_csv(filepath, dtype=str, low_memory=False)
        if field_name not in df.columns:
            raise ValueError(f"Field '{field_name}' not in {filepath}")
        return df[field_name].dropna().astype(str).tolist()

    def _clean_dictionary_entries(self, entries: List[str], label: str = None) -> List[str]:
        cleaned = []
        # Common non-PHI words to exclude from names and providers, etc.
        common_non_phi_words = {
            "a", "an", "the", "and", "but", "or", "for", "nor", "on", "at", "to", "from", "by", "with", "of", "in",
            "is", "was", "were", "are", "be", "been", "being", "have", "has", "had", "do", "does", "did", "not",
            "no", "yes", "patient", "male", "female", "child", "adult", "doctor", "dr", "mr", "mrs", "ms", "prof",
            "hospital", "clinic", "center", "health", "any", "this", "that", "these", "those", "here", "there",
            "when", "where", "how", "why", "what", "which", "who", "whom", "whose", "etc",
            "south", "north", "east", "west", "general", "community", "medical", "park", "saint", "st"  # Expanded
        }

        for e in entries:
            e_stripped = e.strip()
            if not e_stripped:
                continue

            if e_stripped.lower() in common_non_phi_words:
                logger.debug(
                    f"[_clean_dictionary_entries] Skipping common non-PHI word: '{e_stripped}' for label '{label}'.")  # LOG F
                continue

            if len(e_stripped) < 3 and label not in ['SSN', 'MRN', 'ZIP_CODE', 'PHONE']:
                logger.debug(
                    f"[_clean_dictionary_entries] Skipping short entry: '{e_stripped}' for label '{label}'.")  # LOG G
                continue

            # Stricter alphanumeric/symbol check for specific labels
            if label in ['PATIENT_NAME', 'PROVIDER']:
                if not re.fullmatch(r"[a-zA-Z\s'\-]+", e_stripped):  # Only letters, spaces, apostrophes, hyphens
                    logger.debug(
                        f"[_clean_dictionary_entries] Skipping non-alphabetic name/provider: '{e_stripped}' for label '{label}'.")  # LOG H
                    continue
            elif label == 'FACILITY':  # Allow numbers, periods, etc. in facilities
                if not re.fullmatch(r"[a-zA-Z0-9\s'&\-.,]+", e_stripped):
                    logger.debug(
                        f"[_clean_dictionary_entries] Skipping invalid facility name: '{e_stripped}'.")  # LOG I
                    continue

            cleaned.append(e_stripped.lower())
        logger.debug(
            f"[_clean_dictionary_entries] Cleaned {len(entries)} to {len(cleaned)} entries for label '{label}'.")  # LOG J
        return cleaned

    def detect(self, text: str) -> List[Dict]:
        detections = []
        norm_text = normalize_text(text)  # Keep normalization of text for fuzzy/strict comparison

        logger.debug(
            f"[DictionaryDetector.detect] Starting for text length {len(text)}. Normalized text length: {len(norm_text)}.")  # LOG K

        for label, dict_entries in self.dictionaries.items():
            for entry in dict_entries:
                if len(entry) < 3 and label not in ['SSN', 'MRN', 'ZIP_CODE',
                                                    'PHONE']: continue  # Skip very short entries not specific types

                # Use a pattern that is strict about word boundaries but allows trailing punctuation
                # for matching purposes, then extract exact span.
                pattern = re.compile(r'\b' + re.escape(entry) + r"(?:[.,!?;'\)]*)\b", flags=re.IGNORECASE)

                for match in pattern.finditer(text):
                    start, end = match.start(), match.end()
                    span_text_raw = text[start:end]  # Get the exact raw text match
                    span_text_norm = normalize_text(span_text_raw)  # Normalize it for comparison

                    # Check for strict normalized match first if not fuzzy
                    if not self.enable_fuzzy and span_text_norm != normalize_text(entry):
                        logger.debug(
                            f"[DictionaryDetector.detect] Skipping non-exact match: '{span_text_raw}' vs dict entry '{entry}'.")  # LOG M
                        continue

                    confidence = 0.8  # Default confidence for dictionary exact match
                    if self.enable_fuzzy and fuzz is not None:
                        score = fuzz.ratio(span_text_norm, normalize_text(entry))
                        if score < self.fuzzy_threshold:
                            logger.debug(
                                f"[DictionaryDetector.detect] Skipping fuzzy match below threshold: '{span_text_raw}' (score: {score}) vs dict entry '{entry}'.")  # LOG N
                            continue
                        confidence = score / 100.0  # Convert fuzzy score to confidence
                    elif self.enable_fuzzy and fuzz is None:
                        logger.warning(
                            "[DictionaryDetector.detect] Fuzzy matching enabled but 'rapidfuzz' not installed. Falling back to strict matching.")  # LOG O
                        # Fallback to strict match if fuzz is not available
                        if span_text_norm != normalize_text(
                            entry): continue  # Strict check if fuzzy is configured but not working.

                    detection = {
                        "label": label,
                        "start": start,
                        "end": end,
                        "confidence": confidence,
                        "source": "dictionary"
                    }
                    detections.append(detection)
                    logger.debug(
                        f"[DictionaryDetector.detect] Detected dictionary match: label={label}, text='{span_text_raw}', start={start}, end={end}, conf={confidence:.2f}")  # LOG P

        logger.info(
            f"[DictionaryDetector.detect] Detection complete: found {len(detections)} spans across {len(self.dictionaries)} dictionaries.")  # LOG Q
        return detections

