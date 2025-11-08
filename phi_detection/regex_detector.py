import re
from typing import List, Dict
import spacy
import logging

logger = logging.getLogger(__name__)


# ... (normalize_text and prune_facility_dictionary if they are in this file, otherwise assume imported) ...
def normalize_text(text: str) -> str:
    # ... (content)
    text = text.lower()
    text = ''.join(
        c for c in unicodedata.normalize('NFD', text)
        if unicodedata.category(c) != 'Mn'
    )
    text = re.sub(r"[^\w\s'\-]", '', text)  # Keep alphanumeric, space, apostrophe, hyphen
    return text.strip()


# Assuming prune_facility_dictionary is in dictionary_detector or utils

class RegexDetector:
    def __init__(self, patterns: Dict[str, str], nlp_model_name="en_core_web_sm"):
        self.compiled_patterns = {
            label: re.compile(pattern, flags=re.IGNORECASE)
            for label, pattern in patterns.items()
        }
        # Suppress spaCy lemmatizer warning if POS is not needed
        try:
            self.nlp = spacy.load(nlp_model_name, disable=["ner", "parser", "tagger",
                                                           "lemmatizer"])  # Disable lemmatizer if not using POS
            logger.debug(f"[RegexDetector] Loaded spaCy model: {nlp_model_name}")  # LOG A
        except Exception as e:
            logger.error(
                f"[RegexDetector] Failed to load spaCy model {nlp_model_name}: {e}. Token alignment might be impacted.")  # LOG B
            self.nlp = None

    def detect(self, text: str) -> List[Dict]:
        """
        Detect PHI spans using regex and filter matches to token boundaries.
        """
        logger.debug(f"[RegexDetector.detect] Starting for text length {len(text)}.")  # LOG C
        initial_spans = []
        for label, pattern in self.compiled_patterns.items():
            for match in pattern.finditer(text):
                start, end = match.start(), match.end()

                detection = {
                    "label": label,
                    "start": start,
                    "end": end,
                    "confidence": 1.0,  # Regex matches are typically high confidence if patterns are strict
                    "source": "regex"
                }
                initial_spans.append(detection)
                logger.debug(f"[RegexDetector.detect] Raw match: {label} [{start}:{end}] '{text[start:end]}'")  # LOG D

        logger.debug(f"[RegexDetector.detect] Initial regex matches: {len(initial_spans)}")  # LOG E
        filtered_spans = self._filter_token_aligned_spans(text, initial_spans)
        logger.debug(
            f"[RegexDetector.detect] Final regex matches after token alignment: {len(filtered_spans)}")  # LOG F
        return filtered_spans

    def _filter_token_aligned_spans(self, text: str, spans: List[Dict]) -> List[Dict]:
        """
        Filters regex matches to only those whose start/end exactly aligns with token boundaries.
        """
        if self.nlp is None:
            logger.warning(
                "[_filter_token_aligned_spans] spaCy model not loaded. Skipping token alignment filter.")  # LOG G
            return spans  # Return all spans if spaCy not available

        doc = self.nlp(text)
        token_start_set = {token.idx for token in doc}
        token_end_set = {token.idx + len(token) for token in doc}

        filtered = []
        for span in spans:
            if span['start'] <= len(text) and span['end'] <= len(text):  # Basic bounds check
                if span['start'] in token_start_set and span['end'] in token_end_set:
                    filtered.append(span)
                else:
                    logger.debug(
                        f"[_filter_token_aligned_spans] Filtered out non-aligned span: {span['label']} [{span['start']}:{span['end']}] '{text[span['start']:span['end']]}'")  # LOG H
            else:
                logger.warning(
                    f"[_filter_token_aligned_spans] Span outside text bounds: {span['label']} [{span['start']}:{span['end']}] (Text length: {len(text)})")  # LOG I
        return filtered


def build_default_patterns() -> Dict[str, str]:
    """
    Return robust regex patterns anchored at token boundaries to prevent partial matches.
    """
    patterns = {
        "DATE_ISO": r"\b\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b",
        "DATE_US": r"\b(0?[1-9]|1[0-2])[\/\-](0?[1-9]|[12]\d|3[01])[\/\-](\d{2}|\d{4})\b",
        "SSN": r"(?<!\w)\d{3}-\d{2}-\d{4}(?!\w)",
        "PHONE": r"\b(?:\+?\d{1,4}[-.\s]?)?(?:\(?\d{2,5}\)?[\s.\-]?)?(?:\d{3}[.\s\-])?\d{3,4}[.\s\-]?\d{3,4}\b",
        "MRN": r"(?<!\w)\d{6,10}(?!\w)",
        "UK_POSTCODE": r"(?<!\w)(GIR 0AA|([A-PR-UWYZ][0-9](?:[0-9A-HJKSTUW])? ?[0-9][ABD-HJLNP-UW-Z]{2})|([A-PR-UWYZ][A-HK-Y][0-9](?:[0-9ABEHMNPRV-Y])? ?[0-9][ABD-HJLNP-UW-Z]{2}))(?!\w)",
        "ZIP_CODE_US": r"(?<!\w)\d{5}(?:-\d{4})?(?!\w)",
        "ZIP_CODE_CA": r"(?<!\w)[ABCEGHJ-NPRSTVXY]\d[ABCEGHJ-NPRSTV-Z][ -]?\d[ABCEGHJ-NPRSTV-Z]\d(?!\w)",
        "DRIVERS_LICENSE": r"(?<!\w)[A-Z]{1,2}\d{4,9}(?!\w)",
        "PASSPORT_NUMBER": r"(?<!\w)[A-Z]{1,2}\d{6,9}(?!\w)",
        "EMAIL": r"(?<!\w)[\w\.-]+@[\w\.-]+\.\w{2,6}(?!\w)",
    }
    return patterns
