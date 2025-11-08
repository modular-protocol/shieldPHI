import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from transformers import pipeline
import logging  # Import logging

logger = logging.getLogger(__name__)


class NerModel:
    def __init__(self, model_name_or_path='emilyalsentzer/Bio_ClinicalBERT', device=None):
        logger.info(f"[NerModel] Initializing NER Model from {model_name_or_path}.")  # LOG A
        self.device = device if device is not None else ('cuda' if torch.cuda.is_available() else 'cpu')

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)  # Use fast tokenizer
            self.model = AutoModelForTokenClassification.from_pretrained(model_name_or_path).to(self.device)
            logger.info(f"[NerModel] Model and Tokenizer loaded successfully on device: {self.device}.")  # LOG B

            self.nlp = pipeline(
                "ner",
                model=self.model,
                tokenizer=self.tokenizer,
                aggregation_strategy="simple",  # Important for combining B- and I- tokens
                device=0 if self.device == 'cuda' else -1  # Map 'cuda' to 0, 'cpu' to -1
            )
            logger.info("[NerModel] HuggingFace NER pipeline created.")  # LOG C
        except Exception as e:
            logger.error(f"[NerModel] Error loading NER model or pipeline from {model_name_or_path}: {e}")  # LOG D
            self.nlp = None  # Indicate failure to load

    def predict(self, text: str):  # Added type hint for text
        """
        Predict PHI spans in raw text with labels and confidence scores.
        Returns list of dicts:
        [{'label': str, 'start': int, 'end': int, 'confidence': float, 'source': 'ner_model'}]
        """
        logger.debug(f"[NerModel.predict] Starting prediction for text length {len(text)}.")  # LOG E

        if self.nlp is None:
            logger.warning("[NerModel.predict] NER pipeline not initialized. Returning empty detections.")  # LOG F
            return []

        try:
            ner_results = self.nlp(text)
            logger.debug(
                f"[NerModel.predict] Raw NER pipeline results: {len(ner_results)} spans found by HF pipeline.")  # LOG G
            # ner_results are aggregated spans like:
            # [{'entity_group': 'PATIENT', 'score': 0.99, 'word': 'John Doe', 'start': 0, 'end': 8}, ...]

            detections = []
            for ent in ner_results:
                label = ent['entity_group'].upper()  # Ensure label is uppercase for consistency

                # Optionally remap label names to your PHI taxonomy here if model's tags differ
                # Example:
                # if label == 'PATIENT': label = 'PATIENT_NAME'
                # if label == 'LOC': label = 'GEOGRAPHIC_LOCATION'

                detection = {
                    'label': label,
                    'start': ent['start'],
                    'end': ent['end'],
                    'confidence': float(ent['score']),
                    'source': 'ner_model'
                }
                detections.append(detection)
                logger.debug(
                    f"[NerModel.predict] Processed detection: {label} [{ent['start']}:{ent['end']}] '{ent['word']}' (conf: {ent['score']:.2f})")  # LOG H

            logger.debug(f"[NerModel.predict] Final NER detections: {len(detections)}")  # LOG I
            return detections
        except Exception as e:
            logger.error(f"[NerModel.predict] Error during NER prediction: {e}. Returning empty detections.")  # LOG J
            return []
