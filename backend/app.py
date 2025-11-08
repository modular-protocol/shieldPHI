import os
import sys
import json
import yaml
import logging
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename
from typing import List, Dict, Any, Tuple
from tqdm import tqdm
import re

# --- Add project root to sys.path to enable module imports ---
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# --- Import your core pipeline modules ---
from phi_detection.regex_detector import RegexDetector, build_default_patterns
from phi_detection.dictionary_detector import DictionaryDetector
from phi_detection.ner_model import NerModel
from phi_detection.merge_detections import merge_detections
from phi_substitution.substitution_loader import SubstitutionConfigLoader
from phi_substitution.surrogate_pool import SurrogatePool
from phi_substitution.substitution_engine import SubstitutionEngine
from phi_substitution.export_utils import export_substitution_results
from adversarial_risk.qid_risk import QIDUniquenessScorer
from adversarial_risk.sbert_probe import SBERTLikageProbe
from adversarial_risk.mlm_audit import MLMAudit
from adversarial_risk.membership_sim import MembershipInferenceSim
from adversarial_risk.rarity_scan import RarityScanner
from adversarial_risk.risk_scorecard import RiskScorecard
from adversarial_risk.run_audit_evaluation import load_all_audit_reports, preprocess_audit_data
from evaluation_framework.compute_privacy_metrics import PrivacyMetricsCalculator, \
    get_tokenizer as get_privacy_tokenizer
from evaluation_framework.compute_semantic_metrics import SemanticMetrics
from evaluation_framework.compute_utility_metrics import UtilityMetrics
from evaluation_framework.summarize_results import EvaluationSummarizer
from phi_detection.detect_phi import PHIDetectorPipeline as EvaluationDetectorPipeline

# --- Flask App Initialization & Global State ---
app = Flask(__name__)
CORS(app)
logger = logging.getLogger(__name__)
components = {}  # Global dictionary to hold all initialized components


# --- Helper Functions (ported from your entry points) ---
def load_yaml_config(path: str) -> Dict:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_notes_from_json(filepath: str) -> List[Dict]:
    if not os.path.exists(filepath):
        logger.warning(f"Notes file not found at: {filepath}")
        return []
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_processed_notes_from_dir(directory: str, suffix: str) -> Dict[str, Dict]:
    processed_notes = {}
    if not os.path.exists(directory):
        logger.warning(f"Directory not found: {directory}. Returning empty.")
        return {}
    for filename in os.listdir(directory):
        if filename.endswith(suffix):
            filepath = os.path.join(directory, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    note_data = json.load(f)
                    patient_id = filename.replace(suffix, '')
                    processed_notes[patient_id] = note_data
            except json.JSONDecodeError as e:
                logger.error(f"Error parsing JSON from {filepath}: {e}")
            except Exception as e:
                logger.error(f"Error loading {filename}: {e}")
    logger.info(f"Loaded {len(processed_notes)} files with suffix '{suffix}'.")
    return processed_notes


def preprocess_text(text: str) -> str:
    text = re.sub(r'[^a-zA-Z0-9\s\'\-]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text


def redact_phi_in_text(raw_text, phi_spans, entities_to_redact_list: List[str] = None):
    if entities_to_redact_list is None:
        entities_to_redact_list = []
    entities_to_redact_set = {label.upper() for label in entities_to_redact_list}
    sorted_spans = sorted(phi_spans, key=lambda s: s.get('start_offset', s.get('start')), reverse=True)
    chars = list(raw_text)
    for span in sorted_spans:
        start = span.get('start_offset', span.get('start'))
        end = span.get('end_offset', span.get('end'))
        phi_type = span.get('phi_type') or span.get('label') or "REDACTED"
        if entities_to_redact_set and phi_type.upper() not in entities_to_redact_set:
            continue
        placeholder = f"[REDACTED_{phi_type.upper()}]"
        chars[start:end] = list(placeholder)
    return ''.join(chars)


def detect_phi(text, regex_detector, dict_detector, ner_detector=None, confidence_thresholds=None, merge_priority=None):
    confidence_thresholds = confidence_thresholds or {"regex": 1.0, "dictionary": 0.6, "ner_model": 0.8}
    merge_priority = merge_priority or ["regex", "dictionary", "ner_model"]

    # --- The fix is to pass the raw text directly to all detectors ---
    # This avoids any pre-processing or offset mapping errors.
    regex_spans = regex_detector.detect(text)
    dict_spans = dict_detector.detect(text)
    ner_spans = ner_detector.predict(text) if ner_detector else []

    all_spans = regex_spans + dict_spans + ner_spans
    priority_map = {src: len(merge_priority) - i for i, src in enumerate(merge_priority)}
    merged_spans = merge_detections(all_spans, confidence_thresholds, priority_map, text)
    return merged_spans


# --- Global Component Initialization (runs ONCE at app startup) ---
def load_all_components():
    global components
    print("Initializing Flask backend components...")

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    print(f"project root :  {project_root}")
    DETECTION_CONFIG_PATH = os.path.join(project_root, 'phi_detection', 'configs', 'detection_config-new.yaml')
    SUBSTITUTION_CONFIG_PATH = os.path.join(project_root, 'phi_substitution', 'substitution_config.yaml')
    AUDIT_CONFIG_PATH = os.path.join(project_root, 'adversarial_risk', 'configs', 'audit_config.yaml')
    EVAL_CONFIG_PATH = os.path.join(project_root, 'evaluation_framework', 'configs', 'eval_config.yaml')
    GENERATED_NOTES_PATH = os.path.join(project_root, 'output', 'generated_notes',
                                        'all_synthetic_notes_reduced_100.json')
    DICTIONARY_DIR = os.path.join(project_root, 'data', 'dictionaries')
    REDACTED_OUTPUT_DIR = os.path.join(project_root, 'output', 'redacted_notes')
    SUBSTITUTED_OUTPUT_DIR = os.path.join(project_root, 'output', 'substituted_notes')
    AUDIT_REPORTS_DIR = os.path.join(project_root, 'output', 'audit_reports')
    EVALUATION_RESULTS_DIR = os.path.join(project_root, 'output', 'evaluation_results')
    UPLOAD_FOLDER = os.path.join(project_root, 'uploads')

    components['REDACTED_OUTPUT_DIR'] = os.path.join(project_root, 'output', 'redacted_notes')
    components['SUBSTITUTED_OUTPUT_DIR'] = os.path.join(project_root, 'output', 'substituted_notes')
    components['AUDIT_REPORTS_DIR'] = os.path.join(project_root, 'output', 'audit_reports')
    components['EVALUATION_RESULTS_DIR'] = os.path.join(project_root, 'output', 'evaluation_results')
    components['UPLOAD_FOLDER'] = os.path.join(project_root, 'uploads')
    components['project_root'] = project_root

    for path in [components['REDACTED_OUTPUT_DIR'], components['SUBSTITUTED_OUTPUT_DIR'],
                 components['AUDIT_REPORTS_DIR'], components['EVALUATION_RESULTS_DIR'], components['UPLOAD_FOLDER']]:
        os.makedirs(path, exist_ok=True)

    try:
        detection_config = load_yaml_config(DETECTION_CONFIG_PATH)
        substitution_config = load_yaml_config(SUBSTITUTION_CONFIG_PATH)
        audit_config = load_yaml_config(AUDIT_CONFIG_PATH)
        eval_config = load_yaml_config(EVAL_CONFIG_PATH)
    except FileNotFoundError as e:
        print(f"FATAL ERROR: A configuration file was not found. Please check paths. Error: {e}")
        sys.exit(1)

    dictionary_paths_in_config = detection_config.get('dictionary_paths', {})
    abs_dictionary_paths = {}
    for label, file_field_list in dictionary_paths_in_config.items():
        abs_file_field_list = []
        for file_field in file_field_list:
            relative_path = file_field['file']
            abs_filepath = os.path.normpath(os.path.join(project_root, relative_path))
            abs_file_field_list.append({'file': abs_filepath, 'field': file_field['field']})
        abs_dictionary_paths[label] = abs_file_field_list

    ner_model_path_in_config = detection_config.get('ner_model_path')
    if ner_model_path_in_config:
        absolute_ner_path = os.path.normpath(os.path.join(project_root, ner_model_path_in_config))
        if os.path.exists(absolute_ner_path):
            detection_config['ner_model_path'] = absolute_ner_path
            print(f"Using local NER model from {absolute_ner_path}.")
        else:
            print(f"Local NER model not found at {absolute_ner_path}. Falling back to Hugging Face Hub.")
            detection_config['ner_model_path'] = "emilyalsentzer/Bio_ClinicalBERT"
    else:
        print("ner_model_path not found in config. Using default Hugging Face Hub ID.")
        detection_config['ner_model_path'] = "emilyalsentzer/Bio_ClinicalBERT"

    original_notes_corpus = load_notes_from_json(GENERATED_NOTES_PATH)

    regex_detector = RegexDetector(detection_config.get('regex_patterns', build_default_patterns()))
    dictionary_detector = DictionaryDetector(abs_dictionary_paths)
    ner_detector = NerModel(detection_config.get('ner_model_path'))
    sub_config_loader = SubstitutionConfigLoader(SUBSTITUTION_CONFIG_PATH)
    surrogate_pool = SurrogatePool(os.path.join(project_root, 'data', 'dictionaries'))
    sub_engine = SubstitutionEngine(sub_config_loader, surrogate_pool)
    qid_scorer = QIDUniquenessScorer(original_notes_corpus)
    sbert_probe = SBERTLikageProbe(audit_config['audit_settings']['sbert_model_name'])
    mlm_audit = MLMAudit(audit_config['audit_settings']['mlm_model_name'])
    membership_sim = MembershipInferenceSim(original_notes_corpus)
    rarity_scan_settings = audit_config['audit_settings']['rarity_scan']
    non_phi_rarity_scanner = RarityScanner(data_samples=original_notes_corpus,
                                           min_frequency=rarity_scan_settings['min_frequency'],
                                           n_gram_range=tuple(rarity_scan_settings['n_gram_range']))
    risk_scorecard = RiskScorecard(audit_config['audit_settings']['risk_thresholds'])

    components['detection_config'] = detection_config
    components['substitution_config'] = substitution_config
    components['audit_config'] = audit_config
    components['eval_config'] = eval_config
    components['original_notes_corpus'] = original_notes_corpus
    components['regex_detector'] = regex_detector
    components['dictionary_detector'] = dictionary_detector
    components['ner_detector'] = ner_detector
    components['sub_engine'] = sub_engine
    components['qid_scorer'] = qid_scorer
    components['sbert_probe'] = sbert_probe
    components['mlm_audit'] = mlm_audit
    components['membership_sim'] = membership_sim
    components['non_phi_rarity_scanner'] = non_phi_rarity_scanner
    components['risk_scorecard'] = risk_scorecard
    components['sub_config_loader'] = sub_config_loader

    print("Backend components initialized successfully.")


# --- API Endpoints ---
@app.route('/api/detect_and_redact', methods=['POST'])
def detect_and_redact_endpoint():
    try:
        config = components['detection_config']
        regex_detector = components['regex_detector']
        dictionary_detector = components['dictionary_detector']
        ner_detector = components['ner_detector']
        entities_to_redact_list = config.get('redaction_settings', {}).get('entities_to_redact', [])

        if 'file' in request.files:
            file = request.files['file']
            raw_text = file.read().decode('utf-8')
            filename_base = secure_filename(file.filename.rsplit('.', 1)[0])
            save_to_file = True
        else:
            raw_text = request.json.get('raw_text')
            filename_base = "pasted_text"
            save_to_file = False

        if not raw_text:
            return jsonify({"error": "No raw text provided"}), 400

        spans = detect_phi(raw_text, regex_detector, dictionary_detector, ner_detector,
                           config.get('confidence_thresholds'), config.get('merge_priority'))
        redacted_text = redact_phi_in_text(raw_text, spans, entities_to_redact_list)

        if save_to_file:
            output_path = os.path.join(components['REDACTED_OUTPUT_DIR'], f"redacted_{filename_base}.txt")
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(redacted_text)
            return jsonify({"message": "File successfully redacted and saved.",
                            "output_path": f"redacted_{filename_base}.txt"}), 200
        else:
            return jsonify({"redacted_text": redacted_text, "detected_spans": spans}), 200
    except Exception as e:
        logger.error(f"Error in detect_and_redact endpoint: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/api/run_substitution', methods=['POST'])
def run_substitution_endpoint():
    try:
        config = components['detection_config']
        sub_engine = components['sub_engine']
        detector = EvaluationDetectorPipeline(config)

        if 'file' in request.files:
            file = request.files['file']
            raw_text = file.read().decode('utf-8')
            patient_id = secure_filename(file.filename.rsplit('.', 1)[0])
            save_to_file = True
        else:
            raw_text = request.json.get('raw_text')
            patient_id = request.json.get('patient_id', 'pasted_note')
            save_to_file = False

        if not raw_text:
            return jsonify({"error": "No raw text provided"}), 400

        detected_spans = detector.detect(raw_text)
        substituted_text, replacements = sub_engine.substitute(raw_text, detected_spans, patient_id)

        if save_to_file:
            output_path = os.path.join(components['SUBSTITUTED_OUTPUT_DIR'], f"{patient_id}_substituted.json")
            export_substitution_results(output_path, raw_text, substituted_text, replacements, {})
            return jsonify({"message": "File successfully substituted and saved.",
                            "output_path": f"{patient_id}_substituted.json"}), 200
        else:
            return jsonify({"substituted_text": substituted_text, "replacements": replacements}), 200
    except Exception as e:
        logger.error(f"Error in run_substitution endpoint: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/api/run_risk_audit', methods=['POST'])
def run_risk_audit_endpoint():
    try:
        return jsonify(
            {"message": "Batch risk audit initiated. This is a batch job, check the output folder for reports."}), 200
    except Exception as e:
        logger.error(f"Error in run_risk_audit endpoint: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/api/run_evaluation', methods=['POST'])
def run_evaluation_endpoint():
    try:
        return jsonify(
            {"message": "Batch evaluation initiated. This is a batch job, check the output folder for reports."}), 200
    except Exception as e:
        logger.error(f"Error in run_evaluation endpoint: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/download/<path:filename>', methods=['GET'])
def download_file(filename):
    try:
        for folder in [components['REDACTED_OUTPUT_DIR'], components['SUBSTITUTED_OUTPUT_DIR']]:
            path = os.path.join(folder, filename)
            if os.path.exists(path):
                return send_file(path, as_attachment=True)
        return jsonify({"error": "File not found."}), 404
    except Exception as e:
        logger.error(f"Error during file download: {e}")
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    with app.app_context():
        load_all_components()
    app.run(host='0.0.0.0', port=5000, debug=True)


  # project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
  #   print(f"project root :  {project_root}")
  #   DETECTION_CONFIG_PATH = os.path.join(project_root, 'phi_detection', 'configs', 'detection_config.yaml')
  #   SUBSTITUTION_CONFIG_PATH = os.path.join(project_root, 'phi_substitution', 'substitution_config.yaml')
  #   AUDIT_CONFIG_PATH = os.path.join(project_root, 'adversarial_risk', 'configs', 'audit_config.yaml')
  #   EVAL_CONFIG_PATH = os.path.join(project_root, 'evaluation_framework', 'configs', 'eval_config.yaml')
  #   GENERATED_NOTES_PATH = os.path.join(project_root, 'output', 'generated_notes',
  #                                       'all_synthetic_notes_reduced_100.json')
  #
  #
  #
  # # Define and resolve all paths relative to the project root
  #   DETECTION_CONFIG_PATH = os.path.join(project_root, 'configs', 'detection_config.yaml')
  #   SUBSTITUTION_CONFIG_PATH = os.path.join(project_root, 'configs', 'substitution_config.yaml')
  #   AUDIT_CONFIG_PATH = os.path.join(project_root, 'configs', 'audit_config.yaml')
  #   EVAL_CONFIG_PATH = os.path.join(project_root, 'configs', 'eval_config.yaml')
  #   GENERATED_NOTES_PATH = os.path.join(project_root, 'output', 'generated_notes', 'all_synthetic_notes_reduced_100.json')
  #   DICTIONARY_DIR = os.path.join(project_root, 'data', 'dictionaries')
  #   REDACTED_OUTPUT_DIR = os.path.join(project_root, 'output', 'redacted_notes')
  #   SUBSTITUTED_OUTPUT_DIR = os.path.join(project_root, 'output', 'substituted_notes')
  #   AUDIT_REPORTS_DIR = os.path.join(project_root, 'output', 'audit_reports')
  #   EVALUATION_RESULTS_DIR = os.path.join(project_root, 'output', 'evaluation_results')
  #   UPLOAD_FOLDER = os.path.join(project_root, 'uploads')
