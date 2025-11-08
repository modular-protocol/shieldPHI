import streamlit as st
import os
import sys
import json
import yaml
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import io  # For file operations

# --- Add project root to sys.path to enable module imports ---
# This ensures that Python can find 'phi_detection', 'phi_substitution', etc.
# Assumes app.py is in 'clinical-privacy-tool/ui/' and project root is 'clinical-privacy-tool/'
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
# --- End of sys.path modification ---


# --- Import your core pipeline modules ---
# Ensure these paths are correct relative to where you run the Streamlit app
# For example, if app.py is in 'ui/', these paths might need adjusting like '../phi_detection/detect_phi'
# from phi_detection.detect_phi import PHIDetectorPipeline
from phi_detection.detect_phi import PHIDetectorPipeline
from phi_substitution.substitution_engine import SubstitutionEngine
from phi_substitution.substitution_loader import SubstitutionConfigLoader
from adversarial_risk.qid_risk import QIDUniquenessScorer
from adversarial_risk.sbert_probe import SBERTLikageProbe
from adversarial_risk.mlm_audit import MLMAudit
from adversarial_risk.membership_sim import MembershipInferenceSim
from adversarial_risk.risk_scorecard import RiskScorecard
from adversarial_risk.rarity_scan import RarityScanner
from phi_substitution.surrogate_pool import SurrogatePool


# path = "../data/dictionaries"
# --- Configuration Paths (Adjust as needed relative to app.py) ---
# Example: If app.py is in 'ui/', and configs are in 'configs/' sibling to 'ui/'
# Or, if configs are in '../phi_detection/configs', etc.
# --- Configuration Paths (Updated) ---
# All paths should now be built from the project_root to be absolute and stable.
DETECTION_CONFIG_PATH = os.path.join(project_root, 'phi_detection', 'configs', 'detection_config.yaml')
SUBSTITUTION_CONFIG_PATH = os.path.join(project_root, 'phi_substitution', 'substitution_config.yaml')
AUDIT_CONFIG_PATH = os.path.join(project_root, 'adversarial_risk', 'configs', 'audit_config.yaml')
GENERATED_NOTES_PATH = os.path.join(project_root, 'output', 'generated_notes', 'all_synthetic_notes_reduced_100.json')
AUDIT_REPORTS_DIR = os.path.join(project_root, 'output', 'audit_reports')
EVALUATION_RESULTS_DIR = os.path.join(project_root, 'output', 'evaluation_results')
DICTIONARY_DIR = os.path.join(project_root, 'data', 'dictionaries')

os.makedirs(AUDIT_REPORTS_DIR, exist_ok=True)
os.makedirs(EVALUATION_RESULTS_DIR, exist_ok=True)


# --- Helper Functions (Updated) ---
@st.cache_resource
def load_configs_and_models():
    st.write("Initializing pipeline components... This may take a moment.")

    # Load configs
    detection_config = load_yaml_config(DETECTION_CONFIG_PATH)
    substitution_config_loader = SubstitutionConfigLoader(SUBSTITUTION_CONFIG_PATH)
    audit_config = load_yaml_config(AUDIT_CONFIG_PATH)

    # NEW: Dynamically replace relative paths in the config with absolute paths.
    # This is the key fix for the DictionaryDetector error.
    # Assuming 'dictionary_paths' is a key in detection_config.yaml
    if 'dictionary_paths' in detection_config:
        for label, file_field_list in detection_config['dictionary_paths'].items():
            for file_field in file_field_list:
                relative_path = file_field['file']
                # The path in the config is relative to the project root, e.g., 'data/dictionaries/...'
                file_field['file'] = os.path.join(project_root, relative_path.lstrip('./'))  # lstrip to handle '../'

    # NEW: Fix for the NerModel path error
    ner_model_path_in_config = detection_config.get('ner_model_path')
    if ner_model_path_in_config:
        # Check if the path exists locally before passing it to HuggingFace
        absolute_ner_path = os.path.join(project_root, ner_model_path_in_config.lstrip('./'))
        if os.path.exists(absolute_ner_path):
            detection_config['ner_model_path'] = absolute_ner_path
        else:
            st.warning(f"Local NER model not found at {absolute_ner_path}. Falling back to Hugging Face Hub.")
            detection_config['ner_model_path'] = "emilyalsentzer/Bio_ClinicalBERT"  # A fallback to a valid Hub ID

    # Initialize PHI Detector Pipeline
    detector_pipeline = PHIDetectorPipeline(detection_config)

    # Initialize Substitution Engine with the corrected dictionary directory
    surrogate_pool = SurrogatePool(DICTIONARY_DIR)
    sub_engine = SubstitutionEngine(substitution_config_loader, surrogate_pool)

    # Initialize Adversarial Risk modules (some need full corpus)
    original_notes_corpus = []
    if os.path.exists(GENERATED_NOTES_PATH):
        original_notes_corpus = load_notes_from_json(GENERATED_NOTES_PATH)
    else:
        st.warning(
            f"Original generated notes corpus not found at {GENERATED_NOTES_PATH}. Some audit metrics will be limited.")

    qid_scorer = QIDUniquenessScorer(original_notes_corpus)
    sbert_probe = SBERTLikageProbe(audit_config.get('audit_settings', {}).get('sbert_model_name'))
    mlm_audit = MLMAudit(audit_config.get('audit_settings', {}).get('mlm_model_name'))
    membership_sim = MembershipInferenceSim(original_notes_corpus)
    non_phi_rarity_scanner = RarityScanner(
        original_notes_corpus,
        audit_config.get('audit_settings', {}).get('non_phi_rarity_threshold', 0.01)
    )
    risk_scorecard = RiskScorecard(audit_config.get('audit_settings', {}).get('risk_thresholds', {}))

    return {
        "detector_pipeline": detector_pipeline,
        "sub_engine": sub_engine,
        "qid_scorer": qid_scorer,
        "sbert_probe": sbert_probe,
        "mlm_audit": mlm_audit,
        "membership_sim": membership_sim,
        "non_phi_rarity_scanner": non_phi_rarity_scanner,
        "risk_scorecard": risk_scorecard,
        "audit_config": audit_config,
        "original_notes_corpus": original_notes_corpus
    }


@st.cache_data  # Cache loaded JSON data
def load_yaml_config(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


@st.cache_data  # Cache loaded JSON data
def load_notes_from_json(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


# --- Core De-identification and Audit Function ---
def run_deid_pipeline_and_audit(raw_text: str, components: dict, patient_id: str):
    detector_pipeline = components["detector_pipeline"]
    sub_engine = components["sub_engine"]
    qid_scorer = components["qid_scorer"]
    sbert_probe = components["sbert_probe"]
    mlm_audit = components["mlm_audit"]
    membership_sim = components["membership_sim"]
    non_phi_rarity_scanner = components["non_phi_rarity_scanner"]
    risk_scorecard = components["risk_scorecard"]
    audit_config = components["audit_config"]
    original_notes_corpus = components["original_notes_corpus"]  # For QID and MembershipSim if needed

    audit_settings = audit_config.get('audit_settings', {})

    st.subheader("1. PHI Detection")
    # Run detection
    detected_spans = detector_pipeline.detect(raw_text)
    st.write(f"Detected {len(detected_spans)} PHI spans.")

    # Display detected spans (simple way)
    display_text = raw_text
    sorted_spans = sorted(detected_spans, key=lambda s: s['start'], reverse=True)
    for span in sorted_spans:
        start = span['start']
        end = span['end']
        label = span['label'].upper()
        snippet = raw_text[start:end]
        # Using markdown for highlighting is basic, full highlighting needs HTML/CSS or external lib
        display_text = display_text[:start] + f"**[{label}: {snippet}]**" + display_text[end:]
    st.markdown(f"**Detected Spans:**\n```\n{display_text}\n```")

    st.subheader("2. PHI Substitution")
    # Run substitution
    substituted_text, replacements = sub_engine.substitute(raw_text, detected_spans, patient_id, note_id=patient_id)

    st.write("Substitution Applied.")
    st.markdown(f"**Substituted Text:**\n```\n{substituted_text}\n```")
    st.json(replacements)

    st.subheader("3. Adversarial Risk Audit")
    # Prepare data for audit metrics (mimic run_risk_audit.py's internal logic)
    # For a single note, QID uniqueness needs the full corpus.
    original_note_for_audit = {  # Reconstruct a minimal original_note_data for audit functions
        'patient_id': patient_id,
        'raw_text': raw_text,
        'phi_spans': detector_pipeline.detect(raw_text),
        # Use freshly detected spans as ground truth proxy for this context
        'metadata': {'qid_tuple': [patient_id, 'N/A', 'N/A']}  # QID from original notes_corpus is needed
    }

    # Try to find the exact original_note from corpus if available to get its qid_tuple
    matching_original_note = next((n for n in original_notes_corpus if n.get('patient_id') == patient_id), None)
    if matching_original_note:
        original_note_for_audit['metadata']['qid_tuple'] = matching_original_note['metadata'].get('qid_tuple', ())
        original_note_for_audit['phi_spans'] = matching_original_note['phi_spans']  # Use actual GT spans

    qid_score = qid_scorer.score_qid_uniqueness(original_note_for_audit['metadata']['qid_tuple'])
    semantic_leakage = sbert_probe.measure_leakage(raw_text, substituted_text)
    mlm_predictability = mlm_audit.audit_predictability(raw_text, substituted_text,
                                                        original_note_for_audit['phi_spans'], replacements,
                                                        audit_settings)  # Pass replacements_map
    membership_inference_score = membership_sim.estimate_membership_risk(raw_text, substituted_text,
                                                                         original_note_for_audit['phi_spans'],
                                                                         replacements,
                                                                         audit_settings)  # Pass replacements_map
    rare_non_phi_phrases = non_phi_rarity_scanner.scan_note_for_rare_non_phi(original_note_for_audit,
                                                                             audit_settings.get(
                                                                                 'non_phi_rarity_threshold', 0.01))

    residual_phi_labels = []  # Simplified for demo: if original in replacements_map, it was touched.
    # More accurate residual_phi relies on strict comparison of original GT spans vs final substituted text.
    # For demo, let's just use the fact if original value was a key in replacements and it wasn't a perfect change.
    for original_span_gt in original_note_for_audit['phi_spans']:
        original_val = raw_text[original_span_gt['start_offset']:original_span_gt['end_offset']]
        if original_val in replacements and replacements[original_val] == original_val:
            residual_phi_labels.append(original_span_gt['phi_type'])
    residual_phi_labels = sorted(list(set(residual_phi_labels)))

    risk_tier = risk_scorecard.assign_risk_tier(qid_score, semantic_leakage, mlm_predictability,
                                                membership_inference_score)

    st.write(f"**QID Uniqueness Score:** {qid_score:.4f}")
    st.write(f"**Semantic Leakage:** {semantic_leakage:.4f}")
    st.write(f"**MLM Predictability:** {mlm_predictability:.4f}")
    st.write(f"**Membership Inference Risk:** {membership_inference_score:.4f}")
    st.write(f"**Residual PHI:** {', '.join(residual_phi_labels) if residual_phi_labels else 'None'}")
    st.write(
        f"**Rare Non-PHI Phrases:** {', '.join([p['phrase'] for p in rare_non_phi_phrases]) if rare_non_phi_phrases else 'None'}")
    st.markdown(f"## **Risk Tier: {risk_tier.upper()}**")

    # --- Filtering by risk_tier, template_id, or residual span types (Aggregate Reports) ---
    st.subheader("4. Aggregate Risk & Evaluation Reports (Filtering)")
    st.write("This section requires loading all pre-computed audit/evaluation reports.")

    all_audit_reports = []
    if os.path.exists(AUDIT_REPORTS_DIR):
        for f_name in os.listdir(AUDIT_REPORTS_DIR):
            if f_name.endswith(".json"):
                with open(os.path.join(AUDIT_REPORTS_DIR, f_name), 'r', encoding='utf-8') as f:
                    all_audit_reports.append(json.load(f))
    else:
        st.warning(f"Audit reports directory not found at {AUDIT_REPORTS_DIR}. Filtering not available.")

    if all_audit_reports:
        audit_df = pd.DataFrame(all_audit_reports)
        # Ensure numeric columns are actually numeric
        for col in ['qid_score', 'semantic_leakage', 'mlm_predictability', 'membership_inference_score']:
            if col in audit_df.columns:
                audit_df[col] = pd.to_numeric(audit_df[col], errors='coerce').fillna(0.0)

        st.write(f"Loaded {len(audit_df)} audit reports for filtering.")

        # Filtering Widgets
        st.sidebar.header("Filter Reports")
        selected_risk_tier = st.sidebar.multiselect("Filter by Risk Tier", audit_df['risk_tier'].unique())

        # Filter by residual PHI types
        all_residual_types = sorted(
            list(set(item for sublist in audit_df['residual_phi'] if isinstance(sublist, list) for item in sublist)))
        selected_residual_type = st.sidebar.multiselect("Filter by Residual PHI Type", all_residual_types)

        filtered_df = audit_df.copy()
        if selected_risk_tier:
            filtered_df = filtered_df[filtered_df['risk_tier'].isin(selected_risk_tier)]
        if selected_residual_type:
            filtered_df = filtered_df[
                filtered_df['residual_phi'].apply(lambda x: any(item in x for item in selected_residual_type))]

        st.write(f"Showing {len(filtered_df)} filtered reports.")
        st.dataframe(filtered_df[['note_id', 'risk_tier', 'qid_score', 'semantic_leakage', 'residual_phi']].head(10))

        # --- Basic Visualizations of Aggregate Data ---
        st.subheader("Aggregate Statistics & Visuals")
        if not filtered_df.empty:
            st.write("**Risk Tier Distribution (Filtered):**")
            fig1, ax1 = plt.subplots(figsize=(8, 4))
            sns.countplot(x='risk_tier', data=filtered_df, palette='viridis',
                          order=filtered_df['risk_tier'].value_counts().index, ax=ax1)
            ax1.set_title('Distribution of Risk Tiers')
            ax1.set_xlabel('Risk Tier')
            ax1.set_ylabel('Number of Notes')
            st.pyplot(fig1)

            st.write("**QID Score vs. Semantic Leakage (Filtered):**")
            fig2, ax2 = plt.subplots(figsize=(10, 6))
            sns.scatterplot(x='qid_score', y='semantic_leakage', hue='risk_tier', data=filtered_df, palette='coolwarm',
                            s=100, alpha=0.7, ax=ax2)
            ax2.set_title('QID Uniqueness vs. Semantic Leakage')
            ax2.set_xlabel('QID Uniqueness Score')
            ax2.set_ylabel('Semantic Leakage')
            st.pyplot(fig2)
        else:
            st.write("No data to display aggregate visuals.")

    st.subheader("5. Export Reports")
    # Export current processed note as JSON
    st.download_button(
        label="Download Current Note Audit Report (JSON)",
        data=json.dumps(AUDIT_REPORTS_DIR, indent=2),
        file_name=f"{patient_id}_audit_report.json",
        mime="application/json"
    )

    # Export all filtered audit reports as a single JSON list
    if not filtered_df.empty:
        st.download_button(
            label="Download All Filtered Audit Reports (JSON)",
            data=filtered_df.to_json(orient='records', indent=2),
            file_name="filtered_audit_reports.json",
            mime="application/json"
        )

    st.info("Pipeline executed. Check results above.")


# --- Streamlit App Layout ---
st.set_page_config(layout="wide", page_title="PHI De-identification & Risk Analyzer")

st.title("PHI De-identification and Privacy Risk Analyzer 🔒📊")

# Initialize components once
components = load_configs_and_models()

st.sidebar.header("Upload Clinical Note")
uploaded_file = st.sidebar.file_uploader("Choose a .txt file", type="txt")

if uploaded_file is not None:
    raw_text_input = uploaded_file.read().decode("utf-8")
    patient_id_input = st.sidebar.text_input("Enter Patient ID (for consistency)",
                                             f"uploaded_note_{uploaded_file.name.replace('.txt', '')}")

    st.sidebar.markdown("---")
    if st.sidebar.button("Run De-identification & Audit"):
        with st.spinner("Processing note and running audit..."):
            run_deid_pipeline_and_audit(raw_text_input, components, patient_id_input)
else:
    st.info("Upload a clinical note (.txt) to begin de-identification and risk analysis.")

st.markdown("---")
st.markdown("### Project Overview")
st.write(
    "This tool demonstrates a comprehensive pipeline for de-identifying clinical notes, evaluating privacy risks, and assessing data utility.")
st.write(
    "It includes synthetic data generation, hybrid PHI detection, various substitution strategies, and adversarial risk simulation.")

st.markdown("---")
st.markdown("### Key Metrics Explained")
st.markdown("""
-   **PHI F1-Score:** Measures the accuracy of PHI detection (higher is better).
-   **QID Uniqueness Score:** Estimates re-identification risk based on quasi-identifiers (lower is better for privacy).
-   **Semantic Leakage:** Cosine similarity between original and substituted text (lower is better for privacy).
-   **MLM Predictability:** How easily original PHI can be guessed from context (lower is better for privacy).
-   **Membership Inference Risk:** Likelihood of attributing de-identified note to original dataset (lower is better for privacy).
-   **Token Count Delta:** Change in text length after substitution (lower is better for structural utility).
-   **Clinical Concept Retention:** Proportion of key medical concepts preserved (higher is better for utility).
""")
