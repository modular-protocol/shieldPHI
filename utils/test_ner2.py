from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import torch

from transformers import pipeline

model_name_or_path = "../phi_detection-gaveerror-testforflask/models/bio_clinical_bert_ner_9_7_2025"

tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
model = AutoModelForTokenClassification.from_pretrained(model_name_or_path)
device = 0 if torch.cuda.is_available() else -1

ner = pipeline(
    "ner",
    model=model,
    tokenizer=tokenizer,
    # aggregation_strategy="simple",
    device=device
)

text = "Consultation Note\n\nConsultant: Dr. Brown\n\nDate of consultation: 2023-01-04\n\nPatient Pradeep Delacruz referred for evaluation of 40055000.0 (Migraine) and 224299000.0 (Crohn's disease).\n.\n\nSummary: Reviewed patient's MRI scans; no abnormalities detected.\n\nRecommendations: Physical therapy and routine monitoring.\n\nDr. Brown expects follow-up in 1 week.\n\nPatient to follow up as scheduled."
print(ner(text))
# print(tokenizer)