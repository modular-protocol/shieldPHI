import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import numpy as np


def clean_entity_text(text):
    return text.strip(" \n\t.,;:'\"[](){}")

def manual_aggregate(tokens, labels, scores, min_conf=0.6):
    entities = []
    current_entity = None

    for i, (tok, label, score) in enumerate(zip(tokens, labels, scores)):
        if score < min_conf:
            # Skip low confidence tokens, close cur entity if exists
            if current_entity:
                entities.append(current_entity)
                current_entity = None
            continue

        if label.startswith("B-"):
            if current_entity:
                entities.append(current_entity)
            current_entity = {
                "label": label[2:],
                "tokens": [tok],
                "start": i,
                "end": i + 1,
                "scores": [score]
            }
        elif label.startswith("I-") and current_entity and label[2:] == current_entity["label"]:
            current_entity["tokens"].append(tok)
            current_entity["end"] = i + 1
            current_entity["scores"].append(score)
        else:
            if current_entity:
                entities.append(current_entity)
                current_entity = None
    if current_entity:
        entities.append(current_entity)

    # Merge tokens with ## prefix; average scores; clean text
    for ent in entities:
        text = ent["tokens"][0]
        for t in ent["tokens"][1:]:
            if t.startswith("##"):
                text += t[2:]
            else:
                text += " " + t
        ent["text"] = clean_entity_text(text)
        ent["avg_score"] = sum(ent["scores"]) / len(ent["scores"])
        del ent["tokens"]
        del ent["scores"]

    return entities



def ner_inference_manual_agg(model_path, text):
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
    else:
        device = torch.device('cpu')

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(model_path).to(device)

    # Tokenize input
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
    output = model(**inputs)

    logits = output.logits
    predictions = torch.argmax(logits, dim=-1).cpu().numpy()[0]
    probs = torch.softmax(logits, dim=-1).cpu().detach().numpy()[0]

    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

    labels = [model.config.id2label[pred] for pred in predictions]
    scores = [probs[i][pred] for i, pred in enumerate(predictions)]

    entities = manual_aggregate(tokens, labels, scores)

    return entities


if __name__ == "__main__":
    model_path = "../phi_detection-gaveerror-testforflask/models/bio_clinical_bert_ner_9_7_2025"
    sample_text = "Patient Alice Smith was seen by Dr. John Doe at Mayo Clinic on 2023-01-04."

    ents = ner_inference_manual_agg(model_path, sample_text)
    print(f"Detected {len(ents)} entities:")
    for e in ents:
        print(f"Entity: {e['label']}, Text: '{e['text']}', Avg Score: {e['avg_score']:.3f}")

