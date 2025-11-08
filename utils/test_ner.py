from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import torch


def test_ner_model(model_name_or_path="../phi_detection/models/finetuned_bert_ner"):
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForTokenClassification.from_pretrained(model_name_or_path)

    device = 0 if torch.cuda.is_available() else -1

    ner_pipeline = pipeline(
        "ner",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple",
        device=device
    )

    text = ("Progress Note - 2023-01-04\n\nPatient Zayed Naidu is currently under care at Tri-state Memorial Hospital."
            "\n\nThe patient's current diagnoses include 224299000.0 (Crohn's disease) and 160903007.0"
            " (Unknown diagnosis).\n\nCurrent medications include Acetonazole and Dextrovir.\n\n"
            "Nurse Alice Smith reported no new complaints since last visit.\n\nNext follow-up scheduled for 2023-01-15."
            "\n\nSigned, Dr. Lee.\n\nPatient to follow up as scheduled.\n")

    results = ner_pipeline(text)

    print(f"Aggregated NER results ({len(results)} entities):")
    for ent in results:
        print(f"  Entity: {ent['entity_group']}, Text: '{ent['word']}', "
              f"Start: {ent['start']}, End: {ent['end']}, Score: {ent['score']:.3f}")


if __name__ == "__main__":
    test_ner_model()




# def test_ner_model(model_name_or_path="emilyalsentzer/Bio_ClinicalBERT"):