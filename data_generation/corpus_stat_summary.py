import json
from collections import Counter, defaultdict


def corpus_stat_summary(input_jsonl_path):
    phi_type_counts = Counter()
    qid_tuples = defaultdict(int)
    template_counts = Counter()

    with open(input_jsonl_path, 'r') as f:
        data = json.load(f)

    for note in data:
        template = note.get('metadata', {}).get('template_name', 'unknown')
        template_counts[template] += 1

        qid = tuple(note.get('metadata', {}).get('qid_tuple', []))
        qid_tuples[qid] += 1

        for span in note.get('phi_spans', []):
            phi_type_counts[span['phi_type']] += 1

    print("Template counts:")
    for k, v in template_counts.items():
        print(f"{k}: {v}")

    print("\nPHI type counts:")
    for k, v in phi_type_counts.most_common():
        print(f"{k}: {v}")

    print("\nUnique QID tuples:", len(qid_tuples))
    print("Most common QIDs:")
    for k, v in sorted(qid_tuples.items(), key=lambda x: -x[1])[:10]:
        print(f"{k}: {v}")


if __name__ == "__main__":
    # Provide your path here
    corpus_stat_summary('../output/all_synthetic_notes.json')
