import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from collections import Counter, defaultdict

def build_phi_heatmap(corpus):
    """
    Build and plot a heatmap showing PHI type frequencies per note template.
    Input: list of notes, each with keys ['template_name', 'phi_spans']
    """
    matrix = defaultdict(Counter)
    for note in corpus:
        template = note.get('metadata', {}).get('template_name', 'unknown')
        for span in note.get('phi_spans', []):
            phi_type = span.get('phi_type', 'UNKNOWN')
            matrix[template][phi_type] += 1

    df = pd.DataFrame(matrix).T.fillna(0).astype(int)
    plt.figure(figsize=(12, 8))
    sns.heatmap(df, cmap="YlGnBu", annot=True, fmt='d')
    plt.title("PHI Span Type Distribution by Template")
    plt.ylabel("Template Name")
    plt.xlabel("PHI Type")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    import json
    with open('../output/all_synthetic_notes.json', 'r') as f:
        corpus = json.load(f)
    build_phi_heatmap(corpus)
