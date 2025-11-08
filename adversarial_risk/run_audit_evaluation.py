import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any
from collections import Counter  # For counting residual PHI types

# --- CONFIGURATION ---
# IMPORTANT: Adjust this path to your actual audit reports directory
AUDIT_REPORTS_DIR = '../output/audit_reports'


# AUDIT_REPORTS_DIR = 'path/to/your/audit_reports_folder' # Example

# --- FUNCTIONS ---

def load_all_audit_reports(directory_path: str) -> List[Dict[str, Any]]:
    """
    Loads all JSON audit reports from a specified directory.

    Args:
        directory_path: The path to the directory containing audit report JSON files.

    Returns:
        A list of dictionaries, where each dictionary is an audit report.
    """
    all_reports = []
    if not os.path.exists(directory_path):
        print(f"Error: Directory not found at {directory_path}")
        return []

    print(f"Loading audit reports from: {directory_path}")
    for filename in os.listdir(directory_path):
        if filename.endswith(".json"):
            filepath = os.path.join(directory_path, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    report = json.load(f)
                    all_reports.append(report)
            except json.JSONDecodeError as e:
                print(f"Warning: Could not parse JSON from {filename}: {e}")
            except Exception as e:
                print(f"Warning: An unexpected error occurred while loading {filename}: {e}")
    print(f"Successfully loaded {len(all_reports)} audit reports.")
    return all_reports


def preprocess_audit_data(reports: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Converts a list of audit report dictionaries into a Pandas DataFrame
    and performs basic preprocessing.

    Args:
        reports: A list of audit report dictionaries.

    Returns:
        A Pandas DataFrame.
    """
    if not reports:
        return pd.DataFrame()  # Return empty DataFrame if no reports

    df = pd.DataFrame(reports)

    # Ensure numeric columns are of float type, filling missing with 0.0
    numeric_cols = ['qid_score', 'semantic_leakage', 'mlm_predictability', 'membership_inference_score']
    for col in numeric_cols:
        if col not in df.columns:
            df[col] = 0.0  # Add column if missing
        else:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

    # Ensure 'risk_tier' is categorical for better plotting
    if 'risk_tier' in df.columns:
        risk_order = ['low', 'medium', 'high']
        df['risk_tier'] = pd.Categorical(df['risk_tier'], categories=risk_order, ordered=True)
    else:
        df['risk_tier'] = 'unknown'  # Default if column is missing

    # For residual_phi, flatten the list for overall counts
    if 'residual_phi' in df.columns:
        df['residual_phi_flat'] = df['residual_phi'].apply(lambda x: x if isinstance(x, list) else [])
    else:
        df['residual_phi_flat'] = [[]] * len(df)  # Empty list if column missing

    return df


def plot_risk_tier_distribution(df: pd.DataFrame):
    """
    Generates a bar chart showing the distribution of risk tiers.
    """
    if df.empty:
        print("No data to plot for risk tier distribution.")
        return

    plt.figure(figsize=(8, 6))
    sns.countplot(x='risk_tier', data=df, palette='viridis', order=['low', 'medium', 'high'])
    plt.title('Distribution of Risk Tiers Across Notes')
    plt.xlabel('Risk Tier')
    plt.ylabel('Number of Notes')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()


def plot_scores_scatterplot(df: pd.DataFrame):
    """
    Generates a scatter plot of QID Score vs. Semantic Leakage, colored by Risk Tier.
    """
    if df.empty or 'qid_score' not in df.columns or 'semantic_leakage' not in df.columns:
        print("Not enough data to plot scores scatterplot.")
        return

    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        x='qid_score',
        y='semantic_leakage',
        hue='risk_tier',
        data=df,
        palette='coolwarm',
        s=100,  # size of points
        alpha=0.7
    )
    plt.title('QID Uniqueness vs. Semantic Leakage by Risk Tier')
    plt.xlabel('QID Uniqueness Score (Higher = More Unique)')
    plt.ylabel('Semantic Leakage (Higher = More Similar)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(title='Risk Tier')
    plt.tight_layout()
    plt.show()


def plot_residual_phi_breakdown(df: pd.DataFrame):
    """
    Generates a bar chart showing the breakdown of most common residual PHI types.
    """
    if df.empty or 'residual_phi_flat' not in df.columns:
        print("No data to plot for residual PHI breakdown.")
        return

    # Flatten the list of residual_phi_flat lists
    all_residual_phi_types = [item for sublist in df['residual_phi_flat'] for item in sublist]

    if not all_residual_phi_types:
        print("No residual PHI types found in any reports to plot.")
        return

    phi_type_counts = Counter(all_residual_phi_types)
    phi_type_df = pd.DataFrame(phi_type_counts.items(), columns=['PHI Type', 'Count'])
    phi_type_df = phi_type_df.sort_values('Count', ascending=False)

    plt.figure(figsize=(12, 7))
    sns.barplot(x='Count', y='PHI Type', data=phi_type_df, palette='mako')
    plt.title('Count of Residual PHI Types Across All Notes')
    plt.xlabel('Number of Occurrences')
    plt.ylabel('PHI Type')
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()


# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # Load all audit reports
    reports_data = load_all_audit_reports(AUDIT_REPORTS_DIR)

    if reports_data:
        # Preprocess data into a DataFrame
        audit_df = preprocess_audit_data(reports_data)

        # Generate visualizations
        print("\nGenerating Visualizations...")
        plot_risk_tier_distribution(audit_df)
        plot_scores_scatterplot(audit_df)
        plot_residual_phi_breakdown(audit_df)
        print("Visualizations generated. Close the plot windows to continue.")
    else:
        print("No audit reports loaded. Please check the AUDIT_REPORTS_DIR path and file contents.")
