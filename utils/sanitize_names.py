import re
import pandas as pd


def sanitize_name(name: str) -> str:
    if pd.isna(name):
        return name
    # Remove all characters except A-Z and a-z
    clean_name = re.sub(r'[^A-Za-z]', '', name)
    # Optionally, capitalize the name (first letter uppercase)
    return clean_name.capitalize()
