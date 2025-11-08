import pandas as pd
from datetime import datetime
import random


def parse_date(date_str):
    """
    Parse a date string in DD/MM/YYYY format to a datetime object.
    If parsing fails, returns None.
    """
    if pd.isna(date_str):
        return None
    try:
        return datetime.strptime(date_str, "%d/%m/%Y")
    except Exception:
        return None


def calculate_age(dob, reference_date=None):
    """
    Calculate age in years at reference_date.
    If reference_date is None, use today.
    """
    if dob is None:
        return None
    if reference_date is None:
        reference_date = datetime.today()
    age = reference_date.year - dob.year - ((reference_date.month, reference_date.day) < (dob.month, dob.day))
    return age


def _generate_age():
    return random.randint(18, 90)