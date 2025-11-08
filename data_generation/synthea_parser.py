import pandas as pd
import random
from datetime import datetime
from utils.calculate_age import parse_date, calculate_age  # Assuming these utilities are robust


def load_synthea_data(patients_csv, encounters_csv, conditions_csv):
    patients_df = pd.read_csv(patients_csv)
    encounters_df = pd.read_csv(encounters_csv)
    conditions_df = pd.read_csv(conditions_csv)
    return patients_df, encounters_df, conditions_df


def get_patient_data(patient_id, patients_df, encounters_df, conditions_df):
    patient = patients_df[patients_df['ID'] == patient_id].iloc[0]
    patient_encounters = encounters_df[encounters_df['PATIENT_ID'] == patient_id]
    patient_conditions = conditions_df[conditions_df['PATIENT_ID'] == patient_id]

    # --- Age Calculation ---
    dob_str = patient.get('BIRTHDATE') or patient.get('dob')
    dob = None
    if dob_str:
        try:
            dob = parse_date(dob_str)
        except Exception:
            pass  # dob remains None if parsing fails

    admission_date_str = None
    if not patient_encounters.empty:
        admission_date_str = patient_encounters.iloc[0].get('start', None)

    admission_date = None
    if admission_date_str:
        try:
            admission_date = datetime.strptime(admission_date_str[:10], "%Y-%m-%d")
        except Exception:
            pass  # admission_date remains None if parsing fails

    # Calculate age, default to a reasonable age if DOB/admission date is missing/invalid
    age = None
    if dob:
        age = calculate_age(dob, admission_date)  # calculate_age should handle None admission_date

    if age is None or age < 0 or age > 100:  # Default to a common age if calculated age is invalid
        age = random.randint(18, 65)  # Fallback to a valid, generic age

    # --- Gender Mapping ---
    gender = patient.get('GENDER')
    if gender is None or str(gender).strip() == '':
        gender = random.choice(['Male', 'Female'])
    else:
        gender = gender.upper()
        if gender == 'M':
            gender = 'Male'
        elif gender == 'F':
            gender = 'Female'
        else:
            gender = random.choice(['Male', 'Female'])

    # --- Admission Date for Templating ---
    # Ensure admission_date_val is always a string, even if original was None
    admission_date_val = admission_date_str if admission_date_str else '2023-01-01'

    # --- Conditions ---
    primary_condition = None
    secondary_condition = None
    if not patient_conditions.empty:
        conditions = patient_conditions['CODE'].tolist()
        if conditions:  # Ensure list is not empty
            primary_condition = conditions[0]
            if len(conditions) > 1:
                secondary_condition = conditions[1]

    # Fallback if no conditions found
    if primary_condition is None:
        primary_condition = 'Hypertension'  # Default if no conditions in Synthea data

    return {
        'AGE': age,
        'GENDER': gender,
        'ADMISSION_DATE': admission_date_val,
        'PRIMARY_CONDITION': primary_condition,
        'SECONDARY_CONDITION': secondary_condition,
        'patient_id': patient_id
    }

