
# PHI Label List - Must match your annotation schema (add all labels your dataset uses)
# Ensure consistent ordering: O first, then B- then I- for each type
LABEL_LIST = [
    "O",
    "B-PATIENT_NAME", "I-PATIENT_NAME",
    "B-PROVIDER", "I-PROVIDER",
    "B-FACILITY", "I-FACILITY",
    "B-OCCUPATION", "I-OCCUPATION",
    "B-RELATIVE", "I-RELATIVE",
    "B-DIAGNOSIS", "I-DIAGNOSIS",
    "B-MEDICATION", "I-MEDICATION",
    "B-PHONE", "I-PHONE",
    "B-SSN", "I-SSN",
    "B-FOLLOWUP_INSTRUCTION", "I-FOLLOWUP_INSTRUCTION",
    "B-ADDRESS", "I-ADDRESS",
    "B-ZIP_CODE", "I-ZIP_CODE", # Existing ZIP_CODE
    "B-SURGICAL_FINDINGS", "I-SURGICAL_FINDINGS",
    "B-SURGICAL_OUTCOME", "I-SURGICAL_OUTCOME",
    "B-DATE", "I-DATE", # Existing general DATE
    "B-AGE", "I-AGE",
    "B-EMAIL", "I-EMAIL",
    "B-FAX", "I-FAX",
    "B-MEDICAL_RECORD_NUMBER", "I-MEDICAL_RECORD_NUMBER",
    "B-HEALTH_PLAN_ID", "I-HEALTH_PLAN_ID",
    "B-ACCOUNT", "I-ACCOUNT",
    "B-LICENSE", "I-LICENSE", # Existing LICENSE
    "B-DEVICE", "I-DEVICE",
    "B-WEB_URL", "I-WEB_URL",
    "B-IP_ADDRESS", "I-IP_ADDRESS",
    "B-BIO_ID", "I-BIO_ID",
    "B-VEHICLE_ID", "I-VEHICLE_ID",
    "B-GEOGRAPHIC_LOCATION", "I-GEOGRAPHIC_LOCATION",
    "B-FOLLOWUP_PERIOD", "I-FOLLOWUP_PERIOD",

    # --- ADDED LABELS BASED ON YOUR LOGS ---
    "B-DATE_ISO", "I-DATE_ISO",
    "B-DATE_US", "I-DATE_US",
    "B-DRIVERS_LICENSE", "I-DRIVERS_LICENSE", # Specific DRIVERS_LICENSE
    "B-MRN", "I-MRN", # Medical Record Number
    "B-ZIP_CODE_US", "I-ZIP_CODE_US", # Specific US ZIP Code
    "B-PASSPORT_NUMBER", "I-PASSPORT_NUMBER", # Specific PASSPORT_NUMBER
    # Note: If your regex or dictionary detectors produce UK_POSTCODE or ZIP_CODE_CA,
    # you should add those as well (e.g., B-UK_POSTCODE, I-UK_POSTCODE).
]

LABEL_TO_ID = {label: idx for idx, label in enumerate(LABEL_LIST)}
ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}
