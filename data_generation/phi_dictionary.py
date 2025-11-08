import pandas as pd
import random
from utils.calculate_age import _generate_age
from utils.sanitize_names import sanitize_name
from faker import Faker

fake = Faker()


class PHIDictionaries:
    def __init__(self, ssa_first_csv, ssa_last_csv, hospitals_csv, meds_csv,
                 facility_source='default_dataset', address_source='default_dataset'):
        self.ssa_first_names = self.load_ssa_first_names(ssa_first_csv)
        self.ssa_last_names = self.load_ssa_last_names(ssa_last_csv)
        self.hospitals = self.load_hospitals(hospitals_csv)
        self.medications = self.load_medications(meds_csv)
        self.last_names = ['Smith', 'Johnson', 'Brown', 'Williams', 'Jones']  # fallback
        self.facility_source = facility_source
        self.address_source = address_source

        # Store referential consistency maps per patient_id
        self.patient_phi_cache = {}

    def load_ssa_first_names(self, path):
        df = pd.read_csv(path)
        df = df[:1000]
        first_name = df['forename'].dropna().apply(sanitize_name).tolist()
        first_name = [n for n in first_name if n]
        # Assuming column 'forename'
        return first_name

    def load_ssa_last_names(self, path):
        df = pd.read_csv(path)
        df = df[:1000]
        last_name = df['surname'].dropna().apply(sanitize_name).tolist()
        last_name = [n for n in last_name if n]
        # Assuming column 'surname'
        return last_name

    def load_hospitals(self, path):
        df = pd.read_csv(path)
        # Assuming column 'HospitalName'
        return df['FacilityName'].dropna().tolist()

    def load_medications(self, path):
        df = pd.read_csv(path)
        # Assuming column 'MedicationName'
        return df['MedicationName'].dropna().tolist()

    def sample_patient_name(self):
        return random.choice(self.ssa_first_names)

    def sample_last_name(self):
        return random.choice(self.ssa_last_names)

    def sample_hospital(self):
        return random.choice(self.hospitals)

    def sample_medication(self):
        return random.choice(self.medications)

    def get_or_generate_ids(self, patient_id):
        """
        Generate or retrieve from cache a consistent set of IDs per patient.
        Returns a dict with keys:
        SSN, BIRTHPLACE, ADDRESS, ZIP_CODE, DRIVERS_LICENSE, PASSPORT_NUMBER
        """
        if patient_id in self.patient_phi_cache:
            return self.patient_phi_cache[patient_id]

        ids = {
            'SSN': fake.ssn(),
            'BIRTHPLACE': fake.city(),
            'ADDRESS': fake.street_address(),
            'ZIP_CODE': fake.zipcode(),
            'DRIVERS_LICENSE': fake.bothify(text='??########'),
            'PASSPORT_NUMBER': fake.bothify(text='??########'),
            'PHONE': f"+44-1{random.randint(100000000, 999999999)}",
            'AGE': _generate_age(),
        }
        self.patient_phi_cache[patient_id] = ids
        return ids

