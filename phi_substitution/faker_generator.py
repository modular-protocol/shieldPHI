from faker import Faker

fake = Faker()


class FakerGenerator:
    def __init__(self):
        Faker.seed(42)
        self.cache = {}

    def generate(self, phi_type, original_value=None):
        if phi_type.upper() in ["NAME", "PATIENT_NAME", "FIRST_NAME", "LAST_NAME", "PROVIDER"]:
            return fake.name()
        elif phi_type.upper() == "FACILITY":
            return fake.company() + " Hospital"
        elif phi_type.upper() in ["ADDRESS", "LOCATION", "CITY", "BIRTHPLACE", "GEOGRAPHIC_LOCATION"]:
            return fake.address().replace("\n", ", ")
        elif phi_type.upper() == "ZIP_CODE" or phi_type.upper() == "ZIP_CODE_US":
            return fake.zipcode()
        elif phi_type.upper() == "PHONE":
            return fake.phone_number()
        elif phi_type.upper() == "DATE" or phi_type.upper() == "DATE_ISO":
            return fake.date()  # ISO format by default
        elif phi_type.upper() == "EMAIL":
            return fake.email()
        elif phi_type.upper() == "OCCUPATION":
            return fake.job()
        else:
            # Default fallback mask
            return "***"

    def generate_consistent(self, patient_id, phi_type, original_value):
        key = (patient_id, phi_type, original_value)
        if key not in self.cache:
            self.cache[key] = self.generate(phi_type, original_value)
        return self.cache[key]
