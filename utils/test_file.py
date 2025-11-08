import re

text = """Progress Note - 2023-01-04

Patient Zayed Naidu is currently under care at Tri-state Memorial Hospital.

The patient's current diagnoses include 224299000.0 (Crohn's disease) and 160903007.0 (Unknown diagnosis).

Current medications include Acetonazole and Dextrovir.

Nurse Alice Smith reported no new complaints since last visit.

Next follow-up scheduled for 2023-01-15.

Signed, Dr. Lee.

Patient to follow up as scheduled.
"""

pattern = r"\b\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b"

matches = re.findall(pattern, text)
print(matches)  # findall returns matched groups only, so use finditer to get exact matches

# To get full matches with finditer:
matches = [m.group(0) for m in re.finditer(pattern, text)]
print(matches)
