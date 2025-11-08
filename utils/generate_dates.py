from datetime import datetime, timedelta
import random


def parse_date(date_str):
    try:
        return datetime.strptime(date_str, "%Y-%m-%d")
    except:
        return datetime.today()


def generate_dates_relative(admission_date_str):
    admission_date = parse_date(admission_date_str)

    discharge_date = admission_date + timedelta(days=random.randint(3, 10))
    followup_date = discharge_date + timedelta(days=random.randint(7, 30))
    note_date = admission_date + timedelta(days=random.randint(1, 5))
    referral_date = admission_date + timedelta(days=random.randint(1, 3))
    consultation_date = referral_date + timedelta(days=random.randint(1, 7))
    surgery_date = admission_date + timedelta(days=random.randint(2, 6))

    return {
        'ADMISSION_DATE': admission_date.strftime("%Y-%m-%d"),
        'DISCHARGE_DATE': discharge_date.strftime("%Y-%m-%d"),
        'FOLLOWUP_DATE': followup_date.strftime("%Y-%m-%d"),
        'NOTE_DATE': note_date.strftime("%Y-%m-%d"),
        'REFERRAL_DATE': referral_date.strftime("%Y-%m-%d"),
        'CONSULTATION_DATE': consultation_date.strftime("%Y-%m-%d"),
        'SURGERY_DATE': surgery_date.strftime("%Y-%m-%d"),
    }
