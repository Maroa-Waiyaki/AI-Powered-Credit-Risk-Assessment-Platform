import time

import httpx
from django.conf import settings
from django.core.management.base import BaseCommand


SAMPLES = [
    {
        "person_age": 24,
        "person_income": 46000,
        "person_home_ownership": "RENT",
        "person_emp_length": 3,
        "loan_intent": "PERSONAL",
        "loan_grade": "B",
        "loan_amnt": 8000,
        "loan_int_rate": 9.5,
        "loan_percent_income": 0.17,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 4,
    },
    {
        "person_age": 35,
        "person_income": 120000,
        "person_home_ownership": "MORTGAGE",
        "person_emp_length": 10,
        "loan_intent": "HOMEIMPROVEMENT",
        "loan_grade": "A",
        "loan_amnt": 15000,
        "loan_int_rate": 7.0,
        "loan_percent_income": 0.12,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 12,
    },
    {
        "person_age": 42,
        "person_income": 38000,
        "person_home_ownership": "RENT",
        "person_emp_length": 2,
        "loan_intent": "DEBTCONSOLIDATION",
        "loan_grade": "D",
        "loan_amnt": 18000,
        "loan_int_rate": 14.5,
        "loan_percent_income": 0.47,
        "cb_person_default_on_file": "Y",
        "cb_person_cred_hist_length": 8,
    },
    {
        "person_age": 29,
        "person_income": 65000,
        "person_home_ownership": "OWN",
        "person_emp_length": 6,
        "loan_intent": "VENTURE",
        "loan_grade": "C",
        "loan_amnt": 12000,
        "loan_int_rate": 11.0,
        "loan_percent_income": 0.18,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 7,
    },
    {
        "person_age": 55,
        "person_income": 25000,
        "person_home_ownership": "RENT",
        "person_emp_length": 1,
        "loan_intent": "MEDICAL",
        "loan_grade": "E",
        "loan_amnt": 9000,
        "loan_int_rate": 16.0,
        "loan_percent_income": 0.36,
        "cb_person_default_on_file": "Y",
        "cb_person_cred_hist_length": 20,
    },
]


class Command(BaseCommand):
    help = "Send a few sample applications to the prediction API to seed demo data"

    def handle(self, *args, **options):
        url = f"{settings.API_URL}/predict"
        # wait for API to come up
        for _ in range(30):
            try:
                r = httpx.get(f"{settings.API_URL}/health", timeout=2)
                if r.status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(1)

        for app in SAMPLES:
            try:
                r = httpx.post(url, json=app, timeout=30)
                r.raise_for_status()
                self.stdout.write(self.style.SUCCESS(f"Created prediction {r.json()['id']}"))
            except Exception as e:
                self.stderr.write(self.style.WARNING(f"Failed to create demo prediction: {e}"))
