from django import forms


HOME_OWNERSHIP = [("RENT", "Rent"), ("OWN", "Own"), ("MORTGAGE", "Mortgage"), ("OTHER", "Other")]

LOAN_INTENTS = [
    ("PERSONAL", "Personal"),
    ("EDUCATION", "Education"),
    ("MEDICAL", "Medical"),
    ("VENTURE", "Venture"),
    ("HOMEIMPROVEMENT", "Home Improvement"),
    ("DEBTCONSOLIDATION", "Debt Consolidation"),
]

LOAN_GRADES = [(g, g) for g in "ABCDEFG"]
DEFAULT_HISTORY = [("Y", "Yes"), ("N", "No")]


class LoanApplicationForm(forms.Form):
    person_age = forms.FloatField(
        label="Age",
        min_value=18,
        max_value=100,
        initial=30,
        widget=forms.NumberInput(attrs={"class": "form-control"}),
    )
    person_income = forms.FloatField(
        label="Annual Income",
        min_value=0,
        initial=50000,
        widget=forms.NumberInput(attrs={"class": "form-control"}),
    )
    person_home_ownership = forms.ChoiceField(
        label="Home Ownership",
        choices=HOME_OWNERSHIP,
        widget=forms.Select(attrs={"class": "form-select"}),
    )
    person_emp_length = forms.FloatField(
        label="Employment Length (years)",
        min_value=0,
        max_value=50,
        initial=5,
        widget=forms.NumberInput(attrs={"class": "form-control"}),
    )
    loan_intent = forms.ChoiceField(
        label="Loan Intent",
        choices=LOAN_INTENTS,
        widget=forms.Select(attrs={"class": "form-select"}),
    )
    loan_grade = forms.ChoiceField(
        label="Loan Grade",
        choices=LOAN_GRADES,
        widget=forms.Select(attrs={"class": "form-select"}),
    )
    loan_amnt = forms.FloatField(
        label="Loan Amount",
        min_value=0,
        initial=10000,
        widget=forms.NumberInput(attrs={"class": "form-control"}),
    )
    loan_int_rate = forms.FloatField(
        label="Interest Rate (%)",
        min_value=0,
        initial=10.5,
        widget=forms.NumberInput(attrs={"class": "form-control"}),
    )
    loan_percent_income = forms.FloatField(
        label="Loan % of Income",
        min_value=0,
        max_value=1,
        initial=0.2,
        widget=forms.NumberInput(attrs={"class": "form-control", "step": "0.01"}),
    )
    cb_person_default_on_file = forms.ChoiceField(
        label="Previous Default",
        choices=DEFAULT_HISTORY,
        widget=forms.Select(attrs={"class": "form-select"}),
    )
    cb_person_cred_hist_length = forms.FloatField(
        label="Credit History Length (years)",
        min_value=0,
        initial=5,
        widget=forms.NumberInput(attrs={"class": "form-control"}),
    )


class BatchPredictionForm(forms.Form):
    csv_file = forms.FileField(
        label="CSV file with applicant data",
        widget=forms.FileInput(attrs={"class": "form-control", "accept": ".csv"}),
    )
