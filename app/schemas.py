from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, ConfigDict, Field


class LoanApplication(BaseModel):
    person_age: Optional[float] = Field(default=None, ge=18, le=100)
    person_income: Optional[float] = Field(default=None, ge=0)
    person_home_ownership: Optional[str] = Field(default=None)
    person_emp_length: Optional[float] = Field(default=None, ge=0, le=50)
    loan_intent: Optional[str] = Field(default=None)
    loan_grade: Optional[str] = Field(default=None)
    loan_amnt: Optional[float] = Field(default=None, ge=0)
    loan_int_rate: Optional[float] = Field(default=None, ge=0)
    loan_percent_income: Optional[float] = Field(default=None, ge=0, le=1)
    cb_person_default_on_file: Optional[str] = Field(default=None)
    cb_person_cred_hist_length: Optional[float] = Field(default=None, ge=0)


class PredictionResponse(LoanApplication):
    model_config = ConfigDict(protected_namespaces=())

    id: Optional[int] = None
    created_at: Optional[datetime] = None
    probability: float
    risk_level: str
    recommendation: str
    explanation: List[dict]
    model_name: str
    model_version: str


class BatchPredictionRequest(BaseModel):
    applications: List[LoanApplication]
