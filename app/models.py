from sqlalchemy import Column, DateTime, Float, Integer, JSON, String
from sqlalchemy.sql import func

from app.db import Base


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), index=True)
    model_name = Column(String(128), default="CreditRiskXGBoost")
    model_version = Column(String(32), default="1.0.0")
    input_data = Column(JSON, nullable=False)
    probability = Column(Float, nullable=False)
    risk_level = Column(String(16), nullable=False, index=True)
    recommendation = Column(String(16), nullable=False)
    explanation = Column(JSON)
