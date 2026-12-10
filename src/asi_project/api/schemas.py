"""Schematy Pydantic dla kontraktu API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

PersistenceMode = Literal["sql", "disabled"]


class HealthResponse(BaseModel):
    """Odpowiedź endpointu diagnostycznego GET /healthz."""

    status: Literal["ok"]
    model_version: str = Field(..., min_length=1)
    persistence: PersistenceMode


class PredictRequest(BaseModel):
    """Schemat wejścia POST /predict zgodny z ALLOWED FEATURES w project.yaml."""

    model_config = ConfigDict(populate_by_name=True)

    current_loan_amount: float = Field(..., gt=0, alias="Current Loan Amount")
    credit_score: float | None = Field(default=None, ge=0, alias="Credit Score")
    annual_income: float | None = Field(default=None, gt=0, alias="Annual Income")
    monthly_debt: float = Field(..., ge=0, alias="Monthly Debt")
    years_of_credit_history: float = Field(..., ge=0, alias="Years of Credit History")
    months_since_last_delinquent: float | None = Field(
        default=None, ge=0, alias="Months since last delinquent"
    )
    number_of_open_accounts: int = Field(..., ge=0, alias="Number of Open Accounts")
    number_of_credit_problems: int = Field(..., ge=0, alias="Number of Credit Problems")
    current_credit_balance: float = Field(..., ge=0, alias="Current Credit Balance")
    maximum_open_credit: float | None = Field(default=None, ge=0, alias="Maximum Open Credit")
    bankruptcies: int | None = Field(default=None, ge=0, alias="Bankruptcies")
    tax_liens: int | None = Field(default=None, ge=0, alias="Tax Liens")

    term: str = Field(..., min_length=1, alias="Term")
    years_in_current_job: str | None = Field(default=None, alias="Years in current job")
    home_ownership: str = Field(..., min_length=1, alias="Home Ownership")
    purpose: str = Field(..., min_length=1, alias="Purpose")


class PredictResponse(BaseModel):
    """Odpowiedź endpointu POST /predict."""

    prediction: int = Field(..., ge=0, le=1)
    positive_probability: float = Field(..., ge=0.0, le=1.0)
    model_version: str = Field(..., min_length=1)
