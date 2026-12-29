"""Interfejs użytkownika Streamlit dla API predykcji ryzyka kredytowego"""

import os
from typing import Any

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://api:8000").rstrip("/")
API_KEY = os.getenv("API_KEY", "").strip()
API_KEY_HEADER = "X-API-Key"
PREDICT_TIMEOUT_SECONDS = 10.0

TERM_OPTIONS = ["Short Term", "Long Term"]
YEARS_IN_JOB_OPTIONS = [
    "",
    "< 1 year",
    "1 year",
    "2 years",
    "3 years",
    "4 years",
    "5 years",
    "6 years",
    "7 years",
    "8 years",
    "9 years",
    "10+ years",
]
HOME_OWNERSHIP_OPTIONS = ["Home Mortgage", "Rent", "Own Home", "HaveMortgage"]
PURPOSE_OPTIONS = [
    "Debt Consolidation",
    "Buy House",
    "Home Improvements",
    "Buy a Car",
    "Medical Bills",
    "Business Loan",
    "Take a Trip",
    "Major Purchase",
    "Moving",
    "Educational Expenses",
    "Wedding",
    "Vacation",
    "Renewable Energy",
    "small_business",
    "Other",
]


def _optional_float(value: float, enabled: bool) -> float | None:
    return float(value) if enabled else None


def _optional_int(value: int, enabled: bool) -> int | None:
    return int(value) if enabled else None


def call_predict_api(payload: dict[str, Any]) -> dict[str, Any]:
    headers = {API_KEY_HEADER: API_KEY}
    url = f"{API_URL}/predict"
    with httpx.Client(timeout=PREDICT_TIMEOUT_SECONDS) as client:
        response = client.post(url, json=payload, headers=headers)
        response.raise_for_status()
        return response.json()


def main() -> None:
    st.set_page_config(page_title="ASI Bank Loan Default Prediction", layout="centered")
    st.title("Predykcja ryzyka niewypłacalności kredytu")
    st.caption(f"Endpoint API: `{API_URL}/predict`")

    if not API_KEY:
        st.warning("Brak skonfigurowanej zmiennej `API_KEY` ")

    with st.form("predict_form"):
        st.subheader("Dane pożyczki i zatrudnienia")
        col1, col2 = st.columns(2)

        with col1:
            current_loan_amount = st.number_input(
                "Current Loan Amount", min_value=1.0, max_value=250000.0, step=1000.0
            )
            term = st.selectbox("Term", TERM_OPTIONS, index=0)
            home_ownership = st.selectbox("Home Ownership", HOME_OWNERSHIP_OPTIONS, index=0)
            purpose = st.selectbox("Purpose", PURPOSE_OPTIONS, index=0)
            years_in_current_job = st.selectbox(
                "Years in current job (opcjonalne)", YEARS_IN_JOB_OPTIONS, index=0
            )

        with col2:
            monthly_debt = st.number_input(
                "Monthly Debt", min_value=0.0, max_value=15000.0, step=500.0
            )
            years_of_credit_history = st.number_input(
                "Years of Credit History", min_value=0.0, max_value=15.0, step=0.5
            )
            number_of_open_accounts = st.number_input(
                "Number of open accounts", min_value=0, max_value=10, step=1
            )
            number_of_credit_problems = st.number_input(
                "Number of Credit Problems", min_value=0, value=0, step=1
            )
            current_credit_balance = st.number_input(
                "Current Credit Balance", min_value=0.0, max_value=200000.0, step=1000.0
            )

        st.subheader("Pola opcjonalne")
        opt_col1, opt_col2 = st.columns(2)

        with opt_col1:
            has_credit_score = st.checkbox("Podaj Credit Score", value=True)
            credit_score = st.number_input(
                "Credit Score",
                min_value=0.0,
                value=720.0,
                step=1.0,
                disabled=not has_credit_score,
            )

            has_annual_income = st.checkbox("Podaj Annual Income", value=True)
            annual_income = st.number_input(
                "Annual Income",
                min_value=1.0,
                value=1200000.0,
                step=10000.0,
                disabled=not has_annual_income,
            )

            has_months_delinquent = st.checkbox("Podaj months since last delinquent", value=False)
            months_since_last_delinquent = st.number_input(
                "Months since last delinquent",
                min_value=0.0,
                value=12.0,
                step=1.0,
                disabled=not has_months_delinquent,
            )

        with opt_col2:
            has_max_open_credit = st.checkbox("Podaj max open credit", value=True)
            maximum_open_credit = st.number_input(
                "Maximum open credit",
                min_value=0.0,
                value=400000.0,
                step=5000.0,
                disabled=not has_max_open_credit,
            )

            has_bankruptcies = st.checkbox("Podaj Bankruptcies", value=True)
            bankruptcies = st.number_input(
                "Bankruptcies",
                min_value=0,
                value=0,
                step=1,
                disabled=not has_bankruptcies,
            )

            has_tax_liens = st.checkbox("Podaj Tax Liens", value=True)
            tax_liens = st.number_input(
                "Tax Liens",
                min_value=0,
                value=0,
                step=1,
                disabled=not has_tax_liens,
            )

        submitted = st.form_submit_button("Wyślij do API", use_container_width=True)

    if not submitted:
        return

    if not API_KEY:
        st.error("Nie można wysłać zapytania: zmienna środowiskowa `API_KEY` jest pusta")
        return

    payload: dict[str, Any] = {
        "Current Loan Amount": float(current_loan_amount),
        "Credit Score": _optional_float(credit_score, has_credit_score),
        "Annual Income": _optional_float(annual_income, has_annual_income),
        "Monthly Debt": float(monthly_debt),
        "Years of Credit History": float(years_of_credit_history),
        "Months since last delinquent": _optional_float(
            months_since_last_delinquent, has_months_delinquent
        ),
        "Number of Open Accounts": int(number_of_open_accounts),
        "Number of Credit Problems": int(number_of_credit_problems),
        "Current Credit Balance": float(current_credit_balance),
        "Maximum Open Credit": _optional_float(maximum_open_credit, has_max_open_credit),
        "Bankruptcies": _optional_int(bankruptcies, has_bankruptcies),
        "Tax Liens": _optional_int(tax_liens, has_tax_liens),
        "Term": term,
        "Years in current job": years_in_current_job or None,
        "Home Ownership": home_ownership,
        "Purpose": purpose,
    }

    with st.spinner("Wysyłanie zapytania do API..."):
        try:
            result = call_predict_api(payload)
        except httpx.HTTPStatusError as exc:
            st.error(f"Błąd odpowiedzi API (HTTP {exc.response.status_code}): {exc.response.text}")
            return
        except httpx.RequestError as exc:
            st.error(f"Nie udało się połączyć z API ({API_URL}): {exc}")
            return

    prediction = int(result["prediction"])
    positive_probability = float(result["positive_probability"])
    model_version = result.get("model_version", "unknown")

    st.subheader("Wynik predykcji")
    res_col1, res_col2 = st.columns(2)

    with res_col1:
        st.metric("Etykieta (prediction)", f"{prediction}")
    with res_col2:
        st.metric("Prawdopodobieństwo klasy pozytywnej", f"{positive_probability:.2%}")

    st.progress(min(max(positive_probability, 0.0), 1.0))
    st.caption(f"Wersja modelu: {model_version}")


if __name__ == "__main__":
    main()
