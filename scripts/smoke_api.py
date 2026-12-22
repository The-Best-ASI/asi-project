"""Wspólny smoke test API: /healthz, /predict i zapis predykcji.

Użycie (API_KEY i DATABASE_URL z .env lub ze środowiska):
    python scripts/smoke_api.py                              # kontener na tym komputerze
    python scripts/smoke_api.py --url https://adres-uslugi   # inny adres, np. Cloud Run w S6
"""
# ^^ Cheat sheet by Opus 5.6 ^^

import argparse
import sys
from typing import Any

import httpx
import pandas as pd

from asi_project.api.auth import API_KEY_HEADER_NAME
from asi_project.api.schemas import PredictResponse
from asi_project.api.settings import Settings
from asi_project.config import load_project_config


def sample_payload() -> dict[str, Any]:
    """Zwraca pierwszy wiersz próbki CI jako payload dla /predict."""
    config = load_project_config()
    df = pd.read_csv(config.ci_sample_path)
    return df[list(config.model_features)].iloc[0].dropna().to_dict()


def count_records(database_url: str) -> int:
    """Zwraca liczbę predykcji zapisanych w bazie."""
    return len(pd.read_sql("SELECT id FROM predictions", database_url))


# Opus 5.6 wrote most of the function below, also crucially it debugged the function, but I can explain it.
def run_smoke_test(client: httpx.Client, api_key: str, database_url: str) -> dict[str, Any]:
    """Sprawdza /healthz, autoryzację, /predict i zapis rekordu w trybie sql.

    Każdy błąd przerywa skrypt wyjątkiem — jeśli funkcja zwróci wynik, wszystko działa.
    """
    # 1. Czy API żyje? raise_for_status() przerywa skrypt, gdy serwer odpowie błędem, np. 500.
    health = client.get("/healthz").raise_for_status().json()
    payload = sample_payload()

    # 2. Bez klucza API ma odmówić — tutaj 401 to poprawny wynik, a nie błąd.
    unauthorized = client.post("/predict", json=payload)
    if unauthorized.status_code != 401:
        raise ValueError(f"/predict bez tokenu: oczekiwano 401, jest {unauthorized.status_code}.")

    # 3. Ile predykcji jest w bazie przed testem? W trybie disabled nie ma czego liczyć.
    sql = health["persistence"] == "sql"
    before = count_records(database_url) if sql else 0

    # 4. Z kluczem API ma zwrócić predykcję — model_validate() sprawdza pola i typy odpowiedzi.
    response = client.post("/predict", json=payload, headers={API_KEY_HEADER_NAME: api_key})
    result = PredictResponse.model_validate(response.raise_for_status().json())

    # 5. API samo zapisuje każdą predykcję, więc w bazie ma być dokładnie o jeden rekord więcej.
    if sql and count_records(database_url) != before + 1:
        raise ValueError("Predykcja nie została zapisana w bazie (tryb sql).")

    # Tryb zapisu i wszystkie pola odpowiedzi w jednym słowniku — main() tylko je wypisuje.
    return {"persistence": health["persistence"], **result.model_dump()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wspólny smoke test API.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Adres usługi.")
    args = parser.parse_args(argv)

    settings = Settings()
    with httpx.Client(base_url=args.url, timeout=60) as client:
        res = run_smoke_test(client, settings.api_key_value, settings.database_url)
    print(f"SMOKE TEST OK ({args.url})")
    for key, value in res.items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
