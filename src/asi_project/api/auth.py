"""Autoryzacja API tokenem API_KEY w nagłówku."""

import hmac
from typing import Annotated

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

API_KEY_HEADER_NAME = "X-API-Key"

api_key_header = APIKeyHeader(name=API_KEY_HEADER_NAME, auto_error=False)


def require_api_key(
    request: Request,
    provided_key: Annotated[str | None, Security(api_key_header)] = None,
) -> None:
    """Weryfikuje nagłówek `X-API-Key` względem skonfigurowanego `API_KEY`.

    Brak tokenu, niepoprawny token lub brak skonfigurowanego `API_KEY` zwraca 401.
    """
    expected_key = (getattr(request.app.state, "api_key", "") or "").strip()
    candidate = (provided_key or "").strip()
    if not expected_key or not candidate or not hmac.compare_digest(candidate, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )
