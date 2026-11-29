from __future__ import annotations

import os
from typing import Any

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

_bearer = HTTPBearer(auto_error=False)
_bearer_dependency = Depends(_bearer)


def verify_google_token(token: str, client_id: str) -> dict[str, Any]:
    """Verify a Google OpenID Connect ID token against this app's web client ID."""
    from google.auth.transport.requests import Request
    from google.oauth2 import id_token

    claims = id_token.verify_oauth2_token(token, Request(), audience=client_id)
    if claims.get("iss") not in {"accounts.google.com", "https://accounts.google.com"}:
        raise ValueError("Unexpected Google token issuer.")
    return dict(claims)


def _auth_required() -> bool:
    return os.getenv("RESEARCH_AUTH_REQUIRED", "false").strip().lower() in {
        "1", "true", "yes", "on"
    }


def require_authenticated_user(
    credentials: HTTPAuthorizationCredentials | None = _bearer_dependency,
) -> dict[str, Any] | None:
    """Verify Google-issued bearer ID tokens when production auth is enabled.

    Local development remains frictionless by default. Production must set
    RESEARCH_AUTH_REQUIRED=true and GOOGLE_OAUTH_CLIENT_ID.
    """
    if not _auth_required():
        return None

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sign in with Google is required to use the research service.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    client_id = os.getenv("GOOGLE_OAUTH_CLIENT_ID", "").strip()
    if not client_id:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google sign-in is not configured on the research API.",
        )

    try:
        claims = verify_google_token(credentials.credentials, client_id)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Your Google sign-in session is invalid or has expired. Sign in again.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    user_id = claims.get("sub")
    if not isinstance(user_id, str) or not user_id or claims.get("email_verified") is not True:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="The Google account token does not contain a verified user identity.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return {
        "uid": user_id,
        "email": claims.get("email"),
        "name": claims.get("name"),
        "picture": claims.get("picture"),
    }
