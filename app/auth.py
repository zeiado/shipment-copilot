"""Bearer-token auth: each token maps to one Principal (user, tenant, clearance).

Deliberately simple for a portfolio project: static tokens from API_TOKENS in .env. In
production this would be OAuth/OIDC with signed JWTs, but the important property is the same:
the tenant and clearance come from the credential, never from the request body, so a user
cannot claim to be someone else by editing JSON.
"""

import hmac

from fastapi import HTTPException, Request, status

from app.access import Principal


def parse_token_table(raw: dict[str, str]) -> dict[str, Principal]:
    """'user_id:tenant_id:clearance' -> Principal. Invalid entries fail at startup, not at
    request time (Principal validates tenant and clearance)."""
    table = {}
    for token, spec in raw.items():
        user_id, tenant_id, clearance = spec.split(":")
        table[token] = Principal(user_id=user_id, tenant_id=tenant_id, clearance=clearance)
    return table


def authenticate(header: str | None, tokens: dict[str, Principal]) -> Principal:
    unauthorized = HTTPException(
        status.HTTP_401_UNAUTHORIZED,
        "missing or invalid bearer token",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if not header or not header.startswith("Bearer "):
        raise unauthorized
    presented = header.removeprefix("Bearer ").strip().encode()
    # Compare against every token with a constant-time comparison, so response timing does
    # not reveal how many leading characters of a guess were right.
    match = None
    for token, principal in tokens.items():
        if hmac.compare_digest(presented, token.encode()):
            match = principal
    if match is None:
        raise unauthorized
    return match


def current_principal(request: Request) -> Principal:
    """FastAPI dependency."""
    return authenticate(request.headers.get("Authorization"), request.app.state.tokens)
