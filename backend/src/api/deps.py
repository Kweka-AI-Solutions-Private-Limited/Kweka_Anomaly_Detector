"""
deps.py — FastAPI Common Dependencies & JWT Authentication
----------------------------------------------------------
Provides strict user context dependencies for tenant/user data isolation.
Extracts and cryptographically verifies JWT Bearer tokens signed with JWT_SECRET_KEY.
Enforces that unauthenticated or unauthorized requests are rejected with HTTP 401.
"""

import os
import hmac
import jwt
from dataclasses import dataclass
from typing import Dict, Any, Optional
from fastapi import Request, HTTPException, Depends


@dataclass
class TenantContext:
    """Verified multi-tenant identity extracted from JWT or internal service headers."""
    user_id: str
    company_id: Optional[str] = None
    workspace_id: Optional[str] = None
    is_internal_call: bool = False


def get_jwt_secret() -> str:
    """Returns JWT_SECRET_KEY from environment. Fails closed if not configured."""
    secret = os.getenv("JWT_SECRET_KEY", "").strip()
    if not secret:
        raise RuntimeError("JWT_SECRET_KEY environment variable is not configured.")
    return secret


def get_internal_api_key() -> str:
    """Returns the shared internal key for KWEKA ONE / MCP service-to-service calls."""
    return (
        os.getenv("INTERNAL_SERVICE_SECRET")
        or os.getenv("KWEKA_INTERNAL_SECRET")
        or os.getenv("KWEKA_INTERNAL_KEY")
        or os.getenv("INTERNAL_API_KEY")
        or os.getenv("CORE_INTERNAL_KEY")
        or ""
    ).strip()


def build_tenant_filter(
    user_id: Optional[str] = None,
    company_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Builds a strict MongoDB query filter scoped by company_id, workspace_id, and user_id."""
    clause: Dict[str, Any] = {}
    if company_id:
        clause["company_id"] = company_id
    if workspace_id:
        clause["workspace_id"] = workspace_id
    if user_id and user_id != "mcp_service":
        clause["user_id"] = user_id
    return clause


def tenant_fields(
    user_id: Optional[str] = None,
    company_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Returns tenant attribution fields to persist on newly created documents."""
    fields: Dict[str, Any] = {}
    if user_id:
        fields["user_id"] = user_id
    if company_id:
        fields["company_id"] = company_id
    if workspace_id:
        fields["workspace_id"] = workspace_id
    return fields


def decode_and_verify_token(token: str) -> Dict[str, Any]:
    """
    Cryptographically verifies and decodes a JWT Bearer token using JWT_SECRET_KEY.
    Raises HTTPException 401 if invalid, expired, or tampered.
    """
    secret = get_jwt_secret()
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=["HS256", "HS384", "HS512"],
            options={"verify_signature": True, "verify_exp": True}
        )
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=401,
            detail="You are not authorized to enter: Session token has expired. Please log in at https://agents.kweka.ai/login"
        )
    except jwt.InvalidSignatureError:
        raise HTTPException(
            status_code=401,
            detail="You are not authorized to enter: Invalid token signature. Access denied."
        )
    except jwt.InvalidTokenError as e:
        raise HTTPException(
            status_code=401,
            detail=f"You are not authorized to enter: Invalid authentication token ({str(e)})."
        )


def get_current_user_id(request: Request) -> str:
    """
    Extracts and strictly verifies user identity from either:
      1. Internal service headers: X-Kweka-Internal-Key + X-User-Id / X-Company-Id / X-Workspace-Id
      2. Authorization: Bearer <JWT> signed with JWT_SECRET_KEY
    Populates request.state.user_id, request.state.company_id, and request.state.workspace_id.
    Rejects unauthenticated requests with HTTP 401 Unauthorized.
    """
    internal_key = (request.headers.get("x-kweka-internal-key") or "").strip()
    if internal_key:
        expected_key = get_internal_api_key()
        if not expected_key or not hmac.compare_digest(internal_key, expected_key):
            raise HTTPException(
                status_code=401,
                detail="You are not authorized to enter: Invalid internal service key."
            )

        x_user_id = (request.headers.get("x-user-id") or "").strip()
        x_company_id = (request.headers.get("x-company-id") or "").strip() or None
        x_workspace_id = (request.headers.get("x-workspace-id") or "").strip() or None

        if not x_user_id:
            if x_company_id or x_workspace_id:
                x_user_id = "mcp_service"
            else:
                raise HTTPException(
                    status_code=401,
                    detail="You are not authorized to enter: Missing X-User-Id header for internal service call."
                )

        request.state.user_id = x_user_id
        request.state.company_id = x_company_id
        request.state.workspace_id = x_workspace_id
        request.state.is_internal_call = True
        return x_user_id

    auth_header = request.headers.get("authorization") or request.headers.get("Authorization")
    if not auth_header:
        raise HTTPException(
            status_code=401,
            detail="You are not authorized to enter: Missing Authorization header. Please log in at https://agents.kweka.ai/login"
        )

    parts = auth_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(
            status_code=401,
            detail="You are not authorized to enter: Bearer token format required."
        )

    token = parts[1].strip()
    if not token:
        raise HTTPException(
            status_code=401,
            detail="You are not authorized to enter: Token is empty."
        )

    payload = decode_and_verify_token(token)

    user_id = (
        payload.get("user_id") or
        payload.get("sub") or
        payload.get("id") or
        payload.get("email") or
        payload.get("uid")
    )

    if not user_id:
        raise HTTPException(
            status_code=401,
            detail="You are not authorized to enter: Token payload missing user identity."
        )

    user_id_str = str(user_id).strip()
    company_id = payload.get("company_id") or payload.get("companyId")
    workspace_id = payload.get("workspace_id") or payload.get("workspaceId")

    request.state.user_id = user_id_str
    request.state.company_id = str(company_id).strip() if company_id else None
    request.state.workspace_id = str(workspace_id).strip() if workspace_id else None
    request.state.is_internal_call = False
    request.state.jwt_payload = payload

    return user_id_str


def get_tenant_context(request: Request, user_id: str = Depends(get_current_user_id)) -> TenantContext:
    """FastAPI dependency returning full verified TenantContext (user_id, company_id, workspace_id)."""
    return TenantContext(
        user_id=user_id,
        company_id=getattr(request.state, "company_id", None),
        workspace_id=getattr(request.state, "workspace_id", None),
        is_internal_call=bool(getattr(request.state, "is_internal_call", False)),
    )

