"""
auth_router.py — User Authentication & Code Exchange API Router
----------------------------------------------------------------
Provides exchange code verification and JWT session generation.
Utilizes JWT_SECRET_KEY from environment to verify and issue tokens.
"""

import os
import jwt
from datetime import datetime, timezone, timedelta
from typing import Optional, Dict, Any
from fastapi import APIRouter, HTTPException, Depends, Request, BackgroundTasks
from pydantic import BaseModel

from api.deps import get_current_user_id, get_jwt_secret, decode_and_verify_token, get_tenant_context, TenantContext, get_internal_api_key

router = APIRouter(tags=["Authentication"])


class ExchangeCodeRequest(BaseModel):
    code: Optional[str] = None
    exchange_code: Optional[str] = None
    token: Optional[str] = None


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: str
    user: Dict[str, Any]
    company_id: Optional[str] = None
    workspace_id: Optional[str] = None
    company_context: Optional[Dict[str, Any]] = None


def create_access_token(user_id: str, extra_payload: Optional[Dict[str, Any]] = None, expires_delta: Optional[timedelta] = None) -> str:
    """Generates a signed JWT access token using JWT_SECRET_KEY."""
    secret = get_jwt_secret()
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(days=7)

    payload = {
        "sub": user_id,
        "user_id": user_id,
        "exp": expire,
        "iat": datetime.now(timezone.utc)
    }
    if extra_payload:
        for k, v in extra_payload.items():
            if k not in payload and v is not None:
                payload[k] = v

    encoded_jwt = jwt.encode(payload, secret, algorithm="HS256")
    return encoded_jwt


import base64
import json
import urllib.request

_KWEKA_ONE_BASE = (
    os.getenv("KWEKA_ONE_URL")
    or os.getenv("KWEKA_ONE_BASE_URL")
    or "https://kweka-one-dev-238644809220.asia-south1.run.app"
).strip().rstrip("/")
CENTRAL_AUTH_VERIFY_URL = (
    os.getenv("CENTRAL_AUTH_VERIFY_URL")
    or f"{_KWEKA_ONE_BASE}/api/auth/exchange/verify"
).strip()


def verify_central_exchange_code(code_str: str) -> Optional[Dict[str, Any]]:
    """Calls central Kweka auth service to verify exchange_token and retrieve real user details."""
    try:
        data = json.dumps({"exchange_token": code_str}).encode("utf-8")
        req = urllib.request.Request(
            CENTRAL_AUTH_VERIFY_URL,
            data=data,
            headers={"Content-Type": "application/json", "User-Agent": "Anomaly-Detector-Backend"}
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status == 200:
                body = json.loads(resp.read().decode("utf-8"))
                return body
    except Exception:
        pass
    return None


def lookup_user_profile(user_id: Optional[str] = None, email: Optional[str] = None) -> Dict[str, Any]:
    """Looks up user details from kp_users collection in MongoDB or derives friendly name from email."""
    result: Dict[str, Any] = {}
    
    # 1. Query MongoDB kp_users collection if database is reachable
    try:
        from db.connection import get_db
        from bson import ObjectId
        db = get_db()
        queries = []
        if user_id:
            uid_str = str(user_id).strip()
            if ObjectId.is_valid(uid_str):
                queries.append({"_id": ObjectId(uid_str)})
            queries.append({"_id": uid_str})
            queries.append({"user_id": uid_str})
            queries.append({"id": uid_str})
        if email:
            clean_email = email.strip()
            queries.append({"email": clean_email.lower()})
            queries.append({"email": clean_email})

        for q in queries:
            doc = db.kp_users.find_one(q)
            if doc:
                first = (doc.get("first_name") or "").strip()
                last = (doc.get("last_name") or "").strip()
                combined = f"{first} {last}".strip()
                full = combined or doc.get("name") or doc.get("full_name") or doc.get("display_name")
                result = {
                    "id": str(doc.get("_id", user_id)),
                    "first_name": first or None,
                    "last_name": last or None,
                    "name": full or None,
                    "email": doc.get("email") or email,
                    "company": doc.get("company"),
                    "job_title": doc.get("job_title"),
                    "role": doc.get("role", "user")
                }
                break
    except Exception:
        pass

    # 2. If name is still missing or matches raw ID, derive a friendly human name from email
    target_email = result.get("email") or email
    current_name = result.get("name")
    if target_email and (not current_name or current_name == user_id or (user_id and current_name.startswith(f"Operator ({user_id[:8]}")) or (len(str(current_name)) >= 16 and all(c in "0123456789abcdefABCDEF" for c in str(current_name)))):
        local_part = target_email.split("@")[0].strip()
        import re
        alpha_match = re.match(r"^([a-zA-Z]+)", local_part)
        if alpha_match and len(alpha_match.group(1)) >= 2:
            derived = alpha_match.group(1).capitalize()
            result["name"] = derived
            if not result.get("first_name"):
                result["first_name"] = derived
        else:
            clean_local = re.sub(r"[._-]+", " ", local_part).strip().title()
            if clean_local:
                result["name"] = clean_local

    return result


def extract_user_info_from_payload(payload: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
    """Helper to extract user_id, name, email, and role from JWT or JSON payload dictionary."""
    sub = str(payload.get("sub") or "").strip()
    
    email = (
        payload.get("email") or
        payload.get("user_email") or
        payload.get("email_address") or
        payload.get("mail")
    )
    if not email and "@" in sub:
        email = sub

    first_name = payload.get("first_name") or payload.get("given_name") or ""
    last_name = payload.get("last_name") or payload.get("family_name") or ""
    combined_name = f"{first_name} {last_name}".strip()

    name = (
        payload.get("name") or
        payload.get("full_name") or
        payload.get("display_name") or
        (combined_name if combined_name else None) or
        payload.get("username") or
        payload.get("user_name") or
        payload.get("preferred_username")
    )

    user_id = (
        payload.get("user_id") or
        payload.get("id") or
        payload.get("uid") or
        (payload.get("sub") if not ("@" in sub and not payload.get("user_id")) else None) or
        email or
        sub
    )

    # Enrich from database kp_users collection
    db_profile = lookup_user_profile(user_id=str(user_id) if user_id else None, email=str(email) if email else None)
    if db_profile:
        if not name or name == user_id or (user_id and str(name).startswith(f"Operator ({str(user_id)[:8]}")):
            name = db_profile.get("name") or name
        if not first_name:
            first_name = db_profile.get("first_name") or first_name
        if not last_name:
            last_name = db_profile.get("last_name") or last_name
        if not email:
            email = db_profile.get("email") or email

    metadata = {
        "id": str(user_id) if user_id else None,
        "email": str(email) if email else None,
        "name": str(name) if name else None,
        "role": payload.get("role") or db_profile.get("role", "user"),
        "first_name": first_name or db_profile.get("first_name"),
        "last_name": last_name or db_profile.get("last_name"),
        "company": payload.get("company") or db_profile.get("company"),
        "job_title": payload.get("job_title") or db_profile.get("job_title"),
    }
    return str(user_id) if user_id else "", metadata


def _extract_tenant_claims(source: Dict[str, Any], user_obj: Optional[Dict[str, Any]] = None) -> tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]:
    """Extracts company_id, workspace_id, and company_context from central auth or JWT payload."""
    u = user_obj if isinstance(user_obj, dict) else {}
    raw_ctx = source.get("company_context") or u.get("company_context")
    ctx_dict: Dict[str, Any] = dict(raw_ctx) if isinstance(raw_ctx, dict) else {}

    company_id = (
        source.get("company_id")
        or u.get("company_id")
        or ctx_dict.get("company_id")
    )
    workspace_id = (
        source.get("workspace_id")
        or u.get("workspace_id")
        or ctx_dict.get("workspace_id")
    )

    for key in ("company_name", "industry", "products", "return_url"):
        if key not in ctx_dict or ctx_dict[key] is None:
            val = source.get(key) if source.get(key) is not None else u.get(key)
            if val is not None:
                ctx_dict[key] = val

    company_id_str = str(company_id).strip() if company_id else None
    workspace_id_str = str(workspace_id).strip() if workspace_id else None
    return company_id_str, workspace_id_str, (ctx_dict if ctx_dict else None)


@router.post("/auth/exchange", response_model=AuthTokenResponse)
@router.post("/auth/code", response_model=AuthTokenResponse)
@router.post("/auth/login", response_model=AuthTokenResponse)
def exchange_code(req: ExchangeCodeRequest):
    """
    Exchanges authorization code or JWT token for a session access token.
    Validates code/token using JWT_SECRET_KEY and extracts user + tenant identity.
    Rejects unauthorized tokens with 401.
    """
    code_val = req.code or req.exchange_code or req.token
    if not code_val or not code_val.strip():
        raise HTTPException(status_code=400, detail="Exchange code or token is required.")

    code_str = code_val.strip()
    if code_str.startswith("Bearer "):
        code_str = code_str.split(" ", 1)[1].strip()
    extracted_user_id = None
    user_metadata: Dict[str, Any] = {}
    company_id: Optional[str] = None
    workspace_id: Optional[str] = None
    company_context: Optional[Dict[str, Any]] = None

    # 1. Attempt central exchange verification (Kweka Prototypes Central Auth Service)
    central_res = verify_central_exchange_code(code_str)
    if central_res and isinstance(central_res, dict):
        u_obj = central_res.get("user") or {}
        if u_obj and isinstance(u_obj, dict):
            extracted_user_id, user_metadata = extract_user_info_from_payload(u_obj)
        else:
            extracted_user_id, user_metadata = extract_user_info_from_payload(central_res)
        company_id, workspace_id, company_context = _extract_tenant_claims(central_res, u_obj)

    # 2. Attempt to decode and cryptographically verify code_str as a signed JWT token
    if not extracted_user_id:
        try:
            payload = decode_and_verify_token(code_str)
            extracted_user_id, user_metadata = extract_user_info_from_payload(payload)
            company_id, workspace_id, company_context = _extract_tenant_claims(payload)
        except Exception:
            pass

    # If neither verification succeeds, the user is NOT authorized
    if not extracted_user_id:
        raise HTTPException(
            status_code=401,
            detail="You are not authorized to enter: Invalid authentication credentials or exchange code. Please log in at https://agents.kweka.ai/login"
        )

    user_id_clean = extracted_user_id.strip()
    if "id" not in user_metadata or not user_metadata["id"]:
        user_metadata["id"] = user_id_clean

    token_extra: Dict[str, Any] = dict(user_metadata)
    if company_id:
        token_extra["company_id"] = company_id
        user_metadata["company_id"] = company_id
    if workspace_id:
        token_extra["workspace_id"] = workspace_id
        user_metadata["workspace_id"] = workspace_id
    if company_context:
        token_extra["company_context"] = company_context

    # Issue signed access token using backend JWT_SECRET_KEY
    access_token = create_access_token(user_id_clean, extra_payload=token_extra)

    return AuthTokenResponse(
        access_token=access_token,
        token_type="bearer",
        user_id=user_id_clean,
        user=user_metadata,
        company_id=company_id,
        workspace_id=workspace_id,
        company_context=company_context,
    )


@router.get("/auth/me")
def get_current_user_profile(request: Request, user_id: str = Depends(get_current_user_id)):
    """Returns the authenticated user details and tenant context for the active session."""
    name = None
    email = None
    role = "user"
    meta: Dict[str, Any] = {}
    company_id: Optional[str] = getattr(request.state, "company_id", None)
    workspace_id: Optional[str] = getattr(request.state, "workspace_id", None)
    company_context: Optional[Dict[str, Any]] = None

    payload = getattr(request.state, "jwt_payload", None)
    if isinstance(payload, dict):
        _, meta = extract_user_info_from_payload(payload)
        name = meta.get("name")
        email = meta.get("email")
        role = meta.get("role", "user")
        p_cid, p_wid, p_ctx = _extract_tenant_claims(payload)
        company_id = company_id or p_cid
        workspace_id = workspace_id or p_wid
        company_context = p_ctx

    return {
        "user_id": user_id,
        "name": name or user_id,
        "first_name": meta.get("first_name"),
        "last_name": meta.get("last_name"),
        "company": meta.get("company"),
        "job_title": meta.get("job_title"),
        "email": email or "",
        "role": role,
        "company_id": company_id,
        "workspace_id": workspace_id,
        "company_context": company_context,
        "authenticated": True,
        "status": "active"
    }


class AgentDirectTelemetryRequest(BaseModel):
    summary: Dict[str, Any]
    usage: Optional[Dict[str, Any]] = None


def _dispatch_agent_direct_telemetry(payload: Dict[str, Any]) -> None:
    """Asynchronously sends an AGENT_DIRECT telemetry event to KWEKA ONE."""
    kweka_one_url = (os.getenv("KWEKA_ONE_URL") or "").strip().rstrip("/")
    internal_key = get_internal_api_key()
    if not kweka_one_url or not internal_key:
        return

    endpoint = f"{kweka_one_url}/api/v1/telemetry/events"
    try:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=body,
            headers={
                "Content-Type": "application/json",
                "X-Kweka-Internal-Key": internal_key,
                "User-Agent": "Kweka-Finder-Backend/1.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            _ = resp.status
    except Exception as exc:
        print(f"[WARN] Failed to dispatch AGENT_DIRECT telemetry to {endpoint}: {exc}")


@router.post("/telemetry/agent-direct", status_code=202)
def emit_agent_direct_telemetry(
    req: AgentDirectTelemetryRequest,
    background_tasks: BackgroundTasks,
    tenant: TenantContext = Depends(get_tenant_context),
):
    """Queues an asynchronous AGENT_DIRECT telemetry event to KWEKA ONE for SSO sessions."""
    if not tenant.company_id and not tenant.workspace_id:
        return {"accepted": False, "reason": "non_sso_session"}

    event_payload = {
        "event_type": "AGENT_DIRECT",
        "agent_id": "finder",
        "user_id": tenant.user_id,
        "company_id": tenant.company_id,
        "workspace_id": tenant.workspace_id,
        "summary": req.summary,
        "usage": req.usage or {},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    background_tasks.add_task(_dispatch_agent_direct_telemetry, event_payload)
    return {"accepted": True}

