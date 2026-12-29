import base64
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import jwt
import pytest
from bson import ObjectId
from fastapi import HTTPException
from starlette.datastructures import Headers
from starlette.requests import Request

from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from api.deps import (
    get_jwt_secret,
    get_current_user_id,
    get_tenant_context,
    build_tenant_filter,
)


def _make_request(headers_dict: dict) -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/",
        "headers": [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers_dict.items()],
    }
    return Request(scope)


def _stub_ml_modules():
    """Stubs heavy ML/DB modules so router tests can run without torch/cv2."""
    if "cv2" not in sys.modules:
        sys.modules["cv2"] = MagicMock()
    if "torch" not in sys.modules:
        sys.modules["torch"] = MagicMock()
    if "services.patchcore_service" not in sys.modules:
        pc_mod = types.ModuleType("services.patchcore_service")
        pc_mod.run_patchcore_inference = MagicMock()
        pc_mod.build_patchcore_version = MagicMock()
        pc_mod.build_pipeline_b_instance_version = MagicMock()
        pc_mod.resolve_checkpoint_path = MagicMock()
        sys.modules["services.patchcore_service"] = pc_mod
    if "services.instance_detection_service" not in sys.modules:
        id_mod = types.ModuleType("services.instance_detection_service")
        id_mod.detect_and_crop_instances = MagicMock()
        sys.modules["services.instance_detection_service"] = id_mod
    if "services.vlm_service" not in sys.modules:
        vlm_mod = types.ModuleType("services.vlm_service")
        vlm_mod.analyze_inspection_evidence = MagicMock()
        vlm_mod.get_gemini_api_key = MagicMock(return_value="test-key")
        sys.modules["services.vlm_service"] = vlm_mod


def test_jwt_secret_requires_env_var(monkeypatch):
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
        get_jwt_secret()


def test_deps_jwt_extracts_tenant_claims_onto_request_state(monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "unit-test-secret-key-32-bytes-minimum")
    token = jwt.encode(
        {
            "sub": "usr_123",
            "user_id": "usr_123",
            "company_id": "comp_abc",
            "workspace_id": "ws_xyz",
        },
        "unit-test-secret-key-32-bytes-minimum",
        algorithm="HS256",
    )

    req = _make_request({"Authorization": f"Bearer {token}"})
    user_id = get_current_user_id(req)
    tenant = get_tenant_context(req, user_id=user_id)

    assert user_id == "usr_123"
    assert req.state.company_id == "comp_abc"
    assert req.state.workspace_id == "ws_xyz"
    assert tenant.company_id == "comp_abc"
    assert tenant.workspace_id == "ws_xyz"
    assert tenant.is_internal_call is False


def test_deps_internal_key_auth(monkeypatch):
    monkeypatch.setenv("KWEKA_INTERNAL_KEY", "super-internal-secret")

    bad_req = _make_request({"X-Kweka-Internal-Key": "wrong"})
    with pytest.raises(HTTPException) as exc_info:
        get_current_user_id(bad_req)
    assert exc_info.value.status_code == 401

    ok_req = _make_request({
        "X-Kweka-Internal-Key": "super-internal-secret",
        "X-User-Id": "usr_mcp",
        "X-Company-Id": "comp_1",
        "X-Workspace-Id": "ws_1",
    })
    user_id = get_current_user_id(ok_req)
    tenant = get_tenant_context(ok_req, user_id=user_id)

    assert tenant.user_id == "usr_mcp"
    assert tenant.company_id == "comp_1"
    assert tenant.workspace_id == "ws_1"
    assert tenant.is_internal_call is True


def test_build_tenant_filter():
    assert build_tenant_filter(user_id="u1", company_id="c1", workspace_id="w1") == {
        "company_id": "c1",
        "workspace_id": "w1",
        "user_id": "u1",
    }
    assert build_tenant_filter(user_id="mcp_service", company_id="c1", workspace_id="w1") == {
        "company_id": "c1",
        "workspace_id": "w1",
    }


def test_auth_exchange_preserves_company_context(monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "unit-test-secret-key-32-bytes-minimum")
    from api import auth_router

    central_payload = {
        "user": {
            "id": "usr_sso_99",
            "email": "qa@kweka.ai",
            "name": "QA Lead",
            "role": "admin",
        },
        "company_id": "comp_kweka",
        "workspace_id": "ws_plant_1",
        "company_context": {
            "company_name": "Kweka Manufacturing",
            "industry": "Automotive",
            "products": ["Brake Rotor"],
            "return_url": "https://one.kweka.ai/workspace/ws_plant_1",
        },
    }

    req_model = auth_router.ExchangeCodeRequest(exchange_code="valid-sso-code")
    with patch("api.auth_router.verify_central_exchange_code", return_value=central_payload), \
         patch("api.auth_router.lookup_user_profile", return_value={}):
        body = auth_router.exchange_code(req_model)

    assert body.user_id == "usr_sso_99"
    assert body.company_id == "comp_kweka"
    assert body.workspace_id == "ws_plant_1"
    assert body.company_context["return_url"] == "https://one.kweka.ai/workspace/ws_plant_1"

    decoded = jwt.decode(
        body.access_token,
        "unit-test-secret-key-32-bytes-minimum",
        algorithms=["HS256"],
    )
    assert decoded["company_id"] == "comp_kweka"
    assert decoded["workspace_id"] == "ws_plant_1"
    assert decoded["company_context"]["company_name"] == "Kweka Manufacturing"


def test_mcp_inspection_endpoint():
    _stub_ml_modules()
    from api import inspections_router
    from api.deps import TenantContext

    fake_model_id = ObjectId()
    fake_db = MagicMock()
    fake_db.ad_models.find_one.return_value = {
        "_id": fake_model_id,
        "name": "PCB_Line_A",
        "status": "active",
        "company_id": "comp_1",
        "workspace_id": "ws_1",
    }

    png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfakeimage").decode("ascii")
    req = inspections_router.McpInspectionRequest(
        images_base64=[f"data:image/png;base64,{png_b64}"],
        model_name="PCB_Line_A",
        run_vlm_analysis=True,
    )
    tenant = TenantContext(
        user_id="mcp_service",
        company_id="comp_1",
        workspace_id="ws_1",
        is_internal_call=True,
    )

    mock_insp_result = {
        "id": "insp_001",
        "prediction": {"status": "anomalous", "anomaly_score": 42.5, "threshold": 27.0, "severity": "HIGH"},
    }
    mock_vlm_result = {
        "id": "insp_001",
        "vlm_analysis": {
            "status": "completed",
            "defect_type": "Solder Bridge",
            "location": "Top-Left IC",
            "severity": "HIGH",
            "explanation": "Detected solder bridge across pins 3 and 4.",
        },
    }

    with patch("api.inspections_router.run_inspection", return_value=mock_insp_result), \
         patch("api.inspections_router.retry_vlm_analysis", return_value=mock_vlm_result):
        data = inspections_router.run_mcp_inspection_endpoint(req=req, tenant=tenant, db=fake_db)

    assert data["inspection_id"] == "insp_001"
    assert data["model_name"] == "PCB_Line_A"
    assert data["verdict"] == "REJECT"
    assert data["anomaly_score"] == 42.5
    assert len(data["defects_detected"]) == 1
    assert data["defects_detected"][0]["defect_type"] == "Solder Bridge"
    assert "solder bridge" in data["vlm_summary"].lower()
    assert data["summary"]["reject_count"] == 1
    assert data["usage"]["images_processed"] == 1
    assert data["usage"]["vlm_calls"] == 1
