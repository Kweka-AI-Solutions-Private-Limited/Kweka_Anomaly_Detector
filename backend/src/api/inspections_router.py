"""
InspectAI Inspections API Router
--------------------------------
Endpoints for running single-sample inspections, listing inspection history,
fetching inspection details, and submitting feedback.
"""

import base64
import io
import re
import time
import urllib.request
from typing import List, Optional, Dict, Any
from urllib.parse import urlparse
from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException, Query, Response
from pydantic import BaseModel

from db.connection import get_db
from services.inspection_service import (
    run_inspection, get_inspections, get_inspection,
    submit_feedback, get_feedback, get_all_feedback, retry_vlm_analysis,
    retry_instance_vlm_analysis
)
from services.model_service import get_model, clean_mongo_doc

from api.deps import get_tenant_context, TenantContext, build_tenant_filter

router = APIRouter(prefix="/inspections", tags=["Inspections"])



class FeedbackCreateRequest(BaseModel):
    detection_feedback: str = "correct"  # correct, false_positive, false_negative
    vlm_feedback_categories: Optional[List[str]] = None  # correct, wrong_defect_type, wrong_location, wrong_severity
    corrected_defect_type: Optional[str] = None
    corrected_location: Optional[str] = None
    corrected_severity: Optional[str] = None
    comment: Optional[str] = None
    feedback_type: Optional[str] = None  # backward compatibility


class McpInspectionRequest(BaseModel):
    images_base64: Optional[List[str]] = None
    image_urls: Optional[List[str]] = None
    model_id: Optional[str] = None
    model_name: Optional[str] = None
    run_vlm_analysis: bool = True
    threshold_override: Optional[float] = None
    company_id: Optional[str] = None
    workspace_id: Optional[str] = None
    context: Optional[Dict[str, Any]] = None


def _decode_base64_image(raw: str, index: int) -> UploadFile:
    """Decodes a base64 string (with optional data URI prefix) into an UploadFile."""
    b64_data = raw.strip()
    ext = "png"
    if b64_data.startswith("data:"):
        header, _, payload = b64_data.partition(",")
        if not payload:
            raise HTTPException(status_code=400, detail=f"Invalid data URI in images_base64[{index}].")
        if "jpeg" in header or "jpg" in header:
            ext = "jpg"
        elif "webp" in header:
            ext = "webp"
        b64_data = payload

    try:
        img_bytes = base64.b64decode(b64_data, validate=True)
    except Exception:
        raise HTTPException(status_code=400, detail=f"Invalid base64 encoding in images_base64[{index}].")

    if not img_bytes:
        raise HTTPException(status_code=400, detail=f"Empty image data in images_base64[{index}].")

    return UploadFile(filename=f"mcp_image_{index}.{ext}", file=io.BytesIO(img_bytes))


def _download_image_url(url: str, index: int) -> UploadFile:
    """Downloads an image from an HTTP/HTTPS URL into an UploadFile."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise HTTPException(status_code=400, detail=f"Unsupported URL scheme in image_urls[{index}]: must be http or https.")

    try:
        req = urllib.request.Request(url.strip(), headers={"User-Agent": "Kweka-Finder-MCP/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            img_bytes = resp.read()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to download image_urls[{index}]: {str(exc)}")

    if not img_bytes:
        raise HTTPException(status_code=400, detail=f"Downloaded image_urls[{index}] is empty.")

    path_name = parsed.path.rsplit("/", 1)[-1] if parsed.path else ""
    filename = path_name if path_name and "." in path_name else f"mcp_url_{index}.png"
    return UploadFile(filename=filename, file=io.BytesIO(img_bytes))


def _resolve_active_model_for_mcp(
    db: Any,
    model_id: Optional[str],
    model_name: Optional[str],
    user_id: Optional[str],
    company_id: Optional[str],
    workspace_id: Optional[str],
) -> Dict[str, Any]:
    """Resolves target active model by model_id, model_name, or first active model in tenant workspace."""
    if model_id:
        model = get_model(db, model_id, user_id=user_id, company_id=company_id, workspace_id=workspace_id)
        if (model.get("status") or "").lower() != "active":
            raise HTTPException(
                status_code=400,
                detail=f"Model '{model.get('name', model_id)}' is not active."
            )
        return model

    tenant_clause = build_tenant_filter(user_id=user_id, company_id=company_id, workspace_id=workspace_id)
    base_query: Dict[str, Any] = {
        **tenant_clause,
        "status": "active",
        "is_group": {"$ne": True},
        "model_id": {"$exists": False},
    }

    if model_name and model_name.strip():
        doc = db.ad_models.find_one({
            **base_query,
            "name": {"$regex": f"^{re.escape(model_name.strip())}$", "$options": "i"},
        })
        if not doc:
            raise HTTPException(
                status_code=404,
                detail=f"Active model named '{model_name.strip()}' not found in workspace."
            )
    else:
        doc = db.ad_models.find_one(base_query, sort=[("updated_at", -1)])
        if not doc:
            raise HTTPException(
                status_code=404,
                detail="No active inspection model found in the workspace."
            )

    resolved = clean_mongo_doc(doc)
    resolved["id"] = str(doc["_id"])
    return resolved


@router.post("/mcp")
def run_mcp_inspection_endpoint(
    req: McpInspectionRequest,
    tenant: TenantContext = Depends(get_tenant_context),
    db=Depends(get_db),
):
    """
    MCP JSON/base64/URL inspection endpoint.
    Resolves the target active model within the tenant workspace, runs PatchCore inference
    plus optional Gemini VLM defect analysis, and returns a clean structured summary.
    """
    start_ts = time.time()

    eff_company_id = tenant.company_id if (not tenant.is_internal_call and tenant.company_id) else (req.company_id or tenant.company_id)
    eff_workspace_id = tenant.workspace_id if (not tenant.is_internal_call and tenant.workspace_id) else (req.workspace_id or tenant.workspace_id)

    upload_files: List[UploadFile] = []
    for idx, b64_str in enumerate(req.images_base64 or []):
        if b64_str and b64_str.strip():
            upload_files.append(_decode_base64_image(b64_str, idx))
    for idx, img_url in enumerate(req.image_urls or []):
        if img_url and img_url.strip():
            upload_files.append(_download_image_url(img_url, idx))

    if not upload_files:
        raise HTTPException(
            status_code=400,
            detail="At least one image in 'images_base64' or 'image_urls' is required."
        )

    model = _resolve_active_model_for_mcp(
        db=db,
        model_id=req.model_id,
        model_name=req.model_name,
        user_id=tenant.user_id,
        company_id=eff_company_id,
        workspace_id=eff_workspace_id,
    )
    resolved_model_id = str(model["id"])
    resolved_model_name = model.get("name", resolved_model_id)

    per_image_results: List[Dict[str, Any]] = []
    defects_detected: List[Dict[str, Any]] = []
    vlm_explanations: List[str] = []
    pass_count = 0
    reject_count = 0
    max_score = 0.0
    threshold_used: Optional[float] = None
    vlm_calls = 0

    for up_file in upload_files:
        insp_res = run_inspection(
            db,
            model_id=resolved_model_id,
            upload_file=up_file,
            user_id=tenant.user_id,
            threshold_override=req.threshold_override,
            inspection_mode="single_image",
            company_id=eff_company_id,
            workspace_id=eff_workspace_id,
        )
        insp_id = str(insp_res.get("id") or insp_res.get("_id") or "")
        pred = insp_res.get("prediction") or {}
        pred_status = str(pred.get("status") or "normal").lower()
        is_reject = pred_status in ("anomalous", "reject")
        verdict_item = "REJECT" if is_reject else "PASS"

        if is_reject:
            reject_count += 1
        else:
            pass_count += 1

        score_val = float(pred.get("anomaly_score") or 0.0)
        if score_val > max_score:
            max_score = score_val
        if threshold_used is None and pred.get("threshold") is not None:
            threshold_used = float(pred["threshold"])

        vlm_data = insp_res.get("vlm_analysis") or {}
        if req.run_vlm_analysis and is_reject and insp_id:
            try:
                vlm_calls += 1
                vlm_updated = retry_vlm_analysis(
                    db,
                    insp_id,
                    force=False,
                    user_id=tenant.user_id,
                    company_id=eff_company_id,
                    workspace_id=eff_workspace_id,
                )
                vlm_data = vlm_updated.get("vlm_analysis") or vlm_data
            except Exception as vlm_err:
                vlm_data = {"status": "failed", "explanation": str(vlm_err)}

        if is_reject:
            defect_entry = {
                "inspection_id": insp_id,
                "defect_type": vlm_data.get("defect_type") or "Anomaly detected",
                "location": vlm_data.get("location") or "Unknown",
                "severity": vlm_data.get("severity") or pred.get("severity") or "MEDIUM",
                "anomaly_score": score_val,
                "explanation": vlm_data.get("explanation"),
            }
            defects_detected.append(defect_entry)
            if vlm_data.get("explanation"):
                vlm_explanations.append(str(vlm_data["explanation"]))

        per_image_results.append({
            "inspection_id": insp_id,
            "verdict": verdict_item,
            "anomaly_score": score_val,
            "threshold": pred.get("threshold"),
            "vlm_analysis": vlm_data if vlm_data else None,
        })

    overall_verdict = "REJECT" if reject_count > 0 else "PASS"
    primary_inspection_id = per_image_results[0]["inspection_id"] if per_image_results else ""
    vlm_summary = " | ".join(vlm_explanations) if vlm_explanations else (
        "All inspected images passed with no anomalies detected." if overall_verdict == "PASS" else None
    )
    elapsed_ms = round((time.time() - start_ts) * 1000.0, 2)

    return {
        "inspection_id": primary_inspection_id,
        "model_name": resolved_model_name,
        "verdict": overall_verdict,
        "anomaly_score": round(max_score, 4),
        "defects_detected": defects_detected,
        "vlm_summary": vlm_summary,
        "pdf_artifact": {
            "pdf_url": f"/api/inspections/{primary_inspection_id}/pdf",
            "filename": f"inspection_{primary_inspection_id}.pdf",
            "content_type": "application/pdf",
        } if primary_inspection_id else None,
        "summary": {
            "total_images": len(upload_files),
            "pass_count": pass_count,
            "reject_count": reject_count,
            "threshold": threshold_used,
            "inspection_ids": [r["inspection_id"] for r in per_image_results],
            "results": per_image_results,
            "context": req.context,
        },
        "usage": {
            "images_processed": len(upload_files),
            "vlm_calls": vlm_calls,
            "processing_time_ms": elapsed_ms,
        },
    }


@router.post("", status_code=201)
def create_inspection_endpoint(
    model_id: str = Form(...),
    threshold_override: Optional[float] = Form(None),
    inspection_mode: str = Form("single_image"),
    min_instance_area: int = Form(500),
    max_instances: int = Form(20),
    image: UploadFile = File(...),
    tenant: TenantContext = Depends(get_tenant_context),
    db=Depends(get_db)
):
    """
    Runs PatchCore anomaly detection inference on an uploaded test image.
    Supports single product mode (default) and multi_instance mode.
    """
    return run_inspection(
        db,
        model_id=model_id,
        upload_file=image,
        user_id=tenant.user_id,
        threshold_override=threshold_override,
        inspection_mode=inspection_mode,
        min_instance_area=min_instance_area,
        max_instances=max_instances,
        company_id=tenant.company_id,
        workspace_id=tenant.workspace_id,
    )



@router.get("")
def list_inspections_endpoint(
    model_id: Optional[str] = Query(None),
    model_version_id: Optional[str] = Query(None),
    run_id: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    defect_type: Optional[str] = Query(None),
    location: Optional[str] = Query(None),
    severity: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    skip: int = Query(0, ge=0),
    limit: Optional[int] = Query(None, ge=1),
    tenant: TenantContext = Depends(get_tenant_context),
    db=Depends(get_db)
):
    """
    Lists inspection history with comprehensive filtering
    (model_id, model_version_id, run_id, status, defect_type, location, severity, date range, search, pagination).
    """
    return get_inspections(
        db,
        user_id=tenant.user_id,
        model_id=model_id,
        model_version_id=model_version_id,
        run_id=run_id,
        status=status,
        defect_type=defect_type,
        location=location,
        severity=severity,
        start_date=start_date,
        end_date=end_date,
        search=search,
        skip=skip,
        limit=limit,
        company_id=tenant.company_id,
        workspace_id=tenant.workspace_id,
    )


@router.get("/feedback")
@router.get("/feedback/workspace")
def list_workspace_feedback_endpoint(
    model_id: Optional[str] = Query(None),
    model_version_id: Optional[str] = Query(None),
    run_id: Optional[str] = Query(None),
    feedback_type: Optional[str] = Query(None),
    tenant: TenantContext = Depends(get_tenant_context),
    db=Depends(get_db)
):
    """Lists aggregated feedback records for the Feedback Workspace."""
    return get_all_feedback(
        db,
        user_id=tenant.user_id,
        model_id=model_id,
        model_version_id=model_version_id,
        run_id=run_id,
        feedback_type=feedback_type,
        company_id=tenant.company_id,
        workspace_id=tenant.workspace_id,
    )


@router.get("/{inspection_id}")
def get_inspection_endpoint(
    inspection_id: str,
    tenant: TenantContext = Depends(get_tenant_context),
    db=Depends(get_db)
):
    """Returns details for a single inspection record + result."""
    return get_inspection(
        db,
        inspection_id,
        user_id=tenant.user_id,
        company_id=tenant.company_id,
        workspace_id=tenant.workspace_id,
    )


@router.get("/{inspection_id}/pdf")
def get_inspection_pdf_endpoint(
    inspection_id: str,
    tenant: TenantContext = Depends(get_tenant_context),
    db=Depends(get_db),
):
    """Generate and stream a tenant-scoped PDF report for an inspection."""
    from services.pdf_service import generate_inspection_pdf
    from storage.local_store import resolve_storage_path

    insp = get_inspection(
        db,
        inspection_id,
        user_id=tenant.user_id,
        company_id=tenant.company_id,
        workspace_id=tenant.workspace_id,
    )
    model_name = "PatchCore"
    if insp.get("model_id"):
        try:
            m = get_model(
                db,
                insp["model_id"],
                user_id=tenant.user_id,
                company_id=tenant.company_id,
                workspace_id=tenant.workspace_id,
            )
            if m and m.get("name"):
                model_name = str(m["name"])
        except Exception:
            pass

    pdf_bytes, filename = generate_inspection_pdf(
        insp,
        model_name=model_name,
        resolve_path_fn=resolve_storage_path,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{filename}"'},
    )


@router.post("/{inspection_id}/analyze-vlm")
def analyze_vlm_endpoint(
    inspection_id: str,
    force: bool = Query(False),
    tenant: TenantContext = Depends(get_tenant_context),
    db=Depends(get_db)
):
    """Triggers or retries Gemini VLM analysis for an existing REJECT inspection."""
    return retry_vlm_analysis(
        db,
        inspection_id,
        force=force,
        user_id=tenant.user_id,
        company_id=tenant.company_id,
        workspace_id=tenant.workspace_id,
    )


@router.post("/{inspection_id}/instances/{instance_id}/analyze-vlm")
def analyze_instance_vlm_endpoint(
    inspection_id: str,
    instance_id: int,
    force: bool = Query(False),
    tenant: TenantContext = Depends(get_tenant_context),
    db=Depends(get_db)
):
    """Triggers or retries Gemini VLM analysis for a specific REJECT instance in a multi-instance inspection."""
    return retry_instance_vlm_analysis(
        db,
        inspection_id=inspection_id,
        instance_id=instance_id,
        force=force,
        user_id=tenant.user_id,
        company_id=tenant.company_id,
        workspace_id=tenant.workspace_id,
    )



@router.post("/{inspection_id}/feedback", status_code=201)
def submit_feedback_endpoint(
    inspection_id: str,
    req: FeedbackCreateRequest,
    tenant: TenantContext = Depends(get_tenant_context),
    db=Depends(get_db)
):
    """Submits user feedback for an inspection."""
    return submit_feedback(
        db,
        inspection_id=inspection_id,
        detection_feedback=req.detection_feedback,
        vlm_feedback_categories=req.vlm_feedback_categories,
        corrected_defect_type=req.corrected_defect_type,
        corrected_location=req.corrected_location,
        corrected_severity=req.corrected_severity,
        comment=req.comment,
        feedback_type=req.feedback_type,
        user_id=tenant.user_id,
        company_id=tenant.company_id,
        workspace_id=tenant.workspace_id,
    )


@router.get("/{inspection_id}/feedback")
def get_feedback_endpoint(
    inspection_id: str,
    tenant: TenantContext = Depends(get_tenant_context),
    db=Depends(get_db)
):
    """Lists feedback records for an inspection."""
    return get_feedback(
        db,
        inspection_id,
        user_id=tenant.user_id,
        company_id=tenant.company_id,
        workspace_id=tenant.workspace_id,
    )

