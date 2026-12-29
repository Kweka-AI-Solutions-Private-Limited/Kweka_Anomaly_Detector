"""Pure-Python Matplotlib PDF generator for Anomaly Detector inspections."""

from __future__ import annotations

import io
from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from PIL import Image


def generate_inspection_pdf(
    inspection: Dict[str, Any],
    model_name: str = "PatchCore",
    resolve_path_fn: Any = None,
) -> Tuple[bytes, str]:
    """Render an inspection dossier (verdict, score, VLM analysis, images) to PDF bytes."""
    insp_id = str(inspection.get("inspection_id") or inspection.get("_id") or "inspection")
    verdict = str(inspection.get("verdict") or "UNKNOWN").upper()
    score = inspection.get("anomaly_score")
    threshold = inspection.get("threshold")
    severity = str(inspection.get("severity") or "N/A")
    vlm = inspection.get("vlm_analysis") or {}
    if not isinstance(vlm, dict):
        vlm = {}

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
        fig.patch.set_facecolor("#ffffff")

        ax = fig.add_axes([0.06, 0.06, 0.88, 0.88])
        ax.axis("off")

        ax.text(0.0, 0.97, "KWEKA ANOMALY DETECTOR  |  INSPECTION REPORT", fontsize=10, fontweight="bold", color="#ea580c")
        ax.text(0.0, 0.935, f"Inspection ID: {insp_id}", fontsize=15, fontweight="bold", color="#0f172a")
        ax.text(0.0, 0.905, f"Model: {model_name}   |   Verdict: {verdict}   |   Severity: {severity}", fontsize=10, color="#334155")

        score_str = f"{float(score):.4f}" if score is not None else "N/A"
        thresh_str = f"{float(threshold):.4f}" if threshold is not None else "N/A"
        ax.text(0.0, 0.865, f"Anomaly Score: {score_str}   |   Threshold: {thresh_str}", fontsize=11, fontweight="bold", color="#dc2626" if verdict == "REJECT" else "#16a34a")

        y = 0.81
        if vlm:
            ax.text(0.0, y, "AI Defect Analysis (VLM)", fontsize=11, fontweight="bold", color="#0f172a")
            y -= 0.03
            for label, key in [("Defect Type", "defect_type"), ("Location", "location"), ("Explanation", "explanation")]:
                val = str(vlm.get(key) or "").strip()
                if val:
                    ax.text(0.0, y, f"{label}: {val[:110]}", fontsize=9.5, color="#334155")
                    y -= 0.028

        # Embed original & heatmap images if available on disk
        img_uris = [
            ("Original Image", (inspection.get("input") or {}).get("storage_uri")),
            ("Anomaly Heatmap", (inspection.get("localization") or {}).get("heatmap_uri")),
        ]
        loaded_imgs = []
        if callable(resolve_path_fn):
            for title, uri in img_uris:
                if uri:
                    try:
                        p = resolve_path_fn(uri)
                        if p and p.exists():
                            loaded_imgs.append((title, Image.open(p).convert("RGB")))
                    except Exception:
                        pass

        if loaded_imgs:
            for idx, (title, im) in enumerate(loaded_imgs[:2]):
                left = 0.08 + idx * 0.44
                img_ax = fig.add_axes([left, 0.28, 0.40, 0.40])
                img_ax.imshow(im)
                img_ax.set_title(title, fontsize=10, fontweight="bold", color="#1e293b")
                img_ax.axis("off")

        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    return buf.getvalue(), f"inspection_{insp_id}.pdf"
