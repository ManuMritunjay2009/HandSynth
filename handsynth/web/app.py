"""Flask web application factory and route definitions."""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path

from flask import (
    Flask,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)

from handsynth.config import ASSETS_DIR, OUTPUTS_DIR, PROFILES_DIR, UPLOADS_DIR
from handsynth.web.tasks import job_store

logger = logging.getLogger(__name__)

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".webp"}
ALLOWED_DOC_EXTS = {".txt", ".pdf", ".docx"}
ALLOWED_BG_EXTS = {".jpg", ".jpeg", ".png"}
MAX_UPLOAD_MB = 50


def create_app(config: dict | None = None) -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    app.config["SECRET_KEY"] = os.urandom(24)

    if config:
        app.config.update(config)

    # Ensure runtime directories exist
    for d in [UPLOADS_DIR / "samples", UPLOADS_DIR / "docs", OUTPUTS_DIR, PROFILES_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Home
    # -----------------------------------------------------------------------

    @app.route("/")
    def index():
        from handsynth.synthesis.profile_loader import list_profiles
        profiles = list_profiles()
        return render_template("index.html", profiles=profiles)

    # -----------------------------------------------------------------------
    # Training
    # -----------------------------------------------------------------------

    @app.route("/train")
    def train():
        return render_template("train.html")

    @app.route("/train", methods=["POST"])
    def train_post():
        profile_name = request.form.get("profile_name", "").strip()
        if not profile_name:
            return render_template("train.html", error="Profile name is required.")

        files = request.files.getlist("samples")
        valid_files = [f for f in files if f and f.filename]
        if len(valid_files) < 2:
            return render_template("train.html", error="Please upload at least 2 sample images.")
        if len(valid_files) > 3:
            valid_files = valid_files[:3]

        # Save uploads
        saved_paths = []
        for f in valid_files:
            ext = Path(f.filename).suffix.lower()
            if ext not in ALLOWED_IMAGE_EXTS:
                return render_template(
                    "train.html",
                    error=f"Unsupported image format '{ext}'. Use JPG or PNG.",
                )
            dest = UPLOADS_DIR / "samples" / f"{uuid.uuid4().hex}{ext}"
            f.save(str(dest))
            saved_paths.append(str(dest))

        from handsynth.ingestion.profile_builder import build_profile

        job_id = job_store.submit(
            "train",
            build_profile,
            profile_name=profile_name,
            sample_image_paths=saved_paths,
        )
        return redirect(url_for("status", job_id=job_id))

    # -----------------------------------------------------------------------
    # Prompt sheet download
    # -----------------------------------------------------------------------

    @app.route("/generate-prompt-sheet")
    def prompt_sheet():
        from handsynth.ingestion.prompt_sheet import generate_prompt_sheet
        sheet_path = ASSETS_DIR / "prompts" / "prompt_sheet.pdf"
        if not sheet_path.exists():
            generate_prompt_sheet(sheet_path)
        return send_file(
            str(sheet_path),
            as_attachment=True,
            download_name="HandSynth_Prompt_Sheet.pdf",
            mimetype="application/pdf",
        )

    # -----------------------------------------------------------------------
    # Generation
    # -----------------------------------------------------------------------

    @app.route("/generate")
    def generate():
        from handsynth.synthesis.profile_loader import list_profiles
        profiles = list_profiles()
        return render_template("generate.html", profiles=profiles)

    @app.route("/generate", methods=["POST"])
    def generate_post():
        profile_id = request.form.get("profile_id", "").strip()
        scale_str = request.form.get("scale", "").strip()

        if not profile_id:
            return _gen_error("Please select a profile.")

        doc_file = request.files.get("document")
        bg_file = request.files.get("background")

        if not doc_file or not doc_file.filename:
            return _gen_error("Please upload a document.")

        doc_ext = Path(doc_file.filename).suffix.lower()
        if doc_ext not in ALLOWED_DOC_EXTS:
            return _gen_error(f"Unsupported document format '{doc_ext}'. Use .txt, .pdf, or .docx.")

        doc_path = UPLOADS_DIR / "docs" / f"{uuid.uuid4().hex}{doc_ext}"
        doc_file.save(str(doc_path))

        # Background: use uploaded or default
        if bg_file and bg_file.filename:
            bg_ext = Path(bg_file.filename).suffix.lower()
            if bg_ext not in ALLOWED_BG_EXTS:
                return _gen_error(f"Background must be a JPG or PNG image.")
            bg_path = UPLOADS_DIR / "docs" / f"{uuid.uuid4().hex}{bg_ext}"
            bg_file.save(str(bg_path))
        else:
            bg_path = ASSETS_DIR / "backgrounds" / "ruled_notebook.jpg"
            if not bg_path.exists():
                return _gen_error(
                    "No background image provided and no default background found. "
                    "Please upload a background image."
                )

        output_pdf = OUTPUTS_DIR / f"{uuid.uuid4().hex}_output.pdf"

        scale_override = None
        if scale_str:
            try:
                scale_override = float(scale_str)
            except ValueError:
                pass

        from handsynth.synthesis.pipeline import synthesize

        job_id = job_store.submit(
            "generate",
            synthesize,
            profile_id=profile_id,
            document_path=str(doc_path),
            background_image_path=str(bg_path),
            output_pdf_path=str(output_pdf),
            scale_override=scale_override,
        )
        return redirect(url_for("status", job_id=job_id))

    def _gen_error(msg: str):
        from handsynth.synthesis.profile_loader import list_profiles
        profiles = list_profiles()
        return render_template("generate.html", profiles=profiles, error=msg)

    # -----------------------------------------------------------------------
    # Status
    # -----------------------------------------------------------------------

    @app.route("/status/<job_id>")
    def status(job_id: str):
        job = job_store.as_dict(job_id)
        if job is None:
            return render_template("status.html", error=f"Job '{job_id}' not found.")
        return render_template("status.html", job=job)

    # -----------------------------------------------------------------------
    # API
    # -----------------------------------------------------------------------

    @app.route("/api/status/<job_id>")
    def api_status(job_id: str):
        job = job_store.as_dict(job_id)
        if job is None:
            return jsonify({"error": "not found"}), 404
        result_url = None
        if job["status"] == "done" and job["result_path"]:
            result_url = url_for("download", job_id=job_id)
        return jsonify({**job, "result_url": result_url})

    @app.route("/api/profiles")
    def api_profiles():
        from handsynth.synthesis.profile_loader import list_profiles
        return jsonify(list_profiles())

    # -----------------------------------------------------------------------
    # Download
    # -----------------------------------------------------------------------

    @app.route("/download/<job_id>")
    def download(job_id: str):
        job = job_store.as_dict(job_id)
        if job is None or job["status"] != "done" or not job["result_path"]:
            return "File not ready", 404
        result_path = Path(job["result_path"])
        if not result_path.exists():
            return "File not found on disk", 404
        return send_file(
            str(result_path),
            as_attachment=True,
            download_name="handsynth_output.pdf",
            mimetype="application/pdf",
        )

    # -----------------------------------------------------------------------
    # Profile management
    # -----------------------------------------------------------------------

    @app.route("/api/profiles/<profile_id>", methods=["DELETE"])
    def delete_profile(profile_id: str):
        import shutil
        profile_dir = PROFILES_DIR / profile_id
        if not profile_dir.exists():
            return jsonify({"error": "not found"}), 404
        shutil.rmtree(str(profile_dir))
        return jsonify({"deleted": profile_id})

    return app
