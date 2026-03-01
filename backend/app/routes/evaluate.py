"""Evaluation routes for the API."""

import json
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse

from backend.app.schemas import EvaluationRequest, EvaluationResponse, RubricConfig
from backend.app.services import EvaluatorService
from utils.llm_service import LLMService

router = APIRouter(prefix="/api", tags=["evaluation"])

# Supported file extensions
ALLOWED_EXTS = {".py", ".cpp", ".cc", ".cxx", ".h", ".hpp", ".txt", ".pdf"}


@router.get("/download/{filename}")
def download_csv(filename: str):
    """Download exported CSV file."""
    if ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(400, "Invalid filename")
    file_path = Path("outputs") / filename
    if not file_path.exists():
        raise HTTPException(404, "File not found")
    return FileResponse(file_path, media_type="text/csv", filename=filename)


@router.post("/evaluate", response_model=EvaluationResponse)
def evaluate(
    assignment_type: str = Form(...),
    problem_statement: Optional[str] = Form(None),
    ideal_reference: Optional[str] = Form(None),
    rubric_content: Optional[str] = Form(None),
    files: List[UploadFile] = File(...),
) -> EvaluationResponse:
    """Evaluate student submissions uploaded directly."""
    for file in files:
        ext = "." + file.filename.lower().split(".")[-1] if "." in file.filename else ""
        if ext not in ALLOWED_EXTS:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type. Allowed: .py, .cpp, .cc, .cxx, .h, .hpp, .txt, .pdf",
            )

    temp_dir = tempfile.mkdtemp(prefix="submissions_")
    try:
        for file in files:
            file_path = Path(temp_dir) / file.filename
            with open(file_path, "wb") as f:
                f.write(file.file.read())

        rubric, rubric_warning = _parse_rubric(rubric_content)

        request = EvaluationRequest(
            assignment_type=assignment_type,
            submission_folder=temp_dir,
            problem_statement=problem_statement,
            ideal_reference=ideal_reference,
            rubric=rubric,
        )

        service = EvaluatorService()
        response = service.evaluate(request)
        _rewrite_csv_urls(response)

        if rubric_warning:
            response.message += f" | Warning: {rubric_warning}"

        return response

    except Exception as e:
        return EvaluationResponse(
            status="error",
            message="Evaluation failed",
            error_message=str(e),
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ─────────────────────────────────────────────────────────────────── #
#  Google Drive Evaluation                                            #
# ─────────────────────────────────────────────────────────────────── #

@router.post("/evaluate/drive", response_model=EvaluationResponse)
async def evaluate_drive(
    drive_url: str = Form(...),
    assignment_type: str = Form(...),
    problem_statement: Optional[str] = Form(None),
    ideal_reference: Optional[str] = Form(None),
    rubric_content: Optional[str] = Form(None),
) -> EvaluationResponse:
    """Download a public Google Drive folder and evaluate all submissions."""
    import asyncio

    temp_dir = tempfile.mkdtemp(prefix="drive_submissions_")
    try:
        # Download files in background thread (blocking I/O)
        n_files = await asyncio.to_thread(_download_drive_folder, drive_url, temp_dir)
        print(f"[Drive] Total supported files downloaded: {n_files}")

        if n_files == 0:
            return EvaluationResponse(
                status="error",
                message="No supported files found in Google Drive folder",
                error_message=(
                    "The folder appears empty or has no .py/.cpp/.txt/.pdf files. "
                    "Ensure the folder is set to 'Anyone with the link can view'."
                ),
            )

        rubric, rubric_warning = _parse_rubric(rubric_content)

        request = EvaluationRequest(
            assignment_type=assignment_type,
            submission_folder=temp_dir,
            problem_statement=problem_statement,
            ideal_reference=ideal_reference,
            rubric=rubric,
        )

        # Run blocking evaluation in background thread
        service = EvaluatorService()
        response = await asyncio.to_thread(service.evaluate, request)
        _rewrite_csv_urls(response)

        if rubric_warning:
            response.message += f" | Warning: {rubric_warning}"

        return response

    except Exception as e:
        import traceback
        traceback.print_exc()
        return EvaluationResponse(
            status="error",
            message="Evaluating Drive folder failed",
            error_message=str(e),
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ─────────────────────────────────────────────────────────────────── #
#  Drive download helpers                                             #
# ─────────────────────────────────────────────────────────────────── #

def _extract_folder_id(url: str) -> Optional[str]:
    """Extract the folder ID from a Google Drive URL."""
    for pat in [r"/folders/([a-zA-Z0-9_-]{10,})", r"id=([a-zA-Z0-9_-]{10,})"]:
        m = re.search(pat, url)
        if m:
            return m.group(1)
    return None


def _resolve_files_in_dir(dest_dir: str) -> int:
    """
    After gdown download, files may end up in a child subfolder.
    Move all supported files up to dest_dir and count them.
    """
    dest = Path(dest_dir)
    count = 0
    for p in list(dest.rglob("*")):
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTS:
            if p.parent != dest:
                target = dest / p.name
                if not target.exists():
                    p.rename(target)
            count += 1
    return count


def _download_one_file(file_id: str, file_name: str, dest_dir: str, retries: int = 3) -> bool:
    """Download a single Drive file with retries. Returns True on success."""
    import requests as req

    safe_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', file_name).strip()
    if not safe_name:
        safe_name = file_id

    dest_path = Path(dest_dir) / safe_name
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return True

    url = f"https://drive.google.com/uc?export=download&id={file_id}"

    for attempt in range(retries):
        try:
            session = req.Session()
            headers = {"User-Agent": "Mozilla/5.0"}
            resp = session.get(url, stream=True, timeout=60, headers=headers)

            # Handle Google virus-scan confirmation
            token = None
            for k, v in resp.cookies.items():
                if "download_warning" in k.lower():
                    token = v
                    break
            if token:
                resp = session.get(
                    f"https://drive.google.com/uc?export=download&id={file_id}&confirm={token}",
                    stream=True,
                    timeout=60,
                    headers=headers,
                )

            # Try to extract actual filename from Content-Disposition
            cd = resp.headers.get("Content-Disposition", "")
            fn_m = re.search(r'filename\*?=["\']?(?:UTF-\d\'\')?([^"\';\r\n]+)', cd)
            if fn_m:
                cd_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', fn_m.group(1).strip())
                if cd_name:
                    safe_name = cd_name
                    dest_path = Path(dest_dir) / safe_name

            # Skip unsupported extensions
            if Path(safe_name).suffix.lower() not in ALLOWED_EXTS:
                return False

            with open(dest_path, "wb") as fout:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        fout.write(chunk)

            if dest_path.exists() and dest_path.stat().st_size > 0:
                return True
            dest_path.unlink(missing_ok=True)

        except Exception as e:
            print(f"  [Drive] Download attempt {attempt + 1}/{retries} failed for '{file_name}': {e}")
            time.sleep(2 ** attempt)

    return False


def _list_files_via_scrape(folder_id: str) -> List[dict]:
    """
    Scrape the public Drive folder page to collect file IDs and names.
    Returns list of {id, name} dicts.
    """
    import requests as req

    files = []
    page_url = f"https://drive.google.com/drive/folders/{folder_id}"
    headers = {"User-Agent": "Mozilla/5.0"}

    try:
        resp = req.get(page_url, headers=headers, timeout=30)
        resp.raise_for_status()
        html = resp.text

        # Google embeds file metadata as JSON arrays in the page source.
        # Pattern: ["filename.ext","file_id","..."]
        pattern = r'\["([^"]{1,200}\.[a-zA-Z0-9]{1,6})","([a-zA-Z0-9_-]{20,})"'
        matches = re.findall(pattern, html)
        seen_ids = set()
        for name, fid in matches:
            if fid not in seen_ids:
                seen_ids.add(fid)
                files.append({"id": fid, "name": name})

        if not files:
            # Alternative pattern
            ids = re.findall(r'"([a-zA-Z0-9_-]{25,})"', html)
            for fid in dict.fromkeys(ids):  # deduplicate preserving order
                files.append({"id": fid, "name": fid})

    except Exception as e:
        print(f"[Drive] Scrape failed: {e}")

    return files


def _download_drive_folder(drive_url: str, temp_dir: str) -> int:
    """
    Main entry point for downloading a Drive folder.
    Strategy 1: gdown bulk download (fast, may fail for large folders).
    Strategy 2: Per-file download using scraped file list.
    Returns number of supported files available in temp_dir.
    """
    folder_id = _extract_folder_id(drive_url)
    if not folder_id:
        raise ValueError(f"Cannot extract folder ID from URL: {drive_url}")

    print(f"[Drive] Folder ID: {folder_id}")

    # ── Strategy 1: gdown bulk ────────────────────────────────────────
    print("[Drive] Trying gdown bulk download…")
    try:
        import gdown
        gdown.download_folder(
            id=folder_id,
            output=temp_dir,
            quiet=False,
            use_cookies=False,
            remaining_ok=True,
        )
    except Exception as e:
        print(f"[Drive] gdown.download_folder raised: {e}")

    # Resolve any nested subfolder gdown may have created
    n = _resolve_files_in_dir(temp_dir)
    print(f"[Drive] After gdown: {n} supported files")

    if n > 0:
        return n

    # ── Strategy 2: Per-file download via HTML scrape ──────────────────
    print("[Drive] gdown found 0 files. Falling back to per-file download…")
    file_list = _list_files_via_scrape(folder_id)
    print(f"[Drive] Found {len(file_list)} file entries from scrape")

    downloaded = 0
    for finfo in file_list:
        ok = _download_one_file(finfo["id"], finfo["name"], temp_dir)
        if ok:
            downloaded += 1
            print(f"  ✓ Downloaded: {finfo['name']}")
        else:
            print(f"  ✗ Skipped/failed: {finfo['name']}")

    return downloaded


# ─────────────────────────────────────────────────────────────────── #
#  Shared helpers                                                     #
# ─────────────────────────────────────────────────────────────────── #

def _parse_rubric(rubric_content: Optional[str]):
    """Parse rubric from JSON string or plain text via LLM. Returns (rubric, warning)."""
    if not rubric_content:
        return None, None

    rubric = None
    warning = None
    try:
        rubric_dict = json.loads(rubric_content)
        rubric = RubricConfig(**rubric_dict)
    except (json.JSONDecodeError, ValueError):
        print("Rubric JSON parse failed. Trying LLM parsing…")
        try:
            llm_service = LLMService()
            parsed_dict = llm_service.parse_rubric_text(rubric_content)
            if parsed_dict:
                rubric = RubricConfig(**parsed_dict)
            else:
                warning = "Failed to parse rubric via LLM. Using default."
        except Exception as e:
            warning = f"LLM rubric parsing error: {e}. Using default."
            print(warning)

    return rubric, warning


def _rewrite_csv_urls(response: EvaluationResponse) -> None:
    """Replace local file paths with downloadable API URLs."""
    base_url = "http://localhost:8000/api/download"
    if response.csv_output_path:
        fn = Path(response.csv_output_path).name
        response.csv_output_path = f"{base_url}/{fn}"
    if response.csv_detailed_output_path:
        fn = Path(response.csv_detailed_output_path).name
        response.csv_detailed_output_path = f"{base_url}/{fn}"
