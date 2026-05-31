from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "model"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

app = FastAPI(title="License Plate Recognition")
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


def default_model_paths() -> tuple[Path, Path]:
    folder = MODEL_DIR / "yolo11"
    return folder / "plate_detector.pt", folder / "plate_ocr.pt"


@lru_cache(maxsize=8)
def get_recognizer(detector_path: str, ocr_path: str):
    try:
        from lpr.pipeline import ModelPaths, PlateRecognizer
    except ModuleNotFoundError as exc:
        missing = exc.name or "dependency"
        raise RuntimeError(f"Missing dependency `{missing}`. Run `python -m pip install -r requirements.txt`.") from exc

    return PlateRecognizer(ModelPaths(Path(detector_path), Path(ocr_path)))


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    detector_model, ocr_model = default_model_paths()
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "error": None,
            "result": None,
            "plates": [],
            "model_status": {
                "detector_path": str(detector_model),
                "ocr_path": str(ocr_model),
                "detector_ready": detector_model.exists(),
                "ocr_ready": ocr_model.exists(),
            },
        },
    )


@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    confidence: Annotated[float, Form()] = 0.45,
    file: UploadFile = File(...),
) -> HTMLResponse:
    detector_model, ocr_model = default_model_paths()
    model_status = {
        "detector_path": str(detector_model),
        "ocr_path": str(ocr_model),
        "detector_ready": detector_model.exists(),
        "ocr_ready": ocr_model.exists(),
    }

    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "error": "Only image and video files are supported.",
                "result": None,
                "plates": [],
                "model_status": model_status,
            },
            status_code=400,
        )

    upload_path = UPLOAD_DIR / f"{uuid4().hex}{suffix}"
    upload_path.write_bytes(await file.read())

    output_suffix = ".jpg" if suffix in IMAGE_EXTENSIONS else ".mp4"
    output_name = f"{upload_path.stem}_result{output_suffix}"
    output_path = OUTPUT_DIR / output_name

    try:
        recognizer = get_recognizer(str(detector_model), str(ocr_model))
        if suffix in IMAGE_EXTENSIONS:
            plates = recognizer.process_image(upload_path, output_path, confidence)
            media_type = "image"
        else:
            plates = recognizer.process_video(upload_path, output_path, confidence)
            media_type = "video"
    except Exception as exc:
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "error": str(exc),
                "result": None,
                "plates": [],
                "model_status": model_status,
            },
            status_code=500,
        )

    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "error": None,
            "result": {
                "url": f"/outputs/{output_name}",
                "type": media_type,
                "detector_path": str(detector_model),
                "ocr_path": str(ocr_model),
            },
            "plates": sorted(plates),
            "model_status": model_status,
        },
    )
