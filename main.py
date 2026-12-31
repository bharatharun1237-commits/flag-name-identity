"""FastAPI application for FLAG IDENTIFYING."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

try:
    from .countries import COUNTRIES
    from .image_processing import MAX_UPLOAD_BYTES, ImageValidationError, preprocess_for_clip
    from .model import get_model_service
except ImportError:
    from countries import COUNTRIES
    from image_processing import MAX_UPLOAD_BYTES, ImageValidationError, preprocess_for_clip
    from model import get_model_service

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("flag_identifying.api")


def _parse_allowed_origins() -> List[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize model warmup in background without blocking HTTP port binding."""
    service = get_model_service()
    lazy_mode = os.getenv("LAZY_MODEL_LOAD", "false").strip().lower() in ("1", "true", "yes")
    if not lazy_mode:
        logger.info("Starting non-blocking background CLIP warmup...")
        service.start_background_warmup()
    else:
        logger.info("LAZY_MODEL_LOAD enabled; CLIP will initialize on first /identify call.")
    yield


app = FastAPI(
    title="FLAG IDENTIFYING API",
    description="AI-Powered Country Flag Recognition System using openai/clip-vit-base-patch32.",
    version="1.0.0",
    lifespan=lifespan,
)

_allowed_origins = _parse_allowed_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(ImageValidationError)
async def image_validation_exception_handler(
    _request: Request,
    exc: ImageValidationError,
) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.message, "error_code": exc.code},
    )


@app.get("/", tags=["System"])
async def root() -> Dict[str, Any]:
    """Basic API discovery endpoint."""
    service = get_model_service()
    return {
        "service": "FLAG IDENTIFYING",
        "subtitle": "AI-Powered Country Flag Recognition System",
        "countries_supported": len(COUNTRIES),
        "model_ready": service.is_ready,
        "endpoints": {
            "health": "/health",
            "identify": "/identify",
            "countries": "/countries",
        },
    }


@app.get("/health", tags=["System"])
async def health_check() -> Dict[str, Any]:
    """Report backend status, model loading status, and model readiness."""
    service = get_model_service()
    snapshot = service.get_health_snapshot()
    return {
        "status": "degraded" if snapshot["model_status"] == "error" else "ok",
        "service": "FLAG IDENTIFYING",
        **snapshot,
    }


@app.get("/countries", tags=["Database"])
async def list_countries(
    q: Optional[str] = Query(default=None, description="Optional case-insensitive country filter."),
) -> Dict[str, Any]:
    """Return supported country flag profiles."""
    if q:
        needle = q.strip().lower()
        filtered = [c.to_public_dict() for c in COUNTRIES if needle in c.name.lower()]
    else:
        filtered = [c.to_public_dict() for c in COUNTRIES]

    return {
        "total_supported": len(COUNTRIES),
        "returned": len(filtered),
        "countries": filtered,
    }


def _run_identification_pipeline(raw_bytes: bytes, filename: Optional[str]) -> Dict[str, Any]:
    """Synchronous CPU inference pipeline executed inside FastAPI's worker threadpool."""
    preprocessed = preprocess_for_clip(
        raw_bytes=raw_bytes,
        filename=filename,
        max_bytes=MAX_UPLOAD_BYTES,
    )
    service = get_model_service()
    return service.identify(preprocessed)


@app.post("/identify", tags=["Identification"])
async def identify_flag(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Analyze an uploaded flag image (JPG, JPEG, PNG, WEBP) and predict its country."""
    if file is None:
        raise HTTPException(
            status_code=400,
            detail="No image file was provided. Please upload a JPG, JPEG, PNG, or WEBP image.",
        )

    try:
        raw_bytes = await file.read()
    except Exception as exc:
        logger.exception("Failed reading uploaded file bytes")
        raise HTTPException(
            status_code=400,
            detail="Could not read the uploaded image file. Please try again.",
        ) from exc
    finally:
        await file.close()

    try:
        result = await run_in_threadpool(_run_identification_pipeline, raw_bytes, file.filename)
        return result
    except ImageValidationError:
        raise
    except Exception as exc:
        logger.exception("Unexpected identification failure")
        raise HTTPException(
            status_code=500,
            detail=(
                "The AI analysis service encountered an unexpected error while processing this image. "
                "Please try again or verify model readiness at /health."
            ),
        ) from exc
