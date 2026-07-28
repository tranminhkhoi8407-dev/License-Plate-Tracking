"""FastAPI application. Run with:

uvicorn license_plate_detection.api:app --reload
"""

from __future__ import annotations

import base64
from functools import lru_cache

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool

from license_plate_detection import __version__
from license_plate_detection.config import RuntimeConfig
from license_plate_detection.service import RecognitionService

MAX_IMAGE_BYTES = 15 * 1024 * 1024

app = FastAPI(
    title="License Plate Detection API",
    version=__version__,
    description="Detect and recognize license plates without persisting uploaded images.",
)


@lru_cache(maxsize=1)
def get_service() -> RecognitionService:
    return RecognitionService(RuntimeConfig.from_env())


@app.get("/health")
def health() -> dict[str, str]:
    # Deliberately does not initialize/download models.
    return {"status": "ok", "version": __version__}


@app.post("/recognize")
async def recognize(
    image: UploadFile = File(...),
    include_annotated_image: bool = Query(False),
) -> dict[str, object]:
    if image.content_type not in {"image/jpeg", "image/png", "image/webp", "image/bmp"}:
        raise HTTPException(status_code=415, detail="Chỉ hỗ trợ JPEG, PNG, WEBP hoặc BMP")

    content = await image.read(MAX_IMAGE_BYTES + 1)
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Ảnh vượt quá giới hạn 15 MB")

    array = np.frombuffer(content, dtype=np.uint8)
    frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Không giải mã được ảnh")

    try:
        service = get_service()
        result = await run_in_threadpool(service.recognize, frame)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    payload: dict[str, object] = result.to_dict()
    if include_annotated_image:
        annotated = service.annotate(frame, result)
        ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            payload["annotated_image_base64"] = base64.b64encode(encoded).decode("ascii")
    return payload

