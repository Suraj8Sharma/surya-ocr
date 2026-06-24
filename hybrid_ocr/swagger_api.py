import csv
import logging
import shutil
import tempfile
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from hybrid_ocr import extract_ocr_text, get_text_quality_score

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

app = FastAPI(
    title="Hybrid OCR Swagger API",
    description="Upload an image and get OCR text from the hybrid Surya + EasyOCR pipeline.",
    version="1.0.0",
)

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


class OCRResponse(BaseModel):
    filename: str
    text: str
    quality_score: float


class BatchOCRResponse(BaseModel):
    filename: str
    text: str
    quality_score: float


class BatchOCRResults(BaseModel):
    results: List[BatchOCRResponse]


def _validate_upload_file(file: UploadFile) -> Path:
    file_extension = Path(file.filename).suffix.lower()
    if file_extension not in SUPPORTED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension: {file_extension}. Supported: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}",
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
        shutil.copyfileobj(file.file, tmp_file)
        return Path(tmp_file.name)


def _process_upload_file(file: UploadFile, caption: Optional[str] = None, surya_only: bool = False) -> tuple[str, float]:
    tmp_path = _validate_upload_file(file)
    try:
        logger.info(f"Processing file: {file.filename}, surya_only={surya_only}")
        ocr_text = extract_ocr_text(str(tmp_path), surya_only=surya_only)
        logger.info(f"OCR extraction complete, text length: {len(ocr_text)}, chars: {ocr_text[:100]}")
        quality_score = get_text_quality_score(ocr_text, caption)
        logger.info(f"Quality score: {quality_score}")
        return ocr_text, quality_score
    except Exception as exc:
        logger.exception(f"Error processing file {file.filename}: {exc}")
        raise HTTPException(status_code=500, detail=f"Error: {str(exc)}")
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/ocr/upload", response_model=OCRResponse, summary="Upload an image for OCR (Surya primary, no EasyOCR)")
async def ocr_upload(file: UploadFile = File(...), caption: Optional[str] = None) -> OCRResponse:
    ocr_text, quality_score = _process_upload_file(file, caption, surya_only=True)
    return OCRResponse(
        filename=file.filename,
        text=ocr_text,
        quality_score=quality_score,
    )


@app.post("/ocr/upload/surya", response_model=OCRResponse, summary="Upload an image for Surya-only OCR (requires Docker)")
async def ocr_upload_surya(file: UploadFile = File(...), caption: Optional[str] = None) -> OCRResponse:
    ocr_text, quality_score = _process_upload_file(file, caption, surya_only=True)
    return OCRResponse(
        filename=file.filename,
        text=ocr_text,
        quality_score=quality_score,
    )


@app.post("/ocr/batch", response_model=BatchOCRResults, summary="Upload multiple images for OCR")
async def ocr_batch(
    files: List[UploadFile] = File(...),
    captions: Optional[List[str]] = None,
) -> BatchOCRResults:
    if captions and len(captions) != len(files):
        raise HTTPException(
            status_code=400,
            detail="The number of captions must match the number of files.",
        )

    results: List[BatchOCRResponse] = []
    tmp_paths: List[Path] = []

    try:
        for idx, file in enumerate(files):
            tmp_path = _validate_upload_file(file)
            tmp_paths.append(tmp_path)
            caption = captions[idx] if captions else None
            try:
                ocr_text = extract_ocr_text(str(tmp_path), surya_only=True)
                quality_score = get_text_quality_score(ocr_text, caption)
                results.append(BatchOCRResponse(
                    filename=file.filename,
                    text=ocr_text,
                    quality_score=quality_score,
                ))
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"OCR failed for {file.filename}: {exc}")

        return BatchOCRResults(results=results)
    finally:
        for path in tmp_paths:
            path.unlink(missing_ok=True)


@app.post("/ocr/batch/surya", response_model=BatchOCRResults, summary="Upload multiple images for Surya-only OCR")
async def ocr_batch_surya(
    files: List[UploadFile] = File(...),
    captions: Optional[List[str]] = None,
) -> BatchOCRResults:
    if captions and len(captions) != len(files):
        raise HTTPException(
            status_code=400,
            detail="The number of captions must match the number of files.",
        )

    results: List[BatchOCRResponse] = []
    tmp_paths: List[Path] = []

    try:
        for idx, file in enumerate(files):
            tmp_path = _validate_upload_file(file)
            tmp_paths.append(tmp_path)
            caption = captions[idx] if captions else None
            try:
                ocr_text = extract_ocr_text(str(tmp_path), surya_only=True)
                quality_score = get_text_quality_score(ocr_text, caption)
                results.append(BatchOCRResponse(
                    filename=file.filename,
                    text=ocr_text,
                    quality_score=quality_score,
                ))
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Surya OCR failed for {file.filename}: {exc}")

        return BatchOCRResults(results=results)
    finally:
        for path in tmp_paths:
            path.unlink(missing_ok=True)


@app.get("/health", summary="Check service health")
def health() -> dict[str, str]:
    return {"status": "ok"}
