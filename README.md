# Hybrid OCR

Hybrid OCR is a Python OCR pipeline that combines Surya OCR as the primary recognizer with EasyOCR as an Indic-script fallback.

## What it includes

- `hybrid_ocr/hybrid_ocr.py`: core OCR extraction and text scoring logic
- `hybrid_ocr/swagger_api.py`: FastAPI app for OCR uploads and batch requests
- `hybrid_ocr/test_hybrid_ocr.py`: CLI helper for sampling images locally
- `hybrid_ocr/batch_test_csv.py`: batch evaluation helper that writes CSV results

## Notes

- The project expects image inputs such as JPG, PNG, BMP, TIFF, and WebP.
- Runtime dependencies include `fastapi`, `uvicorn`, `opencv-python`, `numpy`, `requests`, `easyocr`, `torch`, `pillow`, and `surya`.
- GPU acceleration is used when available, but the code can fall back to CPU-based inference paths.

## Running

Typical entry points:

- Import `extract_ocr_text()` from `hybrid_ocr`
- Run the FastAPI app from `hybrid_ocr/swagger_api.py`
- Use `hybrid_ocr/test_hybrid_ocr.py` for local sampling tests

