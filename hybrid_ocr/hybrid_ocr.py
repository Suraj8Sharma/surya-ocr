"""Hybrid OCR: SuryaOCR (primary) + EasyOCR (Indic fallback).

Architecture
────────────
  1. **SuryaOCR (primary)** — 650M-param VLM-based OCR with layout analysis,
     reading order, and 90+ language support.  Handles document-quality,
     meme, and poster text with high accuracy.  Uses vllm / llama.cpp
     inference server managed by SuryaInferenceManager.

  2. **EasyOCR (Indic fallback)** — Lightweight per-script readers for
     Devanagari (Hindi/Marathi), Telugu, Kannada, Bengali, and Urdu.
     Adds a targeted second pass *only* for Indic scripts that Surya
     might under-detect on stylised social-media images.

Hybrid merge strategy:
  • Surya runs first on the original image.
  • EasyOCR runs on the primary reader (en+hi) over preprocessed variants.
  • Additional Indic readers (te, kn, bn, ur) run on the original image only.
  • All fragments are deduplicated (case-insensitive) and concatenated.

Public API (drop-in compatible with pipeline/ocr.py):
  • extract_ocr_text(image_path) -> str
  • get_text_quality_score(ocr_text, caption) -> float
"""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── Configuration ──────────────────────────────────────────────────────────────

# Minimum confidence for Surya OCR blocks to be included.
SURYA_MIN_CONFIDENCE = 0.25

# EasyOCR language groups — one reader per script family.
_LANGUAGE_GROUPS: list[list[str]] = [
    ["en", "hi"],   # Devanagari — Hindi, Marathi, Sanskrit (primary)
    ["te", "en"],   # Telugu
    ["kn", "en"],   # Kannada
    ["bn", "en"],   # Bengali
    ["ur", "en"],   # Urdu
]

# ── Singletons ─────────────────────────────────────────────────────────────────

_surya_predictor: Any = None
_surya_manager: Any = None
_surya_lock = threading.Lock()

_easyocr_readers: list[Any] = []
_easyocr_lock = threading.Lock()

# ── Regex patterns ─────────────────────────────────────────────────────────────

URL_PATTERN = re.compile(r"https?://|www\.", re.IGNORECASE)
WHITESPACE_PATTERN = re.compile(r"\s+")

SPAM_PHRASES = (
    "click here", "subscribe now", "follow for more",
    "limited time offer", "dm me", "whatsapp me", "join my channel",
)
SCAM_PHRASES = (
    "free money", "guaranteed income", "earn money instantly",
    "double your money", "risk free profit", "investment scheme",
)
PROMOTIONAL_PHRASES = (
    "buy now", "sale", "discount", "sponsored",
    "advertisement", "promo code", "brand deal",
)
FAKE_HISTORY_PHRASES = (
    "aliens built this temple", "secret history they hide",
    "proof historians lied", "fake history exposed",
    "ancient astronauts built",
)


# ══════════════════════════════════════════════════════════════════════════════
# Preprocessing (shared with EasyOCR pass)
# ══════════════════════════════════════════════════════════════════════════════

def _preprocess_variants(image_path: str) -> list[np.ndarray]:
    """Return a list of image variants that improve OCR on different content types.

    Variant 0 — original (handles clean, high-contrast images)
    Variant 1 — upscaled + CLAHE (memes with colourful/gradient backgrounds)
    Variant 2 — adaptive threshold (stylized/outlined fonts on busy backgrounds)
    Variant 3 — sharpened (blurry/compressed social-media images)
    """
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        return []

    h, w = img_bgr.shape[:2]

    # Upscale if smaller than 600px on the short side (low-res posters / thumbnails)
    if min(h, w) < 600:
        scale = 600 / min(h, w)
        img_bgr = cv2.resize(img_bgr, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_LANCZOS4)

    variants: list[np.ndarray] = [img_bgr]   # variant 0 — original (possibly upscaled)

    # Variant 1: CLAHE on L-channel (boosts low-contrast / dark-overlay text)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    enhanced = cv2.merge([l_eq, a, b])
    variants.append(cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR))

    # Variant 2: grayscale + adaptive threshold (stylized/outlined white-on-dark text)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    adaptive = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=21, C=8,
    )
    variants.append(cv2.cvtColor(adaptive, cv2.COLOR_GRAY2BGR))

    # Variant 3: unsharp mask (blurry compressed social-media images)
    blurred = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=2)
    sharpened = cv2.addWeighted(img_bgr, 1.5, blurred, -0.5, 0)
    variants.append(sharpened)

    return variants


# ══════════════════════════════════════════════════════════════════════════════
# SuryaOCR engine
# ══════════════════════════════════════════════════════════════════════════════

def _get_surya_predictor() -> Any:
    """Return (manager, recognition_predictor), initialised once.

    Uses SuryaInferenceManager which auto-spawns vllm (NVIDIA) or
    llama-server (CPU/Apple Silicon).
    """
    global _surya_predictor, _surya_manager
    if _surya_predictor is not None:
        return _surya_predictor

    with _surya_lock:
        if _surya_predictor is not None:
            return _surya_predictor

        try:
            from surya.inference import SuryaInferenceManager
            from surya.recognition import RecognitionPredictor

            _surya_manager = SuryaInferenceManager()
            _surya_predictor = RecognitionPredictor(_surya_manager)
            logger.info("SuryaOCR predictor initialised (manager=%s)", type(_surya_manager).__name__)
        except Exception:
            logger.exception("SuryaOCR initialisation failed — Surya pass will be skipped")
            _surya_predictor = None

    return _surya_predictor


def _run_surya_ocr(image_path: str) -> list[str]:
    """Run SuryaOCR on an image and return text fragments.

    Surya returns structured blocks with layout labels, bounding boxes,
    HTML content, and confidence scores.  We extract the html/text from
    each non-skipped block.
    """
    predictor = _get_surya_predictor()
    if predictor is None:
        return []

    try:
        from PIL import Image as PILImage
        img = PILImage.open(image_path).convert("RGB")

        # RecognitionPredictor accepts a list of images.
        results = predictor([img])

        fragments: list[str] = []
        if results and len(results) > 0:
            page = results[0]  # single image → single page result
            blocks = getattr(page, "blocks", None) or []
            for block in blocks:
                # Skip visual-only blocks (images, figures).
                if getattr(block, "skipped", False):
                    continue
                if getattr(block, "error", False):
                    continue
                # Filter by confidence.
                conf = getattr(block, "confidence", 1.0)
                if conf < SURYA_MIN_CONFIDENCE:
                    continue

                # Prefer html content (richer), fall back to text.
                text = getattr(block, "html", "") or ""
                # Strip HTML tags to get plain text.
                text = re.sub(r"<[^>]+>", " ", text).strip()
                if text:
                    fragments.append(text)

        logger.info("SuryaOCR extracted %d text blocks from %s", len(fragments), Path(image_path).name)
        return fragments
    except Exception:
        logger.exception("SuryaOCR inference failed for %s", Path(image_path).name)
        return []


# ══════════════════════════════════════════════════════════════════════════════
# EasyOCR engine (Indic-script specialist)
# ══════════════════════════════════════════════════════════════════════════════

def _get_easyocr_readers() -> list[Any]:
    """Return one EasyOCR reader per language group, initialised once.

    Each Indic script must be in its own reader (EasyOCR constraint).
    Readers are cached for the lifetime of the process.
    """
    global _easyocr_readers
    if _easyocr_readers:
        return _easyocr_readers

    with _easyocr_lock:
        if _easyocr_readers:
            return _easyocr_readers

        import torch
        import easyocr
        use_gpu = torch.cuda.is_available()
        logger.info("Initialising %d EasyOCR readers (gpu=%s)", len(_LANGUAGE_GROUPS), use_gpu)

        built: list[Any] = []
        for langs in _LANGUAGE_GROUPS:
            try:
                reader = easyocr.Reader(
                    langs,
                    gpu=use_gpu,
                    download_enabled=True,
                    verbose=False,
                )
                built.append(reader)
                logger.info("EasyOCR reader ready: %s", langs)
            except Exception:
                logger.exception("EasyOCR reader failed for langs=%s — skipping", langs)

        _easyocr_readers = built
        logger.info("EasyOCR: %d/%d readers loaded", len(built), len(_LANGUAGE_GROUPS))

    return _easyocr_readers


# Keep old name for model_warmup.py compatibility
def _get_ocr() -> list[Any]:
    return _get_easyocr_readers()


def _run_easyocr_on_array(reader: Any, img: np.ndarray) -> list[str]:
    """Run EasyOCR on a numpy array; return list of text strings."""
    try:
        results = reader.readtext(img, detail=0, paragraph=True)
        return [str(r) for r in results if r and str(r).strip()]
    except Exception:
        logger.debug("EasyOCR pass failed on variant", exc_info=True)
        return []


def _run_easyocr_pass(image_path: str) -> list[str]:
    """Run all EasyOCR Indic readers and return deduplicated fragments.

    Primary reader (en+hi) runs on all 4 preprocessing variants.
    Additional readers run on the original image only.
    """
    readers = _get_easyocr_readers()
    if not readers:
        return []

    variants = _preprocess_variants(image_path)
    fragments: list[str] = []

    for reader in readers:
        if variants:
            run_variants = variants if reader is readers[0] else variants[:1]
            for variant in run_variants:
                fragments.extend(_run_easyocr_on_array(reader, variant))
        else:
            # cv2 failed — fall back to raw path for primary reader only
            if reader is readers[0]:
                try:
                    results = reader.readtext(image_path, detail=0, paragraph=True)
                    fragments.extend(str(r) for r in results if r and str(r).strip())
                except Exception:
                    logger.debug("EasyOCR raw-path fallback failed", exc_info=True)

    return fragments


# ══════════════════════════════════════════════════════════════════════════════
# Hybrid merge
# ══════════════════════════════════════════════════════════════════════════════

def _normalize_text(text: str) -> str:
    return WHITESPACE_PATTERN.sub(" ", text).strip()


def _merge_fragments(*fragment_lists: list[str]) -> str:
    """Deduplicate and merge text fragments from multiple OCR engines.

    Uses case-insensitive deduplication to avoid counting the same
    text found by both Surya and EasyOCR.
    """
    seen: set[str] = set()
    merged: list[str] = []

    for fragments in fragment_lists:
        for fragment in fragments:
            norm = fragment.strip()
            key = norm.lower()
            if norm and key not in seen:
                seen.add(key)
                merged.append(norm)

    return _normalize_text(" ".join(merged))


# ══════════════════════════════════════════════════════════════════════════════
# Public API
# ══════════════════════════════════════════════════════════════════════════════

def extract_ocr_text(image_path: str, surya_only: bool = True) -> str:
    """Extract OCR text using SuryaOCR by default, with EasyOCR fallback in hybrid mode.

    If ``surya_only`` is True, only Surya is attempted. If it is False, Surya is
    tried first and EasyOCR is used as a fallback when Surya produces no text.
    """
    logger.info("OCR inference started: %s", Path(image_path).name)
    try:
        if surya_only:
            surya_fragments = _run_surya_ocr(image_path)
            logger.info(
                "SuryaOCR pass: %d fragments, %d chars",
                len(surya_fragments),
                sum(len(f) for f in surya_fragments),
            )
            text = _merge_fragments(surya_fragments)
            logger.info("OCR completed: %d chars", len(text))
            return text

        # ── Hybrid mode: Surya first, EasyOCR fallback ─────────────────────
        surya_fragments = _run_surya_ocr(image_path)
        logger.info(
            "SuryaOCR pass: %d fragments, %d chars",
            len(surya_fragments),
            sum(len(f) for f in surya_fragments),
        )

        easyocr_fragments: list[str] = []
        if not surya_fragments:
            easyocr_fragments = _run_easyocr_pass(image_path)
            logger.info(
                "EasyOCR pass: %d fragments, %d chars",
                len(easyocr_fragments),
                sum(len(f) for f in easyocr_fragments),
            )

        text = _merge_fragments(surya_fragments, easyocr_fragments)

    except Exception:
        logger.exception("OCR inference failed")
        return ""

    logger.info("OCR completed: %d chars", len(text))
    return text


def extract_surya_ocr_text(image_path: str) -> str:
    """Extract only SuryaOCR text, without any EasyOCR fallback."""
    return extract_ocr_text(image_path, surya_only=True)


def get_text_quality_score(ocr_text: str, caption: str | None = None) -> float:
    """Return a conservative spam/scam/promotional quality risk score [0, 1]."""
    logger.info("Text quality scoring started")
    try:
        combined = _normalize_text(f"{ocr_text or ''} {caption or ''}").lower()
        if not combined:
            return 0.0

        score = 0.0
        url_count = len(URL_PATTERN.findall(combined))
        if url_count >= 3:
            score += 0.4
        elif url_count >= 1:
            score += 0.2

        phrase_groups = (
            (SPAM_PHRASES, 0.2),
            (SCAM_PHRASES, 0.35),
            (PROMOTIONAL_PHRASES, 0.2),
            (FAKE_HISTORY_PHRASES, 0.35),
        )
        for phrases, weight in phrase_groups:
            matches = sum(1 for phrase in phrases if phrase in combined)
            if matches:
                score += min(weight * matches, weight + 0.15)

        if combined.count("#") >= 8:
            score += 0.2

        final_score = max(0.0, min(1.0, score))
    except Exception:
        logger.exception("Text quality scoring failed")
        return 0.0

    logger.info("Text quality scoring completed")
    return final_score
