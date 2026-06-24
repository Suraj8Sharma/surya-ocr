import unittest
from pathlib import Path

from hybrid_ocr import extract_ocr_text


class HybridOcrFallbackTests(unittest.TestCase):
    def test_extract_ocr_text_falls_back_to_easyocr_when_surya_is_unavailable(self) -> None:
        image_path = Path(__file__).resolve().parent.parent / "images" / "hello world.webp"
        self.assertTrue(image_path.exists(), f"sample image missing: {image_path}")

        text = extract_ocr_text(str(image_path), surya_only=False)

        self.assertTrue(text.strip(), "expected OCR text from EasyOCR fallback")


if __name__ == "__main__":
    unittest.main()
