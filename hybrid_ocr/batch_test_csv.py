import argparse
import csv
import random
import re
from pathlib import Path
from typing import Dict, List, Optional

import requests


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def normalize_text(text: str) -> str:
    text = text or ""
    text = re.sub(r"\s+", " ", text.strip())
    return text.lower()


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    previous_row = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current_row = [i]
        for j, cb in enumerate(b, start=1):
            insertions = previous_row[j] + 1
            deletions = current_row[j - 1] + 1
            substitutions = previous_row[j - 1] + (ca != cb)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def char_accuracy(expected: str, actual: str) -> float:
    expected_norm = normalize_text(expected)
    actual_norm = normalize_text(actual)
    if not expected_norm:
        return 1.0 if not actual_norm else 0.0
    dist = levenshtein_distance(expected_norm, actual_norm)
    return max(0.0, 1.0 - dist / len(expected_norm))


def word_accuracy(expected: str, actual: str) -> float:
    expected_words = normalize_text(expected).split()
    actual_words = normalize_text(actual).split()
    if not expected_words:
        return 1.0 if not actual_words else 0.0
    matching = sum(1 for word in expected_words if word in actual_words)
    return matching / len(expected_words)


def load_truth_map(truth_csv: Path) -> Dict[str, str]:
    truth_map: Dict[str, str] = {}
    with truth_csv.open("r", encoding="utf-8", newline="") as csvfile:
        reader = csv.DictReader(csvfile)
        if "filename" not in reader.fieldnames:
            raise ValueError("Truth CSV must include a 'filename' column.")
        text_field = "expected_text" if "expected_text" in reader.fieldnames else "truth_text" if "truth_text" in reader.fieldnames else None
        if not text_field:
            raise ValueError("Truth CSV must include 'expected_text' or 'truth_text' column.")
        for row in reader:
            filename = row["filename"].strip()
            truth_map[filename] = row.get(text_field, "").strip()
    return truth_map


def find_image_files(image_dir: Path) -> List[Path]:
    return sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


def sample_images(image_paths: List[Path], count: int) -> List[Path]:
    sample_count = min(count, len(image_paths))
    return random.sample(image_paths, sample_count)


def run_batch(
    image_paths: List[Path],
    api_url: str,
    output_csv: Path,
    truth_map: Optional[Dict[str, str]] = None,
    captions: Optional[List[str]] = None,
    surya_only: bool = False,
) -> None:
    fieldnames = [
        "filename",
        "expected_text",
        "ocr_text",
        "quality_score",
        "exact_match",
        "char_accuracy",
        "word_accuracy",
        "status",
        "error",
    ]

    with output_csv.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        file_handles = []
        try:
            files = []
            for image_path in image_paths:
                f = image_path.open("rb")
                file_handles.append(f)
                files.append(("files", (image_path.name, f, "application/octet-stream")))

            data = {}
            if captions:
                for caption in captions:
                    data.setdefault("captions", []).append(caption)

            endpoint = "/ocr/batch/surya" if surya_only else "/ocr/batch"
            response = requests.post(f"{api_url}{endpoint}", files=files, data=data)
            response.raise_for_status()
            payload = response.json()
            if "results" not in payload:
                raise ValueError("Unexpected API response")

            for result in payload["results"]:
                filename = result.get("filename", "")
                ocr_text = result.get("text", "")
                quality_score = float(result.get("quality_score", 0.0))
                expected_text = truth_map.get(filename, "") if truth_map else ""
                exact_match = normalize_text(expected_text) == normalize_text(ocr_text)
                writer.writerow({
                    "filename": filename,
                    "expected_text": expected_text,
                    "ocr_text": ocr_text,
                    "quality_score": quality_score,
                    "exact_match": str(exact_match),
                    "char_accuracy": f"{char_accuracy(expected_text, ocr_text):.4f}",
                    "word_accuracy": f"{word_accuracy(expected_text, ocr_text):.4f}",
                    "status": "ok",
                    "error": "",
                })
        except Exception as exc:
            print(f"ERROR: {exc}")
            for image_path in image_paths:
                writer.writerow({
                    "filename": image_path.name,
                    "expected_text": truth_map.get(image_path.name, "") if truth_map else "",
                    "ocr_text": "",
                    "quality_score": 0.0,
                    "exact_match": "False",
                    "char_accuracy": "0.0",
                    "word_accuracy": "0.0",
                    "status": "error",
                    "error": str(exc),
                })
        finally:
            for f in file_handles:
                f.close()

    print(f"Results saved to {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run batch OCR using the Swagger API and export results to CSV."
    )
    parser.add_argument("image_dir", type=Path, help="Directory containing images to test.")
    parser.add_argument("api_url", type=str, help="Base URL of the running Swagger API, e.g. http://127.0.0.1:8000")
    parser.add_argument("--count", type=int, default=10, help="Number of random images to test.")
    parser.add_argument("--output", type=Path, default=Path("ocr_results.csv"), help="CSV output file path.")
    parser.add_argument(
        "--truth-csv",
        type=Path,
        default=None,
        help="Optional CSV file mapping filenames to expected text for accuracy evaluation.",
    )
    parser.add_argument(
        "--surya-only",
        action="store_true",
        help="Use Surya-only OCR mode instead of the hybrid pipeline.",
    )
    args = parser.parse_args()

    if not args.image_dir.exists() or not args.image_dir.is_dir():
        raise SystemExit(f"Image directory not found: {args.image_dir}")

    image_paths = find_image_files(args.image_dir)
    if not image_paths:
        raise SystemExit(f"No supported image files found in {args.image_dir}")

    sampled = sample_images(image_paths, args.count)
    truth_map = load_truth_map(args.truth_csv) if args.truth_csv else None
    run_batch(
        sampled,
        args.api_url.rstrip("/"),
        args.output,
        truth_map=truth_map,
        surya_only=args.surya_only,
    )


if __name__ == "__main__":
    main()
