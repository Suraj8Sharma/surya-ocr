import argparse
import random
from pathlib import Path

from hybrid_ocr import extract_ocr_text


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run hybrid OCR on a random sample of images."
    )
    parser.add_argument(
        "image_dir",
        type=Path,
        help="Directory containing image files to test.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=10,
        help="Number of random images to test (default: 10).",
    )
    args = parser.parse_args()

    if not args.image_dir.exists() or not args.image_dir.is_dir():
        raise SystemExit(f"Image directory not found: {args.image_dir}")

    image_paths = sorted(
        p for p in args.image_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    )
    if not image_paths:
        raise SystemExit(f"No supported image files found in {args.image_dir}")

    sample_count = min(args.count, len(image_paths))
    sampled = random.sample(image_paths, sample_count)

    print(f"Testing {sample_count} random images from: {args.image_dir}\n")
    for idx, image_path in enumerate(sampled, start=1):
        print(f"[{idx}/{sample_count}] {image_path.name}")
        text = extract_ocr_text(str(image_path))
        print("--- OCR output ---")
        if text:
            print(text)
        else:
            print("(no text detected)")
        print("""\n""")

    print("Testing completed.")


if __name__ == "__main__":
    main()
