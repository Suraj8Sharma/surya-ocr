"""Docker-based Surya OCR integration for reliable inference."""

import json
import logging
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


def run_surya_docker(image_path: str) -> str:
    """Run Surya OCR via Docker container.
    
    Requires:
    - Docker installed and running
    - Surya image: ghcr.io/VikParuchuri/surya:latest
    
    Usage:
        docker pull ghcr.io/VikParuchuri/surya:latest
    """
    try:
        # Get absolute path
        abs_path = Path(image_path).resolve()
        
        if not abs_path.exists():
            logger.error(f"Image file not found: {abs_path}")
            return ""
        
        logger.info(f"Running Surya OCR via Docker on: {abs_path}")
        
        # Mount the image directory and run Surya
        result = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "-v", f"{abs_path.parent}:/input",
                "ghcr.io/VikParuchuri/surya:latest",
                "surya",
                "ocr",
                f"/input/{abs_path.name}",
                "--output_dir", "/tmp/surya_output",
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        
        if result.returncode != 0:
            logger.error(f"Surya Docker error: {result.stderr}")
            return ""
        
        logger.info(f"Surya Docker output:\n{result.stdout}")
        
        # Extract text from markdown output
        text = _parse_surya_markdown_output(result.stdout)
        return text
        
    except subprocess.TimeoutExpired:
        logger.error("Surya Docker command timed out")
        return ""
    except Exception as exc:
        logger.exception(f"Surya Docker execution failed: {exc}")
        return ""


def _parse_surya_markdown_output(output: str) -> str:
    """Parse Surya markdown output and extract text."""
    if not output:
        return ""
    
    lines = output.split('\n')
    text_lines = []
    
    for line in lines:
        # Skip markdown headers and metadata
        if line.startswith('#') or line.startswith('---'):
            continue
        if '```' in line:
            continue
        if line.strip():
            text_lines.append(line.strip())
    
    return ' '.join(text_lines)
