"""Input check before SfM: every image must decode, and images sharing a camera must have one resolution.

Called by scripts/01_sfm_hloc.sh, so that a bad input stops the run before the slow feature matching.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from src.sfm.sfm_report import IMAGE_SUFFIXES


def find_problems(image_dir: Path, camera_mode: str) -> List[str]:
    """Lists unreadable images and resolution mismatches below image_dir.

    Args:
        image_dir: Input image directory.
        camera_mode: CAMERA_MODE; SINGLE compares all images, PER_FOLDER compares each folder, others compare none.

    Returns:
        List[str]: One line per problem, empty when the input is fine.
    """
    from PIL import Image

    problems: List[str] = []
    groups: Dict[str, Dict[Tuple[int, int], List[str]]] = {}
    for path in sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES):
        name = path.relative_to(image_dir).as_posix()
        try:
            with Image.open(path) as img:
                img.load()
                size = img.size
        except Exception as error:
            problems.append(f"unreadable: {name} ({error})")
            continue
        if camera_mode in ("SINGLE", "PER_FOLDER"):
            folder = path.parent.relative_to(image_dir).as_posix() if camera_mode == "PER_FOLDER" else "."
            groups.setdefault(folder, {}).setdefault(size, []).append(name)

    for folder, sizes in groups.items():
        if len(sizes) > 1:
            listed = ", ".join(f"{w}x{h}: {len(names)} images, e.g. {names[0]}" for (w, h), names in sizes.items())
            problems.append(f"mixed resolutions in '{folder}' with CAMERA_MODE={camera_mode} ({listed})")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description="Check SfM input images")
    parser.add_argument("image_dir", help="Input image directory")
    parser.add_argument("--camera_mode", default=os.environ.get("CAMERA_MODE", "SINGLE"))
    args = parser.parse_args()

    problems = find_problems(Path(args.image_dir), args.camera_mode.upper())
    if problems:
        print("[FATAL] Input images failed the check:", *problems, sep="\n  ", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
