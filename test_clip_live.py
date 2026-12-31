"""Interactive CLI verification script for FLAG IDENTIFYING using live CLIP inference.

Tests:
- Core 5 countries (India, United States, United Kingdom, Japan, France)
- Additional countries & visually similar flag pairs
- Rotated, cropped, blurry, and vertical-framed flags
- Non-flag images and invalid inputs
- Any custom image path passed via command-line arguments

Usage (from inside backend/):
    python test_clip_live.py
    python test_clip_live.py path/to/custom_flag.jpg
"""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from image_processing import ImageValidationError, preprocess_for_clip
from model import get_model_service
from tests.flag_generator import (
    build_standard_test_flags,
    make_blurry_variant,
    make_cropped_variant,
    make_non_flag_document_image,
    make_rotated_variant,
    make_vertical_framed_variant,
    to_bytes,
)


def run_benchmark() -> int:
    print("=" * 72)
    print("FLAG IDENTIFYING — Live CLIP (openai/clip-vit-base-patch32) Test Suite")
    print("=" * 72)

    service = get_model_service()
    print("Loading CLIP model on CPU...")
    service.ensure_loaded()
    print(f"Model ready in {service.load_time_seconds}s.\n")

    flags = build_standard_test_flags()
    passed = 0
    total = 0

    print(f"{'Test Case':<30} {'Status':<15} {'Predicted':<18} {'Conf%':<8} {'RawCos'}")
    print("-" * 86)

    for expected, img in flags.items():
        total += 1
        pre = preprocess_for_clip(to_bytes(img, "PNG"), f"{expected}.png")
        res = service.identify(pre)
        pred = res["predicted_country"] or "-"
        ok = pred == expected
        if ok:
            passed += 1
        mark = "PASS" if ok else "MISS"
        print(
            f"{expected:<30} {res['status']:<15} {pred:<18} "
            f"{res['confidence_percent']:<8} {res['raw_cosine_similarity']} [{mark}]"
        )

    # Challenge transformations on India
    india = flags["India"]
    variants = [
        ("India (Rotated 12 deg)", make_rotated_variant(india, 12.0), "India"),
        ("India (Cropped 78%)", make_cropped_variant(india, 0.78), "India"),
        ("India (Vertical Frame)", make_vertical_framed_variant(india), "India"),
        ("India (Heavy Blur)", make_blurry_variant(india, 10.0), "India"),
    ]
    for label, img, expected in variants:
        total += 1
        pre = preprocess_for_clip(to_bytes(img, "PNG"), f"{label}.png")
        res = service.identify(pre)
        pred = res["predicted_country"] or "-"
        ok = pred == expected
        if ok:
            passed += 1
        mark = "PASS" if ok else "MISS"
        print(
            f"{label:<30} {res['status']:<15} {pred:<18} "
            f"{res['confidence_percent']:<8} {res['raw_cosine_similarity']} [{mark}]"
        )

    # Non-flag check
    total += 1
    non_flag_pre = preprocess_for_clip(to_bytes(make_non_flag_document_image(), "PNG"), "chart.png")
    non_flag_res = service.identify(non_flag_pre)
    non_flag_ok = non_flag_res["status"] in ("not_a_flag", "low_confidence")
    if non_flag_ok:
        passed += 1
    print(
        f"{'Non-Flag Expense Chart':<30} {non_flag_res['status']:<15} "
        f"{(non_flag_res['predicted_country'] or 'None'):<18} "
        f"{non_flag_res['confidence_percent']:<8} {non_flag_res['raw_cosine_similarity']} "
        f"[{'PASS' if non_flag_ok else 'MISS'}]"
    )

    # Invalid input check
    total += 1
    try:
        preprocess_for_clip(b"invalid-bytes", "corrupt.jpg")
        print("Corrupt Image Test: FAIL (no exception)")
    except ImageValidationError as exc:
        passed += 1
        print(f"{'Corrupt Image Rejection':<30} {'rejected':<15} {'-':<18} {'-':<8} {exc.code} [PASS]")

    print("-" * 86)
    print(f"Summary: {passed}/{total} automated live checks passed.")
    print(
        "Note: Synthetic Pillow flags verify core visual logic; always test real-world "
        "photographs, waving flags, and complex coats of arms across additional countries."
    )
    return 0 if passed == total else 1


def inspect_custom_files(paths: list[str]) -> int:
    service = get_model_service()
    service.ensure_loaded()
    for p in paths:
        file_path = Path(p)
        raw = file_path.read_bytes()
        pre = preprocess_for_clip(raw, file_path.name)
        res = service.identify(pre)
        print(f"\nFile: {file_path}")
        print(f"Status: {res['status']} | Predicted: {res['predicted_country']} | Confidence: {res['confidence_percent']}%")
        print(f"Message: {res['message']}")
        print(f"Top 3: {res['top_candidates'][:3]}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise SystemExit(inspect_custom_files(sys.argv[1:]))
    raise SystemExit(run_benchmark())
