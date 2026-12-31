"""Image validation, preprocessing, multi-view TTA, and visual diagnostics.

Handles real-world flag inputs (JPG, JPEG, PNG, WEBP) across varied sizes,
aspect ratios, transparent backgrounds, rotations, crops, screen captures, and
photographs while catching empty, corrupted, oversized, or unsupported files.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SUPPORTED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB upload ceiling
MAX_WORKING_DIM = 1024               # Downscale huge 4K+ inputs early to save RAM
CLIP_INPUT_SIZE = 224
NEUTRAL_CANVAS_RGB = (226, 232, 240)  # Slate-gray neutral matte for padding/alpha

# Cap Pillow pixel decoding to prevent decompression bomb OOMs (~40 MP)
Image.MAX_IMAGE_PIXELS = 40_000_000


class ImageValidationError(ValueError):
    """Raised when an uploaded file fails format, size, or integrity checks."""

    def __init__(self, message: str, status_code: int = 400, code: str = "invalid_image"):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


@dataclass(frozen=True)
class VisualDiagnostics:
    """Lightweight color, layout, and quality signals extracted from the image."""

    width: int
    height: int
    aspect_ratio: float
    orientation: str
    dominant_colors: Tuple[str, ...]
    top_color: str
    bottom_color: str
    left_color: str
    right_color: str
    center_color: str
    sharpness_score: float
    is_blurry: bool
    has_uniform_border: bool


@dataclass
class PreprocessedImage:
    """Validated RGB image paired with multi-view CLIP crops and visual diagnostics."""

    base_rgb: Image.Image
    clip_views: List[Image.Image]
    diagnostics: VisualDiagnostics
    original_format: str


def validate_and_load_image(
    raw_bytes: bytes,
    filename: Optional[str] = None,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> Tuple[Image.Image, str]:
    """Validate uploaded bytes and decode into a clean EXIF-corrected RGB Pillow image."""
    if not raw_bytes:
        raise ImageValidationError(
            "The uploaded file is empty. Please select a JPG, JPEG, PNG, or WEBP flag image.",
            status_code=400,
            code="empty_file",
        )

    if len(raw_bytes) > max_bytes:
        max_mb = round(max_bytes / (1024 * 1024))
        raise ImageValidationError(
            f"Image file is too large (exceeds {max_mb} MB). Please upload a smaller image.",
            status_code=413,
            code="file_too_large",
        )

    if filename:
        lower_name = filename.lower().strip()
        dot_idx = lower_name.rfind(".")
        ext = lower_name[dot_idx:] if dot_idx != -1 else ""
        if ext and ext not in SUPPORTED_EXTENSIONS:
            raise ImageValidationError(
                "Unsupported file type. Please upload a JPG, JPEG, PNG, or WEBP image.",
                status_code=415,
                code="unsupported_format",
            )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            detected_format = (img.format or "").upper()
            if detected_format not in SUPPORTED_PIL_FORMATS:
                raise ImageValidationError(
                    "Unsupported image format. Please upload a valid JPG, JPEG, PNG, or WEBP file.",
                    status_code=415,
                    code="unsupported_format",
                )
            # Force full image decode to catch truncated or corrupted files immediately.
            img.load()
            transposed = ImageOps.exif_transpose(img)
            rgb_image = _to_clean_rgb(transposed)
    except ImageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageValidationError(
            "Image resolution is excessively large and could not be processed safely.",
            status_code=413,
            code="image_too_large",
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError(
            "The uploaded file appears corrupted or unreadable. Please try another image.",
            status_code=400,
            code="corrupted_image",
        ) from exc

    w, h = rgb_image.size
    if w < 8 or h < 8:
        raise ImageValidationError(
            "Image dimensions are too small to analyze. Please upload a clearer flag image.",
            status_code=400,
            code="image_too_small",
        )

    # Bound working resolution to protect memory on CPU-only deployments.
    if max(w, h) > MAX_WORKING_DIM:
        rgb_image.thumbnail((MAX_WORKING_DIM, MAX_WORKING_DIM), Image.Resampling.BICUBIC)

    return rgb_image, detected_format


def _to_clean_rgb(img: Image.Image) -> Image.Image:
    """Convert palette, grayscale, CMYK, or transparent RGBA images safely to RGB."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (*NEUTRAL_CANVAS_RGB, 255))
        composited = Image.alpha_composite(background, rgba)
        return composited.convert("RGB")
    if img.mode != "RGB":
        return img.convert("RGB")
    return img.copy()


def _trim_uniform_margin(img: Image.Image) -> Tuple[Image.Image, bool]:
    """Trim uniform outer borders (e.g., screen captures or white letterbox margins)."""
    arr = np.asarray(img, dtype=np.uint8)
    h, w, _ = arr.shape
    if h < 48 or w < 48:
        return img, False

    corners = np.array([arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]], dtype=np.float32)
    bg = np.median(corners, axis=0)
    # Check if outer edge rows/cols mostly match the background color.
    diff = np.max(np.abs(arr.astype(np.float32) - bg), axis=2)
    non_bg = diff > 22.0
    if not np.any(non_bg):
        return img, False

    ys, xs = np.where(non_bg)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    # Only trim if margin removal removes at least 8% on some axis and leaves >= 35% image.
    area_ratio = ((x1 - x0) * (y1 - y0)) / float(w * h)
    if area_ratio < 0.92 and (x1 - x0) >= int(w * 0.35) and (y1 - y0) >= int(h * 0.35):
        return img.crop((x0, y0, x1, y1)), True
    return img, False


def _letterbox_square(img: Image.Image, target_size: int = CLIP_INPUT_SIZE) -> Image.Image:
    """Resize while preserving full aspect ratio and pad onto a neutral square canvas."""
    w, h = img.size
    scale = target_size / float(max(w, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (target_size, target_size), NEUTRAL_CANVAS_RGB)
    offset_x = (target_size - new_w) // 2
    offset_y = (target_size - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas


def _center_focus_crop(img: Image.Image, fraction: float = 0.86) -> Image.Image:
    """Crop the central region and gently normalize contrast for outdoor/screen photos."""
    w, h = img.size
    cw = max(16, int(round(w * fraction)))
    ch = max(16, int(round(h * fraction)))
    left = (w - cw) // 2
    top = (h - ch) // 2
    cropped = img.crop((left, top, left + cw, top + ch))
    enhanced = ImageOps.autocontrast(cropped, cutoff=1)
    return enhanced.resize((CLIP_INPUT_SIZE, CLIP_INPUT_SIZE), Image.Resampling.BICUBIC)


def _classify_rgb_pixel(r: float, g: float, b: float) -> str:
    """Map an RGB triplet into a coarse perceptual flag color name."""
    max_c = max(r, g, b)
    min_c = min(r, g, b)
    delta = max_c - min_c
    val = max_c / 255.0
    sat = (delta / max_c) if max_c > 0 else 0.0

    if val < 0.20:
        return "black"
    if sat < 0.18:
        if val > 0.76:
            return "white"
        if val < 0.35:
            return "black"
        return "gray"

    if delta == 0:
        hue = 0.0
    elif max_c == r:
        hue = 60.0 * (((g - b) / delta) % 6.0)
    elif max_c == g:
        hue = 60.0 * (((b - r) / delta) + 2.0)
    else:
        hue = 60.0 * (((r - g) / delta) + 4.0)

    if hue < 15 or hue >= 342:
        return "maroon" if val < 0.52 else "red"
    if 15 <= hue < 42:
        return "orange"
    if 42 <= hue < 68:
        return "yellow"
    if 68 <= hue < 168:
        return "green"
    if 168 <= hue < 208:
        return "light blue" if val > 0.65 else "blue"
    if 208 <= hue < 262:
        if val < 0.45:
            return "dark blue"
        if sat < 0.55 and val > 0.70:
            return "light blue"
        return "blue"
    if 262 <= hue < 318:
        return "purple"
    return "red"


def _region_dominant_color(arr: np.ndarray) -> str:
    """Return the most common perceptual color inside an RGB uint8 region."""
    if arr.size == 0:
        return "unknown"
    small = Image.fromarray(arr).resize((24, 24), Image.Resampling.BILINEAR)
    pixels = np.asarray(small, dtype=np.float32).reshape(-1, 3)
    counts: Dict[str, int] = {}
    for r, g, b in pixels:
        label = _classify_rgb_pixel(float(r), float(g), float(b))
        counts[label] = counts.get(label, 0) + 1
    return max(counts.items(), key=lambda kv: kv[1])[0]


def analyze_visual_features(img: Image.Image, has_uniform_border: bool = False) -> VisualDiagnostics:
    """Compute dominant perceptual colors, spatial zones, and blur score."""
    w, h = img.size
    aspect_ratio = round(w / float(h), 2)
    if aspect_ratio > 1.15:
        orientation = "horizontal"
    elif aspect_ratio < 0.87:
        orientation = "vertical"
    else:
        orientation = "square"

    # Downsample to 64x64 for fast deterministic color & spatial analysis.
    sample = np.asarray(img.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
    counts: Dict[str, int] = {}
    for r, g, b in sample.reshape(-1, 3):
        label = _classify_rgb_pixel(float(r), float(g), float(b))
        counts[label] = counts.get(label, 0) + 1

    total = float(sample.shape[0] * sample.shape[1])
    sorted_colors = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    dominant = tuple(
        name
        for name, cnt in sorted_colors
        if name != "gray" and (cnt / total) >= 0.05
    )[:5]
    if not dominant and sorted_colors:
        dominant = tuple(name for name, _ in sorted_colors[:3])

    sample_u8 = sample.astype(np.uint8)
    top_color = _region_dominant_color(sample_u8[:18, 8:56])
    bottom_color = _region_dominant_color(sample_u8[46:, 8:56])
    left_color = _region_dominant_color(sample_u8[8:56, :18])
    right_color = _region_dominant_color(sample_u8[8:56, 46:])
    center_color = _region_dominant_color(sample_u8[20:44, 20:44])

    # Estimate sharpness via discrete Laplacian variance on grayscale preview.
    gray_img = img.convert("L")
    gray_img.thumbnail((256, 256), Image.Resampling.BILINEAR)
    gray = np.asarray(gray_img, dtype=np.float32)
    if gray.shape[0] >= 4 and gray.shape[1] >= 4:
        lap = (
            -4.0 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        sharpness_score = float(np.var(lap))
    else:
        sharpness_score = 0.0

    # Flat vector illustrations can have sharp edges with moderate variance;
    # very blurry photos typically fall below ~18.0.
    is_blurry = sharpness_score < 18.0

    return VisualDiagnostics(
        width=w,
        height=h,
        aspect_ratio=aspect_ratio,
        orientation=orientation,
        dominant_colors=dominant,
        top_color=top_color,
        bottom_color=bottom_color,
        left_color=left_color,
        right_color=right_color,
        center_color=center_color,
        sharpness_score=round(sharpness_score, 2),
        is_blurry=is_blurry,
        has_uniform_border=has_uniform_border,
    )


def preprocess_for_clip(
    raw_bytes: bytes,
    filename: Optional[str] = None,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> PreprocessedImage:
    """Validate, trim outer borders, extract diagnostics, and build multi-view CLIP inputs."""
    base_rgb, detected_format = validate_and_load_image(
        raw_bytes=raw_bytes,
        filename=filename,
        max_bytes=max_bytes,
    )
    trimmed_rgb, has_uniform_border = _trim_uniform_margin(base_rgb)
    diagnostics = analyze_visual_features(trimmed_rgb, has_uniform_border=has_uniform_border)

    # View 1: Full-aspect letterboxed canvas (prevents center-crop clipping of 2:1 or vertical flags).
    view_letterbox = _letterbox_square(trimmed_rgb, CLIP_INPUT_SIZE)
    # View 2: Full-frame direct resize (covers full ViT patch grid without border padding).
    view_full = trimmed_rgb.resize((CLIP_INPUT_SIZE, CLIP_INPUT_SIZE), Image.Resampling.BICUBIC)
    # View 3: Central auto-contrasted view (reduces wall/sky/bezel distractions in photos).
    view_center = _center_focus_crop(trimmed_rgb, fraction=0.86)

    views = [view_letterbox, view_full, view_center]

    return PreprocessedImage(
        base_rgb=trimmed_rgb,
        clip_views=views,
        diagnostics=diagnostics,
        original_format=detected_format,
    )
