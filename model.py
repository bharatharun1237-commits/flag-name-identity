"""CLIP-based country flag recognition service (`openai/clip-vit-base-patch32`).

Implements a thread-safe singleton around Hugging Face's CLIP ViT-B/32 model
configured for CPU-compatible inference, memory-conscious initialization,
multi-view Test-Time Augmentation (TTA), non-flag domain gating, and spatial
color verification for visually similar / mirror-pair flags.
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

try:
    from .countries import COUNTRIES, CountryFlagRecord, build_clip_prompts
    from .image_processing import PreprocessedImage, VisualDiagnostics
except ImportError:
    from countries import COUNTRIES, CountryFlagRecord, build_clip_prompts
    from image_processing import PreprocessedImage, VisualDiagnostics

logger = logging.getLogger("flag_identifying.model")

MODEL_ID = os.getenv("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32")
EFFECTIVE_SOFTMAX_CAP = float(os.getenv("CLIP_SOFTMAX_SCALE_CAP", "55.0"))

# Keep OpenMP / PyTorch thread pool compact on CPU laptops and cloud containers.
_DEFAULT_THREADS = max(1, min(4, int(os.getenv("TORCH_NUM_THREADS", "2"))))
torch.set_num_threads(_DEFAULT_THREADS)

_FLAG_DOMAIN_PROMPTS = [
    "a national flag of a sovereign country",
    "a flat graphic illustration of a country flag",
    "a photograph of a country flag waving outdoors on a pole",
    "a rectangular country banner featuring stripes, stars, crosses, or a national emblem",
]

_NON_FLAG_DOMAIN_PROMPTS = [
    "a portrait photograph of a person, face, or crowd",
    "a photograph of an animal, pet, dog, cat, or wildlife",
    "food, a prepared meal, fruit, or a beverage",
    "a natural landscape of mountains, forest, ocean, or sky without a flag",
    "a vehicle, car, building, or street scene without a flag",
    "a screenshot of computer code, text document, or mobile app interface",
    "a financial chart, table, receipt, or spreadsheet",
    "an everyday household object, furniture, or electronic device",
    "an abstract texture, blank solid color, or blurry noise without any flag",
    "a product package or corporate brand icon that is not a national flag",
]

# Prompt weights emphasize canonical flag wording while preserving visual disambiguation.
_TEMPLATE_WEIGHTS = torch.tensor([0.35, 0.25, 0.20, 0.20], dtype=torch.float32)

# Directional color expectations used strictly as a mild disambiguator when top
# CLIP candidates are mirror/vertical flips or close horizontal tricolors.
_SPATIAL_COLOR_EXPECTATIONS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "ID": {"top": ("red", "maroon"), "bottom": ("white",)},
    "MC": {"top": ("red", "maroon"), "bottom": ("white",)},
    "PL": {"top": ("white",), "bottom": ("red", "maroon")},
    "UA": {"top": ("blue", "light blue"), "bottom": ("yellow",)},
    "IE": {"left": ("green",), "right": ("orange", "yellow")},
    "CI": {"left": ("orange", "yellow"), "right": ("green",)},
    "ML": {"left": ("green",), "right": ("red", "maroon")},
    "GN": {"left": ("red", "maroon"), "right": ("green",)},
    "NL": {"top": ("red",), "bottom": ("blue", "dark blue")},
    "LU": {"top": ("red",), "bottom": ("light blue", "blue")},
    "RU": {"top": ("white",), "bottom": ("red",)},
    "DE": {"top": ("black",), "bottom": ("yellow", "orange")},
    "HU": {"top": ("red",), "bottom": ("green",)},
    "BG": {"top": ("white",), "bottom": ("red",)},
    "CO": {"top": ("yellow",), "bottom": ("red",)},
    "AM": {"top": ("red",), "bottom": ("orange", "yellow")},
    "YE": {"top": ("red",), "bottom": ("black",)},
    "SL": {"top": ("green",), "bottom": ("blue", "dark blue")},
    "GA": {"top": ("green",), "bottom": ("blue", "dark blue")},
    "TH": {"top": ("red",), "center": ("dark blue", "blue"), "bottom": ("red",)},
    "CR": {"top": ("blue", "dark blue"), "center": ("red",), "bottom": ("blue", "dark blue")},
}


def _extract_tensor(output: Any, preferred_attr: str) -> torch.Tensor:
    """Safely extract a feature tensor across Transformers 4.x and 5.x signatures."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, preferred_attr) and getattr(output, preferred_attr) is not None:
        return getattr(output, preferred_attr)
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if isinstance(output, (tuple, list)) and len(output) > 0:
        return output[0]
    raise TypeError(f"Unexpected CLIP feature output type: {type(output)!r}")


class FlagIdentifierService:
    """Thread-safe singleton managing CLIP loading and country flag prediction."""

    def __init__(self, model_id: str = MODEL_ID) -> None:
        self.model_id = model_id
        self.device = torch.device("cpu")
        self._lock = threading.Lock()

        self._status: str = "uninitialized"  # uninitialized | loading | ready | error
        self._error_message: Optional[str] = None
        self._load_time_seconds: Optional[float] = None

        self._model: Optional[CLIPModel] = None
        self._processor: Optional[CLIPProcessor] = None
        self._country_text_features: Optional[torch.Tensor] = None
        self._gate_text_features: Optional[torch.Tensor] = None
        self._effective_scale: float = EFFECTIVE_SOFTMAX_CAP

    @property
    def status(self) -> str:
        return self._status

    @property
    def is_ready(self) -> bool:
        return self._status == "ready" and self._model is not None

    @property
    def error_message(self) -> Optional[str]:
        return self._error_message

    @property
    def load_time_seconds(self) -> Optional[float]:
        return self._load_time_seconds

    def get_health_snapshot(self) -> Dict[str, Any]:
        """Return current readiness and model configuration metadata."""
        return {
            "model_name": self.model_id,
            "model_status": self._status,
            "model_ready": self.is_ready,
            "device": str(self.device),
            "countries_supported": len(COUNTRIES),
            "load_time_seconds": self._load_time_seconds,
            "error": self._error_message,
        }

    def start_background_warmup(self) -> None:
        """Warm up the CLIP model asynchronously so HTTP server binds immediately."""
        if self._status in ("loading", "ready"):
            return
        thread = threading.Thread(target=self._safe_warmup, name="clip-warmup", daemon=True)
        thread.start()

    def _safe_warmup(self) -> None:
        try:
            self.ensure_loaded()
        except Exception as exc:  # pragma: no cover - logged for startup diagnostics
            logger.exception("Background CLIP warmup failed: %s", exc)

    def ensure_loaded(self) -> None:
        """Load CLIP model and precompute text embeddings once across all threads."""
        if self.is_ready:
            return

        with self._lock:
            if self.is_ready:
                return

            started = time.perf_counter()
            self._status = "loading"
            self._error_message = None
            logger.info("Loading CLIP model '%s' on CPU...", self.model_id)

            try:
                processor = CLIPProcessor.from_pretrained(self.model_id)
                model = CLIPModel.from_pretrained(self.model_id)
                model.to(self.device)
                model.eval()

                # Precompute normalized text embeddings in compact batches to limit peak RAM.
                country_features = self._encode_country_prompts(model, processor)
                gate_features = self._encode_texts(
                    model,
                    processor,
                    _FLAG_DOMAIN_PROMPTS + _NON_FLAG_DOMAIN_PROMPTS,
                    batch_size=16,
                )

                raw_logit_scale = float(model.logit_scale.exp().detach().cpu().item())
                self._effective_scale = min(raw_logit_scale, EFFECTIVE_SOFTMAX_CAP)

                self._processor = processor
                self._model = model
                self._country_text_features = country_features
                self._gate_text_features = gate_features
                self._load_time_seconds = round(time.perf_counter() - started, 2)
                self._status = "ready"
                logger.info(
                    "CLIP model '%s' ready in %.2fs (%d countries indexed).",
                    self.model_id,
                    self._load_time_seconds,
                    len(COUNTRIES),
                )
            except Exception as exc:
                self._status = "error"
                self._error_message = str(exc)
                logger.exception("Failed to initialize CLIP model '%s'", self.model_id)
                raise
            finally:
                gc.collect()

    def _encode_texts(
        self,
        model: CLIPModel,
        processor: CLIPProcessor,
        texts: List[str],
        batch_size: int = 32,
    ) -> torch.Tensor:
        """Encode and L2-normalize a list of text prompts in small CPU batches."""
        chunks: List[torch.Tensor] = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i : i + batch_size]
                tokens = processor(
                    text=batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=77,
                    return_tensors="pt",
                )
                tokens = {k: v.to(self.device) for k, v in tokens.items()}
                raw_feats = model.get_text_features(**tokens)
                feats = _extract_tensor(raw_feats, "text_embeds").float()
                feats = F.normalize(feats, p=2, dim=-1)
                chunks.append(feats.cpu())
                del tokens, raw_feats, feats
        return torch.cat(chunks, dim=0)

    def _encode_country_prompts(
        self,
        model: CLIPModel,
        processor: CLIPProcessor,
    ) -> torch.Tensor:
        """Precompute weighted ensemble text prototypes for all 195 countries."""
        all_prompts: List[str] = []
        for country in COUNTRIES:
            all_prompts.extend(build_clip_prompts(country))

        flat_embeddings = self._encode_texts(model, processor, all_prompts, batch_size=32)
        num_templates = len(_TEMPLATE_WEIGHTS)
        reshaped = flat_embeddings.view(len(COUNTRIES), num_templates, -1)
        weights = _TEMPLATE_WEIGHTS.view(1, num_templates, 1)
        weighted = (reshaped * weights).sum(dim=1)
        return F.normalize(weighted, p=2, dim=-1)

    def identify(self, preprocessed: PreprocessedImage) -> Dict[str, Any]:
        """Run multi-view CLIP inference and return structured identification results."""
        self.ensure_loaded()
        assert self._model is not None
        assert self._processor is not None
        assert self._country_text_features is not None
        assert self._gate_text_features is not None

        started = time.perf_counter()
        views = preprocessed.clip_views
        view_weights = torch.tensor([0.45, 0.35, 0.20], dtype=torch.float32)
        if len(views) != 3:
            view_weights = torch.full((len(views),), 1.0 / len(views), dtype=torch.float32)

        with torch.inference_mode():
            image_inputs = self._processor(
                images=views,
                do_resize=False,
                do_center_crop=False,
                return_tensors="pt",
            )
            pixel_values = image_inputs["pixel_values"].to(self.device)
            raw_img_feats = self._model.get_image_features(pixel_values=pixel_values)
            view_feats = _extract_tensor(raw_img_feats, "image_embeds").float().cpu()
            view_feats = F.normalize(view_feats, p=2, dim=-1)

            pooled_image = (view_feats * view_weights.view(-1, 1)).sum(dim=0, keepdim=True)
            pooled_image = F.normalize(pooled_image, p=2, dim=-1)

            # 1. Evaluate non-flag vs flag domain gate using CLIP cosine similarities.
            gate_sims = (pooled_image @ self._gate_text_features.T).squeeze(0)
            gate_probs = F.softmax(gate_sims * 30.0, dim=0)
            n_flag_prompts = len(_FLAG_DOMAIN_PROMPTS)
            flag_domain_prob = float(gate_probs[:n_flag_prompts].sum().item())
            max_flag_prompt_cos = float(gate_sims[:n_flag_prompts].max().item())

            # 2. Compute raw CLIP cosine similarities across all 195 country prototypes.
            raw_country_sims = (pooled_image @ self._country_text_features.T).squeeze(0)

        # 3. Apply a bounded spatial-orientation verification nudge ONLY for top candidates
        #    when mirror/flip flags have near-identical CLIP scores.
        adjusted_sims = self._apply_spatial_verification(
            raw_country_sims,
            preprocessed.diagnostics,
        )

        probs = F.softmax(adjusted_sims * self._effective_scale, dim=0)
        top_k = torch.topk(probs, k=5)
        top_indices = top_k.indices.tolist()
        top_probs = top_k.values.tolist()

        best_idx = top_indices[0]
        best_country = COUNTRIES[best_idx]
        best_prob = float(top_probs[0])
        second_prob = float(top_probs[1])
        best_raw_cos = float(raw_country_sims[best_idx].item())
        margin = best_prob - second_prob

        top_candidates = [
            {
                "code": COUNTRIES[idx].code,
                "country": COUNTRIES[idx].name,
                "confidence_percent": round(float(prob) * 100.0, 1),
                "raw_cosine_similarity": round(float(raw_country_sims[idx].item()), 4),
                "pattern": COUNTRIES[idx].pattern,
                "colors": list(COUNTRIES[idx].colors),
            }
            for idx, prob in zip(top_indices, top_probs)
        ]

        # 4. Determine outcome status without ever fabricating certainty or rejecting valid flags.
        is_likely_non_flag = (
            flag_domain_prob < 0.22
            or (flag_domain_prob < 0.42 and best_raw_cos < 0.225 and best_prob < 0.25)
        )

        inference_ms = round((time.perf_counter() - started) * 1000.0, 1)
        diagnostics = preprocessed.diagnostics

        if is_likely_non_flag:
            return {
                "status": "not_a_flag",
                "is_flag": False,
                "predicted_country": None,
                "country_code": None,
                "confidence_percent": 0.0,
                "confidence_note": (
                    "AI confidence scores reflect relative CLIP visual-text similarity, "
                    "not calibrated statistical probability."
                ),
                "flag_likelihood_percent": round(flag_domain_prob * 100.0, 1),
                "raw_cosine_similarity": round(best_raw_cos, 4),
                "message": (
                    "The uploaded image does not appear to contain a recognizable country flag. "
                    "Please upload a clear JPG, JPEG, PNG, or WEBP image showing a national flag."
                ),
                "confirmation_prompt": None,
                "explanation": (
                    "CLIP zero-shot domain comparison scored this image much closer to general "
                    "non-flag scenes than to national flag imagery, so no country was guessed."
                ),
                "uncertainty_warning": (
                    "Avoid cropped backgrounds without a visible flag, heavy obstructions, or "
                    "non-flag graphics."
                ),
                "similar_flag_note": None,
                "country_details": None,
                "top_candidates": top_candidates[:3],
                "visual_diagnostics": _serialize_diagnostics(diagnostics, preprocessed.original_format),
                "model_info": {
                    "model_name": self.model_id,
                    "inference_ms": inference_ms,
                    "countries_evaluated": len(COUNTRIES),
                },
            }

        confidence_pct = round(best_prob * 100.0, 1)
        runner_up = COUNTRIES[top_indices[1]]

        is_low_confidence = (
            confidence_pct < 52.0
            or best_raw_cos < 0.235
            or margin < 0.08
            or (diagnostics.is_blurry and confidence_pct < 68.0)
        )

        similar_flag_note = _build_similar_flag_note(best_country, runner_up, margin)
        explanation = _build_explanation(best_country, diagnostics, best_raw_cos, max_flag_prompt_cos)

        if is_low_confidence:
            reasons: List[str] = []
            if margin < 0.10:
                reasons.append(
                    f"it shares close visual features with {runner_up.name} "
                    f"({round(second_prob * 100.0, 1)}%)"
                )
            if diagnostics.is_blurry:
                reasons.append("the uploaded image appears soft or blurry")
            if best_raw_cos < 0.24:
                reasons.append("the flag angle, crop, or background reduces visual clarity")
            if not reasons:
                reasons.append("multiple country flags scored closely in CLIP similarity")

            uncertainty_warning = (
                "Low-confidence estimate: "
                + "; ".join(reasons).capitalize()
                + ". Please verify the flag visually or try a clearer image."
            )
            status = "low_confidence"
            message = (
                f"The uploaded image most closely resembles the flag of {best_country.name} "
                f"(estimated confidence: {confidence_pct}%), though visual ambiguity remains. "
                f"Is this the flag you wanted to identify?"
            )
        else:
            uncertainty_warning = None
            status = "identified"
            message = (
                f"The uploaded flag appears to be the flag of {best_country.name}. "
                f"Is this the flag you wanted to identify?"
            )

        return {
            "status": status,
            "is_flag": True,
            "predicted_country": best_country.name,
            "country_code": best_country.code,
            "confidence_percent": confidence_pct,
            "confidence_note": (
                "Confidence is an AI similarity estimate across 195 country profiles using "
                "openai/clip-vit-base-patch32; it is not a calibrated probability or guarantee."
            ),
            "flag_likelihood_percent": round(flag_domain_prob * 100.0, 1),
            "raw_cosine_similarity": round(best_raw_cos, 4),
            "message": message,
            "confirmation_prompt": f"Is this the flag of {best_country.name}?",
            "explanation": explanation,
            "uncertainty_warning": uncertainty_warning,
            "similar_flag_note": similar_flag_note,
            "country_details": best_country.to_public_dict(),
            "top_candidates": top_candidates,
            "visual_diagnostics": _serialize_diagnostics(diagnostics, preprocessed.original_format),
            "model_info": {
                "model_name": self.model_id,
                "inference_ms": inference_ms,
                "countries_evaluated": len(COUNTRIES),
            },
        }

    def _apply_spatial_verification(
        self,
        raw_sims: torch.Tensor,
        diagnostics: VisualDiagnostics,
    ) -> torch.Tensor:
        """Apply a subtle +/-0.015 spatial orientation tie-breaker among top CLIP candidates.

        CLIP ViT-B/32 patches can occasionally confuse inverted or mirrored
        bicolor/tricolor pairs (e.g., Poland vs. Indonesia, Ireland vs. Ivory Coast).
        Only candidates already ranked in CLIP's top 6 are checked, and raw
        cosine similarities remain unaltered in the returned metadata.
        """
        adjusted = raw_sims.clone()
        top6 = torch.topk(raw_sims, k=6).indices.tolist()
        top_score = float(raw_sims[top6[0]].item())

        for idx in top6:
            # Only disambiguate candidates reasonably close to the leading CLIP score.
            if top_score - float(raw_sims[idx].item()) > 0.035:
                continue
            code = COUNTRIES[idx].code
            expectation = _SPATIAL_COLOR_EXPECTATIONS.get(code)
            if not expectation:
                continue

            zone_map = {
                "top": diagnostics.top_color,
                "bottom": diagnostics.bottom_color,
                "left": diagnostics.left_color,
                "right": diagnostics.right_color,
                "center": diagnostics.center_color,
            }
            matches = 0
            mismatches = 0
            for zone, allowed_colors in expectation.items():
                observed = zone_map[zone]
                if observed in ("unknown", "gray"):
                    continue
                if observed in allowed_colors:
                    matches += 1
                else:
                    mismatches += 1

            if matches == len(expectation) and mismatches == 0:
                adjusted[idx] += 0.015
            elif mismatches >= 2 and matches == 0:
                adjusted[idx] -= 0.015

        return adjusted


def _build_similar_flag_note(
    best: CountryFlagRecord,
    runner_up: CountryFlagRecord,
    margin: float,
) -> Optional[str]:
    """Generate a clear comparison note when visually similar flags are nearby."""
    is_known_lookalike = runner_up.name in best.similar_flags or best.name in runner_up.similar_flags
    if is_known_lookalike or margin < 0.22:
        return (
            f"Visually similar flag check: {best.name} shares color or layout similarities "
            f"with {runner_up.name}. Key distinction for {best.name}: {best.distinguishing_features}"
        )
    if best.similar_flags:
        peers = ", ".join(best.similar_flags[:3])
        return f"Flags with related colors or layouts include: {peers}."
    return None


def _build_explanation(
    country: CountryFlagRecord,
    diagnostics: VisualDiagnostics,
    best_raw_cos: float,
    max_flag_prompt_cos: float,
) -> str:
    """Create a grounded, human-readable explanation linking visual traits to the database."""
    detected_colors = ", ".join(diagnostics.dominant_colors) if diagnostics.dominant_colors else "varied tones"
    parts = [
        f"CLIP matched the uploaded image most closely to {country.name} "
        f"(raw cosine similarity {best_raw_cos:.3f}; general flag likeness {max_flag_prompt_cos:.3f}).",
        f"Observed image colors include {detected_colors} in a {diagnostics.orientation} frame "
        f"({diagnostics.width}x{diagnostics.height}).",
        f"{country.name}'s flag features {country.description}",
        f"Distinguishing detail: {country.distinguishing_features}",
    ]
    return " ".join(parts)


def _serialize_diagnostics(diagnostics: VisualDiagnostics, original_format: str) -> Dict[str, Any]:
    """Serialize visual diagnostics into JSON-friendly output."""
    return {
        "format": original_format,
        "width": diagnostics.width,
        "height": diagnostics.height,
        "aspect_ratio": diagnostics.aspect_ratio,
        "orientation": diagnostics.orientation,
        "dominant_colors": list(diagnostics.dominant_colors),
        "is_blurry": diagnostics.is_blurry,
        "sharpness_score": diagnostics.sharpness_score,
        "trimmed_outer_margin": diagnostics.has_uniform_border,
    }


_service_singleton: Optional[FlagIdentifierService] = None
_singleton_lock = threading.Lock()


def get_model_service() -> FlagIdentifierService:
    """Return the process-wide singleton FlagIdentifierService instance."""
    global _service_singleton
    if _service_singleton is None:
        with _singleton_lock:
            if _service_singleton is None:
                _service_singleton = FlagIdentifierService()
    return _service_singleton
