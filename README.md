# FLAG IDENTIFYING

**AI-Powered Country Flag Recognition System**

`FLAG IDENTIFYING` is a full-stack web application that analyzes user-uploaded flag images across **195 sovereign country profiles** (all 193 UN member states plus Vatican City and the State of Palestine) using Hugging Face's **`openai/clip-vit-base-patch32`** model on CPU.

---

## Key Capabilities

- **Original AI Model Preserved**: Uses `openai/clip-vit-base-patch32` with CPU-optimized PyTorch inference (`torch.inference_mode()` and bounded OpenMP thread count).
- **195-Country Visual Database (`backend/countries.py`)**: Enriched with `pycountry` ISO 3166-1 metadata plus structured descriptions (main colors, patterns, stripes, stars, emblems, aspect hints, and visually similar lookalikes).
- **Improved CLIP Pipeline (`backend/model.py`, `backend/image_processing.py`)**:
  - Multi-template visual prompt ensembling (4 concise prompts <= 77 tokens per country, precomputed once on startup).
  - Multi-view Test-Time Augmentation (aspect-preserving letterbox canvas, full resize, and central auto-contrasted crop) so 2:1 flags, vertical frames, and screen captures do not lose hoist cantons or fly emblems.
  - Zero-shot **non-flag domain gating** so non-flag images receive a clear guidance message rather than a fabricated country prediction.
  - Spatial color orientation disambiguation for mirror/flip lookalikes (e.g., Poland vs. Indonesia, Ireland vs. Ivory Coast) plus clear runner-up comparison notes.
  - Transparent **AI similarity estimate** confidence scores with explicit uncertainty warnings when margins are narrow or images are blurry.
- **Two Complete Frontend Pages (`React + Vite`)**:
  1. **Flag Identification (`/`)**: Direct local drag-and-drop or **Browse Image** upload (JPG, JPEG, PNG, WEBP — no external URL fetching), live preview, animated scanning state, visual explanation, and interactive confirmation (`YES, THIS IS CORRECT` / `NO, TRY AGAIN`).
  2. **How to Use (`/instructions`)**: Complete 9-step user guide, image quality tips, explanation of confidence limits, and **Back to Home** navigation.

---

## Limitations of `openai/clip-vit-base-patch32` & Improvements Made

1. **Coarse `32×32` Patch Resolution**: CLIP ViT-B/32 divides a `224×224` input into a `7×7` patch grid, which can blur fine coats of arms (e.g., Moldova vs. Andorra vs. Romania, or Slovakia vs. Slovenia). *Mitigation*: Detailed emblem/symbol prompt descriptors, multi-view cropping, and explicit similar-flag alerts + top candidates list.
2. **Spatial Mirror Confusion**: Pooled CLIP embeddings can occasionally confuse vertically or horizontally mirrored bicolors/tricolors (e.g., Poland vs. Indonesia, Ireland vs. Ivory Coast). *Mitigation*: Lightweight top-6 spatial zone verification using perceptual dominant colors without altering raw CLIP scores.
3. **Default Center-Crop Clipping**: Standard `CLIPProcessor` crops wide `2:1` flags or portrait frames. *Mitigation*: Custom aspect-preserving letterbox view + full resize view + border-trimmed central crop.
4. **No Native "Not a Flag" Output**: Softmax over 195 classes always sums to 100%. *Mitigation*: Dedicated CLIP zero-shot flag-vs-non-flag domain gate.
5. **Unverified Confidence Calibration**: Softmax scores over raw CLIP similarities are **relative estimates**, not statistical guarantees of correctness.

---

## Project Structure

```text
flag-identifying/
├── backend/
│   ├── __init__.py
│   ├── main.py                  # FastAPI app (/health, /identify, /countries)
│   ├── model.py                 # Thread-safe CLIP singleton & inference pipeline
│   ├── countries.py             # All 195 country flag profiles + pycountry integration
│   ├── image_processing.py      # Validation, EXIF fix, multi-view TTA, diagnostics
│   ├── requirements.txt         # Local Python dependencies
│   ├── requirements-render.txt  # Production Render deps (CPU PyTorch wheel)
│   ├── .env.example
│   ├── test_clip_live.py        # Live CLI benchmark script
│   └── tests/
│       ├── __init__.py
│       ├── flag_generator.py    # Synthetic & challenge-variant test flag generator
│       └── test_flag_identifying.py
├── frontend/
│   ├── public/
│   │   ├── _redirects
│   │   └── favicon.svg
│   ├── src/
│   │   ├── components/
│   │   │   ├── Navbar.jsx
│   │   │   ├── Footer.jsx
│   │   │   ├── UploadZone.jsx
│   │   │   └── ResultCard.jsx
│   │   ├── pages/
│   │   │   ├── HomePage.jsx
│   │   │   └── InstructionsPage.jsx
│   │   ├── services/api.js
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   └── index.css
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── .env.example
├── .gitignore
├── render.yaml
└── README.md
```

---

## Local Setup & Execution (Windows PowerShell)

### 1. Backend Setup

```powershell
cd "flag-identifying\backend"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn main:app --host 127.0.0.1 --port 8000
```

Verify backend readiness in another PowerShell window or browser:
- `http://127.0.0.1:8000/health`

### 2. Frontend Setup

Open a **new** PowerShell terminal:

```powershell
cd "flag-identifying\frontend"
npm install
Copy-Item .env.example .env
npm run dev
```

Open Chrome at: `http://localhost:5173`

---

## Running Tests

From `flag-identifying\backend` (with `.venv` activated):

```powershell
# Fast unit, validation, 195-country DB, and API contract tests
pytest -v

# Full integration tests including live openai/clip-vit-base-patch32 inference
$env:RUN_CLIP_INTEGRATION="1"; pytest -v

# Detailed live benchmark table across core 5, lookalikes, rotated, cropped, blurry & non-flag
python test_clip_live.py
```

---

## Deployment & Render Memory Guidance (Avoiding HTTP 502)

### Why Render Free Tier Causes HTTP 502 / OOM
`openai/clip-vit-base-patch32` (~605 MB model weights) combined with PyTorch and Transformers uses approximately **1.1 GB – 1.4 GB RAM** at runtime.
- Render **Free (512 MB RAM)** and **Starter (512 MB RAM)** plans **cannot** hold PyTorch + CLIP ViT-B/32 in memory and will terminate the worker with Out-Of-Memory (`HTTP 502 Bad Gateway`).
- **Minimum recommended Render plan**: **Standard (2 GB RAM)** with `--workers 1` and CPU-only PyTorch (`--index-url https://download.pytorch.org/whl/cpu`).
- **Free alternative**: Hugging Face Spaces (Docker / Gradio / FastAPI SDK on CPU Basic gives **16 GB RAM** free).

### Connecting Frontend & Backend on Render
1. Push the `flag-identifying` repository to GitHub.
2. Deploy via `render.yaml` Blueprint (or create two Render services manually: Web Service for `backend/` and Static Site for `frontend/`).
3. Copy your deployed backend URL (e.g. `https://flag-identifying-api.onrender.com`).
4. In `flag-identifying-web` (Static Site) Environment Variables, set:
   - `VITE_API_BASE_URL` = `https://flag-identifying-api.onrender.com`
5. In `flag-identifying-api` Environment Variables, set:
   - `ALLOWED_ORIGINS` = `https://flag-identifying-web.onrender.com`
6. Trigger a manual redeploy of the Static Site so Vite embeds `VITE_API_BASE_URL` at build time.
