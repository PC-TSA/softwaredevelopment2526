"""
GPT-5 Clinical Report Generator
- Hash-based caching: same image bytes -> same cached report (guaranteed)
- temperature=0 + seed=42 for additional determinism on cache miss
- Layer status simplified to {elevated, normal}
"""

import os, json, hashlib, base64, io
from pathlib import Path
from typing import Optional, Dict, Any

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


ALLOWED_LAYERS    = ["NFL", "GCL/IPL", "INL", "OPL", "ONL", "PRL", "RPE"]
ALLOWED_STATUS    = ["normal", "elevated"]
ALLOWED_ROI_TYPES = ["box", "poly"]
ALLOWED_TARGETS   = ["original", "seg", "both"]


# ── API key resolution ────────────────────────────────────────────────────────
def _get_api_key():
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if key:
        return key
    env_files = [
        Path(__file__).resolve().parent / ".env",
        Path(__file__).resolve().parent.parent / ".env",
    ]
    for env_file in env_files:
        if not env_file.exists():
            continue
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line.startswith("OPENAI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def get_client():
    if not OPENAI_AVAILABLE:
        return None
    key = _get_api_key()
    if not key:
        return None
    try:
        return OpenAI(api_key=key)
    except Exception as e:
        print(f"OpenAI client init error: {e}")
        return None


def is_configured():
    return OPENAI_AVAILABLE and _get_api_key() is not None


# ── helpers ───────────────────────────────────────────────────────────────────
def image_hash(pil_image) -> str:
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]


def _pil_to_b64(pil_image, max_dim=1024):
    """Resize so longest side <= max_dim (standardizes what GPT-5 sees) and encode."""
    from PIL import Image as _PIL
    w, h = pil_image.size
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        pil_image = pil_image.resize((new_w, new_h), _PIL.LANCZOS)
        w, h = new_w, new_h
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode(), w, h


# ── prompt + tool schema ──────────────────────────────────────────────────────
def build_prompt(disease_class: str, img_w: int = 1024, img_h: int = 512) -> str:
    return f"""
You are a retina-specialized medical vision-language model.

Inputs:
1) disease_class = "{disease_class}" (echo this EXACT string).
2) One OCT B-scan (raw).
3) One OCT image with retinal layers segmented (top-to-bottom: NFL, GCL/IPL, INL, OPL, ONL, PRL, RPE).

Output: Return ONLY via the function "submit_oct_report" with these keys:

- disease_class: must equal "{disease_class}"

- layers_table: list of 7 objects in EXACT order [NFL, GCL/IPL, INL, OPL, ONL, PRL, RPE].
  Each: {{"layer":"<one of the 7>", "status":"<elevated|normal>"}}
  STATUS RULES (binary):
    "elevated" - Layer shows ANY visible abnormality: thickening, displacement, disruption,
                 irregularity, fluid, lesion, or contour deviation from healthy baseline.
    "normal"   - Layer appears healthy with no visible deviation.

- biomarker_table: 0-12 objects, ONE PER OCCURRENCE (separate row per lesion even if same type).
  Each: {{"name":"<biomarker>","location":"<layer + position relative to fovea>","relevance":"<1-2 sentence clinical importance>"}}

  Candidate biomarkers by disease_class:
    CNV    : intraretinal fluid (cysts), subretinal fluid, PED, SHRM, hemorrhagic shadowing
    DME    : intraretinal cysts, diffuse thickening, hyperreflective foci, subfoveal detachment
    Drusen : drusen, RPE undulation, sub-RPE deposits
    Normal : none

- clinical_summary: 4-5 sentence paragraph describing visible findings only.

- roi_list: EXACTLY ONE ROI per biomarker (one-to-one).

  COORDINATE FRAME (CRITICAL — be precise):
    The OCT image is {img_w} pixels wide x {img_h} pixels tall.
    Coordinates are normalized to [0, 1]:
      x = horizontal position of the box's TOP-LEFT corner (0 = left edge, 1 = right edge)
      y = vertical position of the box's TOP-LEFT corner   (0 = top edge,  1 = bottom edge)
      w = box width  as a fraction of image width
      h = box height as a fraction of image height
    The box must FULLY CONTAIN the lesion. Tight is better than loose.
    Mentally locate the lesion in the image first, then convert its pixel position to fractions.
    Example: a small cyst at the foveal center of a wide OCT lives near (x=0.45, y=0.45, w=0.10, h=0.20).

  Each: {{
    "biomarker_ref": <int index into biomarker_table>,
    "name": "<short label>",
    "type": "box",
    "target": "original",
    "layer": "<one of 7 layers or empty string>",
    "confidence": <0.0-1.0>,
    "coords": [<x>, <y>, <w>, <h>]
  }}

EVIDENCE RULES:
- Base findings ONLY on visible content in the provided images.
- Never name a disease other than "{disease_class}".
- Skip any biomarker you cannot clearly see.
- Create separate rows for distinct lesions; do not merge.
- Length(roi_list) MUST equal length(biomarker_table).
""".strip()


def build_tools_schema(disease_class: str):
    return [{
        "type": "function",
        "function": {
            "name": "submit_oct_report",
            "description": "Return the OCT report as structured JSON.",
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "disease_class": {"type": "string", "enum": [disease_class]},
                    "layers_table": {
                        "type": "array", "minItems": 7, "maxItems": 7,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "layer":  {"type": "string", "enum": ALLOWED_LAYERS},
                                "status": {"type": "string", "enum": ALLOWED_STATUS},
                            },
                            "required": ["layer", "status"],
                        },
                    },
                    "biomarker_table": {
                        "type": "array", "minItems": 0, "maxItems": 12,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "name":      {"type": "string"},
                                "location":  {"type": "string"},
                                "relevance": {"type": "string"},
                            },
                            "required": ["name", "location", "relevance"],
                        },
                    },
                    "clinical_summary": {"type": "string"},
                    "roi_list": {
                        "type": "array", "minItems": 0, "maxItems": 24,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "biomarker_ref": {"type": "integer", "minimum": 0},
                                "name":          {"type": "string"},
                                "type":          {"type": "string", "enum": ALLOWED_ROI_TYPES},
                                "target":        {"type": "string", "enum": ALLOWED_TARGETS},
                                "layer":         {"type": "string", "enum": ALLOWED_LAYERS + [""]},
                                "confidence":    {"type": "number", "minimum": 0.0, "maximum": 1.0},
                                "coords": {
                                    "type": "array", "minItems": 4, "maxItems": 4,
                                    "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                                },
                            },
                            "required": ["biomarker_ref", "name", "type", "target", "confidence"],
                        },
                    },
                },
                "required": ["disease_class", "layers_table", "biomarker_table",
                             "clinical_summary", "roi_list"],
            },
        },
    }]


def _extract_report(resp):
    """Returns (report_dict, error_string). One of them is always None."""
    try:
        choice = resp.choices[0]
        msg = choice.message
        finish = getattr(choice, "finish_reason", "?")

        tool_calls = getattr(msg, "tool_calls", None) or []
        for tc in tool_calls:
            if getattr(tc, "type", "") == "function" and \
               getattr(tc.function, "name", "") == "submit_oct_report":
                args_str = tc.function.arguments or ""
                try:
                    return json.loads(args_str), None
                except json.JSONDecodeError as e:
                    return None, (f"Tool call returned malformed JSON ({e}). "
                                  f"This usually means GPT-5 hit max_completion_tokens "
                                  f"mid-output. finish_reason={finish}, args length={len(args_str)} chars.")

        # No tool call -- the model returned text or refused
        text = (getattr(msg, "content", "") or "").strip()
        if not text:
            return None, (f"GPT-5 returned an empty response with no tool call. "
                          f"finish_reason={finish}. This sometimes happens when seed "
                          f"is incompatible with vision+tools or when the safety filter triggers.")
        return None, (f"GPT-5 returned text instead of calling submit_oct_report. "
                      f"finish_reason={finish}. Model said: {text[:400]}")
    except Exception as e:
        return None, f"Extraction exception: {e}"


# ── main entry point ──────────────────────────────────────────────────────────
def generate_report(
    oct_pil,
    seg_pil,
    disease_class: str,
    cache_dir: Path,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Returns report dict (with '_cached' boolean and '_cache_key', or 'error' on failure).
    """
    cache_dir = Path(cache_dir)

    # Cache key = hash(OCT image bytes) ONLY -- disease class is stored inside the JSON.
    # This prevents classifier-flipping (e.g. CNV 51% vs DME 49%) from changing the key.
    h = image_hash(oct_pil)
    cache_path = cache_dir / f"{h}.json"

    # Check cache first
    if cache_path.exists() and not force:
        try:
            with open(cache_path) as f:
                report = json.load(f)
            report["_cached"] = True
            report["_cache_key"] = h
            report["_oct_image"] = f"{h}_oct.png"
            print(f"✓ CACHE HIT for image hash {h} (disease={report.get('disease_class','?')})")
            return report
        except Exception as e:
            print(f"⚠ cache load error: {e}")

    print(f"✗ CACHE MISS for image hash {h} -- calling GPT-5 fresh (this WILL produce a new report)")

    # Cache miss -- call GPT-5
    if not OPENAI_AVAILABLE:
        return {"error": "openai package not installed. Run: pip install openai"}

    client = get_client()
    if client is None:
        return {
            "error": "GPT-5 not configured.",
            "hint": "Set OPENAI_API_KEY environment variable, or create a .env file in the project root containing: OPENAI_API_KEY=sk-..."
        }

    oct_b64, oct_w, oct_h = _pil_to_b64(oct_pil, max_dim=1024)

    # Save the EXACT image GPT-5 sees, so the frontend can overlay boxes on the same pixels
    cache_dir.mkdir(parents=True, exist_ok=True)
    resized_oct_path = cache_dir / f"{h}_oct.png"
    if not resized_oct_path.exists():
        from PIL import Image as _PIL
        _w, _h = oct_pil.size
        _img = oct_pil
        if max(_w, _h) > 1024:
            _scale = 1024 / max(_w, _h)
            _img = oct_pil.resize((int(round(_w*_scale)), int(round(_h*_scale))), _PIL.LANCZOS)
        _img.save(resized_oct_path, format="PNG")

    content = [
        {"type": "text", "text": build_prompt(disease_class, img_w=oct_w, img_h=oct_h)},
        {"type": "image_url", "image_url": {
            "url": f"data:image/png;base64,{oct_b64}",
            "detail": "high"          # full-resolution tiling for better spatial precision
        }},
    ]
    if seg_pil is not None:
        seg_b64, _, _ = _pil_to_b64(seg_pil, max_dim=1024)
        content.append({"type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{seg_b64}",
                            "detail": "high"
                        }})

    tools = build_tools_schema(disease_class)

    base_kwargs = dict(
        model="gpt-5",
        messages=[
            {"role": "system",
             "content": "You are a retina-specialized medical VLM. You MUST call the submit_oct_report function with structured JSON. Do not output any prose."},
            {"role": "user", "content": content},
        ],
        tools=tools,
        tool_choice={"type": "function", "function": {"name": "submit_oct_report"}},
        max_completion_tokens=4000,
    )

    # Try with seed first; retry without seed if that fails (seed + vision + tools is finicky)
    report = None
    err = None
    last_err = None
    resp = None
    for attempt, kwargs in enumerate([
        dict(base_kwargs, seed=42),
        dict(base_kwargs),
    ], start=1):
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as e:
            last_err = f"GPT-5 API error (attempt {attempt}): {e}"
            print(last_err)
            continue

        report, err = _extract_report(resp)
        if report:
            if attempt == 2:
                print("✓ GPT-5 succeeded on retry without seed")
            break
        last_err = f"Attempt {attempt}: {err}"
        print(last_err)

    if not report:
        return {"error": last_err or "GPT-5 returned no parsable report after 2 attempts"}

    # Force disease class to match the classifier's prediction
    report["disease_class"] = disease_class
    report["_cached"] = False
    report["_cache_key"] = h
    report["_oct_image"] = f"{h}_oct.png"
    # System fingerprint helps debug when seed-based determinism breaks
    # (changes whenever OpenAI updates the model server config)
    report["_system_fingerprint"] = getattr(resp, "system_fingerprint", None) if resp else None

    # Persist to cache for guaranteed consistency on future calls
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"✓ CACHE WRITE: {cache_path.name} ({len(json.dumps(report))} bytes)")
    except Exception as e:
        print(f"⚠ cache save error: {e}")

    return report


def clear_cache_for(oct_pil, disease_class, cache_dir):
    """Manually invalidate cache for a specific image+class."""
    h = image_hash(oct_pil)
    cache_path = Path(cache_dir) / f"{h}_{disease_class}.json"
    if cache_path.exists():
        cache_path.unlink()
        return True
    return False
