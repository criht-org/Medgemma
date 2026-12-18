import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor

try:
    # transformers >= 5.x — correct loader for Gemma 4 / MedGemma 2 (text+vision+audio)
    from transformers import AutoModelForMultimodalLM as AutoMultimodalModel
except ImportError:  # pragma: no cover — older transformers
    from transformers import AutoModelForImageTextToText as AutoMultimodalModel

import os
import re
from pypdf import PdfReader
from PIL import Image, ImageDraw, ImageFont
import io
import numpy as np
import pandas as pd

try:
    import pydicom
    DICOM_SUPPORTED = True
except ImportError:
    DICOM_SUPPORTED = False

# ── Branding and Page Config ──────────────────────────────────────────────────
st.set_page_config(page_title="INNOVDOC -by-doc-for-doc", page_icon="🩺", layout="wide")


def resolve_hf_token() -> str:
    """HF token precedence: env var -> Kaggle Secret -> local (git-ignored) file.

    The token used to be read straight out of `hf_token.txt`, which was
    committed to git. It is now ignored, read last, and only as a local
    convenience — revoke the old token, it is still in the repo history.
    """
    for source in ("env", "kaggle", "file"):
        try:
            if source == "env":
                tok = os.getenv("HF_TOKEN", "") or ""
            elif source == "kaggle":
                from kaggle_secrets import UserSecretsClient  # Kaggle Add-ons > Secrets
                tok = UserSecretsClient().get_secret("HF_TOKEN") or ""
            else:
                with open("hf_token.txt", "r") as fh:
                    tok = fh.read()
        except Exception:
            tok = ""
        tok = tok.strip()
        if tok:
            return tok
    return ""

# Custom CSS for Premium Look
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .stChatFloatingInputContainer {
        bottom: 20px;
    }
    .medical-header {
        color: #2c3e50;
        font-family: 'Inter', sans-serif;
        font-weight: 700;
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }
    .doctor-credit {
        color: #7f8c8d;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Prompt Templates ──────────────────────────────────────────────────────────
PROMPT_TEMPLATES = {
    "General Analysis": None,  # No wrapping — use user's prompt as-is
    "Localization": (
        "You are a medical imaging expert. Analyze this medical image carefully.\n"
        "Identify ALL abnormalities, lesions, or notable findings.\n"
        "For EACH finding you identify, provide:\n"
        "1. Name/description of the finding\n"
        "2. Bounding box coordinates as [y0, x0, y1, x1] where values are normalized to a 0-1000 scale\n"
        "3. Your confidence level (high/medium/low)\n\n"
        "Format each finding as:\n"
        "Finding: <name>\n"
        "Location: [y0, x0, y1, x1]\n"
        "Confidence: <level>\n\n"
        "Then answer the user's question:\n{user_question}"
    ),
    "Detailed Report": (
        "You are a board-certified radiologist. Provide a structured diagnostic report for this medical image.\n\n"
        "Use the following format:\n\n"
        "## FINDINGS\n"
        "For each abnormality, state:\n"
        "- Description and characteristics\n"
        "- Bounding box: [y0, x0, y1, x1] normalized to 0-1000 scale\n"
        "- Severity assessment\n\n"
        "## IMPRESSION\n"
        "Overall diagnostic impression and differential diagnoses.\n\n"
        "## RECOMMENDATION\n"
        "Suggested follow-up studies or clinical actions.\n\n"
        "Clinical question from the referring physician: {user_question}"
    ),
}

# ── Model Registry ────────────────────────────────────────────────────────────
# Keys are real Hugging Face model IDs (passed to from_pretrained);
# values are the human-readable labels shown in the sidebar.
MODEL_OPTIONS = {
    "google/medgemma-2-E4B-it": "MedGemma 2 E4B · multimodal · NEW (Dec 2026) · ~24GB VRAM",
    "google/medgemma-2-26B-A4B-it": "MedGemma 2 26B-A4B · multimodal MoE · NEW (Dec 2026) · 80GB GPU",
    "google/medgemma-1.5-4b-it": "MedGemma 1.5 4B · multimodal · current (Apr 2026)",
    "google/medgemma-4b-it": "MedGemma 1 4B · multimodal · legacy (Oct 2025)",
    "google/medgemma-27b-text-it": "MedGemma 1 27B · TEXT ONLY, no images",
    "google/medgemma-27b-it": "MedGemma 1 27B · multimodal · needs ~24GB VRAM",
}


def is_medgemma2(model_id: str) -> bool:
    """True for the MedGemma 2 (Gemma 4 architecture) checkpoints."""
    return model_id.startswith("google/medgemma-2")


# Minimum GPU VRAM (GB) — bf16 weights + activations headroom.
MODEL_MIN_VRAM_GB = {
    "google/medgemma-2-E4B-it": 20.0,       # ~18 GB bf16
    "google/medgemma-2-26B-A4B-it": 60.0,   # ~58 GB bf16 → 80 GB GPU
    "google/medgemma-27b-it": 30.0,
    "google/medgemma-27b-text-it": 30.0,
    "google/medgemma-1.5-4b-it": 10.0,
    "google/medgemma-4b-it": 10.0,
}

# MedGemma 2 thinking spans: `<|think|> … <|/think|>` (Gemma 4) and the
# generic `<thinking> … </thinking>` form. Both tolerate a truncated end.
_THINK_PATTERNS = [
    re.compile(r"<\|think\|>.*?(?:<\|/think\|>|$)", re.DOTALL),
    re.compile(r"<thinking>.*?(?:</thinking>|$)", re.DOTALL | re.IGNORECASE),
]


def strip_thinking(text: str) -> str:
    """Remove MedGemma 2 reasoning spans so only the answer is shown/stored."""
    for pattern in _THINK_PATTERNS:
        text = pattern.sub("", text)
    return text.strip()


def clean_model_output(text: str, tokenizer=None) -> str:
    """Strip thinking spans, then any leftover control/special tokens."""
    text = strip_thinking(text)
    # A stray assistant turn marker would otherwise leave a bare "model" word.
    text = re.sub(r"<start_of_turn>\s*model\s*", "", text)
    if tokenizer is not None:
        for special in getattr(tokenizer, "all_special_tokens", []) or []:
            if special:
                text = text.replace(special, "")
    # Generic HF control tokens such as <|think|>, <|/think|>, <|pad|> …
    text = re.sub(r"<\|[^|<>]{1,40}\|>", "", text)
    return text.strip()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("<h1 style='color: #2e86de;'>INNOVDOC</h1>", unsafe_allow_html=True)
    st.markdown("<p style='font-style: italic;'>by Dr. R. K. Ramanan</p>", unsafe_allow_html=True)
    st.divider()

    st.header("Settings")
    hf_token = st.text_input(
        "Hugging Face Token",
        type="password",
        value=resolve_hf_token(),
        help="Resolved from HF_TOKEN env var, then Kaggle Secret, then local hf_token.txt.",
    )
    model_choice = st.selectbox(
        "Select Model",
        list(MODEL_OPTIONS.keys()),
        format_func=lambda m: MODEL_OPTIONS[m],
        help=(
            "MedGemma 2 (Dec 2026) is gated: accept the HAI-DEF terms at "
            "huggingface.co/google/medgemma-2-E4B-it (or …-26B-A4B-it) with the "
            "same account as your token. 1.5 adds 3D CT/MRI volumes, whole-slide "
            "pathology, anatomical localization and multi-timepoint analysis."
        ),
    )

    thinking_enabled = st.toggle(
        "Thinking mode",
        value=True,
        disabled=not is_medgemma2(model_choice),
        help=(
            "MedGemma 2 only. Lets the model reason before answering "
            "(needs ~8K max new tokens). Thoughts are stripped from the reply "
            "and from chat history."
        ),
    )
    max_new_tokens = st.slider(
        "Max new tokens", 128, 16384, 2048, 128,
        help="Thinking mode needs 8192+. Lower = faster replies.",
    )

    st.divider()
    st.header("Analysis Mode")
    analysis_mode = st.selectbox(
        "Prompt Template",
        list(PROMPT_TEMPLATES.keys()),
        help="Localization & Detailed Report modes instruct the model to output bounding box coordinates."
    )

    st.divider()
    st.header("🔍 Object Detection")
    detection_enabled = st.toggle("Enable Detection Mode", value=False,
                                   help="Uses Grounding DINO to detect objects in medical images.")
    detection_targets = st.text_input(
        "Detection Targets",
        value="tumor, nodule, fracture, opacity, lesion, mass, effusion",
        help="Comma-separated objects to detect in the image.",
        disabled=not detection_enabled,
    )
    detection_threshold = st.slider(
        "Confidence Threshold", 0.1, 0.9, 0.3, 0.05,
        help="Minimum confidence score for detections.",
        disabled=not detection_enabled,
    )

    st.divider()
    st.header("Medical Files")
    uploaded_file = st.file_uploader(
        "Upload Case File (PDF, Image, DICOM, CSV, Excel, Text)",
        type=["pdf", "png", "jpg", "jpeg", "txt", "dcm", "csv", "xlsx", "xls"]
    )

# ── Persistent State ──────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_image" not in st.session_state:
    st.session_state.current_image = None

# ── Model Loading (Cached) ───────────────────────────────────────────────────
def _get_device_strategy(model_name: str = ""):
    """Auto-detect GPU VRAM and pick the best precision strategy.

    - MedGemma 2 (18 GB / 58 GB bf16) and the 27B always run in half
      precision — float32 would need 2× the VRAM and is never viable.
    - Other models on a big GPU (>=16 GB) keep full precision (float32).
    - GPU with < 16GB VRAM (e.g., RTX 4060 8GB, A1000 6GB):
      - bfloat16 if supported (more stable)
      - float16 otherwise
    - No GPU: float16 on CPU (saves RAM)
    """
    min_vram_gb = MODEL_MIN_VRAM_GB.get(model_name, 16.0)
    always_half = is_medgemma2(model_name) or "27b" in model_name

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

        # Prefer bfloat16 for stability if supported by GPU
        bf16_supported = torch.cuda.is_bf16_supported()
        preferred_dtype = torch.bfloat16 if bf16_supported else torch.float16
        dtype_label = "bfloat16" if bf16_supported else "float16"

        if vram_gb >= 16 and not always_half:
            return {
                "dtype": torch.float32,
                "device_map": "auto",
                "label": f"🟢 Full Precision (float32) — {gpu_name} ({vram_gb:.0f} GB)",
            }
        else:
            label = f"🟡 Half Precision ({dtype_label}) — {gpu_name} ({vram_gb:.0f} GB)"
            if vram_gb < min_vram_gb:
                label = (
                    f"🔴 {gpu_name} has {vram_gb:.0f} GB but this model wants "
                    f"~{min_vram_gb:.0f} GB — expect CPU offload or OOM. "
                    "Use a bigger GPU (Jarvis Labs A100 40GB / 80GB)."
                )
            return {
                "dtype": preferred_dtype,
                "device_map": "auto",
                "label": label,
            }
    else:
        if is_medgemma2(model_name):
            # float16 kernels are unreliable on CPU; bf16 weights are ~18 GB.
            return {
                "dtype": torch.float32,
                "device_map": None,
                "label": (
                    f"🔴 CPU mode (float32, ~{min_vram_gb * 2:.0f} GB RAM) — "
                    "MedGemma 2 is too heavy for practical CPU chat testing. "
                    "Run it on a Jarvis Labs GPU."
                ),
            }
        return {
            "dtype": torch.float16,
            "device_map": None,
            "label": "🔴 CPU mode (float16) — no GPU detected",
        }


@st.cache_resource
def load_model_and_processor(model_name, token):
    if not token:
        return None, None, None
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
        try:
            processor = AutoProcessor.from_pretrained(model_name, token=token)
        except Exception:
            processor = None

        strategy = _get_device_strategy(model_name)
        st.sidebar.info(strategy["label"])

        # MedGemma 2 / Gemma 4 / PaliGemma are conditional-generation models —
        # AutoModelForCausalLM cannot instantiate all of them.
        model_cls = AutoMultimodalModel if is_medgemma2(model_name) else AutoModelForCausalLM
        try:
            model = model_cls.from_pretrained(
                model_name,
                dtype=strategy["dtype"],
                device_map=strategy["device_map"],
                token=token,
            )
        except (TypeError, ValueError):
            # transformers < 5.x only knows `torch_dtype`
            model = model_cls.from_pretrained(
                model_name,
                torch_dtype=strategy["dtype"],
                device_map=strategy["device_map"],
                token=token,
            )
        model.eval()
        return tokenizer, processor, model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None


@st.cache_resource
def load_detection_model():
    """Load Grounding DINO Tiny for zero-shot object detection (runs on CPU)."""
    try:
        from transformers import AutoProcessor as AP, AutoModelForZeroShotObjectDetection
        det_processor = AP.from_pretrained("IDEA-Research/grounding-dino-tiny")
        det_model = AutoModelForZeroShotObjectDetection.from_pretrained(
            "IDEA-Research/grounding-dino-tiny",
            torch_dtype=torch.float32,  # CPU — float32 is fine and fast
        )
        det_model.eval()
        return det_processor, det_model
    except Exception as e:
        st.error(f"Could not load Grounding DINO: {e}")
        return None, None


def run_detection(image, targets_text, threshold, det_processor, det_model):
    """Run Grounding DINO on an image and return annotated image + results."""
    # Prepare inputs — Grounding DINO expects a text prompt with "." separators
    # Convert comma separated string to dot separated
    text_prompt = targets_text.lower().replace(",", ".").strip().rstrip(".")  + "."
    inputs = det_processor(images=image, text=text_prompt, return_tensors="pt")

    with torch.no_grad():
        outputs = det_model(**inputs)

    # Post-process
    results = det_processor.post_process_grounded_object_detection(
        outputs,
        inputs["input_ids"],
        threshold=threshold,
        text_threshold=threshold,
        target_sizes=[image.size[::-1]],  # (height, width)
    )[0]

    return results


def draw_detection_boxes(image, results):
    """Draw bounding boxes from Grounding DINO results on the image."""
    draw_img = image.copy()
    draw = ImageDraw.Draw(draw_img)

    # Color palette for different detections
    colors = ["#e74c3c", "#2ecc71", "#3498db", "#f39c12", "#9b59b6",
              "#1abc9c", "#e67e22", "#e84393", "#00cec9", "#fdcb6e"]

    boxes = results["boxes"]
    scores = results["scores"]
    labels = results["labels"]

    detections_info = []
    for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
        color = colors[i % len(colors)]
        x0, y0, x1, y1 = box.tolist()

        # Draw box
        draw.rectangle([x0, y0, x1, y1], outline=color, width=4)
        # Draw label background
        label_text = f"{label} {score:.0%}"
        draw.rectangle([x0, y0 - 20, x0 + len(label_text) * 8, y0], fill=color)
        draw.text((x0 + 4, y0 - 18), label_text, fill="white")

        detections_info.append(f"- **{label}** — confidence: {score:.0%}")

    return draw_img, detections_info

# ── Bounding Box Parsing (improved) ──────────────────────────────────────────
def parse_and_draw_bboxes(response_text, image):
    """Parse bounding box coordinates from model response text and draw them."""
    if not image:
        return None, []

    # Pattern 1: labeled — "Finding: tumor\nLocation: [100, 200, 300, 400]"
    labeled_pattern = r'(?:Finding|Label|Name)[:\s]*([^\n]+)\n\s*(?:Location|Box|Bounding)[:\s]*\[(\d+)[,\s]+(\d+)[,\s]+(\d+)[,\s]+(\d+)\]'
    # Pattern 2: inline labeled — "tumor: [100, 200, 300, 400]"
    inline_pattern = r'(\w[\w\s]{0,30}):\s*\[(\d+)[,\s]+(\d+)[,\s]+(\d+)[,\s]+(\d+)\]'
    # Pattern 3: bare coordinates — [100, 200, 300, 400]
    bare_pattern = r'\[(\d+)[,\s]+(\d+)[,\s]+(\d+)[,\s]+(\d+)\]'

    bboxes = []

    # Try labeled patterns first
    for match in re.finditer(labeled_pattern, response_text, re.IGNORECASE):
        label = match.group(1).strip()
        coords = [int(match.group(i)) for i in range(2, 6)]
        bboxes.append((label, coords))

    if not bboxes:
        for match in re.finditer(inline_pattern, response_text, re.IGNORECASE):
            label = match.group(1).strip()
            # Skip if label looks like a non-finding word
            if label.lower() in ("location", "box", "bounding", "coordinates", "size", "image"):
                continue
            coords = [int(match.group(i)) for i in range(2, 6)]
            bboxes.append((label, coords))

    if not bboxes:
        for match in re.finditer(bare_pattern, response_text):
            coords = [int(match.group(i)) for i in range(1, 5)]
            # Filter out obviously non-bbox values (e.g. years, small numbers)
            if all(0 <= c <= 1000 for c in coords):
                bboxes.append(("FINDING", coords))

    if not bboxes:
        return None, []

    # Draw boxes
    draw_img = image.copy()
    draw = ImageDraw.Draw(draw_img)
    width, height = draw_img.size

    colors = ["#e74c3c", "#2ecc71", "#3498db", "#f39c12", "#9b59b6",
              "#1abc9c", "#e67e22", "#e84393", "#00cec9", "#fdcb6e"]
    findings = []

    for i, (label, coords) in enumerate(bboxes):
        color = colors[i % len(colors)]
        y0, x0, y1, x1 = coords  # MedGemma format: [y0, x0, y1, x1]

        # Convert from 0-1000 normalized to pixel coordinates
        left = x0 * width / 1000
        top = y0 * height / 1000
        right = x1 * width / 1000
        bottom = y1 * height / 1000

        draw.rectangle([left, top, right, bottom], outline=color, width=4)
        # Label background
        draw.rectangle([left, top - 20, left + len(label) * 8 + 8, top], fill=color)
        draw.text((left + 4, top - 18), label.upper(), fill="white")
        findings.append(f"- **{label}** at [{y0}, {x0}, {y1}, {x1}]")

    return draw_img, findings


# ── Main UI ───────────────────────────────────────────────────────────────────
st.markdown("<div class='medical-header'>INNOVDOC</div>", unsafe_allow_html=True)
st.markdown("<div class='doctor-credit'>Powered by MedGemma | Developed by Dr. R. K. Ramanan</div>", unsafe_allow_html=True)

# ── Handle File Content ───────────────────────────────────────────────────────
context = ""
image_data = None
if uploaded_file:
    file_ext = uploaded_file.name.split(".")[-1].lower() if uploaded_file.name else ""

    if uploaded_file.type == "application/pdf":
        reader = PdfReader(uploaded_file)
        for page in reader.pages:
            context += page.extract_text() + "\n"
        st.sidebar.success("PDF Context Loaded!")
    elif file_ext == "dcm" or uploaded_file.type == "application/dicom":
        if not DICOM_SUPPORTED:
            st.sidebar.error("❌ Install pydicom: `pip install pydicom`")
        else:
            ds = pydicom.dcmread(uploaded_file)
            pixel_array = ds.pixel_array.astype(np.float32)
            if hasattr(ds, 'WindowCenter') and hasattr(ds, 'WindowWidth'):
                wc = float(ds.WindowCenter[0]) if isinstance(ds.WindowCenter, pydicom.multival.MultiValue) else float(ds.WindowCenter)
                ww = float(ds.WindowWidth[0]) if isinstance(ds.WindowWidth, pydicom.multival.MultiValue) else float(ds.WindowWidth)
                img_min = wc - ww / 2
                img_max = wc + ww / 2
                pixel_array = np.clip(pixel_array, img_min, img_max)
            pixel_array = ((pixel_array - pixel_array.min()) / (pixel_array.max() - pixel_array.min() + 1e-8) * 255).astype(np.uint8)
            image_data = Image.fromarray(pixel_array).convert("RGB")
            st.session_state.current_image = image_data
            dicom_info = []
            for tag in ['PatientName', 'Modality', 'StudyDescription', 'BodyPartExamined']:
                if hasattr(ds, tag):
                    dicom_info.append(f"**{tag}**: {getattr(ds, tag)}")
            if dicom_info:
                st.sidebar.info("\n\n".join(dicom_info))
            st.sidebar.success("🏥 DICOM image ready — ask a question to analyze it.")
    elif file_ext in ("csv", "xlsx", "xls"):
        try:
            if file_ext == "csv":
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
            st.session_state["uploaded_df"] = df
        except Exception as e:
            st.sidebar.error(f"❌ Could not read file: {e}")
    elif uploaded_file.type.startswith("image/"):
        image_data = Image.open(uploaded_file).convert("RGB")
        st.session_state.current_image = image_data
        st.session_state.pop("uploaded_df", None)  # Clear stale CSV data
        st.sidebar.success("🖼️ Image ready — ask a question to analyze it.")
    else:
        context = uploaded_file.read().decode("utf-8")
        st.session_state.pop("uploaded_df", None)  # Clear stale CSV data
        st.sidebar.success("Text File Context Loaded!")

# ── CSV/Excel Column Selector UI (shown after upload) ────────────────────────
if "uploaded_df" in st.session_state and st.session_state["uploaded_df"] is not None:
    df = st.session_state["uploaded_df"]
    total_rows, total_cols = df.shape

    with st.sidebar:
        st.divider()
        st.subheader("📊 Data Settings")
        st.caption(f"File: **{total_rows}** rows × **{total_cols}** columns")

        # Column selector
        selected_cols = st.multiselect(
            "Select columns to analyze",
            options=list(df.columns),
            default=list(df.columns[:5]),  # default: first 5 columns
            help="Pick only the columns relevant to your question. Fewer = faster & more accurate.",
        )

        # Row limit
        max_rows = st.slider(
            "Max rows to include",
            min_value=10,
            max_value=min(total_rows, 500),
            value=min(total_rows, 50),
            step=10,
            help="More rows = more context for the model, but slower.",
        )

        # Build context from selection
        if selected_cols:
            df_subset = df[selected_cols].head(max_rows)
            context_table = df_subset.to_markdown(index=False)

            # Token estimate (~4 chars per token is a rough heuristic)
            est_tokens = len(context_table) // 4
            model_limit = 8192

            # Token indicator
            if est_tokens < model_limit * 0.6:
                st.success(f"✅ ~{est_tokens:,} tokens — fits well ({est_tokens * 100 // model_limit}% of limit)")
            elif est_tokens < model_limit:
                st.warning(f"⚠️ ~{est_tokens:,} tokens — tight fit ({est_tokens * 100 // model_limit}% of limit)")
            else:
                st.error(f"🔴 ~{est_tokens:,} tokens — exceeds {model_limit:,} limit! Reduce columns or rows.")

            # Build the context string
            context = (
                f"Data table ({total_rows} total rows, showing {len(df_subset)} rows, "
                f"{len(selected_cols)}/{total_cols} columns):\n\n"
                + context_table
            )

            # Add summary stats if we're truncating rows
            if max_rows < total_rows:
                context += (
                    f"\n\n(Remaining {total_rows - max_rows} rows omitted)\n\n"
                    f"Summary statistics for ALL {total_rows} rows:\n"
                    + df[selected_cols].describe(include="all").to_markdown()
                )

            # Data preview
            with st.expander("👀 Preview data being sent", expanded=False):
                st.dataframe(df_subset, use_container_width=True)
        else:
            st.info("👆 Select at least one column to analyze.")

# ── Chat History ──────────────────────────────────────────────────────────────
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message.get("image"):
            st.image(message["image"], caption="Uploaded Medical Image", use_container_width=True)
        st.markdown(message["content"])

# ── Chat Input ────────────────────────────────────────────────────────────────
if prompt := st.chat_input("How can I help with your clinical query today?"):
    user_msg = {"role": "user", "content": prompt}
    if image_data:
        user_msg["image"] = image_data
    st.session_state.messages.append(user_msg)

    with st.chat_message("user"):
        if image_data:
            st.image(image_data, caption="Uploaded Medical Image", use_container_width=True)
        st.markdown(prompt)

    if not hf_token:
        st.warning("Please provide your Hugging Face token in the sidebar to start.")
    else:
        # ── Step 1: Grounding DINO Detection (if enabled) ─────────────────
        if detection_enabled and image_data:
            with st.chat_message("assistant"):
                with st.spinner("🔍 Running object detection (Grounding DINO)..."):
                    det_processor, det_model = load_detection_model()
                    if det_processor and det_model:
                        results = run_detection(image_data, detection_targets, detection_threshold, det_processor, det_model)
                        if len(results["boxes"]) > 0:
                            annotated_img, det_info = draw_detection_boxes(image_data, results)
                            st.image(annotated_img, caption="🔍 Grounding DINO Detection Results", use_container_width=True)
                            det_summary = f"**🔍 Detected {len(results['boxes'])} region(s):**\n" + "\n".join(det_info)
                            st.markdown(det_summary)
                            st.session_state.messages.append({"role": "assistant", "content": det_summary})
                        else:
                            st.info("No objects matching the detection targets were found above the confidence threshold.")
                    else:
                        st.warning("Detection model could not be loaded. Continuing with MedGemma analysis only.")

        # ── Step 2: MedGemma Analysis ─────────────────────────────────────
        tokenizer, processor, model = load_model_and_processor(model_choice, hf_token)

        if model:
            with st.chat_message("assistant"):
                with st.spinner("🧠 Analyzing with MedGemma..."):
                    # Apply prompt template
                    template = PROMPT_TEMPLATES[analysis_mode]
                    if template:
                        full_prompt = template.format(user_question=prompt)
                    else:
                        full_prompt = prompt

                    # Add document context if available
                    if context:
                        full_prompt = f"Context:\n{context}\n\n{full_prompt}"

                    # MedGemma 2 thinking mode — passed as a chat-template
                    # variable; harmless if the template ignores it.
                    m2 = is_medgemma2(model_choice)
                    chat_kwargs = {"enable_thinking": bool(thinking_enabled)} if m2 else {}

                    # For multimodal models
                    if image_data and processor:
                        # Build history for multimodal
                        history = []
                        for msg in st.session_state.messages[:-1]: # exclude the current one we just appended
                            if msg["role"] in ["user", "assistant"]:
                                # Simplified history passing for multimodal
                                history.append({"role": msg["role"], "content": [{"type": "text", "text": msg["content"]}]})
                                
                        messages = history + [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image"},
                                    {"type": "text", "text": full_prompt},
                                ],
                            }
                        ]
                        input_text = tokenizer.apply_chat_template(
                            messages, add_generation_prompt=True, tokenize=False, **chat_kwargs
                        )
                        inputs = processor(text=input_text, images=image_data, return_tensors="pt")
                    else:
                        # Build history for text-only
                        history = []
                        for msg in st.session_state.messages[:-1]:
                            if msg["role"] in ["user", "assistant"]:
                                history.append({"role": msg["role"], "content": msg["content"]})
                        
                        messages = history + [{"role": "user", "content": full_prompt}]
                        input_text = tokenizer.apply_chat_template(
                            messages, add_generation_prompt=True, tokenize=False, **chat_kwargs
                        )
                        inputs = tokenizer(input_text, return_tensors="pt")

                    if torch.cuda.is_available():
                        inputs = {
                            k: (v.to(model.device) if hasattr(v, "to") else v)
                            for k, v in inputs.items()
                        }

                    # Sampling — Gemma 4 / MedGemma 2 recommends
                    # temperature=1.0, top_p=0.95, top_k=64 (thinking needs room).
                    if m2:
                        gen_kwargs = dict(
                            max_new_tokens=max_new_tokens,
                            do_sample=True,
                            temperature=1.0,
                            top_p=0.95,
                            top_k=64,
                        )
                        greedy_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False)
                    else:
                        gen_kwargs = dict(
                            max_new_tokens=max_new_tokens,
                            do_sample=True,
                            temperature=0.7,
                            top_p=0.9,
                            top_k=50,
                            repetition_penalty=1.1,
                        )
                        greedy_kwargs = dict(
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            repetition_penalty=1.1,
                        )

                    # Generate response with error handling for numerical stability
                    try:
                        outputs = model.generate(**inputs, **gen_kwargs)
                    except RuntimeError as e:
                        if "probability tensor" in str(e):
                            st.warning("⚠️ Sampling error detected. Falling back to stable greedy search...")
                            outputs = model.generate(**inputs, **greedy_kwargs)
                        else:
                            raise e

                    # Decode — Slice to get only generated tokens
                    input_len = inputs["input_ids"].shape[1]
                    generated_tokens = outputs[:, input_len:]

                    if m2:
                        # Keep control tokens so the <|think|> span can be cut out
                        # before the reply is shown or stored in history.
                        raw = tokenizer.decode(generated_tokens[0], skip_special_tokens=False)
                        response = clean_model_output(raw, tokenizer)
                    elif processor and image_data:
                        response = processor.batch_decode(generated_tokens, skip_special_tokens=True)[0].strip()
                    else:
                        response = tokenizer.decode(generated_tokens[0], skip_special_tokens=True).strip()

                    # Final fallback check to prevent empty results from showing
                    if not response:
                        response = "*(Model produced an empty response. This can happen with very high confidence/threshold settings or precision issues.)*"

                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})

                    # ── Visualize bounding boxes from MedGemma response ───
                    annotated_img, findings = parse_and_draw_bboxes(response, image_data)
                    if annotated_img:
                        st.info("🎯 Medical Localization Detected!")
                        st.image(annotated_img, caption="Grounded Medical Analysis", use_container_width=True)
                        if findings:
                            st.markdown("**Identified Regions:**\n" + "\n".join(findings))
                        st.success("Anatomical regions highlighted based on model findings.")
        else:
            st.error("Model could not be initialized. Check your token and permissions.")


# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption("Disclaimer: This tool is for research purposes and should not be used as a substitute for professional medical advice.")
