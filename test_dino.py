"""End-to-end test of the Grounding DINO path used by app.py."""
import inspect
import sys

print("=" * 60)
print("STEP 1 — imports that app.py line 3 needs")
print("=" * 60)
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor
    print("  OK  AutoTokenizer / AutoModelForCausalLM / AutoProcessor")
except Exception as e:
    print("  FAIL:", repr(e))
    sys.exit(1)

print()
print("=" * 60)
print("STEP 2 — detection API surface")
print("=" * 60)
from transformers import AutoProcessor as AP, AutoModelForZeroShotObjectDetection
print("  OK  AutoModelForZeroShotObjectDetection importable")

MODEL = "IDEA-Research/grounding-dino-tiny"
proc = AP.from_pretrained(MODEL)
fn = proc.post_process_grounded_object_detection
print("  signature:", inspect.signature(fn))

src = inspect.getsource(fn)
for kw in ("threshold", "box_threshold", "text_threshold", "target_sizes"):
    print(f"    accepts {kw}: {kw in inspect.signature(fn).parameters}")

print()
print("=" * 60)
print("STEP 3 — load model + run on a real image")
print("=" * 60)
import torch
from PIL import Image

model = AutoModelForZeroShotObjectDetection.from_pretrained(
    MODEL, torch_dtype=torch.float32
)
model.eval()
print("  model loaded (float32, CPU)")

IMG = "MENIGIOMA.jpg"
image = Image.open(IMG).convert("RGB")
print(f"  image: {IMG}  {image.size}")

# exactly what app.py run_detection() does
targets = "tumor, nodule, fracture, opacity, lesion, mass, effusion"
text_prompt = targets.lower().replace(",", ".").strip().rstrip(".") + "."
print("  prompt:", text_prompt)

inputs = proc(images=image, text=text_prompt, return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs)

results = proc.post_process_grounded_object_detection(
    outputs,
    inputs["input_ids"],
    threshold=0.30,
    text_threshold=0.30,
    target_sizes=[image.size[::-1]],
)[0]

n = len(results["boxes"])
print(f"  detections at threshold 0.30: {n}")
for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
    print(f"    {float(score):.3f}  {label!r}  box={[round(float(v), 1) for v in box]}")

print()
print("VERDICT:", "DINO PATH WORKS" if n > 0 else "DINO RUNS but found 0 regions")
