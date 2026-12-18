import warnings

warnings.filterwarnings("ignore")
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

MODEL = "IDEA-Research/grounding-dino-tiny"
proc = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL, dtype=torch.float32)
model.eval()

img = Image.open("C0432765-MRI_Large_Frontal_Meningioma.jpg").convert("RGB")
prompt = "tumor. nodule. opacity. mass."
inputs = proc(images=img, text=prompt, return_tensors="pt")
with torch.no_grad():
    out = model(**inputs)

r = proc.post_process_grounded_object_detection(
    out, inputs["input_ids"], threshold=0.30, text_threshold=0.30,
    target_sizes=[img.size[::-1]],
)[0]

print("output keys:", sorted(r.keys()))
print()
print(f"{'labels (what app.py uses)':<45} {'text_labels (recommended)':<40}")
print("-" * 90)
for lab, tlab, sc in zip(r["labels"], r.get("text_labels", []), r["scores"]):
    print(f"{str(lab):<45} {str(tlab):<40} {float(sc):.3f}")
