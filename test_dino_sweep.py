"""Quality sweep: does Grounding DINO actually find medical findings?"""
import warnings

warnings.filterwarnings("ignore")

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

MODEL = "IDEA-Research/grounding-dino-tiny"
proc = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForZeroShotObjectDetection.from_pretrained(
    MODEL, dtype=torch.float32
)
model.eval()

IMAGES = [
    "MENIGIOMA.jpg",
    "C0432765-MRI_Large_Frontal_Meningioma.jpg",
    "Pulmonary edema.jpeg",
    "Injured_Nail.jpeg",
    "CBC_Machine.jpeg",
]
TARGETS = "tumor, nodule, fracture, opacity, lesion, mass, effusion"

prompt = TARGETS.lower().replace(",", ".").strip().rstrip(".") + "."


def detect(img, thr):
    inputs = proc(images=img, text=prompt, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs)
    r = proc.post_process_grounded_object_detection(
        out, inputs["input_ids"], threshold=thr, text_threshold=thr,
        target_sizes=[img.size[::-1]],
    )[0]
    return list(zip(r["scores"], r["labels"], r["boxes"]))


print(f"prompt: {prompt}\n")
for name in IMAGES:
    try:
        img = Image.open(name).convert("RGB")
    except Exception as e:
        print(f"{name}: SKIP {e}")
        continue
    print(f"--- {name}  {img.size} ---")
    for thr in (0.30, 0.15):
        hits = detect(img, thr)
        if not hits:
            print(f"   thr {thr:.2f}: 0 detections")
            continue
        print(f"   thr {thr:.2f}: {len(hits)}")
        for score, label, box in hits[:5]:
            w = float(box[2]) - float(box[0])
            h = float(box[3]) - float(box[1])
            area_pct = 100 * w * h / (img.size[0] * img.size[1])
            print(
                f"      {float(score):.3f}  {label!r:<12} "
                f"box={ [round(float(v),1) for v in box] }  "
                f"covers {area_pct:.0f}% of image"
            )
    print()

print("NOTE: a box covering >80% of the image is a degenerate/false detection.")
