import time
from huggingface_hub import snapshot_download

# L4 has 24 GB VRAM -> use E4B (~18 GB bf16). The 26B needs ~58 GB.
MODEL = "google/medgemma-2-E4B-it"
tok = open("/home/hf_token.txt").read().strip()

t0 = time.time()
print("downloading", MODEL, flush=True)
path = snapshot_download(
    MODEL,
    token=tok,
    resume_download=True,
)
print("DONE in %.1f min -> %s" % ((time.time() - t0) / 60, path), flush=True)
