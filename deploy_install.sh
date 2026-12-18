#!/bin/sh
set -e
cd /home

echo "=== installing requirements ==="
pip install -r requirements.txt 2>&1 | tail -25

echo "=== versions ==="
python - <<'PY'
import transformers, streamlit, accelerate, torch
print("transformers", transformers.__version__)
print("streamlit", streamlit.__version__)
print("accelerate", accelerate.__version__)
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
PY

echo "=== syntax check app.py ==="
python -m py_compile app.py && echo "app.py OK"

echo "=== install complete ==="
