#!/bin/sh
# One-shot provision: dependencies -> model -> Streamlit
# Run:  sh /home/provision.sh
set -e
cd /home

echo "========== [1/3] dependencies =========="
pip install -q -r requirements.txt 2>&1 | tail -6
python -c "import transformers,streamlit,accelerate,torch;print('transformers',transformers.__version__,'| streamlit',streamlit.__version__,'| torch',torch.__version__,'| cuda',torch.cuda.is_available())"

echo "========== [2/3] model download =========="
python download_model.py 2>&1 | tail -4

echo "========== [3/3] start streamlit =========="
sh deploy_start.sh

echo "========== PROVISION COMPLETE =========="
