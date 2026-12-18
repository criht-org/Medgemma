#!/bin/sh
# Extract the bundle and run the one-shot provision.
# Run:  sh /home/run_provision.sh
set -e
cd /home

echo "========== extracting bundle =========="
python -m zipfile -e /home/medgemma_deploy.zip /home/
ls -la /home

echo "========== running provision =========="
sh /home/provision.sh
