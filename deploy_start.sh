#!/bin/sh
cd /home

# token for the gated MedGemma 2 repo (read from file, not from the command line)
if [ -f /home/hf_token.txt ]; then
  export HF_TOKEN="$(tr -d ' \r\n' < /home/hf_token.txt)"
  echo "HF_TOKEN loaded (${#HF_TOKEN} chars)"
fi

# kill any previous run
pkill -f "streamlit run app.py" 2>/dev/null
sleep 1

nohup streamlit run app.py \
  --server.address 0.0.0.0 \
  --server.port 8501 \
  --server.headless true \
  > /home/app.log 2>&1 &

echo "streamlit pid: $!"
sleep 12

echo "=== app.log ==="
tail -40 /home/app.log

echo "=== listening ==="
(ss -lntp 2>/dev/null || netstat -lntp 2>/dev/null) | grep 8501 || echo "PORT 8501 NOT LISTENING"
