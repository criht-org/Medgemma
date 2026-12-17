# Quick Start Guide - MedGemma 2 Testing

## ✅ Setup Complete!

All dependencies have been installed. Follow these steps to test MedGemma 2:

## Step 1: Get Your Hugging Face Token

1. **Create/Login** to your Hugging Face account: https://huggingface.co/join
2. **Get a token**: Go to https://huggingface.co/settings/tokens
3. **Create new token** with **read** permissions
4. **Copy** the token

## Step 2: Accept Model Terms

MedGemma 2 is **gated** — visit each page and click "Access repository" **with the same
account that owns your token**:

- https://huggingface.co/google/medgemma-2-E4B-it ← default model
- https://huggingface.co/google/medgemma-2-26B-A4B-it
- https://huggingface.co/google/medgemma-1.5-4b-it
- https://huggingface.co/google/medgemma-4b-it
- https://huggingface.co/google/medgemma-27b-it

## Step 3: Set Your Token (PowerShell)

```powershell
$env:HF_TOKEN="hf_your_token_here"
```

## Step 4: Run the Test

```powershell
python test_medgemma.py                                   # MedGemma 2 E4B (default)
python test_medgemma.py --model google/medgemma-4b-it     # older, lighter model
```

## What Will Happen?

The script will:
1. ✅ Verify your authentication
2. 📥 Download the MedGemma 2 E4B model (~18GB - first time only)
3. 🧪 Test with 3 sample medical queries:
   - "What are the common symptoms of type 2 diabetes?"
   - "Explain the mechanism of action of metformin."
   - "What are the differential diagnoses for chest pain?"
4. 💡 Display the AI's medical responses

## Step 5: Run the Chat Box (Streamlit)

```powershell
streamlit run app.py
```

Pick **MedGemma 2 E4B** in the sidebar, toggle **Thinking mode**, paste your HF token if the
env var isn't set, and chat. Upload a PDF / image / DICOM to test multimodal prompts.

## Where to Run It (Jarvis Labs GPU)

MedGemma 2 is too heavy for a laptop (E4B ≈ 18 GB in bfloat16). Use a GPU VM:

| Model | Min VRAM | Jarvis Labs card |
|---|---|---|
| MedGemma 2 E4B | 24 GB | A100 40 GB — $0.89/hr |
| MedGemma 2 26B-A4B | 64 GB | A100 80 GB — $1.49/hr ← **used for testing** |

```bash
# on the Jarvis Labs instance (SSH in from your PC)
git clone https://github.com/criht-org/Medgemma.git && cd Medgemma
pip install -r requirements.txt
export HF_TOKEN="hf_your_token_here"
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Then open port 8501 in your browser (Jarvis port button, or `ssh -L 8501:localhost:8501 root@<IP>`).
Full details: [README.md](README.md#running-on-jarvis-labs-gpu-a100-80-gb).

## Expected First Run

⏱️ **First time**: 15-30 minutes (downloading ~18 GB model)
⏱️ **Subsequent runs**: 1-2 minutes (model cached)

## System Requirements

- **GPU**: NVIDIA with **24 GB+ VRAM** (A100 40 GB / 80 GB) — required for practical testing
- **RAM**: 64 GB recommended for MedGemma 2 (32 GB minimum for E4B)
- **Storage**: 40 GB free space (model cache + dependencies)
- **transformers**: ≥ 5.15 (pinned in `requirements.txt`)

## Troubleshooting

### "401 Client Error" or "403 Forbidden"
- Make sure you accepted the model terms (Step 2) — gated repos need this per model
- Verify your token is set correctly
- Check token has **read** permissions

### "gated repo" / OSError on download
- You have not accepted the HAI-DEF terms for that specific MedGemma 2 repo yet

### Out of Memory
- Red sidebar warning? The GPU is smaller than the model needs — pick a bigger card
- Lower **Max new tokens** in the app sidebar
- Close other applications / use Jarvis Labs instead of the local machine

### Slow Performance
- Thinking mode is slower by design — turn it off for quick checks
- CPU inference is impractical for MedGemma 2; use a GPU
- First run is dominated by the download

## Next Steps

Once working, you can:
- Modify queries in `test_medgemma.py`
- Try the 26B-A4B model on an A100 80 GB
- Tune temperature / top_p / top_k (defaults follow Google's Gemma 4 guidance)
- Use for your specific medical research questions

---

**⚠️ Important**: MedGemma is for research/educational purposes only. Not for medical diagnosis or treatment.
