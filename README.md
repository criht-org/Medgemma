# MedGemma Testing Guide

This folder contains scripts to test Google's MedGemma medical language models from Hugging Face.

## What is MedGemma?

MedGemma is a family of medical language models developed by Google, built on the Gemma architecture and specialized for medical and clinical applications. Available versions include:

- **MedGemma 2 E4B** (`google/medgemma-2-E4B-it`): **latest (Dec 2026)**, ~18 GB bf16, 128K context, text + vision + audio, thinking mode
- **MedGemma 2 26B-A4B** (`google/medgemma-2-26B-A4B-it`): 25.2 B MoE (~58 GB bf16), needs an 80 GB GPU
- **MedGemma 1.5 4B**: adds 3D CT/MRI volumes, whole-slide pathology, anatomical localization
- **MedGemma 4B / 27B**: original release (Oct 2025); 27B also has a text-only variant

MedGemma 2 uses the **Gemma 4 architecture** and requires **transformers ≥ 5.15** (already pinned in `requirements.txt`).

## Setup Instructions

### 1. Prerequisites

- Python 3.8 or higher
- pip package manager
- (Optional) CUDA-compatible GPU for faster inference

### 2. Get Hugging Face Access Token

1. Create a free account at [Hugging Face](https://huggingface.co/join)
2. Go to [Settings > Access Tokens](https://huggingface.co/settings/tokens)
3. Click "New token" and create a token with **read** permissions
4. Copy the token (you'll need it in step 4)

### 3. Accept Model Terms

You must accept the usage terms for the models (MedGemma 2 is gated under Google's HAI-DEF terms):

- **[MedGemma 2 E4B Terms](https://huggingface.co/google/medgemma-2-E4B-it)** ← default model
- [MedGemma 2 26B-A4B Terms](https://huggingface.co/google/medgemma-2-26B-A4B-it)
- [MedGemma 1.5 4B Terms (Multimodal)](https://huggingface.co/google/medgemma-1.5-4b-it)
- [MedGemma 4B Terms](https://huggingface.co/google/medgemma-4b-it)
- [MedGemma 27B Terms](https://huggingface.co/google/medgemma-27b-it)

Click the "Access repository" button and accept the conditions — **the same account that owns your token must accept each repo**, or downloads fail with a 401.

### 4. Set Your Token

**Windows (PowerShell):**
```powershell
$env:HF_TOKEN="your_token_here"
```

**Windows (Command Prompt):**
```cmd
set HF_TOKEN=your_token_here
```

**Linux/Mac:**
```bash
export HF_TOKEN="your_token_here"
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## Running the Tests

### Basic Test
```bash
python test_medgemma.py                          # defaults to google/medgemma-2-E4B-it
python test_medgemma.py --model google/medgemma-4b-it   # legacy model
```

This will:
1. Verify your authentication and fetch model info from the Hub
2. Load **MedGemma 2 E4B** (default — ~18 GB download, first time only)
3. Run several sample medical queries (thinking disabled for a fast smoke test)
4. Display the model's responses

### Expected Output

The script will test queries like:
- "What are the common symptoms of type 2 diabetes?"
- "Explain the mechanism of action of metformin."
- "What are the differential diagnoses for chest pain?"

## Model Variants

### MedGemma 2 E4B Instruction-Tuned (`google/medgemma-2-E4B-it`) — **default**
- **Size**: ~18 GB (bfloat16)
- **Architecture**: Gemma 4 · text + vision + audio · 128K context · thinking mode
- **Best for**: chat-box testing, multimodal clinical Q&A, reasoning
- **GPU requirement**: **24 GB+ VRAM** (A100 40 GB / 80 GB on Jarvis Labs) — ~64 GB system RAM
- **Gated**: accept terms at https://huggingface.co/google/medgemma-2-E4B-it

### MedGemma 2 26B-A4B Instruction-Tuned (`google/medgemma-2-26B-A4B-it`)
- **Size**: ~58 GB (bfloat16), 25.2 B total / 4 B active (MoE)
- **Best for**: strongest clinical reasoning — needs an **80 GB GPU** (A100 80 GB, $1.49/hr)

### MedGemma 4B Instruction-Tuned (`google/medgemma-4b-it`)
- **Size**: ~8.5GB
- **Best for**: General medical queries, faster inference
- **RAM requirement**: ~16GB system RAM (or 8GB+ VRAM with GPU)

### MedGemma 27B Instruction-Tuned (`google/medgemma-27b-it`)
- **Size**: ~55GB
- **Best for**: Complex clinical reasoning, advanced medical analysis
- **RAM requirement**: ~64GB system RAM (or 24GB+ VRAM with GPU)

## The Streamlit Chat Box (`app.py`)

The main deliverable is the **INNOVDOC** chat box — pick a model in the sidebar, optionally
upload a PDF / image / DICOM / CSV, and chat.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Sidebar controls:
- **Select Model** — MedGemma 2 E4B / 26B-A4B / 1.5 4B / 4B / 27B
- **Thinking mode** — MedGemma 2 only. Lets the model reason first; the `<|think|>` span is
  stripped from the reply *and* from chat history, so the UI only shows the answer.
  Use ~8192+ max new tokens when it is on.
- **Max new tokens** — 128…16384 (default 2048)
- **Prompt Template** — General / Localization / Detailed Report (bounding-box output)
- **Detection Mode** — optional Grounding DINO overlay (runs on CPU, independent of MedGemma)

Generation settings follow Google's guidance for Gemma 4: `temperature=1.0, top_p=0.95, top_k=64`.

## Running on Jarvis Labs GPU (A100 80 GB)

Your laptop has no usable CUDA, so all real testing happens on the remote GPU. Your PC is only
a terminal + browser; the model download and inference run on Jarvis Labs.

**1. Launch the instance** — [jarvislabs.ai](https://jarvislabs.ai/pricing) → **NVIDIA A100 80GB**
(80 GB VRAM, 112 GB RAM, **$1.49/hr**) → download the SSH key and note the IP.
(E4B alone also fits an A100 40 GB at $0.89/hr; 80 GB is needed for the 26B-A4B.)

**2. SSH in from your PC** (PowerShell / terminal):
```powershell
ssh -i .\your-key.pem root@<INSTANCE_IP>
```

**3. On the remote machine:**
```bash
git clone https://github.com/criht-org/Medgemma.git
cd Medgemma
pip install -r requirements.txt

# token: hf_token.txt is git-ignored, so pass it via env (or paste it in the sidebar)
export HF_TOKEN="hf_your_token_here"

streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

**4. Open the chat box on your PC** — either use the port/URL button Jarvis Labs shows for
port `8501`, or create an SSH tunnel in a *second* terminal:
```powershell
ssh -i .\your-key.pem -L 8501:localhost:8501 root@<INSTANCE_IP>
```
then browse to http://localhost:8501

**5. Stop the instance when done** — Jarvis Labs bills per second; pause/delete it from the
dashboard so you don't pay for idle GPU time.

First run downloads ~18 GB (E4B) or ~58 GB (26B-A4B) into the HF cache — allow 10–20 minutes.

## Troubleshooting

### Authentication Errors (401/403)
- Ensure you've accepted the model terms on Hugging Face
- Verify your `HF_TOKEN` is set correctly
- Check your token has read permissions

### Out of Memory Errors
- **MedGemma 2 E4B** needs 24 GB+ VRAM — use an A100 40/80 GB on Jarvis Labs, not a laptop GPU
- **MedGemma 2 26B-A4B** needs an 80 GB GPU; it will not fit on 40 GB
- The sidebar shows a red warning when the detected VRAM is below the model's requirement
- Reduce **Max new tokens** (thinking mode wants 8192+, but costs memory/time)
- Try the 4B model instead of 27B on smaller cards

### Slow Performance
- Install CUDA if you have an NVIDIA GPU
- Use the 4B model for faster responses
- Reduce `max_new_tokens` in the generation parameters

## Customization

You can modify `test_medgemma.py` to:
- Add your own medical queries
- Adjust generation parameters (temperature, max_tokens, etc.)
- Switch between different model variants
- Save outputs to files

## Important Notes

⚠️ **Disclaimer**: MedGemma is for research and educational purposes. It should not be used as a substitute for professional medical advice, diagnosis, or treatment.

## Resources

- [MedGemma Documentation](https://ai.google.dev/gemma/docs/medgemma)
- [Hugging Face Transformers Docs](https://huggingface.co/docs/transformers)
- [MedGemma Research Paper](https://research.google/pubs/)

## License

MedGemma models are subject to Google's Gemma Terms of Use. Please review the terms at the Hugging Face model pages.
