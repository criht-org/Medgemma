"""Build the deploy bundle: everything the instance needs, in one zip.

.sh files are forced to LF so `sh` on Linux can run them (CRLF breaks sh).
.hf_token.txt is included because resolve_hf_token() reads it from CWD.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "medgemma_deploy.zip"

FILES = [
    "app.py",
    "requirements.txt",
    "hf_token.txt",
    "download_model.py",
    "deploy_start.sh",
    "provision.sh",
    ".streamlit/config.toml",
]

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for rel in FILES:
        src = ROOT / rel
        if not src.exists():
            raise SystemExit(f"MISSING: {rel}")
        data = src.read_bytes()
        if rel.endswith(".sh"):
            data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            if b"\r" in data:
                raise SystemExit(f"CR still present in {rel}")
        z.writestr(rel, data)
        print(f"  + {rel}  ({len(data)} bytes)")

print(f"\nbuilt {OUT.name} ({OUT.stat().st_size} bytes)")
with zipfile.ZipFile(OUT) as z:
    print("contents:", ", ".join(z.namelist()))
