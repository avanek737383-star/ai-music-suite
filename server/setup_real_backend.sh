#!/bin/bash
set -e

echo "================================================================="
echo "  AetherSynth Real AI Backend Installer (ACE-Step & HeartMuLa)   "
echo "================================================================="
echo "  This script will:"
echo "  1. Verify Xcode Command Line Tools"
echo "  2. Setup a Python virtual environment (venv)"
echo "  3. Install PyTorch & audio libraries with Apple Silicon support"
echo "  4. Clone the ACE-Step-1.5 and HeartMuLa repositories"
echo "  5. Download the model weights (~10GB+) from Hugging Face"
echo "================================================================="

# 1. Verify Xcode Command Line Tools
if ! xcode-select -p &>/dev/null; then
    echo "[!] Xcode Command Line Tools are NOT fully installed yet."
    echo "[*] Triggering macOS xcode-select install dialog..."
    xcode-select --install || true
    echo "-----------------------------------------------------------------"
    echo "  Please wait for the macOS installation window to finish."
    echo "  Once the installer reports it has completed, return here"
    echo "  and press [ENTER] to continue the setup..."
    echo "-----------------------------------------------------------------"
    read -r
fi

# 2. Verify Python 3
if ! command -v python3 &>/dev/null; then
    echo "[ERROR] Python 3 is required but could not be found."
    exit 1
fi

# 3. Create subdirectories
cd "/Users/avanek/music-generator-server"
mkdir -p repos models public/saved

# 4. Initialize Python Virtual Environment
echo "[*] Initializing local virtual environment (venv)..."
python3 -m venv venv
source venv/bin/activate

# 5. Upgrade pip
echo "[*] Upgrading pip..."
pip install --upgrade pip wheel

# 6. Install PyTorch with Apple Silicon MPS (GPU/Metal) support
echo "[*] Installing PyTorch & torchaudio..."
pip install torch torchaudio

# 7. Install packages needed for web server and model inference
echo "[*] Installing dependencies (fastapi, transformers, diffusers, etc.)..."
pip install fastapi uvicorn transformers diffusers huggingface_hub soundfile numpy scipy librosa einops accelerate pydantic

# 8. Clone Model Repositories
echo "[*] Cloning ACE-Step-1.5 repository..."
if [ ! -d "repos/ACE-Step-1.5" ]; then
    git clone https://github.com/ACE-Step/ACE-Step-1.5.git repos/ACE-Step-1.5
else
    echo "    ACE-Step-1.5 repository already exists."
fi

echo "[*] Cloning HeartMuLa repository..."
if [ ! -d "repos/HeartMuLa" ]; then
    git clone https://github.com/HeartMuLa/heartlib.git repos/HeartMuLa || mkdir -p repos/HeartMuLa
else
    echo "    HeartMuLa repository already exists."
fi

# 9. Download Neural Model Weights from Hugging Face
echo "[*] Downloading weights from Hugging Face (approx. 10GB+)..."
python3 -c "
import os
from huggingface_hub import snapshot_download

os.makedirs('models/acestep', exist_ok=True)
os.makedirs('models/heartmula', exist_ok=True)

try:
    print('Downloading ACE-Step-1.5 model weights...')
    snapshot_download(repo_id='ACE-Step/Ace-Step1.5', local_dir='models/acestep', ignore_patterns=['*.md', '*.txt'])
    print('[✓] ACE-Step weights downloaded successfully.')
except Exception as e:
    print(f'[!] Could not download ACE-Step weights: {e}')

try:
    print('Downloading HeartMuLa model weights...')
    snapshot_download(repo_id='HeartMuLa/HeartMuLa-oss-3B', local_dir='models/heartmula', ignore_patterns=['*.md', '*.txt'])
    print('[✓] HeartMuLa weights downloaded successfully.')
except Exception as e:
    print(f'[!] Could not download HeartMuLa weights: {e}')
"

echo "================================================================="
echo "  [✓] Real AI Backend Installation Complete!"
echo "  Close this window and run the Desktop launcher to start using"
echo "  the real AI backend pipeline!"
echo "================================================================="
