#!/usr/bin/env bash
set -e

echo "=== Quietchip NSFW Tiny Model Builder (macOS) ==="

if [ ! -d ".venv" ]; then
  echo "Creating Python virtual environment (.venv)..."
  python3 -m venv .venv
fi

source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

python3 -c "import torch, timm, onnx; print('PyTorch:', torch.__version__, '| timm:', timm.__version__, '| ONNX:', onnx.__version__, '| Apple MPS GPU:', torch.backends.mps.is_available())"

echo ""
echo "Setup complete! Next steps:"
echo "  1. Drop any mixed images (safe, swimwear/gym, explicit) into: raw_images/"
echo "     (Or put pre-sorted images into dataset/train/{safe,suggestive,nsfw})"
echo "  2. Run auto-distillation: source .venv/bin/activate && python auto_train.py --epochs 8"
echo "  3. Test in browser:       python3 -m http.server 8080  (open http://localhost:8080/test_browser.html)"
echo "  4. Upload to HF:          hf auth login && python upload_to_hf.py --repo vikasghodke/quietchip-nsfw-tiny-onnx"
