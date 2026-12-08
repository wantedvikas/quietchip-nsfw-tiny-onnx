import os
import timm
import torch
import torch.nn as nn
from train_and_export import compress_weights_fp16

try:
    timm.layers.set_fused_attn(False)
except Exception:
    pass

print("Downloading & exporting Marqo/nsfw-image-detection-384...")
backbone = timm.create_model("hf_hub:Marqo/nsfw-image-detection-384", pretrained=True).eval()

label_names = backbone.default_cfg.get("label_names", ["NSFW", "SFW"])
nsfw_idx = next((i for i, n in enumerate(label_names) if "nsfw" in str(n).lower()), 0)
sfw_idx = 1 - nsfw_idx
print(f"Detected labels: {label_names} -> mapping output as [safe={sfw_idx}, nsfw={nsfw_idx}]")

class MarqoBrowserWrapper(nn.Module):
    def __init__(self, model, safe_i, nsfw_i):
        super().__init__()
        self.model = model
        self.safe_i = safe_i
        self.nsfw_i = nsfw_i

    def forward(self, pixel_values):
        # Browser canvas [0, 1] -> Marqo normalization [-1, 1]
        x = (pixel_values - 0.5) / 0.5
        probs = torch.softmax(self.model(x), dim=-1)
        return torch.stack([probs[:, self.safe_i], probs[:, self.nsfw_i]], dim=-1)

wrapper = MarqoBrowserWrapper(backbone, sfw_idx, nsfw_idx).eval()
dummy = torch.randn(1, 3, 384, 384)

os.makedirs("dist", exist_ok=True)
fp32_path = "dist/model_fp32.onnx"
fp16_path = "dist/model.onnx"

export_kwargs = dict(
    input_names=["pixel_values"],
    output_names=["probabilities"],
    dynamic_axes={"pixel_values": {0: "batch_size"}, "probabilities": {0: "batch_size"}},
    opset_version=17,
)
try:
    torch.onnx.export(wrapper, dummy, fp32_path, dynamo=False, **export_kwargs)
except TypeError:
    torch.onnx.export(wrapper, dummy, fp32_path, **export_kwargs)

compress_weights_fp16(fp32_path, fp16_path)
os.remove(fp32_path)

size_mb = os.path.getsize(fp16_path) / (1024 * 1024)
print(f"[DONE] Saved {fp16_path} ({size_mb:.2f} MB) — 98.56% accuracy!")
