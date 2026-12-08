---
license: apache-2.0
pipeline_tag: image-classification
tags:
  - nsfw
  - content-moderation
  - onnx
  - webgpu
  - browser-ai
  - quietchip
---

# Quietchip NSFW Tiny ONNX (~11.3 MB)

FP16 browser-ready ONNX export of `Marqo/nsfw-image-detection-384` (98.56% reported accuracy) for client-side execution via **WebGPU** and **WebAssembly** with zero server uploads.

## Input & Output
- **Input:** `pixel_values` — `float32[1, 3, 384, 384]` (RGB normalized to `[0, 1]`)
- **Output:** `probabilities` — `float32[1, 2]` (`[safe, nsfw]`)
