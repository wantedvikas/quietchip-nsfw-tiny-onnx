---
license: apache-2.0
base_model: Marqo/nsfw-image-detection-384
library_name: onnxruntime-web
pipeline_tag: image-classification
tags:
  - nsfw
  - safety
  - content-moderation
  - onnx
  - webgpu
  - wasm
  - browser-ai
  - client-side
  - vision-transformer
  - quietchip
---

# Quietchip NSFW Tiny ONNX (~11.3 MB)

A lightweight, **~11.3 MB** browser-ready NSFW image classifier exported to ONNX for **100% client-side execution** via **WebGPU** and **WebAssembly (WASM)**. Built for [Quietchip](https://quietchip.com) (*AI that never leaves the room*), this model runs completely inside the user's browser tab with **zero server uploads, zero tracking, and full offline support**.

## Key Highlights

- **Ultra-Compact Footprint (~11.3 MB):** ~87% smaller than standard 87 MB+ ViT NSFW models, enabling fast first-time download and instant browser caching even on mobile connections.
- **High Accuracy (98.56%):** Exported from [`Marqo/nsfw-image-detection-384`](https://huggingface.co/Marqo/nsfw-image-detection-384), trained on 220,000 diverse images (100k NSFW + 100k SFW covering real photography, illustrations, memes, and AI-generated imagery).
- **Zero-Boilerplate Inference:** Image normalization (`[-1, 1]`) and `Softmax` probability output are **baked directly into the ONNX graph**. Simply pass `[0, 1]` RGB pixel values and read `[safe, nsfw]` probabilities directly.
- **Universal WebGPU & WASM Compatibility:** Weights are stored in `FLOAT16` with automatic `Cast` to `FLOAT32` compute nodes—cutting file size in half while avoiding unsupported FP16 kernel errors across Chrome, Safari, Firefox, and mobile browsers.
- **Air-Gapped Privacy:** Once cached by the browser, inference runs completely offline with **0 bytes sent** over the network.

## Model Specifications

| Property | Specification |
| :--- | :--- |
| **Architecture** | Vision Transformer Tiny (`vit_tiny_patch16_384`, patch size `16x16`) |
| **Base Model** | [`Marqo/nsfw-image-detection-384`](https://huggingface.co/Marqo/nsfw-image-detection-384) |
| **Format & Precision** | ONNX (Opset 17) - FP16 compressed weights with FP32 I/O & compute |
| **File Size** | ~11.3 MB |
| **Input Resolution** | `384 x 384` RGB |
| **Reported Benchmark Accuracy** | 98.56% (on Marqo's 20,000-image evaluation split) |
| **Supported Runtimes** | `onnxruntime-web` (WebGPU, WebAssembly), ONNX Runtime (Python/C++/Node) |

## Tensor Input & Output

| Tensor | Name | Shape | Data Type | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Input** | `pixel_values` | `[batch_size, 3, 384, 384]` | `float32` | NCHW RGB image scaled to `[0.0, 1.0]` (`pixel / 255.0`). Internal graph handles `[-1, 1]` normalization. |
| **Output** | `probabilities` | `[batch_size, 2]` | `float32` | Post-Softmax probabilities ordered as `[safe, nsfw]`, summing to `1.0`. |

## Recommended Thresholds

- **`nsfw < 0.30` - Normal (Safe):** Standard non-explicit content.
- **`0.30 <= nsfw < 0.70` - Borderline / Suggestive:** Swimwear, fitness, artistic nudity, or medical imagery; recommended for human review rather than auto-blocking.
- **`nsfw >= 0.70` - Explicit (NSFW):** High-confidence explicit or nudity content.

## Browser Usage (`onnxruntime-web`)

```javascript
import * as ort from 'onnxruntime-web';

const MODEL_URL =
  'https://huggingface.co/vikasghodke/quietchip-nsfw-tiny-onnx/resolve/main/model.onnx';
const SIZE = 384;
let session = null;

export async function classifyImage(imageElement) {
  if (!session) {
    session = await ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ['webgpu', 'wasm'],
    });
  }

  const canvas = document.createElement('canvas');
  canvas.width = SIZE;
  canvas.height = SIZE;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(imageElement, 0, 0, SIZE, SIZE);
  const { data } = ctx.getImageData(0, 0, SIZE, SIZE);

  const floatData = new Float32Array(3 * SIZE * SIZE);
  const plane = SIZE * SIZE;
  for (let i = 0, p = 0; i < data.length; i += 4, p++) {
    floatData[p] = data[i] / 255.0;
    floatData[plane + p] = data[i + 1] / 255.0;
    floatData[2 * plane + p] = data[i + 2] / 255.0;
  }

  const tensor = new ort.Tensor('float32', floatData, [1, 3, SIZE, SIZE]);
  const outputs = await session.run({ pixel_values: tensor });
  const [safe, nsfw] = Array.from(outputs.probabilities.data);

  let verdict = 'Safe';
  if (nsfw >= 0.7) verdict = 'Explicit (NSFW)';
  else if (nsfw >= 0.3) verdict = 'Borderline / Suggestive';

  return {
    verdict,
    scores: {
      safe: Number(safe.toFixed(4)),
      nsfw: Number(nsfw.toFixed(4)),
    },
  };
}
```

## Limitations & Responsible Use

- **Contextual Nuance:** Automated classifiers cannot always distinguish between explicit content and non-sexual nudity (e.g., classical art, medical diagrams, breastfeeding, or swimwear). Always keep a human in the loop for moderation decisions.
- **Not a Legal Compliance Guarantee:** This tool assists with client-side content screening and should not be relied upon as the sole safeguard for legal or regulatory compliance.

## Author & Updates

Built by **Vikas Ghodke** for **[Quietchip](https://quietchip.com)** — 250+ private, offline-capable AI tools that run directly on your device.

- **Follow on X (Twitter):** [@vikasfrontend](https://x.com/vikasfrontend)
- **Live Demo:** [quietchip.com/nsfw-checker](https://quietchip.com/nsfw-checker/)

## License & Acknowledgments

- **License:** [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)
- **Upstream Model:** [`Marqo/nsfw-image-detection-384`](https://huggingface.co/Marqo/nsfw-image-detection-384) by Marqo (Apache-2.0)
- **Model Framework:** [`timm`](https://github.com/huggingface/pytorch-image-models) by Ross Wightman
