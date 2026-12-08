import argparse
import json
import os
import sys
from huggingface_hub import HfApi, create_repo


def main():
    parser = argparse.ArgumentParser(description="Upload Quietchip ONNX model to Hugging Face Hub")
    parser.add_argument(
        "--repo",
        default="vikasghodke/quietchip-nsfw-tiny-onnx",
        help="Target Hugging Face repo ID (username/repo-name)"
    )
    parser.add_argument("--dist-dir", default="dist", help="Directory containing model.onnx")
    parser.add_argument("--private", action="store_true", help="Create as a private repository")
    args = parser.parse_args()

    model_path = os.path.join(args.dist_dir, "model.onnx")
    if not os.path.exists(model_path):
        print(f"ERROR: '{model_path}' not found. Run auto_train.py first.")
        sys.exit(1)

    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"Preparing upload for {args.repo} (model.onnx = {size_mb:.2f} MB)...")

    create_repo(repo_id=args.repo, repo_type="model", exist_ok=True, private=args.private)

    config = {
        "architectures": ["MobileNetV3ForImageClassification"],
        "id2label": {"0": "safe", "1": "suggestive", "2": "nsfw"},
        "label2id": {"safe": 0, "suggestive": 1, "nsfw": 2},
        "model_type": "mobilenet_v3",
        "num_labels": 3
    }

    preprocessor = {
        "do_normalize": False,
        "do_rescale": True,
        "rescale_factor": 0.00392156862745098,
        "do_resize": True,
        "size": {"height": 224, "width": 224},
        "image_processor_type": "BitImageProcessor"
    }

    readme = f"""---
license: apache-2.0
library_name: transformers.js
pipeline_tag: image-classification
tags:
  - nsfw
  - content-moderation
  - onnx
  - webgpu
  - browser-ai
  - quietchip
---

# Quietchip NSFW Tiny ONNX (~{size_mb:.1f} MB)

Lightweight client-side image safety classifier distilled from `Marqo/nsfw-image-detection-384` for in-browser execution (**WebGPU** and **WebAssembly**) with zero server uploads.

## Classes
- `0`: `safe`
- `1`: `suggestive`
- `2`: `nsfw`
"""

    config_path = os.path.join(args.dist_dir, "config.json")
    preproc_path = os.path.join(args.dist_dir, "preprocessor_config.json")
    readme_path = os.path.join(args.dist_dir, "README.md")

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    with open(preproc_path, "w", encoding="utf-8") as f:
        json.dump(preprocessor, f, indent=2)
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme)

    api = HfApi()
    uploads = [
        (model_path, "model.onnx"),
        (model_path, "onnx/model.onnx"),
        (config_path, "config.json"),
        (preproc_path, "preprocessor_config.json"),
        (readme_path, "README.md"),
    ]

    for local_file, remote_path in uploads:
        print(f"Uploading {remote_path}...")
        api.upload_file(
            path_or_fileobj=local_file,
            path_in_repo=remote_path,
            repo_id=args.repo,
            repo_type="model",
        )

    print(f"\nDone! Live at: https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
