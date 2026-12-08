import os
from PIL import Image, ImageFile
from datasets import load_dataset

# Truncated/incomplete image bytes par crash rokne ke liye
ImageFile.LOAD_TRUNCATED_IMAGES = True

os.makedirs("raw_images", exist_ok=True)
existing = len([f for f in os.listdir("raw_images") if f.endswith(".jpg")])
print(f"Already in raw_images/: {existing} images")

ds = load_dataset("DarkyMan/nsfw-image-classification", split="train", streaming=True)
ds = ds.shuffle(seed=99, buffer_size=500)

saved = existing
skipped = 0

for row in ds:
    try:
        img = row.get("image")
        if isinstance(img, Image.Image):
            img.convert("RGB").save(f"raw_images/img_{saved:04d}.jpg", quality=90)
            saved += 1
            if saved % 50 == 0:
                print(f"Total saved: {saved}/400...")
        if saved >= 400:
            break
    except Exception:
        skipped += 1
        continue

print(f"Done! Total {saved} images ready in raw_images/ (skipped {skipped})")
