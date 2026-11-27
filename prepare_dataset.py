from pathlib import Path
import xml.etree.ElementTree as ET
from collections import defaultdict, Counter
from PIL import Image
from tqdm import tqdm
import random
import csv

random.seed(42)

root = Path("dataset/WSODD USV_dataset")
annotation_dir = root / "annotation"
image_dir = root / "image"
output_dir = Path("samples_5class")

mapping = {
    "boat": "vessel",
    "ship": "vessel",
    "person": "person",
    "rubbish": "rubbish",
    "bridge": "bridge",
    "rock": "rock"
}

classes = [
    "vessel",
    "person",
    "rubbish",
    "bridge",
    "rock"
]

records = defaultdict(list)
class_images = defaultdict(set)

if output_dir.exists():
    raise RuntimeError("samples_5class already exists")

for xml_file in tqdm(
    sorted(annotation_dir.glob("*.xml")),
    desc="Reading annotations"
):
    r = ET.parse(xml_file).getroot()
    image_path = image_dir / r.findtext("filename")

    if not image_path.exists():
        continue

    width = int(r.findtext("size/width"))
    height = int(r.findtext("size/height"))

    for obj in r.findall("object"):
        original_label = obj.findtext("name")

        if original_label not in mapping:
            continue

        label = mapping[original_label]
        b = obj.find("bndbox")

        x1 = max(0, int(b.findtext("xmin")) - 1)
        y1 = max(0, int(b.findtext("ymin")) - 1)
        x2 = min(width, int(b.findtext("xmax")))
        y2 = min(height, int(b.findtext("ymax")))

        if x2 - x1 < 32 or y2 - y1 < 32:
            continue

        records[image_path].append(
            (label, original_label, (x1, y1, x2, y2))
        )
        class_images[label].add(image_path)

pilot_images = set()

for label in classes:
    images = sorted(class_images[label])
    pilot_images.update(
        random.sample(images, min(20, len(images)))
    )

groups = defaultdict(list)

for image_path, objects in records.items():
    split = "pilot" if image_path in pilot_images else "test"

    for obj in objects:
        groups[(split, obj[0])].append((image_path, obj))

selected = defaultdict(list)

for split in ["pilot", "test"]:
    n = min(len(groups[(split, c)]) for c in classes)

    if split == "pilot":
        n = min(n, 20)

    if n == 0:
        raise RuntimeError(f"No samples for {split}")

    print(split, "samples per class:", n)

    for label in classes:
        items = random.sample(groups[(split, label)], n)

        for image_path, obj in items:
            selected[image_path].append(obj)

counts = Counter()
rows = []

for image_path, objects in tqdm(
    sorted(selected.items()),
    desc="Cropping objects"
):
    split = "pilot" if image_path in pilot_images else "test"

    with Image.open(image_path) as img:
        img = img.convert("RGB")

        for label, original_label, box in objects:
            x1, y1, x2, y2 = box

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(img.width, x2)
            y2 = min(img.height, y2)

            if x2 - x1 < 32 or y2 - y1 < 32:
                continue

            folder = output_dir / split / label
            folder.mkdir(parents=True, exist_ok=True)

            counts[(split, label)] += 1
            n = counts[(split, label)]

            save_path = folder / f"{n:06d}.jpg"

            cropped = img.crop((x1, y1, x2, y2))
            cropped.save(save_path, quality=95)

            rows.append([
                str(save_path),
                label,
                original_label,
                image_path.name,
                split,
                x1, y1, x2, y2
            ])

with open(
    "samples_5class.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:
    writer = csv.writer(f)

    writer.writerow([
        "path", "label", "original_label",
        "source_image", "split",
        "xmin", "ymin", "xmax", "ymax"
    ])

    writer.writerows(rows)

print("\nDataset preparation completed!")

for split in ["pilot", "test"]:
    print(f"\n{split.upper()}")

    for label in classes:
        print(label, counts[(split, label)])

    print(
        "Subtotal:",
        sum(counts[(split, c)] for c in classes)
    )

print("\nTotal samples:", len(rows))