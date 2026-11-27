from pathlib import Path
from PIL import Image
from transformers import CLIPModel, AutoProcessor
from tqdm import tqdm
import torch
import pandas as pd
import numpy as np
import argparse
import gc

parser = argparse.ArgumentParser()
parser.add_argument("--split", default="pilot",
                    choices=["pilot", "test"])
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
batch_size = 16

classes = [
    "vessel",
    "person",
    "rubbish",
    "bridge",
    "rock"
]

prompts = [
    "a photo of a boat or ship",
    "a photo of a person",
    "a photo of floating garbage or litter",
    "a photo of a bridge",
    "a photo of a rock"
]

models = {
    "clip_b32": "openai/clip-vit-base-patch32",
    "clip_b16": "openai/clip-vit-base-patch16"
}

data = pd.read_csv("samples_5class.csv")
data = data[data["split"] == args.split]
data = data.reset_index(drop=True)

Path("results").mkdir(exist_ok=True)

print("Device:", device)
print("Split:", args.split)
print("Samples:", len(data))

for model_name, model_id in models.items():
    print("\nLoading:", model_id)

    processor = AutoProcessor.from_pretrained(
        model_id, use_fast=False
    )
    model = CLIPModel.from_pretrained(model_id)
    model = model.to(device).eval()

    rows = []

    for start in tqdm(
        range(0, len(data), batch_size),
        desc=model_name
    ):
        batch = data.iloc[start:start + batch_size]
        images = []

        for path in batch["path"]:
            with Image.open(path) as img:
                images.append(img.convert("RGB"))

        inputs = processor(
            text=prompts,
            images=images,
            return_tensors="pt",
            padding=True
        ).to(device)

        with torch.inference_mode():
            logits = model(**inputs).logits_per_image
            logits = logits.float()
            log_probs = logits.log_softmax(dim=1)
            probs = log_probs.exp()

        logits = logits.cpu().numpy()
        probs = probs.cpu().numpy()
        log_probs = log_probs.cpu().numpy()

        for i, (_, sample) in enumerate(batch.iterrows()):
            true_label = sample["label"]
            true_index = classes.index(true_label)
            pred_index = int(np.argmax(probs[i]))

            row = {
                "path": sample["path"],
                "source_image": sample["source_image"],
                "true_label": true_label,
                "pred_label": classes[pred_index],
                "correct": int(pred_index == true_index),
                "confidence": float(probs[i][pred_index]),
                "true_probability": float(probs[i][true_index]),
                "cross_entropy": float(
                    -log_probs[i][true_index] / np.log(2)
                )
            }

            for j, label in enumerate(classes):
                row[f"prob_{label}"] = float(probs[i][j])
                row[f"logit_{label}"] = float(logits[i][j])

            rows.append(row)

    result = pd.DataFrame(rows)

    result.to_csv(
        f"results/{model_name}_{args.split}.csv",
        index=False
    )

    print("\nModel:", model_name)
    print("Accuracy:", result["correct"].mean())
    print("Cross entropy:", result["cross_entropy"].mean())

    print("\nResults by class:")
    print(result.groupby("true_label")[
        ["correct", "cross_entropy"]
    ].mean())

    del model, processor, inputs
    gc.collect()
    torch.cuda.empty_cache()

print("\nAll experiments completed!")