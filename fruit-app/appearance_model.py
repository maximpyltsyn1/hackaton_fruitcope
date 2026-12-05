from functools import lru_cache

from PIL import Image

from storage import CLASSES

INPUT_SIZE = (160, 160)


@lru_cache(maxsize=1)
def load_appearance_model(path, modified_at):
    import torch

    return torch.jit.load(str(path), map_location="cpu").eval()


def rate_appearance(model, image, detections):
    import numpy as np
    import torch

    mean = torch.tensor([.485, .456, .406]).view(3, 1, 1)
    std = torch.tensor([.229, .224, .225]).view(3, 1, 1)
    candidates = []
    for obj in detections:
        x1, y1, x2, y2 = obj["box"]
        if min(x2 - x1, y2 - y1) < 10:
            obj["appearance_prediction"] = "unable_to_assess"
            continue
        dx, dy = .06 * (x2 - x1), .06 * (y2 - y1)
        box = (max(0, int(x1 - dx)), max(0, int(y1 - dy)),
               min(image.width, round(x2 + dx)), min(image.height, round(y2 + dy)))
        candidates.append((obj, box))

    with torch.inference_mode():
        for offset in range(0, len(candidates), 24):
            batch = candidates[offset:offset + 24]
            tensors = []
            for _, box in batch:
                crop = image.crop(box).resize(INPUT_SIZE, Image.Resampling.BILINEAR)
                rgb = torch.from_numpy(np.array(crop)).permute(2, 0, 1).float() / 255
                tensors.append((rgb - mean) / std)
            probabilities = model(torch.stack(tensors)).sigmoid()
            for (obj, _), scores in zip(batch, probabilities):
                defective = float(scores[CLASSES.index(obj["class"])])
                obj["appearance_prediction"] = (
                    "visible_damage" if defective >= .75 else
                    "no_visible_defects" if defective < .25 else
                    "unable_to_assess"
                )
