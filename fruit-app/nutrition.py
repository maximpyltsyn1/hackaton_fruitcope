from __future__ import annotations

from typing import Dict, Mapping, Optional

USDA_SOURCE = {
    "name": "USDA FoodData Central (SR Legacy)",
    "url": "https://fdc.nal.usda.gov/",
}

NUTRITION_PER_100G: Dict[str, Dict[str, object]] = {
    "apple": {
        "fdc_id": 171688,
        "kcal": 52.0,
        "protein_g": 0.26,
        "fat_g": 0.17,
        "carbs_g": 13.81,
    },
    "banana": {
        "fdc_id": 173944,
        "kcal": 89.0,
        "protein_g": 1.09,
        "fat_g": 0.33,
        "carbs_g": 22.84,
    },
    "pear": {
        "fdc_id": 169118,
        "kcal": 57.0,
        "protein_g": 0.36,
        "fat_g": 0.14,
        "carbs_g": 15.23,
    },
    "orange": {
        "fdc_id": 169097,
        "kcal": 47.0,
        "protein_g": 0.94,
        "fat_g": 0.12,
        "carbs_g": 11.75,
    },
}

DEFAULT_FRUIT_WEIGHTS_G: Dict[str, float] = {
    "apple": 182.0,
    "banana": 118.0,
    "pear": 178.0,
    "orange": 131.0,
}

NUTRIENT_KEYS = ("kcal", "protein_g", "fat_g", "carbs_g")


def calculate_scene_kbzhu(
    counts: Mapping[str, int],
    weights_per_fruit_g: Optional[Mapping[str, float]] = None,
) -> Dict[str, object]:
    weights = dict(DEFAULT_FRUIT_WEIGHTS_G)
    if weights_per_fruit_g:
        for k, v in weights_per_fruit_g.items():
            key = str(k).strip().lower()
            if key in NUTRITION_PER_100G:
                weights[key] = max(0.0, float(v))

    items = []
    total = {"portion_g": 0.0, **{n: 0.0 for n in NUTRIENT_KEYS}}
    for cls in ("apple", "banana", "orange", "pear"):
        count = int(counts.get(cls, 0) or 0)
        if count <= 0:
            continue
        ref = NUTRITION_PER_100G[cls]
        grams = weights[cls] * count
        factor = grams / 100.0
        entry = {
            "class": cls,
            "count": count,
            "unit_g": round(weights[cls], 1),
            "portion_g": round(grams, 1),
            "per_100g": {n: float(ref[n]) for n in NUTRIENT_KEYS},
            "kcal": round(float(ref["kcal"]) * factor, 1),
            "protein_g": round(float(ref["protein_g"]) * factor, 2),
            "fat_g": round(float(ref["fat_g"]) * factor, 2),
            "carbs_g": round(float(ref["carbs_g"]) * factor, 2),
        }
        items.append(entry)
        total["portion_g"] += entry["portion_g"]
        for n in NUTRIENT_KEYS:
            total[n] += entry[n]

    return {
        "rows": items,
        "total": {
            "portion_g": round(total["portion_g"], 1),
            "kcal": round(total["kcal"], 1),
            "protein_g": round(total["protein_g"], 2),
            "fat_g": round(total["fat_g"], 2),
            "carbs_g": round(total["carbs_g"], 2),
        },
        "source": USDA_SOURCE,
    }
