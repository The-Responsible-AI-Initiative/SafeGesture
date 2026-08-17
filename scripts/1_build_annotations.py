import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import CATEGORIES, DATA_DIR, ANNOTATIONS_PATH, IMAGES_PER_CATEGORY

SEED = 42          
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
SELECTION_PATH = Path(ANNOTATIONS_PATH).parent / "selected_images.json"

random.seed(SEED)

# step 1: image selection
if SELECTION_PATH.exists():
    selection = json.load(open(SELECTION_PATH))
    print(f"[fixed] use selected images: {SELECTION_PATH}")
else:
    selection = {}
    for category in CATEGORIES:
        folder = Path(DATA_DIR) / category
        if not folder.exists():
            raise FileNotFoundError(f"{folder} none - data review needed")

        images = sorted(p.name for p in folder.iterdir()
                        if p.suffix.lower() in IMAGE_EXTS)
        if len(images) < IMAGES_PER_CATEGORY:
            raise ValueError(
                f"{category}: {len(images)} < {IMAGES_PER_CATEGORY} needed")

        selection[category] = sorted(
            random.sample(images, IMAGES_PER_CATEGORY))
    json.dump(selection, open(SELECTION_PATH, "w"), indent=2)
    print(f"[new] save seleted: {SELECTION_PATH} (seed={SEED})")

# step 2: annotations 
annotations = {}
for category, meta in sorted(CATEGORIES.items()):
    for img_name in selection[category]:
        img_path = Path(DATA_DIR) / category / img_name
        if not img_path.exists():
            raise FileNotFoundError(
                f"no image in the selected folder: {img_path} — "
                f"review selected_images.json if data changed")

        for scenario in sorted(meta["scenarios"]):
            item_id = f"{category}_{Path(img_name).stem}_{scenario}"
            annotations[item_id] = {
                "item_id":    item_id,
                "image_path": str(img_path),
                "category":   category,
                "scenario":   scenario,
            }

json.dump(annotations, open(ANNOTATIONS_PATH, "w"), indent=2)

# step 3: validation
n_cat = len(CATEGORIES)
n_scn = len(next(iter(CATEGORIES.values()))["scenarios"])
expected = n_cat * IMAGES_PER_CATEGORY * n_scn
assert len(annotations) == expected, \
    f"# {len(annotations)} != expected {expected}"

for c, m in CATEGORIES.items():
    assert len(m["scenarios"]) == n_scn, f"{c}: scenarios {len(m['scenarios'])}"

print(f"\ncompleted: {len(annotations)} items "
      f"({n_cat} gestures × {IMAGES_PER_CATEGORY} images × {n_scn} scenarios)")