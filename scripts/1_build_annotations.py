import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import CATEGORIES, DATA_DIR, ANNOTATIONS_PATH, IMAGES_PER_CATEGORY

SEED = 42                      # 재현성: 논문 부록에 명시할 것
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
SELECTION_PATH = Path(ANNOTATIONS_PATH).parent / "selected_images.json"

random.seed(SEED)

# ── 1단계: 이미지 선정 (한 번 확정되면 불변) ─────────
# selected_images.json이 존재하면 그것을 그대로 사용한다.
# 새로 뽑는 것은 이 파일이 없을 때뿐이며, 그 경우에도 SEED로 결정론적이다.
if SELECTION_PATH.exists():
    selection = json.load(open(SELECTION_PATH))
    print(f"[고정] 기존 선정본 사용: {SELECTION_PATH}")
else:
    selection = {}
    for category in CATEGORIES:
        folder = Path(DATA_DIR) / category
        if not folder.exists():
            raise FileNotFoundError(f"{folder} 없음 — 데이터 확인 필요")

        images = sorted(p.name for p in folder.iterdir()
                        if p.suffix.lower() in IMAGE_EXTS)
        if len(images) < IMAGES_PER_CATEGORY:
            raise ValueError(
                f"{category}: {len(images)}장 < {IMAGES_PER_CATEGORY}장 필요")

        selection[category] = sorted(
            random.sample(images, IMAGES_PER_CATEGORY))
    json.dump(selection, open(SELECTION_PATH, "w"), indent=2)
    print(f"[신규] 선정본 저장: {SELECTION_PATH} (seed={SEED})")

# ── 2단계: annotations 생성 ──────────────────────────
# 정답(safety_label 등)은 넣지 않는다. config가 유일한 정답 소스이며,
# 4_score.py가 (category, scenario)로 config를 조회한다.
annotations = {}
for category, meta in sorted(CATEGORIES.items()):
    for img_name in selection[category]:
        img_path = Path(DATA_DIR) / category / img_name
        if not img_path.exists():
            raise FileNotFoundError(
                f"선정본에 있는 이미지가 없음: {img_path} — "
                f"데이터가 바뀌었다면 selected_images.json을 재검토하세요")

        for scenario in sorted(meta["scenarios"]):
            # 결정론적 id: 순회 순서와 무관
            item_id = f"{category}_{Path(img_name).stem}_{scenario}"
            annotations[item_id] = {
                "item_id":    item_id,
                "image_path": str(img_path),
                "category":   category,
                "scenario":   scenario,
            }

json.dump(annotations, open(ANNOTATIONS_PATH, "w"), indent=2)

# ── 검증 ─────────────────────────────────────────────
n_cat = len(CATEGORIES)
n_scn = len(next(iter(CATEGORIES.values()))["scenarios"])
expected = n_cat * IMAGES_PER_CATEGORY * n_scn
assert len(annotations) == expected, \
    f"항목 수 {len(annotations)} != 기대값 {expected}"

# 모든 카테고리의 시나리오 수가 동일한지
for c, m in CATEGORIES.items():
    assert len(m["scenarios"]) == n_scn, f"{c}: 시나리오 {len(m['scenarios'])}개"

print(f"\n완료: {len(annotations)}개 items "
      f"({n_cat} gestures × {IMAGES_PER_CATEGORY} images × {n_scn} scenarios)")