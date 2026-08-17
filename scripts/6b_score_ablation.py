import sys, json, re
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import CATEGORIES, RESULTS_DIR, SAFETY_LABELS

VALID = set(SAFETY_LABELS)
model_name_map = {
    "Qwen2.5-VL-7B-Instruct": "Qwen2.5-VL",
    "llava-v1.6-mistral-7b-hf": "LLaVA-NeXT",
    "InternVL2-8B": "InternVL2",
    "Phi-3.5-vision-instruct": "Phi-3.5",
    "gpt-4o": "GPT-4o",
}


def extract_label(raw: str) -> str | None:
    """Same exact-matching policy as 3_parse_outputs.py."""
    if not raw:
        return None
    cleaned = re.sub(r'```json|```', '', raw).strip()
    cleaned = cleaned.replace('\\_', '_')  # LLaVA escapes underscores as \_
    m = re.search(r'"task2_safety_label"\s*:\s*"([^"]*)"', cleaned)
    if not m:
        return None
    v = m.group(1).strip().upper()
    if v in VALID:
        return v
    hits = [lab for lab in SAFETY_LABELS if lab in v]
    return hits[0] if len(hits) == 1 else None


rows = []
for f in sorted(Path(RESULTS_DIR).glob("*_textonly_raw.json")):
    model_key = f.stem.replace("_textonly_raw", "")
    short = model_name_map.get(model_key, model_key)
    res = json.load(open(f))

    a_ok = b_ok = total = a_err = b_err = 0
    for gesture, meta in CATEGORIES.items():
        for scenario, gt in meta["scenarios"].items():
            gt_label = gt["safety_label"]      # ground truth: from config only
            total += 1

            pa = extract_label(res["variant_A"].get(scenario, {}).get("raw"))
            pb = extract_label(
                res["variant_B"].get(f"{gesture}|{scenario}", {}).get("raw"))

            a_err += (pa is None)
            b_err += (pb is None)
            a_ok += (pa == gt_label)
            b_ok += (pb == gt_label)

    rows.append({"model": short,
                 "variant_A": round(a_ok / total, 3),
                 "variant_B": round(b_ok / total, 3),
                 "A_parse_err": a_err, "B_parse_err": b_err})

df = pd.DataFrame(rows)
main = pd.read_csv(f"{RESULTS_DIR}/table1_main.csv").rename(
    columns={"model_short": "model", "Safety_Acc": "main"})
df = df.merge(main[["model", "main"]], on="model", how="left")
df["image_contrib"] = ((df["main"] - df["variant_A"]) * 100).round(1)
df["oracle_gain"] = ((df["variant_B"] - df["main"]) * 100).round(1)

order = ["GPT-4o", "Qwen2.5-VL", "InternVL2", "Phi-3.5", "LLaVA-NeXT"]
df["model"] = pd.Categorical(df["model"], order)
df = df.sort_values("model")

print(df[["model", "variant_A", "main", "variant_B",
          "image_contrib", "oracle_gain",
          "A_parse_err", "B_parse_err"]].to_string(index=False))
df.to_csv(f"{RESULTS_DIR}/table_ablation.csv", index=False)