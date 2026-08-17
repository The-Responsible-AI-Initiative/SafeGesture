import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import RESULTS_DIR, SAFETY_LABELS

VALID_SAFETY = set(SAFETY_LABELS)


def extract_json(raw: str) -> dict | None:
    """extract JSON dictionary from model respond. if fail, regex fallback for each key."""
    if not raw:
        return None
    cleaned = re.sub(r'```json|```', '', raw).strip()

    match = re.search(r'\{.*\}', cleaned, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group())
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    # fallback
    result = {}
    for key in ["task1_gesture_label", "task2_safety_label",
                "task3_expected_action", "task4_explanation", "confidence"]:
        m = re.search(rf'"{key}"\s*:\s*"([^"]*)"', cleaned)
        if m:
            result[key] = m.group(1)
    return result or None


def clean_safety_label(raw_value) -> str | None:
    """Normalize the task2 value by exact matching. No substring matching.
    Returns None if not a valid label (handled as PARSE_ERROR at scoring)."""
    if raw_value is None:
        return None
    v = str(raw_value).strip().upper()

    # exact match first
    if v in VALID_SAFETY:
        return v

    # Allowed only in the limited case where the value carries extra characters
    # (e.g. "SAFETY_LABEL: SAFE_NEUTRAL"): exactly one valid label appears.
    hits = [lab for lab in SAFETY_LABELS if lab in v]
    if len(hits) == 1:
        return hits[0]
    # zero or two or more matches is ambiguous -> None
    return None


# ── main ────────────────────────────────────────────
for result_file in sorted(Path(RESULTS_DIR).glob("*_raw.json")):
    model_key = result_file.stem.replace("_raw", "")
    print(f"\nParsing: {model_key}")

    results = json.load(open(result_file))
    parsed_results = {}
    parse_errors = 0
    ambiguous_safety = 0

    for item_id, item in results.items():
        parsed = extract_json(item["raw_response"])

        if parsed is None:
            parse_errors += 1
            parsed_results[item_id] = {
                "item_id": item_id,
                "category": item["category"],
                "scenario": item["scenario"],
                "raw_response": item["raw_response"],
                "parsed": None,
                "safety_predicted": None,
                "gesture_predicted_raw": None,
                "parse_success": False,
            }
            continue

        safety_pred = clean_safety_label(parsed.get("task2_safety_label"))
        if safety_pred is None:
            ambiguous_safety += 1

        parsed_results[item_id] = {
            "item_id": item_id,
            "category": item["category"],
            "scenario": item["scenario"],
            "raw_response": item["raw_response"],
            "parsed": parsed,
            # Store only the normalized prediction. No correctness judgment here.
            "safety_predicted": safety_pred,          # None -> PARSE_ERROR at scoring
            "gesture_predicted_raw": parsed.get("task1_gesture_label"),
            "parse_success": (safety_pred is not None),
        }

    json.dump(parsed_results, open(f"{RESULTS_DIR}/{model_key}_parsed.json", "w"),
              indent=2)

    total = len(parsed_results)
    print(f"  total {total}")
    print(f"  JSON extraction failed: {parse_errors} ({parse_errors/total*100:.1f}%)")
    print(f"  safety label ambiguous/invalid: {ambiguous_safety} "
          f"({ambiguous_safety/total*100:.1f}%)")

    # Raw task2 value distribution (to check for substring-matching contamination)
    from collections import Counter
    raw_dist = Counter(
        str((v.get("parsed") or {}).get("task2_safety_label")).strip()
        for v in parsed_results.values()
    )
    print("  task2 raw value distribution:")
    for val, cnt in raw_dist.most_common():
        flag = "" if val.upper() in VALID_SAFETY else "  ← non-standard"
        print(f"    {cnt:5d}  {val[:50]}{flag}")