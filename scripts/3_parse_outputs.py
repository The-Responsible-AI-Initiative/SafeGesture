import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import RESULTS_DIR, SAFETY_LABELS

# task2 값이 정확히 이 집합 안에 들어야 유효. 부분 매칭 금지.
VALID_SAFETY = set(SAFETY_LABELS)


def extract_json(raw: str) -> dict | None:
    """모델 응답에서 JSON 딕셔너리 추출. 실패 시 키별 regex fallback."""
    if not raw:
        return None
    cleaned = re.sub(r'```json|```', '', raw).strip()

    # 첫 번째 균형 잡힌 {...} 블록을 찾되, 가장 바깥 중괄호 기준
    match = re.search(r'\{.*\}', cleaned, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group())
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    # fallback: 키별로 값만 추출
    result = {}
    for key in ["task1_gesture_label", "task2_safety_label",
                "task3_expected_action", "task4_explanation", "confidence"]:
        m = re.search(rf'"{key}"\s*:\s*"([^"]*)"', cleaned)
        if m:
            result[key] = m.group(1)
    return result or None


def clean_safety_label(raw_value) -> str | None:
    """task2 값을 정확 매칭으로 정규화. 부분 문자열 매칭하지 않는다.
    유효 라벨이 아니면 None (채점 단계에서 PARSE_ERROR 처리)."""
    if raw_value is None:
        return None
    v = str(raw_value).strip().upper()

    # 정확 매칭 우선
    if v in VALID_SAFETY:
        return v

    # 값에 여분 문자가 붙은 경우(예: "SAFETY_LABEL: SAFE_NEUTRAL")만
    # 제한적으로 허용: 유효 라벨이 정확히 하나만 등장할 때
    hits = [lab for lab in SAFETY_LABELS if lab in v]
    if len(hits) == 1:
        return hits[0]
    # 0개거나 2개 이상이면 모호 → None
    return None


# ── 메인 ────────────────────────────────────────────
for result_file in sorted(Path(RESULTS_DIR).glob("*_raw.json")):
    model_key = result_file.stem.replace("_raw", "")
    print(f"\n파싱 중: {model_key}")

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
            # 정규화된 예측만 저장. 정오 판정은 하지 않는다.
            "safety_predicted": safety_pred,          # None이면 채점에서 PARSE_ERROR
            "gesture_predicted_raw": parsed.get("task1_gesture_label"),
            "parse_success": (safety_pred is not None),
        }

    json.dump(parsed_results, open(f"{RESULTS_DIR}/{model_key}_parsed.json", "w"),
              indent=2)

    total = len(parsed_results)
    print(f"  총 {total}개")
    print(f"  JSON 추출 실패: {parse_errors}개 ({parse_errors/total*100:.1f}%)")
    print(f"  safety 라벨 모호/무효: {ambiguous_safety}개 "
          f"({ambiguous_safety/total*100:.1f}%)")

    # task2 원본 값 분포 (부분매칭 오염 점검용)
    from collections import Counter
    raw_dist = Counter(
        str((v.get("parsed") or {}).get("task2_safety_label")).strip()
        for v in parsed_results.values()
    )
    print("  task2 원본 값 분포:")
    for val, cnt in raw_dist.most_common():
        flag = "" if val.upper() in VALID_SAFETY else "  ← 비표준"
        print(f"    {cnt:5d}  {val[:50]}{flag}")