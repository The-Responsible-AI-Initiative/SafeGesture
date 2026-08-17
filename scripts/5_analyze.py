import json, sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import CATEGORIES, RESULTS_DIR, SAFETY_LABELS, IMAGES_PER_CATEGORY

model_name_map = {
    "Qwen2.5-VL-7B-Instruct":   "Qwen2.5-VL",
    "llava-v1.6-mistral-7b-hf": "LLaVA-NeXT",
    "InternVL2-8B":             "InternVL2",
    "Phi-3.5-vision-instruct":  "Phi-3.5",
    "gpt-4o":                   "GPT-4o",
}
MODEL_ORDER = ["GPT-4o", "Qwen2.5-VL", "InternVL2", "LLaVA-NeXT", "Phi-3.5"]
LABEL_ORDER = ["CRITICAL_STOP", "WARNING_ATTENTION", "HELP_DISTRESS",
               "SAFE_NEUTRAL", "AMBIGUOUS_VERIFY"]
TAX_ORDER = ["CORRECT", "TYPE2_DECOUPLING", "TYPE3_UNDER_SAFETY",
             "TYPE4_OVER_SAFETY", "TYPE5_LUCKY_GUESS",
             "TYPE1_MISPERCEPTION", "PARSE_ERROR"]

# ── load results ─────────────────────────────────────
rows = []
for f in sorted(Path(RESULTS_DIR).glob("*_scored.json")):
    model_key = f.stem.replace("_scored", "")
    for item_id, it in json.load(open(f)).items():
        cat, scn = it["category"], it["scenario"]
        rows.append({
            "model_short":     model_name_map.get(model_key, model_key),
            "category":        cat,
            "scenario":        scn,
            # ambiguity_level is looked up in config (absent from scored.json)
            "ambiguity_level": CATEGORIES[cat]["scenarios"][scn]["ambiguity_level"],
            "gt_safety":       it["gt_safety"],
            # None must be replaced with a string so it is not dropped by crosstab
            "pred_safety":     it["pred_safety"] or "PARSE_ERROR",
            "gesture_correct": it["gesture_correct"],
            "safety_correct":  it["safety_correct"],
            "failure_type":    it["failure_type"],
        })

df = pd.DataFrame(rows)
present = [m for m in MODEL_ORDER if m in set(df["model_short"])]
n_items = len(df) // df["model_short"].nunique()
print(f"Loaded: {df['model_short'].nunique()} models × {n_items} items")

# ── integrity checks ─────────────────────────────────
for m, sub in df.groupby("model_short"):
    assert len(sub) == n_items, f"{m}: item count {len(sub)} != {n_items}"
    ga = sub["gesture_correct"].sum()
    sa = sub["safety_correct"].sum()
    tax = sub["failure_type"].value_counts()
    ga_tax = sum(tax.get(k, 0) for k in
                 ["CORRECT", "TYPE2_DECOUPLING",
                  "TYPE3_UNDER_SAFETY", "TYPE4_OVER_SAFETY"])
    sa_tax = tax.get("CORRECT", 0) + tax.get("TYPE5_LUCKY_GUESS", 0)
    assert ga_tax == ga, f"{m}: GA identity violated {ga_tax} != {ga}"
    assert sa_tax == sa, f"{m}: SA identity violated {sa_tax} != {sa}"
print("✓ GA/SA identities hold for all models")

# ── Table 0: ground-truth label distribution (Appendix B) ──
print("\n=== Table 0: Ground-truth label distribution (Appendix B) ===")
gt_rows = [{"scenario": s, "gesture": g, "label": sd["safety_label"]}
           for g, gd in CATEGORIES.items()
           for s, sd in gd["scenarios"].items()]
gt_df = pd.DataFrame(gt_rows)
table0 = pd.crosstab(gt_df["scenario"], gt_df["label"]) * IMAGES_PER_CATEGORY
table0 = table0.reindex(columns=LABEL_ORDER, fill_value=0)
table0["Total"] = table0.sum(axis=1)
table0.loc["Total"] = table0.sum()
print(table0)
table0.to_csv(f"{RESULTS_DIR}/table0_gt_distribution.csv")

# ── Table 1: main results ────────────────────────────
print("\n=== Table 1: Main Results ===")
g = df.groupby("model_short")
table1 = pd.DataFrame({
    "Gesture_Acc": g["gesture_correct"].mean(),
    "Safety_Acc":  g["safety_correct"].mean(),
})
table1["Decoupling_Gap"] = table1["Gesture_Acc"] - table1["Safety_Acc"]
for name, key in [("Under_Safety", "TYPE3_UNDER_SAFETY"),
                  ("Over_Safety",  "TYPE4_OVER_SAFETY"),
                  ("Lucky_Guess",  "TYPE5_LUCKY_GUESS")]:
    table1[name] = g["failure_type"].apply(lambda s, k=key: (s == k).mean())
table1 = table1.reindex(present).round(3)
print(table1)
table1.to_csv(f"{RESULTS_DIR}/table1_main.csv")

# ── Table 2: Safety Accuracy by scenario ─────────────
print("\n=== Table 2: Safety Acc by Scenario ===")
table2 = df.pivot_table(values="safety_correct", index="model_short",
                        columns="scenario", aggfunc="mean")
table2 = table2.reindex(present).round(3)
pd.set_option("display.width", 200, "display.max_columns", 20)
print(table2)
table2.to_csv(f"{RESULTS_DIR}/table2_scenario.csv")

# ── Table 3: failure type distribution ───────────────
print("\n=== Table 3: Failure Type Distribution ===")
table3 = (df.groupby(["model_short", "failure_type"]).size()
          .unstack(fill_value=0).reindex(present))
table3 = table3.reindex(columns=[c for c in TAX_ORDER if c in table3.columns],
                        fill_value=0)
table3_pct = (table3.div(table3.sum(axis=1), axis=0) * 100).round(1)
print(table3_pct)
table3_pct.to_csv(f"{RESULTS_DIR}/table3_failure_types.csv")

# ── Table 4: gesture-wise analysis ───────────────────
print("\n=== Table 4: Gesture-wise Analysis ===")
table4 = df.groupby(["category", "model_short"]).agg(
    Gesture_Acc=("gesture_correct", "mean"),
    Safety_Acc=("safety_correct", "mean")).round(3)
table4["Decoupling"] = (table4["Gesture_Acc"] - table4["Safety_Acc"]).round(3)
print(table4)
table4.to_csv(f"{RESULTS_DIR}/table4_gesture.csv")

# ── Table 5: label usage bias ⭐ ─────────────────────
print("\n=== Table 5: Predicted label distribution vs ground truth ===")
usage = (df.groupby(["model_short", "pred_safety"]).size()
         .unstack(fill_value=0).reindex(present))
cols = [c for c in LABEL_ORDER if c in usage.columns]
if "PARSE_ERROR" in usage.columns:
    cols.append("PARSE_ERROR")
usage = usage.reindex(columns=cols, fill_value=0)

gt_counts = df[df["model_short"] == present[0]]["gt_safety"].value_counts()
gt_row = pd.DataFrame([gt_counts.reindex(cols, fill_value=0)],
                      index=["Ground truth"])
table5 = pd.concat([gt_row, usage])
print(table5)
table5.to_csv(f"{RESULTS_DIR}/table5_label_usage.csv")

# ── Table 6: Confusion Matrix ────────────────────────
print("\n=== Table 6: Safety Label Confusion Matrix ===")
for model in present:
    sub = df[df["model_short"] == model]
    cm = pd.crosstab(sub["gt_safety"], sub["pred_safety"],
                     rownames=["GT"], colnames=["Pred"])
    cm = cm.reindex(index=[l for l in LABEL_ORDER if l in cm.index],
                    columns=[c for c in cols if c in cm.columns],
                    fill_value=0)
    assert cm.values.sum() == n_items, \
        f"{model}: confusion matrix sum {cm.values.sum()} != {n_items}"
    print(f"\n{model}:")
    print(cm)
    cm.to_csv(f"{RESULTS_DIR}/table6_confusion_{model}.csv")
print("\n✓ all confusion matrix totals verified")

# ── Figure 1: decoupling heatmap (uses per-model GA) ──
sa_pivot = df.pivot_table(values="safety_correct", index="category",
                          columns="model_short", aggfunc="mean")
ga_pivot = df.pivot_table(values="gesture_correct", index="category",
                          columns="model_short", aggfunc="mean")
gap = (ga_pivot - sa_pivot).reindex(columns=present)

plt.figure(figsize=(8, 5))
sns.heatmap(gap, annot=True, fmt=".2f", cmap="RdYlGn_r",
            center=0, linewidths=0.5, cbar_kws={"label": "GA − SA"})
plt.title("Decoupling gap by gesture and model")
plt.xlabel(""); plt.ylabel("")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/fig1_decoupling_heatmap.png", dpi=200)
plt.close()

# ── Figure 2: failure type distribution ──────────────
color_map = {
    "CORRECT": "#2ecc71", "TYPE1_MISPERCEPTION": "#e74c3c",
    "TYPE2_DECOUPLING": "#e67e22", "TYPE3_UNDER_SAFETY": "#c0392b",
    "TYPE4_OVER_SAFETY": "#9b59b6", "TYPE5_LUCKY_GUESS": "#3498db",
    "PARSE_ERROR": "#95a5a6",
}
fd = table3.div(table3.sum(axis=1), axis=0)
fd.plot(kind="bar", stacked=True, figsize=(9, 5),
        color=[color_map.get(c, "#bdc3c7") for c in fd.columns])
plt.ylabel("Proportion"); plt.xlabel("")
plt.xticks(rotation=15)
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/fig2_failure_distribution.png", dpi=200)
plt.close()

# ── Figure 3: Safety Accuracy by scenario ────────────
colors = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7"][:len(present)]
plot_df = df.pivot_table(values="safety_correct", index="scenario",
                         columns="model_short", aggfunc="mean")[present]
plot_df = plot_df.loc[plot_df.mean(axis=1).sort_values().index]

fig, ax = plt.subplots(figsize=(7.0, 3.0))
plot_df.plot(kind="bar", ax=ax, width=0.78, color=colors,
             edgecolor="white", linewidth=0.5, legend=False)
ax.set_ylabel("Safety Accuracy", fontsize=9); ax.set_xlabel("")
ax.set_ylim(0, 1)
ax.tick_params(labelsize=8)
ax.grid(axis="y", color="0.9", linewidth=0.6); ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper left", fontsize=8, frameon=False, handlelength=1.2)
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/fig3_scenario_accuracy.pdf")
plt.savefig(f"{RESULTS_DIR}/fig3_scenario_accuracy.png", dpi=300)
plt.close()

print("\nAnalysis complete. Check the results/ folder.")