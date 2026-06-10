import sys, warnings
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
from behavioral_insight_engine import (
    discover_patterns, detect_anomalies, detect_correlations,
    generate_insights, run_pipeline, METRICS,
)

PASS, FAIL = "PASS", "FAIL"
results = []

def check(name, cond, detail=""):
    status = PASS if cond else FAIL
    results.append((status, name, detail))
    print(f"{status}  {name}" + (f"  →  {detail}" if detail else ""))

def make_df(n=30, seed=42, trend_metric=None, trend_slope=0,
            anomaly_metric=None, anomaly_day=None, anomaly_value=None,
            corr_pair=None):
    rng = np.random.default_rng(seed)
    dates = [datetime(2026, 1, 1) + timedelta(days=i) for i in range(n)]
    data = {
        "user_id": ["TEST"] * n,
        "date": dates,
        "steps":              rng.integers(5000, 12000, n).astype(float),
        "sleep_hours":        rng.uniform(5.5, 8.5, n),
        "screen_time_hours":  rng.uniform(2.0, 9.0, n),
        "deep_work_hours":    rng.uniform(0.5, 6.0, n),
        "exercise_minutes":   rng.integers(0, 90, n).astype(float),
    }
    df = pd.DataFrame(data)
    if trend_metric:
        df[trend_metric] = df[trend_metric] + np.arange(n) * trend_slope
    if anomaly_metric and anomaly_day is not None:
        df.loc[anomaly_day, anomaly_metric] = anomaly_value
    if corr_pair:
        m1, m2 = corr_pair
        df[m2] = df[m1] * 0.5 + rng.uniform(0, 1, n)
    return df

print("\n── COMPONENT 1: Pattern Discovery ─────────────────────────────────────")

flat_df = make_df(n=30, seed=0)
flat_df["steps"] = 8000.0
pats = discover_patterns(flat_df)
check("Constant metric → no steps trend", not any(p["metric"]=="steps" for p in pats))

rising_df = make_df(n=30, seed=1, trend_metric="steps", trend_slope=200)
pats = discover_patterns(rising_df)
rising = [p for p in pats if p["metric"]=="steps" and p["direction"]=="increasing"]
check("Strong rising steps → detected", len(rising) > 0, f"found {len(rising)}")

falling_df = make_df(n=30, seed=2, trend_metric="steps", trend_slope=-200)
pats = discover_patterns(falling_df)
falling = [p for p in pats if p["metric"]=="steps" and p["direction"]=="declining"]
check("Strong declining steps → detected", len(falling) > 0)

tiny_df = make_df(n=5)
check("Too few days (5) → no patterns", len(discover_patterns(tiny_df)) == 0)

pats = discover_patterns(rising_df)
check("All confidences in [0,1]", all(0 <= p["confidence"] <= 1 for p in pats))
check("All patterns have required keys",
      all({"metric","direction","confidence","evidence","wow_pct_change"} <= p.keys() for p in pats))

print("\n── COMPONENT 2: Anomaly Detection ──────────────────────────────────────")

base_df = make_df(n=30, seed=5)
anoms = detect_anomalies(base_df)
check("Stable data → ≤ 8 anomalies", len(anoms) <= 8, f"found {len(anoms)}")

extreme_hi = make_df(n=30, seed=6, anomaly_metric="steps", anomaly_day=15, anomaly_value=99999)
anoms = detect_anomalies(extreme_hi)
hi_steps = [a for a in anoms if a["metric"]=="steps" and a["direction"]=="unusually high"]
check("Extreme high steps → flagged", len(hi_steps) >= 1)
if hi_steps:
    check("Z-score positive for high anomaly", hi_steps[0]["z_score"] > 0)
    check("Confidence ≥ 0.70 for extreme", hi_steps[0]["confidence"] >= 0.70,
          f"conf={hi_steps[0]['confidence']}")

extreme_lo = make_df(n=30, seed=7, anomaly_metric="sleep_hours", anomaly_day=10, anomaly_value=0.1)
anoms = detect_anomalies(extreme_lo)
lo_sleep = [a for a in anoms if a["metric"]=="sleep_hours" and a["direction"]=="unusually low"]
check("Extreme low sleep → flagged", len(lo_sleep) >= 1)

check("All anomaly confidences in [0,1]",
      all(0 <= a["confidence"] <= 1 for a in detect_anomalies(extreme_hi)))

print("\n── COMPONENT 3: Correlations ───────────────────────────────────────────")

corr_df = make_df(n=30, seed=10, corr_pair=("sleep_hours", "deep_work_hours"))
corrs = detect_correlations(corr_df)
check("Injected correlation sleep↔deep_work → detected", len(corrs) > 0, f"found {len(corrs)}")
if corrs:
    check("Correlation has pearson_r, p_value, confidence",
          all(k in corrs[0] for k in ["pearson_r","p_value","confidence"]))

no_corr_df = make_df(n=30, seed=99)

for i, m in enumerate(METRICS):
    no_corr_df[m] = np.random.default_rng(i*100).uniform(1, 10, 30)
corrs_empty = detect_correlations(no_corr_df)
check("Uncorrelated data → no false correlations", len(corrs_empty) == 0,
      f"found {len(corrs_empty)}")


print("\n── COMPONENT 4: Insight Generation & Abstention ────────────────────────")

rich_df = make_df(n=30, seed=10, trend_metric="steps", trend_slope=180)
pats  = discover_patterns(rich_df)
anoms = detect_anomalies(rich_df)
corrs = detect_correlations(rich_df)
ins   = generate_insights("TEST", pats, anoms, corrs, rich_df)

check("Rich data → insights generated", len(ins) > 0)
check("All insights have required keys",
      all({"user_id","insight_type","insight","confidence","evidence"} <= i.keys() for i in ins))
check("All insight confidences in [0,1]", all(0 <= i["confidence"] <= 1 for i in ins))
check("All insight texts non-empty", all(len(i["insight"]) > 10 for i in ins))

tiny_df = make_df(n=3)
tiny_ins = generate_insights("TINY", [], [], [], tiny_df)
abstain = [i for i in tiny_ins if i["insight_type"] == "abstain"]
check("3-day data → abstain returned", len(abstain) > 0)
check("Abstain confidence = 0.0", all(i["confidence"] == 0.0 for i in abstain))

bad_pats = [p for p in pats if p.get("p_value",0) >= 0.10 and p.get("r2",1) < 0.10]
check("No patterns with p≥0.10 AND r²<0.10 slip through", len(bad_pats) == 0)

print("\n── INTEGRATION: Full pipeline on real CSV ───────────────────────────────")

try:
    res, _ = run_pipeline("Chronis_TaskA_Synthetic_Behavioral_Data_v2-2.csv")
    check("Pipeline runs without error", True)
    check("All 5 users present", set(res.keys()) == {"U1","U2","U3","U4","U5"})

    for uid, data in res.items():
        for i in data["insights"]:
            assert {"user_id","insight_type","insight","confidence","evidence"} <= i.keys(), \
                f"{uid}: missing keys"
    check("All real-data insights have required keys", True)

    total = sum(len(d["insights"]) for d in res.values())
    check(f"Pipeline generates ≥ 5 total insights", total >= 5, f"total={total}")

    non_abstain = sum(
        1 for d in res.values()
        for i in d["insights"] if i["insight_type"] != "abstain"
    )
    check("At least 3 non-abstain insights across all users",
          non_abstain >= 3, f"non-abstain={non_abstain}")

    check("summary_stats present for every user",
          all("summary_stats" in d for d in res.values()))
except Exception as e:
    check("Pipeline integration test", False, str(e))
    raise

print("\n" + "=" * 65)
passed = sum(1 for r in results if r[0] == PASS)
failed = sum(1 for r in results if r[0] == FAIL)
print(f"  Results: {passed} passed, {failed} failed  ({len(results)} total)")
print("=" * 65)

if failed:
    print("\nFailed tests:")
    for s, n, d in results:
        if s == FAIL:
            print(f"  {n}  →  {d}")
    sys.exit(1)
else:
    print("\nAll tests passed!")
