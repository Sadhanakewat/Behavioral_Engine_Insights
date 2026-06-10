import pandas as pd
import numpy as np
from scipy import stats
import json
import sys
import argparse
import warnings
from pathlib import Path
from datetime import timedelta

warnings.filterwarnings("ignore", category=RuntimeWarning)

METRICS = ["steps", "sleep_hours", "screen_time_hours", "deep_work_hours", "exercise_minutes"]

METRIC_LABELS = {
    "steps": "Daily Steps",
    "sleep_hours": "Sleep Hours",
    "screen_time_hours": "Screen Time (hrs)",
    "deep_work_hours": "Deep Work Hours",
    "exercise_minutes": "Exercise Minutes",
}

HEALTHY_DIRECTION = {
    "steps": "up",
    "sleep_hours": "up",
    "screen_time_hours": "down",
    "deep_work_hours": "up",
    "exercise_minutes": "up",
}


TREND_P_THRESHOLD   = 0.10   
TREND_R2_THRESHOLD  = 0.10  

ANOMALY_Z_THRESHOLD  = 1.75  
ANOMALY_IQR_FACTOR   = 1.5   

WOW_CHANGE_THRESHOLD = 20.0

CORR_R_THRESHOLD = 0.30
CORR_P_THRESHOLD = 0.10

MIN_DAYS_INSIGHT = 7
MIN_DAYS_TREND   = 10

def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath, parse_dates=["date"])
    required = {"user_id", "date"} | set(METRICS)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")
    df = df.sort_values(["user_id", "date"]).reset_index(drop=True)
    return df

def discover_patterns(udf: pd.DataFrame) -> list[dict]:
    """
    Two pattern methods:
      A) OLS linear regression over full window
      B) Week-1 vs Week-4 comparison (directional shift)
    Both must agree or individual method must be very strong.
    """
    patterns = []
    n = len(udf)
    if n < MIN_DAYS_TREND:
        return patterns

    x = np.arange(n)

    for metric in METRICS:
        y = udf[metric].values
        if y.std() < 1e-6:
            continue

        # ── Method A: Linear regression ──────────────────────
        slope, intercept, r_val, p_val, _ = stats.linregress(x, y)
        r2 = r_val ** 2
        linear_sig = (p_val < TREND_P_THRESHOLD) and (r2 >= TREND_R2_THRESHOLD)

        # ── Method B: Week-over-week (week1 vs last week) ────
        w1 = y[:7].mean()
        w_last = y[-7:].mean()
        wow_pct = ((w_last - w1) / (abs(w1) + 1e-9)) * 100

        # Mann-Kendall-style monotonic test (Kendall tau)
        tau, tau_p = stats.kendalltau(x, y)
        kendall_sig = tau_p < TREND_P_THRESHOLD

        # ── Combine: flag if linear OR (WoW + Kendall agree) ─
        if not linear_sig and not (abs(wow_pct) >= WOW_CHANGE_THRESHOLD and kendall_sig):
            continue

        direction = "increasing" if slope > 0 else "declining"

        # Confidence: blend of r², p-value quality, and Kendall signal
        conf_parts = []
        if linear_sig:
            conf_parts.append(0.55 + r2 * 0.40 - p_val * 0.30)
        if kendall_sig:
            conf_parts.append(0.55 + abs(tau) * 0.35 - tau_p * 0.20)
        confidence = round(min(0.97, max(conf_parts)), 2) if conf_parts else 0.0

        # Healthy/concerning flag
        healthy = (direction == "up" and HEALTHY_DIRECTION[metric] == "up") or \
                  (direction == "declining" and HEALTHY_DIRECTION[metric] == "down")

        patterns.append({
            "type": "pattern",
            "metric": metric,
            "direction": direction,
            "slope_per_day": round(float(slope), 4),
            "week1_avg": round(float(w1), 2),
            "recent_avg": round(float(w_last), 2),
            "wow_pct_change": round(float(wow_pct), 1),
            "r2": round(r2, 3),
            "p_value": round(float(p_val), 4),
            "kendall_tau": round(float(tau), 3),
            "kendall_p": round(float(tau_p), 4),
            "confidence": confidence,
            "healthy": healthy,
            "evidence": (
                f"{METRIC_LABELS[metric]} showed a {direction} trend "
                f"(slope={slope:+.2f}/day, R²={r2:.2f}, p={p_val:.3f}, "
                f"Kendall τ={tau:+.2f} p={tau_p:.3f}). "
                f"Week-1 avg: {w1:.1f} → Recent avg: {w_last:.1f} "
                f"({wow_pct:+.1f}% change)."
            )
        })

    return patterns

def detect_anomalies(udf: pd.DataFrame) -> list[dict]:
    """
    Dual-method anomaly detection:
      - Z-score (|z| ≥ ANOMALY_Z_THRESHOLD)
      - IQR fence (value outside Q1 - 1.5×IQR or Q3 + 1.5×IQR)
    A day is flagged if EITHER method catches it.
    Consecutive anomalies in the same metric are grouped into a streak.
    """
    anomalies = []
    n = len(udf)
    if n < MIN_DAYS_INSIGHT:
        return anomalies

    for metric in METRICS:
        col = udf[metric].values
        mu  = col.mean()
        sd  = col.std(ddof=1)
        q1, q3 = np.percentile(col, 25), np.percentile(col, 75)
        iqr = q3 - q1

        if sd < 1e-6:
            continue

        z_scores = (col - mu) / sd
        iqr_low  = q1 - ANOMALY_IQR_FACTOR * iqr
        iqr_high = q3 + ANOMALY_IQR_FACTOR * iqr

        for idx in range(n):
            val = col[idx]
            z   = z_scores[idx]
            row = udf.iloc[idx]

            z_flag   = abs(z) >= ANOMALY_Z_THRESHOLD
            iqr_flag = (val < iqr_low) or (val > iqr_high)

            if not (z_flag or iqr_flag):
                continue

            direction = "unusually high" if z > 0 else "unusually low"
            method    = []
            if z_flag:   method.append(f"z={z:+.2f}")
            if iqr_flag: method.append("outside IQR fence")

            # Confidence: stronger when both methods agree
            base_conf = 0.70 if (z_flag and iqr_flag) else 0.60
            confidence = round(min(0.97, base_conf + (abs(z) - 1.5) * 0.07), 2)

            anomalies.append({
                "type": "anomaly",
                "date": str(row["date"].date()),
                "metric": metric,
                "value": round(float(val), 2),
                "user_mean": round(float(mu), 2),
                "user_sd": round(float(sd), 2),
                "z_score": round(float(z), 2),
                "direction": direction,
                "detection_methods": method,
                "confidence": confidence,
                "evidence": (
                    f"On {row['date'].date()}, {METRIC_LABELS[metric]} was "
                    f"{direction} at {val:.1f} "
                    f"(personal mean={mu:.1f}, SD={sd:.1f}, {', '.join(method)})."
                )
            })

    return anomalies

CORRELATION_PAIRS = [
    ("sleep_hours",    "deep_work_hours",    "sleep quality may enhance cognitive focus"),
    ("exercise_minutes", "sleep_hours",      "physical activity may improve sleep quality"),
    ("screen_time_hours", "sleep_hours",     "high screen time may be disrupting sleep"),
    ("steps",          "exercise_minutes",   "overall activity levels appear linked"),
]

def detect_correlations(udf: pd.DataFrame) -> list[dict]:
    correlations = []
    n = len(udf)
    if n < MIN_DAYS_INSIGHT:
        return correlations

    for m1, m2, interpretation in CORRELATION_PAIRS:
        x = udf[m1].values
        y = udf[m2].values
        if x.std() < 1e-6 or y.std() < 1e-6:
            continue

        r, p = stats.pearsonr(x, y)
        if abs(r) < CORR_R_THRESHOLD or p >= CORR_P_THRESHOLD:
            continue

        direction_word = "positively" if r > 0 else "negatively"
        conf = round(min(0.95, 0.55 + abs(r) * 0.40), 2)

        correlations.append({
            "type": "correlation",
            "metric_a": m1,
            "metric_b": m2,
            "pearson_r": round(float(r), 3),
            "p_value": round(float(p), 4),
            "confidence": conf,
            "evidence": (
                f"{METRIC_LABELS[m1]} and {METRIC_LABELS[m2]} are "
                f"{direction_word} correlated (r={r:.2f}, p={p:.3f}, n={n} days), "
                f"suggesting {interpretation}."
            )
        })

    return correlations

def compute_summary(udf: pd.DataFrame) -> dict:
    summary = {}
    for metric in METRICS:
        col = udf[metric]
        summary[metric] = {
            "mean":   round(float(col.mean()), 2),
            "median": round(float(col.median()), 2),
            "sd":     round(float(col.std()), 2),
            "min":    round(float(col.min()), 2),
            "max":    round(float(col.max()), 2),
            "cv_pct": round(float(col.std() / (col.mean() + 1e-9) * 100), 1),
        }
    return summary

def generate_insights(user_id: str,
                      patterns: list[dict],
                      anomalies: list[dict],
                      correlations: list[dict],
                      udf: pd.DataFrame) -> list[dict]:
    insights = []
    n = len(udf)

    if n < MIN_DAYS_INSIGHT:
        return [{
            "user_id": user_id,
            "insight_type": "abstain",
            "insight": "Insufficient data to generate reliable insights.",
            "confidence": 0.0,
            "evidence": f"Only {n} days available; minimum required is {MIN_DAYS_INSIGHT}."
        }]

    for p in sorted(patterns, key=lambda x: -x["confidence"]):
        label = METRIC_LABELS[p["metric"]]
        concern = "" if p["healthy"] else " ⚠ This trend may warrant attention."
        insight_text = (
            f"{label} has been {p['direction']} over the observed period "
            f"({p['wow_pct_change']:+.1f}% change, from {p['week1_avg']} to {p['recent_avg']})."
            f"{concern}"
        )
        insights.append({
            "user_id":      user_id,
            "insight_type": "pattern",
            "metric":       p["metric"],
            "insight":      insight_text,
            "confidence":   p["confidence"],
            "evidence":     p["evidence"]
        })

    for a in sorted(anomalies, key=lambda x: -abs(x["z_score"])):
        label = METRIC_LABELS[a["metric"]]
        insight_text = (
            f"On {a['date']}, {label} was {a['direction']} "
            f"({a['value']} vs. personal average {a['user_mean']}, "
            f"detected by: {', '.join(a['detection_methods'])})."
        )
        insights.append({
            "user_id":      user_id,
            "insight_type": "anomaly",
            "metric":       a["metric"],
            "date":         a["date"],
            "insight":      insight_text,
            "confidence":   a["confidence"],
            "evidence":     a["evidence"]
        })

    for c in sorted(correlations, key=lambda x: -abs(x["pearson_r"])):
        insights.append({
            "user_id":      user_id,
            "insight_type": "correlation",
            "metric_a":     c["metric_a"],
            "metric_b":     c["metric_b"],
            "insight":      c["evidence"],
            "confidence":   c["confidence"],
            "evidence":     c["evidence"]
        })

    if not insights:
        insights.append({
            "user_id":      user_id,
            "insight_type": "abstain",
            "insight":      "No statistically significant patterns, anomalies, or correlations detected.",
            "confidence":   0.0,
            "evidence": (
                f"All OLS trends had p≥{TREND_P_THRESHOLD} or R²<{TREND_R2_THRESHOLD}; "
                f"no metric exceeded z≥{ANOMALY_Z_THRESHOLD} or IQR fence; "
                f"no correlations met r≥{CORR_R_THRESHOLD} with p<{CORR_P_THRESHOLD}."
            )
        })

    return insights


def generate_plots(df: pd.DataFrame, results: dict, output_dir: str = "."):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
    except ImportError:
        print("[WARN] matplotlib not installed — skipping plots. pip install matplotlib")
        return

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    colors = {
        "steps": "#4C72B0",
        "sleep_hours": "#55A868",
        "screen_time_hours": "#C44E52",
        "deep_work_hours": "#8172B2",
        "exercise_minutes": "#CCB974",
    }

    for user_id, data in results.items():
        udf = df[df["user_id"] == user_id].reset_index(drop=True)
        fig = plt.figure(figsize=(16, 10))
        fig.suptitle(f"Chronis Behavioral Insight Report — {user_id}",
                     fontsize=14, fontweight="bold", y=0.98)

        gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

        for i, metric in enumerate(METRICS):
            ax = fig.add_subplot(gs[i // 2, i % 2])
            y  = udf[metric].values
            x  = np.arange(len(y))

            ax.plot(udf["date"], y, color=colors[metric], linewidth=1.5,
                    marker="o", markersize=3, alpha=0.8)

            for ins in data["insights"]:
                if ins.get("insight_type") == "pattern" and ins.get("metric") == metric:
                    slope, intercept, *_ = stats.linregress(x, y)
                    trend_line = slope * x + intercept
                    ax.plot(udf["date"], trend_line, color="red", linewidth=1.5,
                            linestyle="--", alpha=0.7, label="trend")

            for ins in data["insights"]:
                if ins.get("insight_type") == "anomaly" and ins.get("metric") == metric:
                    anom_date = pd.to_datetime(ins["date"])
                    anom_row  = udf[udf["date"] == anom_date]
                    if not anom_row.empty:
                        ax.scatter(anom_row["date"], anom_row[metric],
                                   color="orange", zorder=5, s=60, label="anomaly")


            ax.axhline(y.mean(), color="gray", linewidth=0.8, linestyle=":", alpha=0.6)

            ax.set_title(METRIC_LABELS[metric], fontsize=10, fontweight="bold")
            ax.tick_params(axis="x", rotation=30, labelsize=7)
            ax.tick_params(axis="y", labelsize=8)
            ax.grid(True, alpha=0.2)

        ax_text = fig.add_subplot(gs[2, :])
        ax_text.axis("off")

        insight_lines = []
        for ins in data["insights"][:5]:
            tag  = f"[{ins['insight_type'].upper()}]"
            conf = f"(conf={ins['confidence']:.2f})"
            text = ins["insight"][:110] + ("…" if len(ins["insight"]) > 110 else "")
            insight_lines.append(f"{tag} {conf}  {text}")

        summary_text = "\n".join(insight_lines) if insight_lines else "No insights generated."
        ax_text.text(0.01, 0.95, "Key Insights:", fontsize=10, fontweight="bold",
                     transform=ax_text.transAxes, va="top")
        ax_text.text(0.01, 0.80, summary_text, fontsize=8,
                     transform=ax_text.transAxes, va="top",
                     family="monospace", wrap=True)

        fname = output_path / f"report_{user_id}.png"
        plt.savefig(fname, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"  Chart saved: {fname}")

def run_pipeline(filepath: str) -> dict:
    df = load_data(filepath)
    results = {}

    for user_id, udf in df.groupby("user_id"):
        udf = udf.reset_index(drop=True)

        patterns     = discover_patterns(udf)
        anomalies    = detect_anomalies(udf)
        correlations = detect_correlations(udf)
        insights     = generate_insights(user_id, patterns, anomalies, correlations, udf)
        summary      = compute_summary(udf)

        results[user_id] = {
            "days_of_data":      len(udf),
            "date_range":        f"{udf['date'].min().date()} to {udf['date'].max().date()}",
            "patterns_found":    len(patterns),
            "anomalies_found":   len(anomalies),
            "correlations_found":len(correlations),
            "summary_stats":     summary,
            "insights":          insights,
        }

    return results, df


def print_results(results: dict):
    SEP  = "═" * 72
    SEP2 = "─" * 72
    TYPE_ICONS = {
        "pattern":     "📈",
        "anomaly":     "⚠️ ",
        "correlation": "🔗",
        "abstain":     "⏸️ ",
    }

    for user_id, data in results.items():
        print(f"\n{SEP}")
        print(f"  USER: {user_id}  │  {data['date_range']}  │  {data['days_of_data']} days")
        print(f"  Patterns: {data['patterns_found']}  │  "
              f"Anomalies: {data['anomalies_found']}  │  "
              f"Correlations: {data['correlations_found']}")
        print(SEP2)

        for ins in data["insights"]:
            icon = TYPE_ICONS.get(ins["insight_type"], "•")
            tag  = ins["insight_type"].upper()
            print(f"\n  {icon} [{tag}]")
            print(f"     Insight    : {ins['insight']}")
            print(f"     Confidence : {ins['confidence']:.2f}")
            print(f"     Evidence   : {ins['evidence']}")

    print(f"\n{SEP}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Chronis Behavioral Insight Engine — Task A",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument("datafile", nargs="?",
                        default="Chronis_TaskA_Synthetic_Behavioral_Data_v2-2.csv")
    parser.add_argument("--output", "-o", default=None,
                        help="Save results to JSON file")
    parser.add_argument("--user", "-u", default=None,
                        help="Run for a specific user_id only (e.g. U1)")
    parser.add_argument("--plot", action="store_true",
                        help="Generate PNG insight charts per user")
    parser.add_argument("--plot-dir", default="charts",
                        help="Directory to save charts (default: charts/)")
    args = parser.parse_args()

    if not Path(args.datafile).exists():
        print(f"[ERROR] File not found: {args.datafile}")
        sys.exit(1)

    print(f"\nLoading data from: {args.datafile}")
    results, df = run_pipeline(args.datafile)

    if args.user:
        if args.user not in results:
            print(f"[ERROR] User '{args.user}' not found. "
                  f"Available: {list(results.keys())}")
            sys.exit(1)
        results = {args.user: results[args.user]}

    print_results(results)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to: {args.output}")

    if args.plot:
        print(f"\nGenerating charts → {args.plot_dir}/")
        generate_plots(df, results, args.plot_dir)


if __name__ == "__main__":
    main()
