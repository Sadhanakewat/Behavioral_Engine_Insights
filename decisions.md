# decisions.md — Chronis Behavioral Insight Engine

## Overview

This document explains every design choice, assumption, and known failure mode
for the Task A Behavioral Insight Engine.

---

## Methodology

### Component 1 — Pattern Discovery (Multi-method)

Two independent methods must agree before a trend is reported:

**Method A: OLS Linear Regression**
- Fits a line to the full 30-day window per metric.
- Gated by: `p < 0.10` (significance) AND `R² ≥ 0.10` (explanatory power).
- Gives slope, explained variance, and p-value for the evidence string.

**Method B: Kendall Tau + Week-over-Week (WoW)**
- Kendall τ is a non-parametric monotonic trend test — robust to outliers
  and does not assume linearity.
- WoW compares Week-1 average to last-7-day average; flags if |change| ≥ 20%.
- A trend is confirmed if Kendall τ p < 0.10 AND WoW ≥ 20%.

**Why two methods?**
Using only OLS misses monotonic trends that aren't perfectly linear.
Using only WoW misses gradual shifts. Requiring agreement reduces false positives.

**Confidence formula:**
`conf = min(0.97, max(0.55 + R²×0.40 − p×0.30, 0.55 + |τ|×0.35 − τ_p×0.20))`

---

### Component 2 — Anomaly Detection (Dual-fence)

Two complementary detection methods:

**Method A: Z-score** — `|z| ≥ 1.75` (relaxed from standard 2.0 for 30-day windows)
- Per-user, per-metric: anomaly is relative to *that user's own baseline*, not a
  population norm. This avoids penalising users who are naturally high or low on a metric.

**Method B: IQR Fence** — `value < Q1 − 1.5×IQR` or `value > Q3 + 1.5×IQR`
- The standard Tukey fence. Distribution-free and robust to skewed metrics
  (e.g. exercise_minutes, which can have many low values).

A day is flagged if **either** method catches it.
Confidence is boosted when **both** methods agree (base 0.70 vs 0.60).

**Why z=1.75 and not 2.0?**
With only 30 data points, the maximum possible z-score is bounded by ~√(n−1) ≈ 5.4,
and typical max z in random 30-point samples is ~1.9–2.1. Using 2.0 as a hard threshold
would miss real deviations in this dataset. 1.75 covers the practical top ~8% of each
user's distribution without excessive false positives.

---

### Component 3 — Correlation Insights

Four behaviorally meaningful metric pairs are tested:
- Sleep ↔ Deep Work (sleep → cognitive performance)
- Exercise ↔ Sleep (physical activity → sleep quality)
- Screen Time ↔ Sleep (blue light / bedtime habits)
- Steps ↔ Exercise (general activity coherence)

Gates: `|r| ≥ 0.30` AND `p < 0.10` (Pearson, two-tailed).

Only these four pairs are tested (not all 10 possible pairs) to avoid
multiple-testing inflation and to keep insights actionable.

---

### Component 4 — Evidence Sufficiency (Abstention)

The engine abstains in two scenarios:

1. **Hard abstain**: fewer than 7 days of data — statistics are unreliable.
2. **Soft abstain**: all three components (patterns, anomalies, correlations)
   return empty — the engine explicitly reports nothing rather than fabricating
   a low-confidence claim.

Abstain records carry `confidence = 0.0` so downstream consumers can filter them.

---

## Assumptions

| Assumption | Rationale |
|---|---|
| Behavioral norms are user-relative | A person sleeping 5 hrs is only anomalous vs their own baseline, not a population norm |
| Linear trends are sufficient for 30-day windows | Non-linear models (polynomial, ARIMA) are not justified with 30 data points |
| The four correlation pairs are domain-informed | Testing all pairs would inflate false-positive rate; these four have behavioral literature support |
| Data is already daily-aggregated | No intra-day or hourly patterns are expected |
| Missing values are absent | The supplied CSV has no nulls; production would require imputation policy |

---

## Known Failure Modes

### 1. Weekly Seasonality Not Modeled
If a user consistently has low steps on weekends, every Saturday may be flagged
as an anomaly. The engine has no day-of-week covariate.

**Fix**: group z-scores by weekday, or add a `day_of_week` dummy to the OLS model.

### 2. Step Changes vs. Gradual Trends
A sudden behavioral shift (e.g., starts exercising after day 20) looks like a trend
but has a very different implication. OLS will detect it but cannot distinguish the
mechanism.

**Fix**: add PELT or BOCPD change-point detection (ruptures library).

### 3. Anomaly Clustering
If 3 consecutive days all show low deep_work, they are reported as 3 separate anomalies.
This may overwhelm the user.

**Fix**: merge consecutive same-metric anomalies into a single "streak" event.

### 4. Confidence Score Calibration
Confidence values are heuristic (not calibrated on labeled ground truth).
They should be interpreted as relative rankings, not as true probabilities.

**Fix**: collect human-labeled anomaly data and calibrate via Platt scaling or isotonic regression.

### 5. Short-Window Trend Reliability
With only 30 days, R² ≥ 0.10 is a low bar. A genuine signal is present, but the
effect may not persist. Longer observation windows would improve reliability.

### 6. IQR Fence on Skewed Distributions
For exercise_minutes where many days cluster near 0, the IQR fence may have
`Q1 ≈ 0` and flag moderate-but-reasonable values. Log-transform before anomaly
detection would help for skewed metrics.

---

## CLI Reference

```bash
# Run on default dataset
python behavioral_insight_engine.py

# Custom file
python behavioral_insight_engine.py path/to/data.csv

# Single user + save JSON
python behavioral_insight_engine.py data.csv --user U3 --output u3.json

# Full run with insight charts
python behavioral_insight_engine.py data.csv --plot --plot-dir charts/

# Run tests
python test_engine.py
```
