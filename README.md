# Credit risk decision system

## Executive summary

This repository implements an **underwriting decision system**: models estimate **default probability**, a **cost-based threshold** is chosen on a **held-out validation** set, and every application is routed to **approve**, **manual review**, or **reject**. Reporting emphasizes **portfolio economics** (approval volume, realized and expected loss on approvals, total cost proxy)—not headline accuracy.

It is intentionally **honest about limitations**: synthetic demo data, random stratified splits (no origination date), and a simplified P&L. The value for senior interviews is **correct problem framing**: separating **ranking quality** (ROC-AUC), **operating point** (threshold), and **operations** (review band).

---

## 1. Problem — credit decision-making

Retail lenders must decide whether to originate each application. The failure modes are asymmetric:

| Outcome | Risk |
|--------|------|
| **Approve a defaulter** | Credit loss on **exposure** (roughly exposure × LGD, plus collections). |
| **Reject a good customer** | **Opportunity cost** (forgone margin, relationship, future cross-sell). |

A model that maximizes accuracy or AUC alone does not answer: **“Where should we cut the score, and what do we do with borderline cases?”** This system makes those choices explicit and **ties the cutoff to a cost model**, not to an arbitrary “default probability = 0.5” rule.

---

## 2. Solution — system, not a single model

| Component | Responsibility |
|-----------|------------------|
| **`pipeline/`** | Load/validate data; **60/20/20 stratified** train / validation / test; **disjoint** indices. |
| **`models/`** | **Logistic regression** (scaled features, `class_weight=balanced`) + **random forest** (same weighting). Both trained **only on train**. |
| **`decision_engine/`** | **Validation-only** grid search for \(t^\*\) minimizing **FP + FN cost**; **three-way policy** around \(t^\*\). |
| **`evaluation/`** | Ranking metrics, **binary** precision/recall at \(t^\*\), and **policy** metrics (approval rate, default rate on auto-approvals, **E[loss]** on approvals). |
| **`configs/default.yaml`** | Paths, random seed, costs, review band, model hyperparameters. |

**Entry point:** `python run.py`  
**Invariant checks:** `python scripts/validate_system.py`

---

## 3. Business framing — costs and trade-offs

**Label:** `loan_status = 1` → default (positive class for risk); `0` → performing.

**Threshold search (binary policy for optimization):**  
Approve application \(i\) iff \(\hat{p}_i < t\). Total validation cost:

\[
C(t) = \sum_{i:\,\hat{p}_i < t,\,y_i=1} \text{loan\_size}_i \cdot \text{LGD} \cdot k_{\text{fp}}
+ \sum_{i:\,\hat{p}_i \geq t,\,y_i=0} c_{\text{fn}}
\]

- **FP** (approved defaulter): `loan_size × loss_given_default × cost_false_positive_base` (\(k_{\text{fp}}\) is the multiplier in config, often `1.0`).
- **FN** (rejected good borrower): fixed **`cost_false_negative`** per case (same **currency unit** as the loss proxy so thresholds are comparable—**you must retune** both from real P&L).

**Operational layer (not inside the \(t^\*\) objective):**

- **Review band:** Auto-**approve** only if \(p \le t^\* - b\); auto-**reject** if \(p \ge t^\* + b\); **review** if strictly between (width \(2b\) in probability units, except boundaries—see `decision_engine/policy.py`).
- **Flat `cost_manual_review`** appears in **row-level cost reporting** only; it does **not** move \(t^\*\) in the current implementation (documented in `report.json` → `methodology`).

**Expected loss on the auto-approved book** (forward-looking, model-based):

\[
\text{E[loss]}\mid\text{approve} \;=\; \frac{1}{n_{\text{approve}}} \sum_{i \in \text{approve}} \hat{p}_i \cdot \text{LGD} \cdot \text{loan\_size}_i
\]

Units match **loan_size** (e.g., dollars × dimensionless LGD → dollars if loan_size is dollars).

---

## 4. Architecture

```
configs/          YAML — economics, paths, hyperparameters
data/             lending_data.csv (+ README for schema)
pipeline/         I/O, stratified split (no leakage by construction)
models/           LR (Pipeline + scaler on train), RF on raw features
decision_engine/  Cost grid on val; three-way routing
evaluation/       Metrics + CSV/JSON reporting
scripts/          generate_sample_data.py, validate_system.py
run.py            End-to-end orchestration
outputs/          gitignored artifacts (report.json, summaries, decisions_*.csv)
```

**Leakage controls (validated):**

- Target is **not** in `feature_columns` (`validate_system.py` asserts this).
- **Train / val / test** are **pairwise disjoint** on DataFrame index.
- **Scaler** is inside the LR `Pipeline` and **`fit` only on train**.
- **\(t^\*\)** uses **validation** predictions and labels only; **test** is for **reporting** after the policy is fixed (`run.py` + `report.json` methodology block).

---

## 5. Decision engine

1. Fit both models on **train**.
2. Score **validation**; find \(t^\* = \arg\min_t C(t)\) on a dense grid in \([0,1]\).
3. Apply **three-way** policy on val/test using \(t^\*\) and `review_band` from config.
4. Export per-row **\(p\)** and **decision** on test; aggregate metrics in `report.json`.

**Why a review band?**  
Scores near \(t^\*\) are **economically sensitive**: small probability error swings the binary decision. Routing that band to **humans or policy rules** is standard in credit—this repo makes the band **explicit** rather than hiding it inside a single threshold.

**Edge case:** `review_band: 0` collapses to a single cutoff; `p = t^\*` resolves to **reject** after assignment order (conservative tie-break). See comments in `policy.py`.

---

## 6. Metrics — definitions and interpretation

| Metric | Definition | How to read it |
|--------|------------|----------------|
| **ROC-AUC** | sklearn `roc_auc_score(y, p)` | **Ranking**: probability a random default scores higher than a random non-default. **Not** “probability of correct class.” |
| **Average precision** | Area under precision–recall curve | **Ranking under imbalance**; more sensitive than accuracy when defaults are rare. |
| **Precision / recall / F1 “@ t*”** | Binary \(\hat{y}=1\) iff \(p \ge t^\*\) | Aligns with the **same** \(t^\*\) as the cost-optimal **binary** approve-if-\(p<t^\*\) rule. **Not** the same as counting only auto-approvals under the three-way policy. |
| **Approval rate** | Share with `decision == approve` | **Volume** under the **three-way** policy (stricter auto-approve than \(p < t^\*\)). |
| **Default rate \| approve** | Ex post \(\mathbb{P}(y=1 \mid \text{approve})\) | **Realized** bad rate on **auto-approved** population (hindsight on labeled test). |
| **E[loss] \| approve** | Mean \( \hat{p} \cdot \text{LGD} \cdot \text{loan\_size}\) on approves | **Model-implied** expected loss per approved dollar/exposure unit. |
| **Total cost proxy** | Sum of realized FP/FN/review row costs on labeled split | Illustrative P&L under **stated** assumptions—not claimed production impact. |

### Interpreting ROC-AUC ≈ 0.68 (demo runs)

On synthetic data, **~0.68** means **modest separation**: the model ranks defaulters better than chance (0.5) but **far from perfect** (1.0). For a senior interview, the defensible line is: *“AUC summarizes discrimination across all cutoffs; it does not say the model is ‘production-ready.’ We still choose an operating point with economics and monitor approval quality.”* **Do not** claim this number proves strong predictive power on real loans.

### Trade-offs (what to say in interviews)

- **Lower \(t^\*\)** (approve more): **higher** approval rate, **higher** default risk on approved book, **higher** FP loss exposure unless the model is well calibrated.
- **Higher FN cost** in config: pushes \(t^\*\) **down** (approve more) to avoid turning away good customers.
- **Higher LGD / FP multiplier**: pushes \(t^\*\) **up** (tighter approvals).
- **Recall vs cost:** Raising recall on defaults (more rejections of bads) often **increases** FN cost if many good borrowers live in the high-score region—**there is no free lunch**; the grid search makes that trade-off explicit **for the assumed costs**.

---

## 7. Example decisions

`outputs/decisions_<model>_test.csv` columns: `y_true_default`, `p_default`, `decision`.

| `y_true_default` | `p_default` | Typical `decision` |
|------------------|-------------|---------------------|
| 0 | 0.16 | `approve` |
| 0 | 0.55 | `review` (if near \(t^\*\)) |
| 1 | 0.72 | `reject` |

Exact rows depend on seed and data.

---

## 8. Limitations (explicit)

- **Synthetic data** — reproducibility only; **do not** present metrics as real-world performance.
- **No origination timestamp** — split is **random stratified**, not walk-forward; real credit systems usually require **out-of-time** validation.
- **No calibration guarantee** — \(p\) is a model score; for pricing/regulatory use you would add **calibration** and **monitoring**.
- **No API / serving** — batch artifacts; integrate with your own inference and policy store.
- **Review economics** — not co-optimized with \(t^\*\); extending the objective is a natural “phase 2.”

---

## 9. Interview talking points (defensibility)

1. **Why threshold optimization?**  
   Credit is a **decision problem**: the business needs an **operating point** that balances **loss from bad approvals** and **opportunity cost from good rejections**. AUC alone does not pick that point.

2. **Why business metrics > accuracy?**  
   **Class imbalance** and **asymmetric costs** make accuracy misleading. We report **approval rate**, **default rate on approves**, **expected loss on approves**, and a **cost proxy** aligned with the stated P&L assumptions.

3. **Why a review band?**  
   **Model uncertainty** and **policy** concentrate near the cutoff; forcing a hard binary decision on every borderline file is brittle. The band is an **explicit ops contract** (manual queue / second line).

4. **When would the model fail?**  
   **Covariate shift** (new products, macro stress), **label delay** and **selection bias** (only observe performance on approved loans), **weak features**, and **miscalibrated probabilities**. Mitigations: **OOT validation**, **reject inference**, **calibration**, **drift monitoring**, **champion–challenger**.

5. **How does this scale?**  
   **Batch scoring**: parallelize inference; **online**: low-latency model service + **policy engine** (versioned thresholds and bands); **governance**: audit logs of **\(p\)**, **decision**, **threshold version**, and **feature snapshot**.

---

## Setup

Python 3.10+ recommended.

```bash
cd "Credit Risk Classification"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/generate_sample_data.py
python scripts/validate_system.py
python run.py
```

Artifacts: `outputs/report.json`, `outputs/summary_*.txt`, `outputs/decisions_*_test.csv`.

---

## Repository layout

```
configs/           default.yaml, load_config
data/              lending_data.csv, README
decision_engine/   cost_optimizer.py, policy.py
evaluation/        metrics.py (formula docstring), reporting.py
models/            trainer.py
pipeline/          data_io.py, split.py
scripts/           generate_sample_data.py, validate_system.py
run.py
requirements.txt
README.md
```

---

## Final verification checklist

- [ ] **No data leakage** — `python scripts/validate_system.py`; target ∉ features; disjoint splits; LR scaler fit on train only.
- [ ] **Metrics correct** — formulas in `evaluation/metrics.py` module docstring; P/R/F1 = binary @ \(t^\*\); approval metrics = three-way policy.
- [ ] **Business logic valid** — FP/FN costs documented in `configs/default.yaml`; \(t^\*\) minimizes validation cost; test not used for tuning.
- [ ] **Decisions interpretable** — `policy.py` documents bands and edge cases; summaries label binary vs three-way metrics.
- [ ] **Results explained** — README §6 interprets AUC and trade-offs without inflating claims.
- [ ] **Resume-ready** — one-liner: *“End-to-end credit decision system: val-only cost-based thresholds, three-way approve/review/reject, portfolio metrics.”*
- [ ] **Portfolio-ready** — methodology block in `outputs/report.json` mirrors interview narrative.

---

## License

Use for portfolio and learning; comply with data licenses for any real lending data.
