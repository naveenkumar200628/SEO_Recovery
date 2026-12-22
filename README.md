# SEO Page Failure & Refresh Priority Classifier

Predicts which active pages are at risk of a **≥30% GSC impression drop in the next 30 days**, producing both failure probabilities and a ranked refresh priority queue for SEO analysts.

## Architecture & Workflow
1. **[src/01_inspect_warehouse.py](src/01_inspect_warehouse.py)** — Verifies DuckDB connection to `hf://datasets/FlyRank/internship-warehouse`, checks table row counts, schemas, and client coverage.
2. **[src/02_verify_data_contract.py](src/02_verify_data_contract.py)** — Verifies grain uniqueness, eligible client counts, `fact_query_90d` date alignment, and structured missingness by `content_type` (documented in [docs/data_contract.md](docs/data_contract.md)).
3. **[src/03_extract_features.py](src/03_extract_features.py)** — Runs a partition-pruned DuckDB query over `2026-04`..`2026-06` (~25–30M daily rows), deduplicates daily grain, builds non-overlapping feature (`2026-04-02`..`2026-05-31`) and target (`2026-06-01`..`2026-06-30`) windows, and caches `data/processed/page_decay_dataset.parquet` (`76,297` pages × `63` cols).
4. **[src/04_signal_audit.py](src/04_signal_audit.py)** — Audits heavy-tail distributions, client concentration, and signal mini-tests; saves `outputs/figures/signal_audit_summary.png`.
5. **[src/05_train_and_evaluate.py](src/05_train_and_evaluate.py)** — Evaluates Dummy, Frozen Rule Baseline, Logistic Regression, Random Forest, and LightGBM on 5-fold `StratifiedGroupKFold` (`client_hash_id`); runs leakage & ablation audits; exports `models/lgbm_page_decay.joblib`, `outputs/model_comparison.csv`, `outputs/seo_priority_queue_by_risk.csv`, and `outputs/seo_priority_queue_by_impact.csv`.
6. **[src/06_predict_priority_queue.py](src/06_predict_priority_queue.py)** — Scores any prepared Parquet table using the saved LightGBM model and outputs a ranked priority queue.
7. **[notebooks/seo_page_failure_walkthrough.ipynb](notebooks/seo_page_failure_walkthrough.ipynb)** — Executed interactive walkthrough of the contract, audit, model comparison, leakage checks, and top-K analyst queues.

## Setup & Run
```powershell
# 1. Create .env from .env.example and add HF_TOKEN=hf_...
Copy-Item .env.example .env

# 2. Extract & cache page-level table once (uses DuckDB, no full download)
.\venv\Scripts\python.exe -u src\03_extract_features.py

# 3. Run local audit, training, and scoring (seconds, zero RAM issues)
.\venv\Scripts\python.exe src\04_signal_audit.py
.\venv\Scripts\python.exe -u src\05_train_and_evaluate.py
.\venv\Scripts\python.exe src\06_predict_priority_queue.py --top-k 200
```
