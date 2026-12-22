# Data Contract — SEO Page Failure / Refresh Priority Classifier

## 1. Unit of Analysis (Grain)
One row = **one unique published content item** `(client_hash_id, content_hash_id)` belonging to an eligible GSC client.

- Verified grain of `dim_clients`: `client_hash_id` (104 rows, 0 duplicates).
- Verified grain of `dim_content`: `(client_hash_id, content_hash_id)` (519,606 rows, 0 duplicates).
- Verified anomaly in `fact_daily_sample`: 6,390 `(report_date, client_hash_id, content_hash_id)` pairs had exact duplicate rows (e.g. on `2026-06-18`). All daily fact queries **deduplicate to 1 row per `(report_date, client_hash_id, content_hash_id)`** before window aggregation.

## 2. Time Windows (Strictly Non-Overlapping)
Snapshot end date in `fact_content_daily_performance`: `2026-06-30`.

- **Early Feature Window (`early_30d`):** `2026-04-02` to `2026-05-01` (30 days)
- **Prior Feature Window (`prior_30d`):** `2026-05-02` to `2026-05-31` (30 days; also `last_7d_prior`: `2026-05-25` to `2026-05-31`)
- **Target Window (`target_30d`):** `2026-06-01` to `2026-06-30` (30 days)

Cutoff timestamp for all predictors: **`2026-05-31`**.

## 3. Cohort Eligibility Filters
1. **Client GSC coverage:** `dim_clients.has_gsc_access = TRUE AND dim_clients.gsc_data_start <= DATE '2026-04-02'` (50 of 104 clients verified).
2. **Content existence before window:** `dim_content.is_published = TRUE AND dim_content.content_created_date <= DATE '2026-04-02'`.
3. **Minimum baseline activity:** `imp_prior_30d >= 100` (and `gsc_days_available_prior >= 20`) so near-zero impression fluctuations (`3 -> 1`) are not treated as SEO decay.

## 4. Field Classification

### Context (Grouping / Splitting / Reporting Only — Never Features)
- `client_hash_id`: used strictly for `GroupKFold` / `StratifiedGroupKFold` train-test splits so models are evaluated on unseen clients.
- `content_hash_id`: unique page identifier for analyst queue output.

### Target & Target-Window Columns (Never Features)
- `y_fail`: Binary label (`1` if `imp_target_30d <= 0.70 * imp_prior_30d`, else `0`). Observed in `2026-06-01..2026-06-30`.
- `imp_target_30d`, `clicks_target_30d`, `avg_pos_target_30d`, `pct_change_target_vs_prior`: audit/evaluation columns from `2026-06-01..2026-06-30`.

### Excluded Fields (Leakage or Overlap Risk)
- `fact_content_query_90d`: verified `window_start = 2026-04-02`, `window_end = 2026-06-30` — overlaps the June target window; excluded entirely.
- `dim_content.is_deleted`, `dim_content.optimization_eligible_date`: export-date (`2026-07-03`) state; excluded.
- `dim_content.content_updated_date`, `dim_content.last_optimized_date`: masked to `NULL` if `> DATE '2026-05-31'` before computing age/freshness features.
- `keyword_hash_id`, `url_hash_id`: high-cardinality pseudonymized hashes; excluded.

### Safe Features (Knowable on or before `2026-05-31`)
- **Content & Keyword Metadata (`dim_content`):** `content_type`, `main_intent`, `competition_level`, `provider_used`, `model_used`, `search_volume`, `competition`, `cpc`, `backlinks`, `category_count`, `word_count`, `char_count`, `keyword_char_count`, `keyword_token_count`, `url_char_count`, `content_age_days` (at `2026-05-31`), `days_since_content_update` (masked post-cutoff), `days_since_last_optimized` (masked post-cutoff), `has_keyword_data`, `has_word_count`, `has_backlinks`.
- **Prior & Early GSC Metrics (`fact_daily`, `2026-04-02..2026-05-31`):** impressions, clicks, CTR, impression-weighted average position (ignoring `gsc_avg_position <= 0`), active impression days, daily impression standard deviation, last-7-day run-rate ratio, and 30d-over-30d momentum features (`imp_early_30d -> imp_prior_30d`).
- **GA4 Engagement Metrics (`2026-04-02..2026-05-31`, guarded by `ga4_data_available`):** `has_ga4_in_window`, `ga4_sessions_60d`, `ga4_engaged_sessions_60d`, `ga4_engagement_rate_60d`, `ga4_avg_engagement_sec_60d`, `scroll_rate_60d`, `ai_sessions_60d`.

## 5. Verified Missingness Pattern
In `dim_content`, missingness depends strongly on `content_type`:
- `feedly article` (57,024 rows): 100.0% missing `search_volume`, `competition`, `main_intent`, `backlinks`.
- `keyword article` (459,174 rows): 38.1% missing `word_count`, 45.8% missing `backlinks`, 18.6% missing `search_volume`.
- `comparison article` (3,408 rows): 0.1% missing across metadata fields.

Therefore, numeric missing values are **not** blindly zero-filled; explicit `has_*` flags are included and imputation is handled cleanly per model family.

## 6. Output to the Human
A calibrated probability score `P(fail_next_30d)` and a ranked SEO priority queue (`content_hash_id`, `client_hash_id`, `imp_prior_30d`, `P(fail)`, `expected_impressions_at_risk`, and top drivers) telling an SEO analyst which active pages to audit and refresh first.
