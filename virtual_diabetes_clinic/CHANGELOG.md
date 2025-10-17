# Changelog

## v0.2
- `StandardScaler + Ridge(alpha=2.0)`
- Adds `high_risk` flag using `metadata.risk_threshold` (default 100.0)
- Reports Precision/Recall at threshold

## v0.1
- Baseline: `StandardScaler + LinearRegression`
- API: `/health`, `/predict` with continuous score
