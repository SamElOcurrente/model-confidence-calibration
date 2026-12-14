> **Note:** This repository is a short, self-contained example of the kind of work I do in the
> private repositories of the companies I have worked for. It is not production code and it
> contains no proprietary code, data or models. Paths, datasets and endpoints are placeholders:
> point them to your own data before running anything.

# model-confidence-calibration

A model's confidence is only useful if it means what it says: of all predictions made with 0.8
confidence, about 80% should be right. This small library **measures and fixes miscalibration**
after training, for any model that outputs a score.

## What it shows

- Calibration metrics: **ECE**, MCE, Brier score, negative log-likelihood, reliability tables.
- Post-hoc calibrators with a common `fit / predict` interface:
  - `TemperatureScaling` (multiclass logits),
  - `PlattScaling` (logistic on the logit of the score),
  - `IsotonicCalibrator` (monotone, non-parametric),
  - `HistogramBinning`,
  - `BetaCalibration` (Kull et al. 2017, three parameters).
- Optional per-sample **weights** (e.g. weight by sequence length when a score is per item).
- Reliability diagrams with matplotlib.
- A CLI that fits on one CSV and applies to another, saving the calibrator as JSON.

## Data format

A CSV with one row per prediction:

| column | meaning |
|---|---|
| `confidence` | model score in [0, 1] |
| `correct` | 1 if the prediction was right, 0 otherwise |
| `weight` (optional) | sample weight |

## Usage

```bash
uv sync --extra dev
uv run calibkit evaluate --csv /path/to/val_predictions.csv --plot reliability.png
uv run calibkit fit --csv /path/to/val_predictions.csv --method beta --output calibrator.json
uv run calibkit apply --csv /path/to/test_predictions.csv --calibrator calibrator.json \
    --output test_calibrated.csv
```

From Python:

```python
from calibkit import BetaCalibration, expected_calibration_error

cal = BetaCalibration().fit(val_conf, val_correct)
print(expected_calibration_error(test_conf, test_correct))
print(expected_calibration_error(cal.predict(test_conf), test_correct))
```
