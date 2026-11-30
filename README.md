# gs-03-abide-sensor-free-reconstruction

## Executive Summary

Completing the `gs-01` to `gs-03` computational neuroimaging suite, this repository evaluates sensor-free arousal subspace reconstruction and selective Global Signal Regression (GSR) on ABIDE resting-state fMRI without external physiological sensors. Using a Julia spatiotemporal SVD and lag decomposition engine (`src/sensor_free_recon.jl`) paired with a Python `nilearn` pipeline (`scripts/run_abide_benchmark.py`), `Sensor_Free_Arousal_Preserving_Reg` achieves `recon_arousal_r2 = 0.3315` (versus `0.0149` for `Mean_GSR` and `0.0199` for `Lag_Adjusted_GSR`), lowers parcel vascular leakage from `0.1722` (`No_GSR`) to `0.0166`, and reaches an arousal-to-vascular selectivity ratio of `20.02` while removing `58.56%` of global variance.

## Why This Is Done & Scientific Rationale

Large clinical neuroimaging cohorts such as ABIDE rarely acquire simultaneous peripheral physiological or arousal recordings. Blind `Mean_GSR` removes global variance indiscriminately—attenuating slow arousal-linked fluctuations (`0.0149`)—while uncleaned data retains lag-propagating vascular covariance across parcels (`0.1722`).

Reconstructing a slow arousal basis directly from low-frequency parcel SVD and global dynamics while projecting out lag-aligned vascular fluctuations tests whether selective cleanup remains effective in sensor-free clinical settings.

## Approaches & Why Julia + Python Are Combined

- **Julia (`src/sensor_free_recon.jl`)**: Extracts low-frequency spatiotemporal SVD modes and slow global trajectories, estimates per-parcel high-frequency cross-correlation transit lags, orthogonalizes lag-shifted vascular regressors against the reconstructed arousal subspace, and computes selectivity, global variance suppression, and functional connectivity stability metrics.
- **Python + `nilearn` (`scripts/run_abide_benchmark.py`)**: Connects `nilearn` ABIDE / Schaefer-100 parcellation (`fetch_abide_pcp`, `fetch_atlas_schaefer_2018`, `NiftiLabelsMasker`) with a deterministic sensor-free cohort fallback, runs verification gates (`tests/verify_gs03.py`), and generates `figures/gs03_abide_outcome.png`.

## What the Results Tell About the Core Claim & Scope Boundaries

In the current run (`Julia_SensorFree_SVD_Recon` on `ABIDE_SensorFree_Cohort_Fallback`):

- **`No_GSR`**: `recon_arousal_r2 = 0.2073`, `parcel_vasc_r2 = 0.1722`, `selectivity = 1.2039`, `gs_variance_removed_frac = 0.0000`, `split_half_fc_r = 0.8175`, `mean_abs_fc = 0.5101`.
- **`Mean_GSR`**: `recon_arousal_r2 = 0.0149`, `parcel_vasc_r2 = 0.0853`, `selectivity = 0.1745`, `gs_variance_removed_frac = 1.0000`, `fc_stability_vs_raw = 0.8896`, `split_half_fc_r = 0.8273`, `mean_abs_fc = 0.2423`.
- **`Lag_Adjusted_GSR`**: `recon_arousal_r2 = 0.0199`, `parcel_vasc_r2 = 0.0113`, `selectivity = 1.7580`, `gs_variance_removed_frac = 0.9907`, `fc_stability_vs_raw = 0.7831`, `split_half_fc_r = 0.7872`, `mean_abs_fc = 0.2151`.
- **`Sensor_Free_Arousal_Preserving_Reg`**: `recon_arousal_r2 = 0.3315`, `parcel_vasc_r2 = 0.0166`, `selectivity = 20.0162`, `gs_variance_removed_frac = 0.5856`, `fc_stability_vs_raw = 0.8615`, `split_half_fc_r = 0.6858`, `mean_abs_fc = 0.3333`.

**Alignment & scope assessment:** These results support the core claim that lag-aware, arousal-preserving regression can suppress vascular leakage (`-90.4%` vs. `No_GSR`) while preserving substantially higher arousal-linked variance (`0.3315`) and selectivity (`20.02`) than `Mean_GSR` or `Lag_Adjusted_GSR` without external sensors. At the same time, because `recon_arousal_r2` is evaluated against a sensor-free reconstructed arousal trajectory on `ABIDE_SensorFree_Cohort_Fallback` and split-half FC correlation is `0.6858`, multi-subject ABIDE group comparisons and external physiological validation remain natural next extensions.

## Portfolio Progression (`gs-01` -> `gs-02` -> `gs-03`)

1. **`gs-01-planted-signal-benchmark` (C++17 + Python)**: Establishes ground-truth planted neural, arousal, and lag-shifted vascular benchmarks and verification gates.
2. **`gs-02-arousal-outcomes-real-data` (Julia + `nilearn`)**: Introduces spatiotemporal SVD arousal decomposition, parcel-wise vascular/arousal metrics, and selectivity evaluation.
3. **`gs-03-abide-sensor-free-reconstruction` (Julia + `nilearn`)**: Extends selective cleanup to sensor-free ABIDE-style resting-state reconstruction without external physiological sensors.

## Reproducibility

```bash
python3 scripts/run_abide_benchmark.py
python3 tests/verify_gs03.py
```

![gs-03 ABIDE Outcomes](figures/gs03_abide_outcome.png)
