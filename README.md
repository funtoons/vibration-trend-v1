# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/funtoons/vibration-trend-v1/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/funtoons/vibration-trend-v1/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classifies an irregularly sampled vibration series and estimates the onset of any baseline change: sustained rise, step to a stable plateau, spike with recovery, no change, or insufficient data.

Entry for the make.fun bounty: https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08

## Run

```sh
MAKEFUN_INPUT_DIR=<input dir> MAKEFUN_OUTPUT_DIR=<output dir> python3 main.py
```

`main.py` (Python 3.13, standard library only) reads every `.in` file in the input directory — one JSON line `{"timestamps": [...], "values": [...]}` — and writes the matching `.out` file with one JSON line `{"label": ..., "onset_time": ...}`.

## Method

All work is done in log10 of the amplitudes, where level changes are additive:

1. **Inactive floor readings** (values far below the active level, separated by a large gap in log space) are excluded from level estimation, with guards so a genuine low baseline that later steps up is kept.
2. **Isolated sensor glitches** (one reading far from its neighbours) are excluded from level estimation but kept for the insufficient-data count/span rules.
3. **Rules A/B**: fewer than 15 active readings, or an active span under 14 days, gives `insufficient_data`.
4. **Confirmed changes** need at least 6 pre-onset readings spanning 10 days and at least 7 post-onset readings spanning 14 days. A changepoint scan finds steps; continuous hinge fits (in log and in raw space, picked by R-squared) find sustained rises; a binned robust baseline curve finds spikes that recover, rejecting decaying restart transients and brief overshoots.
5. **Rule C**: a clear upward departure only at the very end, with 2 to 5 elevated readings and under 7 days from the bracketing midpoint to the last active reading, gives `insufficient_data`.
6. Otherwise `no_change`.

Deterministic and offline: no randomness, no network, no timestamps, no absolute paths. Two runs on the same input produce byte-identical output.
