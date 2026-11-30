# Vibration Trend Classification and Onset Estimation

[![competition](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun bounty **Vibration Trend Classification and Onset
Estimation**: given an irregularly sampled vibration series (elapsed days +
amplitudes), classify its trend and estimate when the change started.

## Usage

```sh
python3 main.py   # reads $MAKEFUN_INPUT_DIR/<id>.in, writes $MAKEFUN_OUTPUT_DIR/<id>.out
```

Python 3.13 standard library only — no dependencies, no network, deterministic.

## Method

All work happens in `log10` amplitude, where multiplicative noise is additive:

1. **Inactive readings**: the low "floor" cluster (a tight group of tiny values
   logged while the machine is idle) is split off with a log-space gap split
   plus density / time-overlap rules, so it never counts as signal.
2. **Insufficient data** (rules A/B): fewer than 15 active readings, or an
   active span under 14 days.
3. **Deglitch + smooth**: a rolling median removes isolated glitches; a
   time-aware trailing median and a centered median track the trend through
   gaps and uneven sampling.
4. **Episodes**: runs where the smoothed series rises clearly above the early
   baseline. An episode that restores to baseline is a spike; a small brief
   one is a restart transient; anything else is a persistent change. A rule-C
   detector catches a clear upward departure only at the very end with 2–5
   elevated readings.
5. **Onset**: for a spike or an abrupt step, the raw mid-band crossing with a
   walk-back over elevated readings. For a gradual rise, a linear fit of the
   centered series over the [0.2R, 0.6R] band, intersected with the *local*
   pre-onset level (the baseline wanders between operating levels, so the
   early median would bias the onset). When the fitted onset falls in a wide
   sampling gap, the fitted value is used rather than the gap midpoint.
6. **Confirmation**: enough readings on both sides of the onset, per the
   rules; otherwise `insufficient_data`.
7. **Step vs rise**: a spike-recovery check, then the slope of the last
   segment — still rising at the end means `sustained_rise`, else
   `step_stable`.

## Results on the public dev examples

8/8 correct labels, all onsets within 0.3 days of the reference:

| case | label | onset (ref) |
|------|-------|-------------|
| dev-1 | sustained_rise | 42.40 (42.09) |
| dev-2 | no_change | — |
| dev-3 | insufficient_data | — |
| dev-4 | step_stable | 74.09 (74.09) |
| dev-5 | no_change | — |
| dev-6 | step_stable | 50.99 (50.99) |
| dev-7 | spike_recovery | 38.71 (38.99) |
| dev-8 | no_change | — |

## License

MIT — see `LICENSE`.
