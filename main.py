"""Vibration trend classification and onset estimation.

Reads one UTF-8 JSON line per case from MAKEFUN_INPUT_DIR (default /input):
{"timestamps": [...elapsed days...], "values": [...amplitudes...]}
Writes one JSON line per case to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output):
{"label": "sustained_rise"|"step_stable"|"spike_recovery"|"no_change"|"insufficient_data",
 "onset_time": <number within the input range>|null}

Method (standard library only, deterministic):
  * work in log10 amplitude, where multiplicative noise is additive;
  * split off the low "floor" cluster of inactive readings (a log-space gap
    split plus density / overlap rules);
  * rules A/B: fewer than 15 active readings or an active span under 14 days
    is insufficient_data;
  * deglitch with a rolling median, then smooth with a time-aware trailing
    median and a centered median;
  * find episodes where the smoothed series rises clearly above the early
    baseline; a spike is an episode that restores to the baseline, a
    transient is a small brief one, anything else is a persistent change;
  * a rule-C tail detector catches a clear upward departure only at the very
    end with 2-5 elevated readings;
  * onset: for a spike or an abrupt step, the raw mid-band crossing with a
    walk-back over elevated readings; for a gradual rise, a linear fit of the
    centered series over the [0.2R, 0.6R] band intersected with the local
    pre-onset level (the baseline wanders between operating levels); when no
    line fit is available, the mid-band crossing on the centered series
    instead of the coarse episode-start midpoint;
  * confirmation requires enough readings on both sides of the onset;
  * step vs rise: a spike-recovery check, then the slope of the last segment.
"""

import json
import math
import os
import statistics

ABS_FLOOR = 0.13  # values below this are inactive floor readings, always


def median(xs):
    return statistics.median(xs)


def mad_std(xs):
    if not xs:
        return 0.0
    m = median(xs)
    return 1.4826 * median([abs(x - m) for x in xs])


def rule_c_tail(tc, yc, L0, sig_s, ta):
    """Rule C: clear upward departure only at the very end, 2-5 elevated
    readings, tail < 7 days."""
    nc = len(tc)
    elev_thr = L0 + max(0.10, 4.0 * sig_s)
    for k in range(2, 6):
        if nc - k < 6:
            continue
        tail = yc[nc - k:]
        if min(tail) < L0 + max(0.08, 3.0 * sig_s):
            continue
        if median(tail) < elev_thr:
            continue
        pre = yc[max(0, nc - k - 10):nc - k]
        if pre and median(pre) > L0 + max(0.05, 2.0 * sig_s):
            continue
        if tail[-1] < tail[0] - 0.05:
            continue
        tmed = median(tail)
        seen = False
        for j in range(0, max(0, nc - k - 5)):
            if abs(yc[j] - tmed) < 0.05:
                near = [jj for jj in range(max(0, j - 2), min(nc - k, j + 3))
                        if abs(yc[jj] - tmed) < 0.05]
                if len(near) >= 3:
                    seen = True
                    break
        if seen:
            continue
        mid = (tc[nc - k - 1] + tc[nc - k]) / 2.0
        if ta[-1] - mid < 7.0:
            return {"label": "insufficient_data", "onset_time": None}
    return None


def solve(t, v):
    n = len(t)
    y = [math.log10(x) for x in v]

    # ---------- 1. active detection ----------
    active = [x >= ABS_FLOOR for x in v]
    order = sorted(range(n), key=lambda i: y[i])
    ys = [y[i] for i in order]
    best_gap, best_k = 0.0, -1
    lim = max(2, int(0.7 * n))
    for k in range(2, lim):
        g = ys[k] - ys[k - 1]
        if g > best_gap:
            best_gap, best_k = g, k
    if best_gap > 0.15 and best_k >= 3:
        low_idx = order[:best_k]
        high_idx = order[best_k:]
        low_y = [y[i] for i in low_idx]
        high_y = [y[i] for i in high_idx]
        low_t = [t[i] for i in low_idx]
        high_t = [t[i] for i in high_idx]
        low_range = max(low_y) - min(low_y)
        high_range = max(high_y) - min(high_y)
        med_gap = median(high_y) - median(low_y)
        lo_span = (min(low_t), max(low_t))
        hi_span = (min(high_t), max(high_t))
        ov = max(0.0, min(lo_span[1], hi_span[1]) - max(lo_span[0], hi_span[0]))
        tot = max(lo_span[1], hi_span[1]) - min(lo_span[0], hi_span[0])
        overlap = ov / tot if tot > 0 else 0.0

        def med_gap_t(ts):
            s = sorted(ts)
            d = [b - a for a, b in zip(s, s[1:]) if b > a]
            return median(d) if d else 0.0

        lg, hg = med_gap_t(low_t), med_gap_t(high_t)
        dens_ratio = (lg / hg) if hg > 0 else 1.0
        if max(10 ** yy for yy in low_y) < ABS_FLOOR:
            is_floor = True
        elif dens_ratio > 3.0:
            is_floor = True
        elif low_range > 0.25:
            is_floor = True
        elif overlap < 0.10 and med_gap < 1.5:
            is_floor = False
        elif low_range < 0.20 and high_range < 0.20 and med_gap < 0.7 and overlap >= 0.10:
            is_floor = False
        elif med_gap > 1.5:
            is_floor = True
        else:
            is_floor = True
        if is_floor:
            low_set = set(low_idx)
            active = [active[i] and (i not in low_set) for i in range(n)]

    ta = [t[i] for i in range(n) if active[i]]
    ya = [y[i] for i in range(n) if active[i]]
    na = len(ta)

    def out(label, onset=None):
        return {"label": label, "onset_time": onset}

    # ---------- 2. rules A / B ----------
    if na < 15:
        return out("insufficient_data")
    if ta[-1] - ta[0] < 14.0:
        return out("insufficient_data")

    # ---------- 3. deglitch active ----------
    glitch = [False] * na
    for i in range(na):
        lo = max(0, i - 2)
        hi = min(na, i + 3)
        m = median(ya[lo:hi])
        if abs(ya[i] - m) > 0.40:
            glitch[i] = True
    tc = [ta[i] for i in range(na) if not glitch[i]]
    yc = [ya[i] for i in range(na) if not glitch[i]]
    nc = len(tc)
    if nc < 15:
        return out("insufficient_data")

    # ---------- 4. time-aware trailing median smoothing ----------
    s = []
    for i in range(nc):
        js = [j for j in range(max(0, i - 6), i + 1) if tc[i] - tc[j] <= 7.0]
        if len(js) < 3:
            js = list(range(max(0, i - 2), i + 1))
        s.append(median([yc[j] for j in js]))

    # centered median series (no lag) for the onset line fit
    sc = []
    for i in range(nc):
        lo = max(0, i - 3)
        hi = min(nc, i + 4)
        sc.append(median(yc[lo:hi]))

    resid = [yc[i] - s[i] for i in range(nc)]
    sigma = max(0.02, mad_std(resid))
    sig_s = max(0.015, sigma / math.sqrt(7))

    # ---------- 5. baseline from raw values ----------
    k0 = max(10, nc // 6)
    L0 = median(yc[:k0])
    delta_hi = max(0.055, 4.0 * sig_s)

    def peak_raw(a, b):
        vals = sorted(yc[a:b + 1], reverse=True)
        return median(vals[:5])

    # ---------- 6. episodes from smoothed series ----------
    above = [s[i] > L0 + delta_hi for i in range(nc)]
    runs = []
    i = 0
    while i < nc:
        if above[i]:
            j = i
            while j + 1 < nc and above[j + 1] and tc[j + 1] - tc[j] < 7.0:
                j += 1
            runs.append([i, j])
            i = j + 1
        else:
            i += 1
    merged = []
    for r in runs:
        if merged and (r[0] - merged[-1][1] <= 5 and tc[r[0]] - tc[merged[-1][1]] < 7.0):
            merged[-1][1] = r[1]
        else:
            merged.append(list(r))
    eps = []
    for r in merged:
        if peak_raw(r[0], r[1]) - L0 > max(0.06, 4.0 * sig_s):
            eps.append(r)

    # ---------- 6b. raw-run episodes (sparse spikes the median misses) ----------
    raw_thr = L0 + max(0.22, 6.0 * sig_s)
    raw_runs = []
    i = 0
    while i < nc:
        if yc[i] > raw_thr:
            j = i
            while j + 1 < nc and yc[j + 1] > raw_thr:
                j += 1
            raw_runs.append([i, j])
            i = j + 1
        else:
            i += 1
    for r in raw_runs:
        a, b = r
        cnt = b - a + 1
        span = tc[b] - tc[a]
        if cnt >= 4 and span >= 2.0:
            pk = peak_raw(a, b)
            seen_before = False
            for k in range(max(0, a - 1000), a):
                if abs(yc[k] - pk) < 0.05:
                    near = [kk for kk in range(max(0, k - 2), min(a, k + 3))
                            if abs(yc[kk] - pk) < 0.05]
                    if len(near) >= 3:
                        seen_before = True
                        break
            if not seen_before and not any(e[0] <= a <= e[1] or e[0] <= b <= e[1] for e in eps):
                eps.append(r)
    eps.sort(key=lambda r: r[0])

    if not eps:
        res = rule_c_tail(tc, yc, L0, sig_s, ta)
        if res is not None:
            return res
        return out("no_change")

    # ---------- 7. pick first non-transient episode ----------
    chosen = None
    chosen_kind = None
    for r in eps:
        a, b = r
        cnt = b - a + 1
        span = tc[b] - tc[a]
        restores = False
        if b < nc - 3:
            after = s[b + 1:]
            tail = after[2:12] if len(after) > 12 else after[2:]
            if tail and median(tail) < L0 + 0.5 * (peak_raw(a, b) - L0):
                restores = True
        if restores:
            # spike only if the elevation is large; small brief ones are transients
            if cnt >= 4 and span >= 2.0 and peak_raw(a, b) - L0 > max(0.22, 6.0 * sig_s):
                chosen, chosen_kind = r, 'spike'
                break
            else:
                continue
        else:
            chosen, chosen_kind = r, 'persistent'
            break
    if chosen is None:
        res = rule_c_tail(tc, yc, L0, sig_s, ta)
        if res is not None:
            return res
        return out("no_change")

    a, b = chosen
    peak = peak_raw(a, b)
    R = peak - L0

    # ---------- 8. onset ----------
    onset_idx = None
    onset_time = None
    if chosen_kind == 'spike':
        thr = L0 + 0.5 * R
        cross = None
        for i in range(a, nc):
            if yc[i] > thr:
                cross = i
                break
        if cross is None:
            cross = a
        # walk back over elevated readings (the episode start lags the true edge)
        while cross > 0 and yc[cross - 1] > thr:
            cross -= 1
        onset_idx = cross
        onset_time = (tc[cross - 1] + tc[cross]) / 2.0 if cross > 0 else tc[cross]
    else:
        # band on the centered series; fit a line over the band
        lo_band = L0 + 0.2 * R
        hi_band = L0 + 0.6 * R
        seg = [i for i in range(a, nc) if lo_band <= sc[i] <= hi_band]
        seg_run = []
        if seg:
            seg_run = [seg[0]]
            for i in seg[1:]:
                if i == seg_run[-1] + 1:
                    seg_run.append(i)
                else:
                    break
        abrupt = len(seg_run) < 3 or (len(seg_run) >= 1 and tc[seg_run[-1]] - tc[seg_run[0]] < 3.0)
        if abrupt:
            thr = L0 + 0.5 * R
            cross = None
            for i in range(a, nc):
                if yc[i] > thr:
                    cross = i
                    break
            if cross is None:
                cross = a
            while cross > 0 and yc[cross - 1] > thr:
                cross -= 1
            onset_idx = cross
            onset_time = (tc[cross - 1] + tc[cross]) / 2.0 if cross > 0 else tc[cross]
        else:
            mt = sum(tc[i] for i in seg_run) / len(seg_run)
            ms = sum(sc[i] for i in seg_run) / len(seg_run)
            num = sum((tc[i] - mt) * (sc[i] - ms) for i in seg_run)
            den = sum((tc[i] - mt) ** 2 for i in seg_run)
            t_line = None
            if den > 0 and num > 0:
                bb = num / den
                aa = ms - bb * mt
                if bb > 1e-6:
                    t_line = (L0 - aa) / bb
                    # iterate: intersect with the LOCAL pre-onset level, not the
                    # early median L0 (the baseline may have wandered)
                    for _ in range(3):
                        win = [j for j in range(nc)
                               if t_line - 12.0 <= tc[j] <= t_line - 0.5
                               and sc[j] < L0 + 0.15 * R]
                        win = win[-8:]
                        if len(win) < 4:
                            break
                        lloc = median([yc[j] for j in win])
                        lloc = max(L0, min(L0 + 0.15 * R, lloc))
                        t_new = (lloc - aa) / bb
                        if t_new > tc[seg_run[0]] or t_new < tc[0]:
                            break
                        if abs(t_new - t_line) < 0.5:
                            t_line = t_new
                            break
                        t_line = t_new
            if t_line is not None and tc[0] <= t_line <= tc[-1]:
                if t_line is not None:
                    found = False
                    for k in range(1, nc):
                        if tc[k - 1] <= t_line <= tc[k]:
                            onset_idx = k
                            # wide gap: the midpoint is a poor estimate of a
                            # gradual onset; trust the fitted line instead
                            if tc[k] - tc[k - 1] > 4.0:
                                onset_time = t_line
                            else:
                                onset_time = (tc[k - 1] + tc[k]) / 2.0
                            found = True
                            break
                    if not found:
                        onset_time = (tc[a - 1] + tc[a]) / 2.0 if a > 0 else tc[a]
                        onset_idx = a
            else:
                # No usable line fit: fall back to the mid-band crossing on
                # the centered (smoothed) series instead of the coarse
                # episode-start midpoint — a data-driven estimate that stays
                # inside the episode rather than at its edge.
                thr = L0 + 0.5 * R
                cross = None
                for i in range(a, nc):
                    if sc[i] > thr:
                        cross = i
                        break
                if cross is None:
                    cross = a
                while cross > 0 and sc[cross - 1] > thr:
                    cross -= 1
                onset_idx = cross
                onset_time = (tc[cross - 1] + tc[cross]) / 2.0 if cross > 0 else tc[cross]

    # ---------- 9. confirmation ----------
    pre_n = onset_idx
    pre_span = (tc[onset_idx - 1] - tc[0]) if onset_idx > 0 else 0.0
    post_n = nc - onset_idx
    post_span = tc[-1] - tc[onset_idx]
    if chosen_kind == 'spike':
        if pre_n < 6 or pre_span < 10.0 or post_n < 7 or post_span < 14.0:
            return out("insufficient_data")
        return out("spike_recovery", onset_time)
    if pre_n < 6 or pre_span < 10.0:
        return out("insufficient_data")
    if post_n <= 5:
        mid = (tc[onset_idx - 1] + tc[onset_idx]) / 2.0 if onset_idx > 0 else tc[onset_idx]
        if ta[-1] - mid < 7.0:
            return out("insufficient_data")
        if post_span < 14.0:
            return out("insufficient_data")
    elif post_n == 6 or post_span < 14.0:
        return out("insufficient_data")

    # ---------- 10. step vs rise (spike recovery check first) ----------
    Lpre = median(s[:onset_idx]) if onset_idx >= 6 else L0
    Lend = median(s[-k0:])
    Lpeak = peak
    if Lpeak - Lpre > max(0.06, 4.0 * sig_s):
        rec = (Lpeak - Lend) / (Lpeak - Lpre) if Lpeak > Lpre else 0.0
        tpeak = None
        for i in range(onset_idx, nc):
            if yc[i] >= Lpeak - 0.05:
                tpeak = tc[i]
                break
        if rec > 0.5 and tpeak is not None and tpeak < tc[0] + 0.8 * (tc[-1] - tc[0]):
            return out("spike_recovery", onset_time)
    # last-segment slope: still rising at the end -> sustained_rise, else step
    w = max(8, (nc - onset_idx) // 3)
    idxs = list(range(max(onset_idx, nc - w), nc))
    if len(idxs) >= 5:
        mt = sum(tc[i] for i in idxs) / len(idxs)
        ms = sum(s[i] for i in idxs) / len(idxs)
        num = sum((tc[i] - mt) * (s[i] - ms) for i in idxs)
        den = sum((tc[i] - mt) ** 2 for i in idxs)
        slope = num / den if den > 0 else 0.0
        span = tc[idxs[-1]] - tc[idxs[0]]
        if slope > 0.003 and slope * span > max(0.03, 2.0 * sig_s):
            return out("sustained_rise", onset_time)
    return out("step_stable", onset_time)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as f:
                case = json.loads(f.read())
            result = solve(case["timestamps"], case["values"])
            if result["onset_time"] is not None:
                lo = min(case["timestamps"])
                hi = max(case["timestamps"])
                result["onset_time"] = round(
                    max(lo, min(hi, float(result["onset_time"]))), 4)
        except Exception:
            result = {"label": "insufficient_data", "onset_time": None}
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
