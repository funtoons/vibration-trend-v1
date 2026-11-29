#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input),
writes one JSON line per matching .out file in MAKEFUN_OUTPUT_DIR
(default /output).  Python 3.13 standard library only, deterministic,
offline, no randomness, no timestamps, no absolute paths.

Method (all work in log10 of the amplitudes, where level changes are
additive):
  1. Floor/inactive readings: values far below the active level, separated
     by a large gap in log space, are excluded from level estimation.
     A low cluster that looks like a genuine low baseline (it precedes all
     higher readings, and both sides span enough time) is kept.
  2. Isolated sensor glitches (one reading far from its neighbours) are
     excluded from level estimation but kept for the A/B count/span rules.
  3. Rules A (<15 active readings) and B (active span < 14 days) give
     insufficient_data.
  4. Confirmed changes need >=6 pre-onset readings spanning >=10 days and
     >=7 post-onset readings spanning >=14 days.  A median/mean changepoint
     scan finds steps; a constant+linear scan finds sustained rises; a
     binned robust baseline curve finds spikes that recover.
  5. Rule C (2..5 elevated readings only at the very end, last active time
     minus the midpoint bracketing the departure < 7 days) gives
     insufficient_data.
  6. Otherwise no_change.
"""
import json
import math
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")


def med(a):
    """Median of a non-empty sequence."""
    s = sorted(a)
    n = len(s)
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def classify(ts, vs):
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    y = [math.log10(v) if v > 0 else -12.0 for v in vs]

    # ---- 1. floor / inactive readings -------------------------------------
    active = [True] * n
    order = sorted(range(n), key=lambda i: y[i])
    sy = [y[i] for i in order]
    split = None
    for i in range(len(sy) - 1):
        if sy[i + 1] - sy[i] >= 0.18 and i + 1 >= 2 and len(sy) - i - 1 >= 2:
            split = 0.5 * (sy[i] + sy[i + 1])
            break
    if split is not None:
        below = [i for i in range(n) if y[i] < split]
        above = [i for i in range(n) if y[i] >= split]
        if below and above:
            tb_max = max(ts[i] for i in below)
            tb_min = min(ts[i] for i in below)
            ta_min = min(ts[i] for i in above)
            ta_max = max(ts[i] for i in above)
            # Genuine low baseline that later steps up: the low cluster is
            # entirely before the high readings and both sides span enough
            # time to be a confirmed change.  Keep it as active.
            genuine = (tb_max < ta_min and ta_max - ta_min >= 14.0
                       and len(below) >= 6 and tb_max - tb_min >= 10.0)
            # Safety net: a low cluster is not floor if removing it would
            # leave only a short bump while the low readings themselves
            # span the series at a level close to the bump (a spike on a
            # low baseline).  A true floor is far below the active level
            # (ratio >= 10x), so the ratio check keeps dev-3's floor.
            bump = (ta_max - ta_min < 14.0 and tb_max - tb_min >= 14.0
                    and len(below) >= 15
                    and med([y[i] for i in above])
                    - med([y[i] for i in below]) < 1.0)
            if not genuine and not bump:
                for i in below:
                    active[i] = False

    act_idx = [i for i in range(n) if active[i]]
    if not act_idx:
        return "insufficient_data", None
    first_act, last_act = ts[act_idx[0]], ts[act_idx[-1]]

    # ---- rules A and B (glitches count as active) -------------------------
    if len(act_idx) < 15 or last_act - first_act < 14.0:
        return "insufficient_data", None

    ay = [y[i] for i in act_idx]
    at = [ts[i] for i in act_idx]
    m = len(ay)

    # ---- 2. isolated glitches ---------------------------------------------
    glitch = [False] * m
    for j in range(m):
        lo = max(0, j - 3)
        hi = min(m, j + 4)
        neigh = [ay[k] for k in range(lo, hi) if k != j]
        if len(neigh) < 3:
            continue
        if max(neigh) - min(neigh) > 0.4:
            continue  # neighbours disagree (ramp/step): not a lone glitch
        if abs(ay[j] - med(neigh)) > 0.5:
            glitch[j] = True

    cy = [ay[j] for j in range(m) if not glitch[j]]
    ct = [at[j] for j in range(m) if not glitch[j]]
    N = len(cy)
    if N < 13 or ct[-1] - ct[0] < 14.0:
        # After glitch removal too little is left to judge.
        return "insufficient_data", None

    # Robust noise scale from successive differences.
    diffs = [abs(cy[j + 1] - cy[j]) for j in range(N - 1)]
    sigma = 1.4826 * med(diffs) / math.sqrt(2.0) if diffs else 0.05
    sigma = min(max(sigma, 0.01), 0.4)

    # Prefix sums for O(1) segment statistics.
    S = [0.0] * (N + 1)
    S2 = [0.0] * (N + 1)
    ST = [0.0] * (N + 1)
    STT = [0.0] * (N + 1)
    STY = [0.0] * (N + 1)
    for j in range(N):
        S[j + 1] = S[j] + cy[j]
        S2[j + 1] = S2[j] + cy[j] * cy[j]
        ST[j + 1] = ST[j] + ct[j]
        STT[j + 1] = STT[j] + ct[j] * ct[j]
        STY[j + 1] = STY[j] + ct[j] * cy[j]

    def seg_stats(a, b):
        """Mean and (biased) variance of cy[a:b]."""
        cnt = b - a
        if cnt <= 0:
            return 0.0, 0.0
        mu = (S[b] - S[a]) / cnt
        var = (S2[b] - S2[a]) / cnt - mu * mu
        return mu, var if var > 0.0 else 0.0

    def lin_sse(a, b):
        """SSE of the least-squares line over cy[a:b] vs ct[a:b]."""
        cnt = b - a
        if cnt < 2:
            return 0.0, 0.0
        st = ST[b] - ST[a]
        stt = STT[b] - STT[a]
        sy_ = S[b] - S[a]
        sty = STY[b] - STY[a]
        syy = S2[b] - S2[a]
        den = cnt * stt - st * st
        if den <= 0.0:
            mu = sy_ / cnt
            return syy - cnt * mu * mu, 0.0
        slope = (cnt * sty - st * sy_) / den
        icept = (sy_ - slope * st) / cnt
        sse = syy - icept * sy_ - slope * sty
        return sse if sse > 0.0 else 0.0, slope

    # ---- 3. step scan: best two-constant split ----------------------------
    best_step = None  # (z, sep, k)
    for k in range(6, N - 6):
        if ct[k - 1] - ct[0] < 10.0 or ct[-1] - ct[k] < 14.0:
            continue
        mu0, v0 = seg_stats(0, k)
        mu1, v1 = seg_stats(k, N)
        sep = mu1 - mu0
        if sep <= 0.0:
            continue
        dof = N - 2
        sp2 = ((k - 1) * v0 + (N - k - 1) * v1) / dof if dof > 0 else 0.0
        sp = math.sqrt(sp2) if sp2 > 0.0 else 0.0
        if sp <= 0.0:
            z = 1e9 if sep > 0.0 else 0.0
        else:
            z = sep / (sp * math.sqrt(1.0 / k + 1.0 / (N - k)))
        if best_step is None or z > best_step[0]:
            best_step = (z, sep, k)

    # ---- 4. hinge scans: flat, then a line starting at the break ---------
    # A continuous hinge (constant, then linear from the break) localises
    # the start of a gradual/accelerating rise far better than a free
    # constant+linear fit, which can put the break anywhere in the ramp.
    # Fit in both log space and raw space: a rise linear in raw amplitude
    # is concave in log space and vice versa.  The space whose hinge
    # explains more variance (higher R^2) gives the break.
    mu_all, _ = seg_stats(0, N)
    sse_const = S2[N] - N * mu_all * mu_all

    def hinge_scan(raw):
        yy = [10.0 ** v for v in cy] if raw else cy
        # prefix sums in this space
        p = [0.0] * (N + 1)
        p2 = [0.0] * (N + 1)
        pt = [0.0] * (N + 1)
        ptt = [0.0] * (N + 1)
        pty = [0.0] * (N + 1)
        for j in range(N):
            p[j + 1] = p[j] + yy[j]
            p2[j + 1] = p2[j] + yy[j] * yy[j]
            pt[j + 1] = pt[j] + ct[j]
            ptt[j + 1] = ptt[j] + ct[j] * ct[j]
            pty[j + 1] = pty[j] + ct[j] * yy[j]
        mu_y = p[N] / N
        sst = p2[N] - N * mu_y * mu_y
        best = None  # (sse, k, slope)
        for k in range(6, N - 6):
            if ct[k - 1] - ct[0] < 10.0 or ct[-1] - ct[k] < 14.0:
                continue
            tau = ct[k]
            cnt_post = N - k
            su = (pt[N] - pt[k]) - cnt_post * tau
            suu = ((ptt[N] - ptt[k]) - 2.0 * tau * (pt[N] - pt[k])
                   + cnt_post * tau * tau)
            suy = (pty[N] - pty[k]) - tau * (p[N] - p[k])
            sy_ = p[N]
            det = N * suu - su * su
            if det <= 0.0:
                continue
            slope = (N * suy - su * sy_) / det
            if slope <= 0.0:
                continue
            c0 = (sy_ * suu - su * suy) / det
            sse = p2[N] - c0 * sy_ - slope * suy
            if sse < 0.0:
                sse = 0.0
            if best is None or sse < best[0]:
                best = (sse, k, slope)
        if best is None:
            return None
        r2 = 1.0 - best[0] / sst if sst > 0.0 else 0.0
        return (best[0], best[1], best[2], r2)

    hinge_log = hinge_scan(False)
    hinge_raw = hinge_scan(True)
    if hinge_log is not None and hinge_raw is not None:
        best_rise = hinge_log if hinge_log[3] >= hinge_raw[3] else hinge_raw
    elif hinge_log is not None:
        best_rise = hinge_log
    else:
        best_rise = hinge_raw
    # best_rise is (sse, k, slope, r2); the log hinge is kept for the
    # rise-without-step fallback test below.
    best_rise_log = hinge_log

    # Rise onset: the R^2-picked hinge break, unless the smoothed series
    # only crosses 15% of the total log rise much later (the hinge is
    # biased early when the baseline drifts upward before the true
    # departure), in which case use that crossing.
    def rise_onset_est():
        if best_rise is None:
            return None
        k = best_rise[1]
        tau = 0.5 * (ct[k - 1] + ct[k])
        sm = []
        for j in range(N):
            lo = max(0, j - 3)
            hi = min(N, j + 4)
            sm.append(med(cy[lo:hi]))
        b0 = med(cy[:max(6, N // 6)])
        b1 = med(cy[-max(6, N // 6):])
        thr = b0 + 0.15 * (b1 - b0)
        cross = None
        for j in range(6, N):
            if ct[j - 1] - ct[0] < 10.0:
                continue
            if sm[j] > thr:
                cross = 0.5 * (ct[j - 1] + ct[j])
                break
        if cross is not None and cross - tau > 10.0:
            return cross
        return tau

    step_ok = False
    k_step = None
    sep_step = 0.0
    if best_step is not None:
        z, sep_step, k_step = best_step
        step_ok = z > 6.0 and sep_step > 0.06

    # ---- 5. spike detection via binned robust baseline --------------------
    spike = None  # (onset_time,)
    nb = 30
    span = ct[-1] - ct[0]
    bw = span / nb if span > 0 else 1.0
    bins = [[] for _ in range(nb)]
    for j in range(N):
        b = int((ct[j] - ct[0]) / bw) if bw > 0 else 0
        if b >= nb:
            b = nb - 1
        bins[b].append(cy[j])
    bin_med = []
    bin_cen = []
    for b in range(nb):
        if bins[b]:
            bin_med.append(med(bins[b]))
            bin_cen.append(ct[0] + (b + 0.5) * bw)
    if len(bin_med) >= 6:
        # Baseline = a low quantile of the bin medians: robust when the
        # post-change portion is the majority of bins (a plain median
        # would sit on the new plateau and fake a recovery), but not the
        # extreme low, which noisy near-empty bins can drag down.
        srt = sorted(bin_med)
        base_q = srt[(len(srt) - 1) // 4]
        end_level = med(bin_med[-max(1, len(bin_med) // 4):])
        peak = max(bin_med)
        j_peak = bin_med.index(peak)
        elev = peak - base_q
        peak_late = j_peak >= len(bin_med) - max(1, len(bin_med) // 7)
        if (elev > max(0.15, 3.0 * sigma) and not peak_late
                and end_level - base_q < 0.5 * elev):
            # Coarse onset: first bin clearly above half elevation.
            coarse = None
            for b in range(len(bin_med)):
                if bin_med[b] > base_q + 0.5 * elev:
                    coarse = bin_cen[b]
                    break
            if coarse is not None:
                pre = [cy[j] for j in range(N) if ct[j] < coarse]
                if len(pre) >= 6 and pre[-1] and coarse - ct[0] >= 10.0:
                    base = med(pre)
                    elev2 = peak - base
                    if elev2 > max(0.15, 3.0 * sigma):
                        j = 6
                        while j < N - 2:
                            if ct[j - 1] - ct[0] < 10.0:
                                j += 1
                                continue
                            if ct[-1] - ct[j] < 14.0:
                                break
                            if cy[j] > base + 0.5 * elev2:
                                nxt = cy[j + 1:j + 3]
                                ok = sum(1 for v in nxt
                                         if v > base + 0.3 * elev2)
                                if ok >= 1 and len(nxt) >= 1:
                                    # The run above half elevation must be
                                    # sustained (multi-reading, multi-day):
                                    # a brief overshoot after a step fails
                                    # this even though the plateau sits
                                    # above the lower confirmation level.
                                    run = [j]
                                    for q in range(j + 1, N):
                                        if cy[q] > base + 0.5 * elev2:
                                            run.append(q)
                                        elif len(run) >= 3:
                                            break
                                    if (len(run) >= 3
                                            and ct[run[-1]] - ct[run[0]]
                                            >= 2.0):
                                        # A restart transient decays from
                                        # its peak; a genuine spike stays
                                        # elevated.  A decaying run is a
                                        # transient: skip the whole episode
                                        # instead of retrying a later
                                        # reading inside it.
                                        first = med([cy[q] for q in run[:2]])
                                        second = med([cy[q] for q in run[-2:]])
                                        if first - second > 0.4 * elev2:
                                            j = run[-1] + 1
                                            continue
                                        spike = (ct[j],)
                                        break
                                    j = run[-1] + 1
                                    continue
                            j += 1

    if spike is not None:
        onset = spike[0]
        onset = min(max(onset, ts[0]), ts[-1])
        return "spike_recovery", round(onset, 4)

    # ---- 6. step / rise decision ------------------------------------------
    if step_ok:
        k = k_step
        mu0, _ = seg_stats(0, k)
        mu1, _ = seg_stats(k, N)
        # Mixture guard: if many post-onset readings still sit near the
        # pre level, a shifting mix of operating levels mimics a step.
        if sep_step < 0.4:
            thr = mu0 + 0.25 * sep_step
            low_frac = sum(1 for j in range(k, N) if cy[j] < thr) / (N - k)
            if low_frac > 0.20:
                step_ok = False
        if step_ok:
            # Post-onset slope test: still rising -> sustained_rise.
            sse_post, slope = lin_sse(k, N)
            n_post = N - k
            post_span = ct[-1] - ct[k]
            rise = False
            if slope > 0.0 and post_span > 0.0 and n_post >= 7:
                # standard error of the slope from residual scale
                dof = max(1, n_post - 2)
                s2 = sse_post / dof
                st = ST[N] - ST[k]
                stt = STT[N] - STT[k]
                den = n_post * stt - st * st
                if den > 0.0 and s2 > 0.0:
                    se = math.sqrt(s2 * n_post / den)
                    if se > 0.0 and slope / se > 3.0 \
                            and slope * post_span > 0.06:
                        rise = True
            if rise and best_rise is not None:
                on = rise_onset_est()
                if on is None:
                    rk = best_rise[1]
                    on = 0.5 * (ct[rk - 1] + ct[rk])
                on = min(max(on, ts[0]), ts[-1])
                return "sustained_rise", round(on, 4)
            onset = 0.5 * (ct[k - 1] + ct[k])
            onset = min(max(onset, ts[0]), ts[-1])
            return "step_stable", round(onset, 4)

    # Rise without a significant step split.
    if best_rise_log is not None:
        tot, rk, slope = best_rise_log[0], best_rise_log[1], best_rise_log[2]
        if sse_const > 0.0 and tot < 0.7 * sse_const and slope > 0.0:
            mu0, _ = seg_stats(0, rk)
            mu1, _ = seg_stats(rk, N)
            if mu1 - mu0 > 0.15:
                on = rise_onset_est()
                if on is None:
                    on = 0.5 * (ct[rk - 1] + ct[rk])
                on = min(max(on, ts[0]), ts[-1])
                return "sustained_rise", round(on, 4)

    # ---- 7. rule C: clear departure only at the very end ------------------
    for m_tail in (5, 4, 3, 2):
        if N - m_tail < 6:
            continue
        tail = cy[-m_tail:]
        rest = cy[:-m_tail]
        b = med(rest)
        if med(tail) - b > max(0.30, 5.0 * sigma):
            early = med(cy[:max(6, N // 4)])
            if abs(med(tail) - early) < 0.15:
                continue  # return to an earlier high regime
            # Time condition on full active timestamps (glitches kept).
            # First tail reading in the clean series:
            t_first_tail = ct[-m_tail]
            # last active timestamp strictly before it
            t_pre = None
            for tt in at:
                if tt < t_first_tail:
                    t_pre = tt
                else:
                    break
            if t_pre is None:
                continue
            mid = 0.5 * (t_pre + t_first_tail)
            if last_act - mid < 7.0:
                return "insufficient_data", None

    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        stem = fn[:-3]
        try:
            with open(os.path.join(in_dir, fn), "r",
                      encoding="utf-8") as fh:
                data = json.load(fh)
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            label, onset = "insufficient_data", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
