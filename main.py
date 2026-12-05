#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (compact build).

Reads one JSON case per .in file in MAKEFUN_INPUT_DIR and writes the answer
(label + onset_time) to the matching .out file in MAKEFUN_OUTPUT_DIR.
Method: separate inactive floor readings from active ones, drop isolated
glitches, apply the insufficient-data rules, then find the change with a
local level-shift profile (window medians either side of each split) and
classify the shape after the onset.
"""

import bisect
import json
import math
import os
import sys

# Floor: a gap of this many nats in log space between consecutive sorted
# values separates an inactive floor band from the signal band.
FLOOR_LOG_GAP = 0.35
FLOOR_BIG_GAP = 1.6      # a band this far below the signal is a real floor
FLOOR_MAX_RUN = 24       # ...in runs up to this long
FLOOR_SHORT_RUN = 6      # a nearer band only counts as floor in short runs
MIN_FLOOR_RUN = 2        # a lone floor-band reading is a glitch, not a floor

MIN_ACTIVE = 15          # rule A
MIN_ACTIVE_SPAN = 14.0   # rule B
C_TAIL_MIN, C_TAIL_MAX, C_WINDOW = 2, 5, 7.0   # rule C
C_CLEAR, C_NOISE_SIGMAS = 0.25, 3.0

MIN_PRE, MIN_PRE_SPAN = 6, 10.0      # confirmation, before onset
MIN_POST, MIN_POST_SPAN = 7, 14.0    # confirmation, at/after onset

LOCAL_SHIFT_MIN = 0.18   # smallest local log shift that counts as a change
LOCAL_NOISE_SIGMAS = 4.0 # ...and it must clear this many noise scales
BASELINE_EPS = 0.08      # "still on the old baseline" band, relative
RECOVER_EPS, RECOVER_END_EPS, RECOVER_MIN_COUNT = 0.10, 0.25, 2
PROFILE_WINDOW = 12
RISING_RATIO, RISING_TSTAT = 1.12, 4.0
TRANSIENT_DAYS = 5.0     # restart transients after the start / a floor gap


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    return s[mid] if n % 2 else 0.5 * (s[mid - 1] + s[mid])


def slope_tstat(times, values):
    """t-statistic of the OLS slope of log(value) against time."""
    n = len(times)
    if n < 4:
        return 0.0
    zs = [math.log(v) for v in values]
    st, sz = sum(times), sum(zs)
    stt = sum(t * t for t in times)
    stz = sum(t * z for t, z in zip(times, zs))
    szz = sum(z * z for z in zs)
    sxx = stt - st * st / n
    sxy = stz - st * sz / n
    syy = szz - sz * sz / n
    if sxx <= 0.0:
        return 0.0
    slope = sxy / sxx
    if slope <= 0.0:
        return 0.0
    rss = syy - sxy * sxy / sxx
    if rss <= 1e-15:
        return float("inf")
    se = math.sqrt(rss / (n - 2) / sxx)
    return slope / se if se > 0.0 else float("inf")


def low_band_edge(values):
    """Value below which readings are floor candidates, plus the gap size.

    Only gaps under the middle of the distribution count: a floor is an
    inactive band at the bottom; a gap above the middle is something else.
    """
    pos = sorted(v for v in values if v > 0.0)
    if len(pos) < 4:
        return None, 0.0
    mid = pos[len(pos) // 2]
    best_gap, best_edge = 0.0, None
    for i in range(1, len(pos)):
        if pos[i - 1] >= mid:
            break
        gap = math.log(pos[i] / pos[i - 1])
        if gap > best_gap:
            best_gap, best_edge = gap, pos[i - 1]
    if best_gap < FLOOR_LOG_GAP:
        return None, best_gap
    return best_edge, best_gap


def split_floor_glitch(values, edge, gap):
    """(floor_flags, glitch_flags) for the candidate band at/below edge.

    A run of >= MIN_FLOOR_RUN candidates is an inactive stretch, within the
    run-length limit for its gap; a longer block at a lower operating level
    is a step, not a floor, and stays ordinary. Isolated candidates are
    glitches and stay active.
    """
    n = len(values)
    floor = [False] * n
    glitch = [False] * n
    if edge is None:
        return floor, glitch
    limit = FLOOR_MAX_RUN if gap >= FLOOR_BIG_GAP else FLOOR_SHORT_RUN
    cand = [v <= edge for v in values]
    i = 0
    while i < n:
        if not cand[i]:
            i += 1
            continue
        j = i
        while j < n and cand[j]:
            j += 1
        if j - i >= MIN_FLOOR_RUN:
            if j - i <= limit:
                for k in range(i, j):
                    floor[k] = True
        else:
            for k in range(i, j):
                glitch[k] = True
        i = j
    return floor, glitch


def mark_transient(timestamps, floor):
    """Readings within TRANSIENT_DAYS of the start, or of the end of an
    inactive stretch, are restart transients."""
    n = len(timestamps)
    transient = [False] * n
    starts = [0]
    i = 0
    while i < n:
        if floor[i]:
            j = i
            while j < n and floor[j]:
                j += 1
            starts.append(j)
            i = j
        else:
            i += 1
    for s in starts:
        if s >= n:
            continue
        limit = timestamps[s] + TRANSIENT_DAYS
        for k in range(s, n):
            if timestamps[k] > limit:
                break
            transient[k] = True
    return transient


def _wmedian(ordered):
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    return ordered[mid] if n % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])


def _wspread(before, after):
    parts = []
    for w in (before, after):
        if len(w) < 3:
            continue
        med = _wmedian(w)
        if med <= 0.0:
            continue
        parts.append(median([abs(x - med) for x in w]) / med)
    return sum(parts) / len(parts) if parts else 0.0


def local_shift_profile(values, width):
    """For each split k: (k, median before, median after, spread).

    Two sorted windows slide along the series, so the profile stays sharp
    at the change instead of saturating like a whole-series profile.
    """
    n = len(values)
    if n < 2 * width + 1:
        return []
    before = sorted(values[:width])
    after = sorted(values[width:2 * width])
    out = []
    for k in range(width, n - width):
        out.append((k, _wmedian(before), _wmedian(after), _wspread(before, after)))
        drop = values[k - width]
        before.pop(bisect.bisect_left(before, drop))
        bisect.insort(before, values[k])
        drop = values[k]
        after.pop(bisect.bisect_left(after, drop))
        bisect.insort(after, values[k + width])
    return out


def rule_c(timestamps, values, active, glitch, transient):
    """Rule C: a clear upward departure only at the very end, with 2 to 5
    elevated active readings and the last active time within 7 days of the
    midpoint between the last pre-departure and first elevated timestamps."""
    signal = [i for i in active if not glitch[i] and not transient[i]]
    if len(signal) < 4:
        signal = list(active)
    if len(signal) < 4:
        return False
    sig_vals = [values[i] for i in signal]
    m = len(signal)
    pre_level = median(sig_vals[:max(1, m // 2)])
    if pre_level <= 0:
        return False
    cut = m
    while cut > 0 and sig_vals[cut - 1] > pre_level * (1.0 + BASELINE_EPS):
        cut -= 1
    if cut == m or cut == 0:
        return False
    kept = [k for k in range(cut, m) if not glitch[signal[k]]]
    if not (C_TAIL_MIN <= len(kept) <= C_TAIL_MAX):
        return False
    if active[-1] != signal[m - 1] and not glitch[active[-1]]:
        return False
    midpoint = 0.5 * (timestamps[signal[cut - 1]] + timestamps[signal[cut]])
    if timestamps[active[-1]] - midpoint >= C_WINDOW:
        return False
    pre = sig_vals[:cut]
    if len(pre) < 4:
        return False
    noise = median([abs(x - pre_level) for x in pre])
    clear = max(C_CLEAR, C_NOISE_SIGMAS * noise / pre_level)
    return median([sig_vals[k] for k in range(cut, m)]) >= pre_level * (1.0 + clear)


def confirmed(timestamps, active, onset_index):
    before = [i for i in active if i < onset_index]
    after = [i for i in active if i >= onset_index]
    if len(before) < MIN_PRE or len(after) < MIN_POST:
        return False
    if timestamps[before[-1]] - timestamps[before[0]] < MIN_PRE_SPAN:
        return False
    if timestamps[after[-1]] - timestamps[after[0]] < MIN_POST_SPAN:
        return False
    return True


def shape_label(times, values, level0, onset_index):
    post_t = times[onset_index:]
    post_v = values[onset_index:]
    n = len(post_v)
    if n < 4:
        return "step_stable"
    peak_i = 0
    for i in range(1, n):
        if post_v[i] > post_v[peak_i]:
            peak_i = i
    if peak_i < n - 1:
        tail = post_v[peak_i + 1:]
        below = sum(1 for x in tail if x <= level0 * (1.0 + RECOVER_EPS))
        if below >= RECOVER_MIN_COUNT and tail[-1] <= level0 * (1.0 + RECOVER_END_EPS):
            return "spike_recovery"
    k = max(4, n // 3)
    if slope_tstat(post_t[n - k:], post_v[n - k:]) > RISING_TSTAT:
        return "sustained_rise"
    cut = max(1, n // 5)
    if 2 * cut <= n:
        last = median(post_v[n - cut:])
        prev = median(post_v[n - 2 * cut:n - cut])
        if prev > 0 and last >= prev * RISING_RATIO:
            return "sustained_rise"
    return "step_stable"


def find_onset(s_values, best_k, level0):
    """The start of the stretch that leaves the pre-change baseline."""
    m = len(s_values)
    hi_band = level0 * (1.0 + BASELINE_EPS)
    if s_values[best_k] > hi_band:
        onset = best_k
        while onset > 0 and s_values[onset - 1] > hi_band:
            onset -= 1
    else:
        onset = best_k
        while onset < m and s_values[onset] <= hi_band:
            onset += 1
    return onset


def classify(timestamps, values):
    n = len(values)
    if n < 4:
        return "insufficient_data", None
    edge, gap = low_band_edge(values)
    floor, glitch = split_floor_glitch(values, edge, gap)
    transient = mark_transient(timestamps, floor)
    active = [i for i in range(n) if not floor[i]]
    if len(active) < MIN_ACTIVE:
        return "insufficient_data", None
    if timestamps[active[-1]] - timestamps[active[0]] < MIN_ACTIVE_SPAN:
        return "insufficient_data", None
    if rule_c(timestamps, values, active, glitch, transient):
        return "insufficient_data", None
    signal = [i for i in active if not glitch[i]]
    if len(signal) < 8:
        signal = list(active)
    s_times = [timestamps[i] for i in signal]
    s_values = [values[i] for i in signal]
    m = len(s_values)
    width = min(PROFILE_WINDOW, max(3, (m - 1) // 2))
    best_k, local_d = None, 0.0
    for k, before_med, after_med, spread in local_shift_profile(s_values, width):
        if k < MIN_PRE or k > m - MIN_POST:
            continue
        if before_med <= 0.0 or after_med <= 0.0:
            continue
        d = math.log(after_med / before_med)
        if d < max(LOCAL_SHIFT_MIN, LOCAL_NOISE_SIGMAS * spread):
            continue
        if d > local_d:
            local_d, best_k = d, k
    if best_k is None:
        return "no_change", None
    level0 = median(s_values[:best_k])
    onset = find_onset(s_values, best_k, level0)
    if onset == 0 or onset >= m:
        return "no_change", None
    for _ in range(3):
        new_level0 = median(s_values[:onset])
        if new_level0 <= 0:
            break
        new_onset = find_onset(s_values, best_k, new_level0)
        if new_onset == onset:
            break
        onset, level0 = new_onset, new_level0
    if onset == 0 or onset >= m:
        return "no_change", None
    if not confirmed(timestamps, active, signal[onset]):
        return "no_change", None
    label = shape_label(s_times, s_values, level0, onset)
    onset_time = timestamps[signal[onset]]
    onset_time = max(timestamps[0], min(timestamps[-1], onset_time))
    return label, onset_time


def run_case(path_in, path_out):
    with open(path_in, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    label, onset = classify(payload["timestamps"], payload["values"])
    with open(path_out, "w", encoding="utf-8") as fh:
        json.dump({"label": label, "onset_time": onset}, fh, ensure_ascii=False)
        fh.write("\n")


def main(argv):
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(input_dir))
    except OSError:
        return 1
    os.makedirs(output_dir, exist_ok=True)
    for name in names:
        if name.endswith(".in"):
            run_case(os.path.join(input_dir, name),
                     os.path.join(output_dir, name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
