"""Controlled Stress-Test Upgrade: Empirical Hardware Noise Replay & L1-L5 Failure Boundary Curves.

Upgrades controlled fault stress testing away from self-matched synthetic waves:
  1. Extracts empirical hardware noise directly from real TAPTIC/NOHAPTIC tactile spikes and real
     SO-101/TAPTIC human teleoperation residual velocity spectra (NO Nyquist `[-1, +1]` waves).
  2. Adds non-stationary time-varying lag (drifting 2-6+ frames) and single-camera async drop/drift/freeze.
  3. Benchmarks a 30-Line Industrial Heuristic Baseline head-to-head against RoboData.
  4. Sweeps graded severity L1 (mild) -> L5 (severe) to expose honest Failure Boundary Curves.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import av
import numpy as np
import pyarrow.parquet as pq

from robodata.config import PROJECT_ROOT
from robodata.studio.metrics_rules import _detect_action_jerk, _validate_timestamps
from robodata.studio.physics_qc import compute_sparc_and_ldj, detect_state_action_lag_and_stall
from robodata.studio.signal_remedies import (
    apply_geometry_safe_smooth,
    apply_lag_shift_to_action,
    select_adaptive_smooth_config,
)
from robodata.studio.spike_repair import _detect_signal_spikes
from robodata.studio.visual_qc import evaluate_visual_sequence

FALLBACK_SPIKE_REL = np.array([0.034, 0.048, 0.062, 0.088, 0.118, 0.175, 0.249, 0.340, 0.449, 0.592])
FALLBACK_PSD_5BAND = np.array([0.283, 0.399, 0.216, 0.079, 0.022])
FALLBACK_SO101_RMS = 0.0110
LEVELS = ("L1", "L2", "L3", "L4", "L5")


def _gauss_1d(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.15:
        return arr.copy()
    rad = max(1, int(round(3.0 * sigma)))
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    if arr.ndim == 1:
        return np.convolve(np.pad(arr, rad, mode="edge"), k, mode="valid")
    return np.column_stack([np.convolve(np.pad(arr[:, d], rad, mode="edge"), k, mode="valid") for d in range(arr.shape[1])])


def _gauss_blur_2d(gray: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.15:
        return gray.copy()
    rad = max(1, int(round(2.5 * sigma)))
    x = np.arange(-rad, rad + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / np.float32(sigma)) ** 2)
    k /= k.sum()
    tmp = np.vstack([np.convolve(np.pad(row, rad, mode="edge"), k, mode="valid") for row in gray])
    return np.column_stack([np.convolve(np.pad(tmp[:, c], rad, mode="edge"), k, mode="valid") for c in range(gray.shape[1])])


def _load_real_parquet(ds_dir: Path, max_eps: int = 25) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    info = json.loads((ds_dir / "meta/info.json").read_text(encoding="utf-8"))
    s_names = info.get("features", {}).get("observation.state", {}).get("names") or []
    if isinstance(s_names, dict):
        s_names = list(s_names.values())[0] if s_names else []
    ep_rows: list[dict[str, Any]] = []
    for f in sorted((ds_dir / "meta/episodes").rglob("*.parquet")):
        ep_rows.extend(pq.read_table(f).to_pylist())
    ep_rows.sort(key=lambda r: int(r["episode_index"]))
    pq_cache: dict[tuple[int, int], pq.Table] = {}
    states, actions = [], []
    for em in ep_rows[:max_eps]:
        ep_idx = int(em["episode_index"])
        key = (int(em["data/chunk_index"]), int(em["data/file_index"]))
        if key not in pq_cache:
            pq_cache[key] = pq.read_table(ds_dir / info["data_path"].format(chunk_index=key[0], file_index=key[1]))
        tbl = pq_cache[key]
        sub = tbl.take(np.flatnonzero(tbl["episode_index"].to_numpy() == ep_idx).tolist())
        states.append(np.asarray(sub["observation.state"].to_pylist(), dtype=np.float64))
        actions.append(np.asarray(sub["action"].to_pylist(), dtype=np.float64))
    return states, actions, [str(x) for x in s_names]


def _load_real_frames(ds_dir: Path, n_frames: int = 24) -> list[np.ndarray]:
    info = json.loads((ds_dir / "meta/info.json").read_text(encoding="utf-8"))
    cams = [k for k, v in info.get("features", {}).items() if v.get("dtype") == "video"]
    if not cams:
        return []
    cam = cams[0]
    em = pq.read_table(sorted((ds_dir / "meta/episodes").rglob("*.parquet"))[0]).to_pylist()[0]
    vpath = ds_dir / info["video_path"].format(
        video_key=cam, chunk_index=int(em[f"videos/{cam}/chunk_index"]), file_index=int(em[f"videos/{cam}/file_index"])
    )
    grays: list[np.ndarray] = []
    with av.open(str(vpath)) as container:
        for idx, fr in enumerate(container.decode(container.streams.video[0])):
            if idx % 2 == 0:
                grays.append(fr.reformat(width=320, height=180, format="gray").to_ndarray().astype(np.float32))
            if len(grays) >= n_frames:
                break
    return grays


def _extract_tactile_spikes(dirs: tuple[Path, ...]) -> list[float]:
    rel_amps: list[float] = []
    for dpath in dirs:
        if not (dpath / "meta/info.json").is_file():
            continue
        states, _acts, s_names = _load_real_parquet(dpath, max_eps=30)
        for s in states:
            diffs = np.abs(np.diff(s, axis=0))
            bridge = np.abs(s[2:] - s[:-2])
            min_e = np.minimum(diffs[:-1], diffs[1:])
            for d in range(min(s.shape[1], len(s_names))):
                if "force" not in s_names[d]:
                    continue
                span = float(np.ptp(s[:, d]))
                if span < 1.0:
                    continue
                scale = max(float(np.median(diffs[:, d])), 1e-3)
                hits = (min_e[:, d] >= 3.0) & (min_e[:, d] > np.maximum(bridge[:, d] * 5.0, 1e-4)) & (min_e[:, d] > 15.0 * scale)
                rel_amps.extend(float(min_e[r, d] / span) for r in np.flatnonzero(hits).tolist())
    return rel_amps


def extract_empirical_hardware_priors() -> dict[str, Any]:
    """Extract real spike amplitudes, SO-101/TAPTIC human residual spectra, and real clean clips."""
    so101 = PROJECT_ROOT / "work/public-audit/svla_so101_pickplace"
    taptic = PROJECT_ROOT / "work/community-audit/taptic_eval_haptic"
    nohaptic = PROJECT_ROOT / "work/community-audit/nohaptic_eval_nohaptic"

    spike_rel = _extract_tactile_spikes((taptic, nohaptic))
    spectra, so_rms, base_trajs, base_frames = [], [], [], []
    source = "pinned_empirical_fallback"

    if (so101 / "meta/info.json").is_file():
        source = "real_parquet_extracted"
        _s, so_actions, _sn = _load_real_parquet(so101, max_eps=25)
        for a in so_actions:
            if a.shape[0] < 150:
                continue
            seg = a[:150, :6]
            base_trajs.append(_gauss_1d(seg, 2.0))
            p5, p95 = np.percentile(seg, [5, 95], axis=0)
            an = seg / np.maximum(p95 - p5, 1e-3)
            res = an - _gauss_1d(an, 1.5)
            so_rms.append(float(np.sqrt(np.mean(res * res))))
            spectra.append(np.abs(np.fft.rfft(res[:120, :5], n=120, axis=0)).mean(axis=1))
        base_frames = _load_real_frames(so101, n_frames=24)
        if (taptic / "meta/info.json").is_file():
            _ts, ta, _tn = _load_real_parquet(taptic, max_eps=15)
            for a in ta:
                if a.shape[0] >= 120:
                    p5, p95 = np.percentile(a[:120], [5, 95], axis=0)
                    res = (a[:120] / np.maximum(p95 - p5, 1e-3)) - _gauss_1d(a[:120] / np.maximum(p95 - p5, 1e-3), 1.5)
                    spectra.append(np.abs(np.fft.rfft(res[:, :6], n=120, axis=0)).mean(axis=1))

    if not base_trajs:
        rng = np.random.default_rng(42)
        t = np.linspace(0.0, 2.5 * np.pi, 150)
        base_trajs = [np.column_stack([35.0 * np.sin(rng.uniform(0.7, 1.3) * t + rng.uniform(0, 6.28)) for _ in range(6)]) for _ in range(20)]
    if not base_frames:
        rng = np.random.default_rng(7)
        yy, xx = np.mgrid[0:180, 0:320]
        base_frames = [np.clip(110.0 + 38.0 * np.sin((xx + k * 4) / 9.0) * np.cos((yy + k * 2) / 11.0) + rng.normal(0, 4.0, (180, 320)), 0, 255).astype(np.float32) for k in range(24)]

    rel_arr = np.asarray(spike_rel, dtype=np.float64) if spike_rel else FALLBACK_SPIKE_REL
    rms_p90 = float(np.percentile(so_rms, 90)) if so_rms else FALLBACK_SO101_RMS
    if spectra:
        mean_mag = np.mean(np.vstack(spectra), axis=0)
    else:
        freqs = np.fft.rfftfreq(120, d=1.0) / 0.5
        mean_mag = np.zeros_like(freqs)
        for bi, w in enumerate(FALLBACK_PSD_5BAND):
            mean_mag[(freqs >= bi * 0.2) & (freqs < (bi + 1) * 0.2 + 0.02)] = np.sqrt(w)
    mean_mag[0] = 0.0
    return {
        "source": source,
        "empirical_spike_count": len(spike_rel),
        "spike_rel_quantiles": [round(float(x), 4) for x in np.percentile(rel_arr, [10, 25, 50, 75, 95])],
        "spike_rel_pool": rel_arr,
        "teleop_residual_p90_rms": round(rms_p90, 5),
        "teleop_spectrum_mag": mean_mag,
        "base_trajs": base_trajs,
        "base_frames": base_frames,
    }


def _replay_empirical_tremor(rng: np.random.Generator, n: int, dims: int, spec_mag: np.ndarray, rms: float) -> np.ndarray:
    m = len(spec_mag)
    cols = []
    for _ in range(dims):
        ph = rng.uniform(0.0, 2.0 * np.pi, size=m)
        ph[0] = ph[-1] = 0.0
        sig = np.fft.irfft(spec_mag * np.exp(1j * ph), n=120)
        w = np.interp(np.linspace(0, 119, n), np.arange(120), sig)
        cols.append(w / max(float(np.sqrt(np.mean(w * w))), 1e-8) * rms)
    return np.column_stack(cols)


def _apply_timevarying_lag(action: np.ndarray, lag_start: float, lag_end: float) -> np.ndarray:
    n, d = action.shape
    t = np.arange(n, dtype=np.float64)
    src_t = np.clip(t - np.linspace(lag_start, lag_end, n), 0.0, float(n - 1))
    return np.column_stack([np.interp(src_t, t, action[:, j]) for j in range(d)])


# --- 30-Line Industrial Heuristic Baseline (standard ad-hoc engineering checks) ---
def _h30_spike(mat: np.ndarray) -> bool:
    ds = np.abs(np.diff(mat, axis=0))
    mad = np.median(np.abs(ds - np.median(ds, axis=0)), axis=0) * 1.4826
    return bool(np.any(ds > np.maximum.reduce([6.0 * mad, 5.0 * ds.std(axis=0), np.full(mat.shape[1], 2.5)])))


def _h30_tremor(mat: np.ndarray) -> tuple[bool, np.ndarray]:
    span = np.maximum(np.ptp(mat, axis=0), 1e-3)
    acc = np.diff(mat / span, n=2, axis=0)
    k = np.ones(5, dtype=np.float64) / 5.0
    sm = np.column_stack([np.convolve(np.pad(mat[:, d], 2, mode="edge"), k, mode="valid") for d in range(mat.shape[1])])
    return float(np.sqrt(np.mean(acc * acc))) > 0.045, sm


def _h30_lag(state: np.ndarray, action: np.ndarray) -> bool:
    da, ds = np.diff(action, axis=0), np.diff(state, axis=0)
    best_k, best_c = 0, -1.0
    for k in range(10):
        x, y = (da[:-k] if k else da), (ds[k:] if k else ds)
        xc, yc = x - x.mean(0), y - y.mean(0)
        den = np.sqrt((xc * xc).sum(0) * (yc * yc).sum(0))
        ok = den > 1e-8
        c = float(((xc[:, ok] * yc[:, ok]).sum(0) / den[ok]).mean()) if ok.any() else 0.0
        if c > best_c:
            best_k, best_c = k, c
    return best_k >= 2 and best_c >= 0.75


def _h30_stall(state: np.ndarray, action: np.ndarray) -> bool:
    span = np.maximum(np.ptp(state, axis=0), 1e-3)
    st = ((np.abs(action - state) / span)[:-1].max(axis=1) > 0.25) & ((np.abs(np.diff(state, axis=0)) / span).max(axis=1) < 0.01)
    cur = mx = 0
    for fl in st.tolist():
        cur = cur + 1 if fl else 0
        mx = max(mx, cur)
    return mx >= 12


def _h30_async(ts_a: np.ndarray, ts_b: np.ndarray, fps: float) -> bool:
    dt = np.diff(ts_b)
    return ts_a.size != ts_b.size or bool(np.any(dt > 2.5 / fps) or np.any(dt < 0.25 / fps))


def _h30_visual(grays: list[np.ndarray]) -> bool:
    laps = [float(np.var(-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])) for g in grays]
    means = [float(g.mean()) for g in grays]
    return float(np.median(laps)) < 20.0 or max(means) > 220.0 or min(means) < 25.0


def _summarize(
    suite: str,
    specs: dict[str, str],
    b_hits: dict[str, int],
    r_hits: dict[str, int],
    b_fp: int,
    r_fp: int,
    n: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    b_rec = {lv: round(b_hits[lv] / n * 100.0, 1) for lv in LEVELS}
    r_rec = {lv: round(r_hits[lv] / n * 100.0, 1) for lv in LEVELS}
    out: dict[str, Any] = {
        "suite": suite,
        "level_specs": specs,
        "trials_per_level": n,
        "baseline_30line_recall_pct": b_rec,
        "robodata_recall_pct": r_rec,
        "baseline_30line_clean_fpr_pct": round(b_fp / n * 100.0, 1),
        "robodata_clean_fpr_pct": round(r_fp / n * 100.0, 1),
        "robodata_L50_boundary": next((lv for lv in LEVELS if r_rec[lv] >= 50.0), ">L5"),
        "robodata_L90_boundary": next((lv for lv in LEVELS if r_rec[lv] >= 90.0), ">L5"),
    }
    if extra:
        out["extra_metrics"] = extra
    return out


def bench_empirical_spikes(priors: dict[str, Any], n: int = 20) -> dict[str, Any]:
    rng = np.random.default_rng(101)
    trajs, pool = priors["base_trajs"], priors["spike_rel_pool"]
    bands = {"L1": (2, 12, 0.45), "L2": (12, 30, 0.75), "L3": (30, 55, 1.0), "L4": (55, 80, 1.0), "L5": (80, 98, 1.0)}
    specs = {lv: f"p{lo}-p{hi} real TAPTIC rel-span x{sc}" for lv, (lo, hi, sc) in bands.items()}
    bh, rh, bfp, rfp = {lv: 0 for lv in LEVELS}, {lv: 0 for lv in LEVELS}, 0, 0
    for i in range(n):
        clean = trajs[i % len(trajs)].copy()
        bfp += int(_h30_spike(clean))
        rfp += int(bool(_detect_signal_spikes(clean)))
        span = np.maximum(np.ptp(clean, axis=0), 10.0)
        for lv, (lo, hi, sc) in bands.items():
            q0, q1 = float(np.percentile(pool, lo)), float(np.percentile(pool, hi))
            d, f = int(rng.integers(0, clean.shape[1])), int(rng.integers(20, clean.shape[0] - 20))
            cor = clean.copy()
            cor[f, d] += (1.0 if rng.random() > 0.5 else -1.0) * float(rng.uniform(q0, max(q1, q0 + 1e-4))) * float(span[d]) * sc
            bh[lv] += int(_h30_spike(cor))
            rh[lv] += int(bool(_detect_signal_spikes(cor)))
    return _summarize("empirical_tactile_spike", specs, bh, rh, bfp, rfp, n)


def bench_empirical_tremor(priors: dict[str, Any], n: int = 20) -> dict[str, Any]:
    rng = np.random.default_rng(202)
    trajs, spec_mag, p90 = priors["base_trajs"], priors["teleop_spectrum_mag"], float(priors["teleop_residual_p90_rms"])
    scales = {"L1": 0.8, "L2": 2.0, "L3": 3.5, "L4": 5.5, "L5": 8.0}
    specs = {lv: f"{sc:.1f}x real SO-101 30Hz p90 RMS (broadband empirical PSD)" for lv, sc in scales.items()}
    bh, rh, bfp, rfp = {lv: 0 for lv in LEVELS}, {lv: 0 for lv in LEVELS}, 0, 0
    sp0, spb, spr, err_b, err_r = [], [], [], [], []
    for i in range(n):
        clean = trajs[i % len(trajs)].copy()
        p5, p95 = np.percentile(clean, [5, 95], axis=0)
        rspan = np.maximum(p95 - p5, 10.0)
        bfp += int(_h30_tremor(clean)[0])
        rfp += int(_detect_action_jerk(clean, clean)["flagged"])
        for lv, sc in scales.items():
            cor = clean + _replay_empirical_tremor(rng, clean.shape[0], clean.shape[1], spec_mag, p90 * sc) * rspan
            bf, sm_b = _h30_tremor(cor)
            bh[lv] += int(bf)
            rh[lv] += int(_detect_action_jerk(cor, clean)["flagged"])
            if lv == "L4":
                cfg = select_adaptive_smooth_config(cor, clean)
                sm_r = apply_geometry_safe_smooth(cor, window=cfg["window"], polyorder=cfg["polyorder"], method=cfg["method"])
                s0, sb, sr = (compute_sparc_and_ldj(m, 30.0)["sparc_score"] for m in (cor, sm_b, sm_r))
                if s0 is not None and sb is not None and sr is not None:
                    sp0.append(s0)
                    spb.append(sb)
                    spr.append(sr)
                err_b.append(float(np.sqrt(np.mean(((sm_b - clean) / rspan) ** 2))))
                err_r.append(float(np.sqrt(np.mean(((sm_r - clean) / rspan) ** 2))))
    extra = {
        "L4_sparc_raw_vs_30L_vs_RD": [round(float(np.mean(sp0)), 3), round(float(np.mean(spb)), 3), round(float(np.mean(spr)), 3)],
        "L4_clean_fidelity_nrmse_30L_vs_RD": [round(float(np.mean(err_b)), 4), round(float(np.mean(err_r)), 4)],
    }
    return _summarize("empirical_teleop_tremor", specs, bh, rh, bfp, rfp, n, extra)


def bench_nonstationary_lag(priors: dict[str, Any], n: int = 20) -> dict[str, Any]:
    trajs = priors["base_trajs"]
    drifts = {"L1": (1.0, 2.0), "L2": (1.5, 3.0), "L3": (2.0, 4.5), "L4": (2.0, 6.0), "L5": (3.0, 7.5)}
    specs = {lv: f"time-varying drifting lag {a:.1f}->{b:.1f}f" for lv, (a, b) in drifts.items()}
    bh, rh, bfp, rfp = {lv: 0 for lv in LEVELS}, {lv: 0 for lv in LEVELS}, 0, 0
    nrmse_pre, nrmse_post, cleared = [], [], 0
    for i in range(n):
        action = trajs[i % len(trajs)].copy()
        st_clean = _apply_timevarying_lag(action, 0.5, 1.5 if i % 2 else 1.0)
        bfp += int(_h30_lag(st_clean, action))
        rfp += int(detect_state_action_lag_and_stall(st_clean, action, 30.0)["lag_flagged"])
        for lv, (l0, l1) in drifts.items():
            st = _apply_timevarying_lag(action, l0, l1)
            bh[lv] += int(_h30_lag(st, action))
            res = detect_state_action_lag_and_stall(st, action, 30.0)
            rh[lv] += int(res["lag_flagged"])
            if lv == "L4":
                nrmse_pre.append(float(res["tracking_nrmse"]))
                a_fix = apply_lag_shift_to_action(action, int(res["suggested_lag_shift"])) if res["suggested_lag_shift"] else action
                post = detect_state_action_lag_and_stall(st, a_fix, 30.0)
                nrmse_post.append(float(post["tracking_nrmse"]))
                cleared += int(not post["lag_flagged"])
    extra = {
        "L4_2to6f_nrmse_before_vs_static_shift": [round(float(np.mean(nrmse_pre)), 4), round(float(np.mean(nrmse_post)), 4)],
        "L4_static_shift_clears_flag": f"{cleared}/{n}",
        "boundary_note": "Global integer shift removes mean ~4f lag but cannot remove +-2f non-stationary slope.",
    }
    return _summarize("nonstationary_timevarying_lag", specs, bh, rh, bfp, rfp, n, extra)


def bench_single_cam_async(priors: dict[str, Any], n: int = 20) -> dict[str, Any]:
    rng = np.random.default_rng(303)
    frames, fps, dt = priors["base_frames"], 30.0, 1.0 / 30.0
    nf = len(frames)
    specs = {
        "L1": "Cam B 1.6x dt timing jitter (no freeze)",
        "L2": "Cam B 2f micro-freeze (0.07s, clean ts)",
        "L3": "Cam B 4f silent buffer freeze (0.13s < 0.18s Block-QA floor, clean ts)",
        "L4": "Cam B 7f silent buffer freeze (0.23s, clean ts, equal frame count)",
        "L5": "Cam B 10f buffer freeze (0.33s) + 4f tail drop desync",
    }
    bh, rh, bfp, rfp = {lv: 0 for lv in LEVELS}, {lv: 0 for lv in LEVELS}, 0, 0

    def _rd_async(ts_a: np.ndarray, ts_b: np.ndarray, gb: list[np.ndarray]) -> bool:
        iss: list[str] = []
        _validate_timestamps(ts_b, len(ts_b), fps, lambda r, *_a, **_k: iss.append(r), lambda _r: None)
        if abs(ts_a.size - ts_b.size) > 2:
            iss.append("video_frame_count")
        vis = evaluate_visual_sequence([(idx, g) for idx, g in enumerate(gb)], camera_name="cam_b", fps=fps)
        return bool(iss or vis["freeze_frames"] or vis["issues"])

    ts_a = np.arange(nf, dtype=np.float64) * dt
    for _ in range(n):
        ts_clean = ts_a + np.linspace(0.0, 0.002, nf)
        bfp += int(_h30_async(ts_a, ts_clean, fps))
        rfp += int(_rd_async(ts_a, ts_clean, frames))
        for lv in LEVELS:
            ts_b, gb = ts_a.copy(), [g.copy() for g in frames]
            mid = int(rng.integers(5, max(6, nf - 12)))
            if lv == "L1":
                ts_b[mid:] += 0.6 * dt
            elif lv in ("L2", "L3", "L4"):
                span_f = {"L2": 2, "L3": 4, "L4": 7}[lv]
                for k in range(mid + 1, min(nf, mid + span_f + 1)):
                    gb[k] = gb[mid].copy()
            else:
                ts_b, gb = ts_b[:-4], gb[:-4]
                for k in range(mid + 1, min(len(gb), mid + 11)):
                    gb[k] = gb[mid].copy()
            bh[lv] += int(_h30_async(ts_a, ts_b, fps))
            rh[lv] += int(_rd_async(ts_a, ts_b, gb))
    return _summarize("single_cam_async_drop_drift", specs, bh, rh, bfp, rfp, n)


def bench_tracking_stall(priors: dict[str, Any], n: int = 20) -> dict[str, Any]:
    rng = np.random.default_rng(404)
    trajs = priors["base_trajs"]
    params = {"L1": (6, 0.14), "L2": (12, 0.22), "L3": (18, 0.30), "L4": (28, 0.45), "L5": (45, 0.65)}
    specs = {lv: f"{run}f ({run/30:.2f}s) stall with {int(div*100)}% span cmd divergence" for lv, (run, div) in params.items()}
    bh, rh, bfp, rfp = {lv: 0 for lv in LEVELS}, {lv: 0 for lv in LEVELS}, 0, 0
    for i in range(n):
        clean = trajs[i % len(trajs)].copy()
        ac = np.vstack([clean[1:], clean[-1:]])
        bfp += int(_h30_stall(clean, ac))
        rfp += int(detect_state_action_lag_and_stall(clean, ac, 30.0)["stall_flagged"])
        span = np.maximum(np.ptp(clean, axis=0), 10.0)
        for lv, (run, div) in params.items():
            s, a = clean.copy(), clean.copy()
            sf, d = int(rng.integers(25, 75)), int(rng.integers(0, clean.shape[1]))
            s[sf : sf + run] = s[sf]
            a[sf : sf + run, d] = s[sf, d] + div * float(span[d])
            bh[lv] += int(_h30_stall(s, a))
            rh[lv] += int(detect_state_action_lag_and_stall(s, a, 30.0)["stall_flagged"])
    return _summarize("tracking_stall_graded", specs, bh, rh, bfp, rfp, n)


def bench_visual_degradation(priors: dict[str, Any], n: int = 16) -> dict[str, Any]:
    rng = np.random.default_rng(505)
    frames = priors["base_frames"][:12]
    levels = {"L1": (0.40, 10.0), "L2": (0.90, 22.0), "L3": (1.80, 38.0), "L4": (3.20, 62.0), "L5": (5.50, 92.0)}
    specs = {lv: f"3f burst blur sigma={sg:.2f} OR exposure +{ex:.0f} luma" for lv, (sg, ex) in levels.items()}
    bh, rh, bfp, rfp = {lv: 0 for lv in LEVELS}, {lv: 0 for lv in LEVELS}, 0, 0
    for i in range(n):
        cseq = [np.clip(g + rng.normal(0, 0.8, g.shape), 0, 255).astype(np.float32) for g in frames]
        bfp += int(_h30_visual(cseq))
        rfp += int(bool(evaluate_visual_sequence([(f * 5, g) for f, g in enumerate(cseq)], camera_name="cam", fps=30.0)["issues"]))
        for lv, (sg, ex) in levels.items():
            deg = [g.copy() for g in cseq]
            s_idx = int(rng.integers(2, len(deg) - 4))
            for k in range(s_idx, s_idx + 3):
                deg[k] = _gauss_blur_2d(deg[k], sg) if (i % 2 == 0) else np.clip(deg[k] + ex, 0.0, 255.0)
            bh[lv] += int(_h30_visual(deg))
            rh[lv] += int(bool(evaluate_visual_sequence([(f * 5, g) for f, g in enumerate(deg)], camera_name="cam", fps=30.0)["issues"]))
    return _summarize("visual_degradation_graded", specs, bh, rh, bfp, rfp, n)


def print_curves(priors: dict[str, Any], suites: list[dict[str, Any]], elapsed: float) -> None:
    print("=" * 106)
    print(
        f"Controlled Empirical-Noise Stress Test & L1-L5 Failure Boundary Curves "
        f"(source={priors['source']}, real_spikes={priors['empirical_spike_count']}, elapsed={elapsed:.2f}s)"
    )
    print(f"Empirical TAPTIC Spike Rel-Span [p10,p25,p50,p75,p95]: {priors['spike_rel_quantiles']} | SO-101 p90 RMS: {priors['teleop_residual_p90_rms']}")
    print("=" * 106)
    print(f"{'Stress Suite':29s} | {'Sys':4s} | {'Clean FPR':9s} | {'L1':6s} | {'L2':6s} | {'L3':6s} | {'L4':6s} | {'L5':6s} | {'RD L50/L90':11s}")
    print("-" * 106)
    for row in suites:
        b, r = row["baseline_30line_recall_pct"], row["robodata_recall_pct"]
        print(f"{row['suite']:29s} | {'30L':4s} | {row['baseline_30line_clean_fpr_pct']:8.1f}% | {b['L1']:5.1f}% | {b['L2']:5.1f}% | {b['L3']:5.1f}% | {b['L4']:5.1f}% | {b['L5']:5.1f}% | {'—':11s}")
        bndry = f"{row['robodata_L50_boundary']}/{row['robodata_L90_boundary']}"
        print(f"{'':29s} | {'RD':4s} | {row['robodata_clean_fpr_pct']:8.1f}% | {r['L1']:5.1f}% | {r['L2']:5.1f}% | {r['L3']:5.1f}% | {r['L4']:5.1f}% | {r['L5']:5.1f}% | {bndry:11s}")
        if row.get("extra_metrics"):
            print(f"  -> Extra: {row['extra_metrics']}")
    print("=" * 106)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-json", type=Path, default=PROJECT_ROOT / "work" / "wild_roboqc" / "stress_empirical_noise_results.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    priors = extract_empirical_hardware_priors()
    suites = [
        bench_empirical_spikes(priors),
        bench_empirical_tremor(priors),
        bench_nonstationary_lag(priors),
        bench_single_cam_async(priors),
        bench_tracking_stall(priors),
        bench_visual_degradation(priors),
    ]
    elapsed = time.perf_counter() - t0
    print_curves(priors, suites, elapsed)

    payload = {
        "benchmark": "stress_empirical_noise_v1",
        "elapsed_s": round(elapsed, 2),
        "empirical_priors": {k: v for k, v in priors.items() if k not in {"spike_rel_pool", "teleop_spectrum_mag", "base_trajs", "base_frames"}},
        "suites": suites,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved stress-test JSON -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
