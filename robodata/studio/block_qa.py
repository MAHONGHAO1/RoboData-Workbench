"""Pure-NumPy 4x4 active-tile Block-QA visual quality gate (zero OpenCV dependency)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BlockQAConfig:
    """Parameters for 4x4 active-tile spatio-temporal quality checks."""

    grid_rows: int = 4
    grid_cols: int = 4
    active_tile_count: int = 6
    grad_sobel_weight: float = 0.20

    motion_onset_diff: float = 0.35
    freeze_diff_max: float = 0.045
    freeze_min_sec: float = 0.18
    freeze_min_frames: int = 3
    pre_freeze_motion_min: float = 0.12
    blackout_mean_max: float = 4.5
    blackout_std_max: float = 1.5
    blackout_p99_max: float = 6.0

    shift_low_pct: float = 18.0
    shift_high_pct: float = 82.0
    exp_shift_min: float = 9.5
    exp_luma_min: float = 14.0
    exp_over_hi_min: float = 0.08
    exp_over_hi_scale: float = 0.15
    exp_under_lo_scale: float = 0.30
    exp_under_base_min: float = 32.0

    blur_ref_energy_min: float = 35.0
    blur_max_global_shift: float = 12.0
    blur_max_luma_shift: float = 22.0
    blur_retention_start: float = 0.62
    blur_retention_full: float = 0.42

    occ_mad_floor: float = 8.5
    occ_z_start: float = 1.50
    occ_z_scale: float = 1.45
    occ_struct_start: float = 0.55
    occ_struct_scale: float = 0.34
    occ_energy_cap: float = 85.0
    occ_energy_scale: float = 60.0
    occ_top_tiles: int = 3
    occ_blur_suppress: float = 0.25
    occ_exp_suppress: float = 0.30

    moving_view_mad_med: float = 6.0
    moving_view_mad_p75: float = 11.0
    moving_blur_abs_sharp_max: float = 160.0
    moving_occ_sd_ratio_max: float = 0.42
    moving_occ_sharp_max: float = 120.0


DEFAULT_BLOCK_QA_CONFIG = BlockQAConfig()


def _compute_shannon_entropy(gray: np.ndarray) -> float:
    q = np.clip(gray, 0.0, 255.0).astype(np.uint8).ravel() >> 3
    hist = np.bincount(q, minlength=32)
    p = hist[hist > 0].astype(np.float64) / float(q.size)
    return float(-np.sum(p * np.log2(p)))


def _laplacian_and_sobel_ksize3(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy 3x3 Laplacian and Sobel gradients with reflect border padding."""
    g = gray.astype(np.float32, copy=False)
    p = np.pad(g, 1, mode="reflect")
    lap = 2.0 * (p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:]) - 8.0 * p[1:-1, 1:-1]
    gx = (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    return lap, gx, gy


def _compute_block_qa_features(grays: list[np.ndarray], cfg: BlockQAConfig) -> dict[str, np.ndarray]:
    n = len(grays)
    h, w = grays[0].shape
    th, tw = max(1, h // cfg.grid_rows), max(1, w // cfg.grid_cols)
    n_tiles = cfg.grid_rows * cfg.grid_cols
    ch, cw = cfg.grid_rows * th, cfg.grid_cols * tw

    mu_global = np.zeros(n, dtype=np.float64)
    sd_global = np.zeros(n, dtype=np.float64)
    p99_global = np.zeros(n, dtype=np.float64)
    ent_global = np.zeros(n, dtype=np.float64)
    sh_global = np.zeros(n, dtype=np.float64)
    hi_ratio = np.zeros(n, dtype=np.float64)
    lo_ratio = np.zeros(n, dtype=np.float64)
    tile_mu = np.zeros((n, n_tiles), dtype=np.float64)
    tile_sd = np.zeros((n, n_tiles), dtype=np.float64)
    tile_en = np.zeros((n, n_tiles), dtype=np.float64)
    diff_l1 = np.zeros(n, dtype=np.float64)

    for t, raw_g in enumerate(grays):
        g = raw_g.astype(np.float32, copy=False)
        mu_t = float(np.mean(g))
        mu_global[t] = mu_t
        sd_global[t] = float(np.std(g))
        # Since max/p99 >= mean mathematically, exact p99 is only needed when mean < 12.
        p99_global[t] = float(np.percentile(g, 99)) if mu_t < 12.0 else mu_t
        ent_global[t] = _compute_shannon_entropy(g)
        hi_ratio[t] = float(np.mean(g >= 245.0))
        lo_ratio[t] = float(np.mean(g <= 10.0))

        lap, gx, gy = _laplacian_and_sobel_ksize3(g)
        grad_map = lap * lap + cfg.grad_sobel_weight * (gx * gx + gy * gy)
        sh_global[t] = float(np.var(lap))

        tiles_g = g[:ch, :cw].reshape(cfg.grid_rows, th, cfg.grid_cols, tw).transpose(0, 2, 1, 3).reshape(n_tiles, th, tw)
        tiles_e = grad_map[:ch, :cw].reshape(cfg.grid_rows, th, cfg.grid_cols, tw).transpose(0, 2, 1, 3).reshape(n_tiles, th, tw)
        tile_mu[t] = tiles_g.mean(axis=(1, 2))
        tile_sd[t] = tiles_g.std(axis=(1, 2))
        tile_en[t] = tiles_e.mean(axis=(1, 2))

        if t > 0:
            diff_l1[t] = float(np.mean(np.abs(g - grays[t - 1].astype(np.float32, copy=False))))

    return {
        "mu_global": mu_global,
        "sd_global": sd_global,
        "p99_global": p99_global,
        "ent_global": ent_global,
        "sh_global": sh_global,
        "hi_ratio": hi_ratio,
        "lo_ratio": lo_ratio,
        "tile_mu": tile_mu,
        "tile_sd": tile_sd,
        "tile_en": tile_en,
        "diff_l1": diff_l1,
    }


def _score_blackout_and_freeze(
    feats: dict[str, np.ndarray],
    fps: float,
    cfg: BlockQAConfig,
    *,
    check_freeze: bool = True,
) -> np.ndarray:
    """Detect signal blackouts and active-motion buffer freezes."""
    mu_g = feats["mu_global"]
    sd_g = feats["sd_global"]
    p99_g = feats["p99_global"]
    diff_l1 = feats["diff_l1"]
    n = len(mu_g)

    moving_idx = np.where(diff_l1 > cfg.motion_onset_diff)[0]
    motion_start = int(moving_idx[0]) if len(moving_idx) > 4 else 0

    a_freeze = np.zeros(n, dtype=np.float64)
    min_freeze_run = max(cfg.freeze_min_frames, int(round(cfg.freeze_min_sec * max(1.0, fps))))
    run_len = 0
    pre_freeze_motion = 0.0

    for t in range(n):
        is_blackout = (
            mu_g[t] < cfg.blackout_mean_max
            and sd_g[t] < cfg.blackout_std_max
            and p99_g[t] < cfg.blackout_p99_max
        )
        if is_blackout:
            a_freeze[t] = max(a_freeze[t], 1.5 + (cfg.blackout_mean_max - mu_g[t]) * 0.15)
            run_len = 0
        elif check_freeze and t >= max(1, motion_start):
            if diff_l1[t] < cfg.freeze_diff_max:
                if run_len == 0:
                    pre_freeze_motion = float(np.max(diff_l1[max(0, t - 4) : t]))
                run_len += 1
                if run_len >= min_freeze_run and (
                    pre_freeze_motion >= cfg.pre_freeze_motion_min or run_len >= min_freeze_run * 2
                ):
                    sc = 1.0 + 0.16 * (run_len - min_freeze_run)
                    for k in range(t - run_len + 1, t + 1):
                        a_freeze[k] = max(a_freeze[k], sc)
                else:
                    a_freeze[t] = max(a_freeze[t], 0.60 * (run_len / float(min_freeze_run)))
            else:
                run_len = 0
    return a_freeze


def _score_moving_view_blur_and_occ(
    *,
    tile_sd_t: np.ndarray,
    tile_en_t: np.ndarray,
    sh_t: float,
    sd_t: float,
    med_sd: float,
    ref_med_topk: float,
    s_global: float,
    luma_shift: float,
    d_hi: float,
    a_exp_t: float,
    cfg: BlockQAConfig,
) -> tuple[float, float]:
    """Coordinate-invariant blur & near-lens occlusion scoring for moving (e.g. wrist/ego) cameras."""
    k = min(cfg.active_tile_count, int(tile_en_t.size))
    top_en_sum = float(np.sum(np.sort(tile_en_t)[-k:])) if k > 0 else 0.0
    blur_sc = 0.0
    if (
        ref_med_topk >= cfg.blur_ref_energy_min
        and sh_t < cfg.moving_blur_abs_sharp_max
        and abs(s_global) < cfg.blur_max_global_shift
        and abs(luma_shift) < cfg.blur_max_luma_shift
    ):
        focus_ret = top_en_sum / ref_med_topk
        blur_sc = max(
            0.0,
            (cfg.blur_retention_start - focus_ret) / (cfg.blur_retention_start - cfg.blur_retention_full),
        )

    occ_sc = 0.0
    sd_ratio = sd_t / max(med_sd, 4.5)
    flat_frac = float(np.mean((tile_sd_t < 10.0) & (tile_en_t < cfg.occ_energy_cap)))
    if sh_t < cfg.moving_occ_sharp_max and sd_ratio < cfg.moving_occ_sd_ratio_max and flat_frac >= 0.70:
        occ_sc = 2.0 + ((cfg.moving_occ_sd_ratio_max - sd_ratio) / 0.10) + ((cfg.moving_occ_sharp_max - sh_t) / 40.0)
        if a_exp_t >= 1.0 and d_hi >= cfg.exp_over_hi_min:
            occ_sc *= cfg.occ_exp_suppress
    return blur_sc, occ_sc


def _score_block_qa_frames(
    feats: dict[str, np.ndarray],
    a_freeze: np.ndarray,
    cfg: BlockQAConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score per-frame exposure drift, active-tile blur, and near-lens occlusion."""
    n = len(a_freeze)
    valid_mask = a_freeze < 1.0
    if not np.any(valid_mask):
        valid_mask = np.ones(n, dtype=bool)

    mu_global = feats["mu_global"]
    sd_global = feats["sd_global"]
    sh_global = feats["sh_global"]
    hi_ratio = feats["hi_ratio"]
    lo_ratio = feats["lo_ratio"]
    ent_global = feats["ent_global"]
    tile_mu = feats["tile_mu"]
    tile_sd = feats["tile_sd"]
    tile_en = feats["tile_en"]

    med_mu = float(np.median(mu_global[valid_mask]))
    med_sd = float(np.median(sd_global[valid_mask]))
    med_hi = float(np.median(hi_ratio[valid_mask]))
    med_lo = float(np.median(lo_ratio[valid_mask]))
    med_ent = float(np.median(ent_global[valid_mask]))

    med_tile_mu = np.median(tile_mu[valid_mask], axis=0)
    mad_tile_mu = 1.4826 * np.median(np.abs(tile_mu[valid_mask] - med_tile_mu), axis=0)
    med_tile_sd = np.median(tile_sd[valid_mask], axis=0)
    med_tile_en = np.median(tile_en[valid_mask], axis=0)
    q75_tile_en = np.percentile(tile_en[valid_mask], 75, axis=0)
    k_act = min(cfg.active_tile_count, tile_en.shape[1])
    active_tiles = np.argsort(q75_tile_en)[-k_act:]
    ref_med_active = float(np.sum(med_tile_en[active_tiles])) + 1e-4

    # Detect non-stationary moving viewpoints (e.g. wrist/ego cameras) where fixed (r,c) tile medians do not track one surface
    moving_view = (
        float(np.median(mad_tile_mu)) >= cfg.moving_view_mad_med
        and float(np.percentile(mad_tile_mu, 75)) >= cfg.moving_view_mad_p75
    )
    ref_med_topk = (
        float(np.median(np.sum(np.sort(tile_en[valid_mask], axis=1)[:, -k_act:], axis=1))) + 1e-4
        if moving_view
        else ref_med_active
    )

    a_exp = np.zeros(n, dtype=np.float64)
    a_occ = np.zeros(n, dtype=np.float64)
    a_blur = np.zeros(n, dtype=np.float64)

    for t in range(n):
        if a_freeze[t] >= 1.0:
            continue
        tile_delta = tile_mu[t] - med_tile_mu
        s_pos = max(0.0, float(np.percentile(tile_delta, cfg.shift_low_pct)))
        s_neg = min(0.0, float(np.percentile(tile_delta, cfg.shift_high_pct)))
        s_global = s_pos + s_neg
        local_residual = tile_delta - s_global

        d_hi = max(0.0, hi_ratio[t] - med_hi)
        d_lo = max(0.0, lo_ratio[t] - med_lo)
        luma_shift = mu_global[t] - med_mu
        ent_drop = max(0.0, (med_ent - ent_global[t]) / max(0.4, med_ent))

        over_sc = 0.0
        if s_pos > cfg.exp_shift_min or d_hi > cfg.exp_over_hi_min:
            over_sc = max(
                d_hi / cfg.exp_over_hi_scale,
                (max(0.0, s_pos - cfg.exp_shift_min) / 15.0) * (0.75 + 1.8 * d_hi + 0.8 * ent_drop),
                (max(0.0, luma_shift - cfg.exp_luma_min) / 25.0) * (0.65 + 2.0 * d_hi + ent_drop),
            )
        under_sc = 0.0
        if (s_neg < -cfg.exp_shift_min or luma_shift < -(cfg.exp_luma_min + 0.5)) and med_mu >= cfg.exp_under_base_min:
            under_sc = max(
                d_lo / cfg.exp_under_lo_scale,
                (max(0.0, abs(s_neg) - cfg.exp_shift_min) / 14.5) * (0.75 + 1.6 * d_lo + 0.8 * ent_drop),
                (max(0.0, abs(luma_shift) - cfg.exp_luma_min) / 27.0) * (0.65 + 1.8 * d_lo + ent_drop),
            )
        a_exp[t] = float(max(over_sc, under_sc))

        if moving_view:
            b_sc, o_sc = _score_moving_view_blur_and_occ(
                tile_sd_t=tile_sd[t],
                tile_en_t=tile_en[t],
                sh_t=float(sh_global[t]),
                sd_t=float(sd_global[t]),
                med_sd=med_sd,
                ref_med_topk=ref_med_topk,
                s_global=s_global,
                luma_shift=luma_shift,
                d_hi=d_hi,
                a_exp_t=a_exp[t],
                cfg=cfg,
            )
            a_blur[t], a_occ[t] = float(b_sc), float(o_sc)
            continue

        active_rets = tile_en[t, active_tiles] / np.maximum(med_tile_en[active_tiles], 12.0)
        focus_ret = float(np.sum(tile_en[t, active_tiles])) / ref_med_active
        q75_active_ret = float(np.percentile(active_rets, 75))
        if (
            ref_med_active >= cfg.blur_ref_energy_min
            and abs(s_global) < cfg.blur_max_global_shift
            and abs(luma_shift) < cfg.blur_max_luma_shift
        ):
            a_blur[t] = max(
                0.0,
                (cfg.blur_retention_start - focus_ret) / (cfg.blur_retention_start - cfg.blur_retention_full),
            )

        z_local = np.abs(local_residual) / np.maximum(mad_tile_mu, cfg.occ_mad_floor)
        struct_ret = np.minimum(
            tile_sd[t] / np.maximum(med_tile_sd, 4.5),
            tile_en[t] / np.maximum(med_tile_en, 12.0),
        )
        defocus_gate = np.clip((cfg.occ_energy_cap - tile_en[t]) / cfg.occ_energy_scale, 0.0, 1.0)
        tile_occ_ev = (
            np.maximum(0.0, (z_local - cfg.occ_z_start) / cfg.occ_z_scale)
            * np.maximum(0.0, (cfg.occ_struct_start - struct_ret) / cfg.occ_struct_scale)
            * defocus_gate
        )
        top_occ = float(np.mean(np.sort(tile_occ_ev)[-cfg.occ_top_tiles :]))
        if abs(luma_shift) < 4.5 and q75_active_ret < 0.58 and a_blur[t] >= 0.85:
            top_occ *= cfg.occ_blur_suppress
        elif a_exp[t] >= 1.0 and abs(s_global) > cfg.exp_shift_min:
            top_occ *= cfg.occ_exp_suppress
        a_occ[t] = float(top_occ)

    return a_exp, a_occ, a_blur


def evaluate_block_qa_gate(
    grays: list[np.ndarray],
    fps: float = 30.0,
    config: BlockQAConfig = DEFAULT_BLOCK_QA_CONFIG,
    *,
    check_freeze: bool = True,
) -> dict[str, Any]:
    """Run pure-NumPy 4x4 active-tile quality assessment on a sequence of grayscale frames."""
    n = len(grays)
    if n == 0:
        return {
            "has_defect": False,
            "seq_score": 0.0,
            "dominant_defect": "clean",
            "defect_types": [],
            "flagged_frames": {},
            "clean_indices": [],
            "frame_scores": np.zeros(0, dtype=np.float64),
            "sharpness_curve": np.zeros(0, dtype=np.float64),
            "timeline": [],
        }

    feats = _compute_block_qa_features(grays, config)
    a_freeze = _score_blackout_and_freeze(feats, fps, config, check_freeze=check_freeze)
    a_exp, a_occ, a_blur = _score_block_qa_frames(feats, a_freeze, config)
    frame_scores = np.maximum.reduce([a_freeze, a_exp, a_occ, a_blur])

    timeline: list[dict[str, Any]] = []
    flagged_frames: dict[int, list[str]] = {}
    defect_counts: dict[str, int] = {}
    defect_mass: dict[str, float] = {}
    clean_indices: list[int] = []
    names_4 = ("blackout_freeze", "exposure_drift", "near_lens_occlusion", "motion_blur")

    for t in range(n):
        subs = [a_freeze[t], a_exp[t], a_occ[t], a_blur[t]]
        best_k = int(np.argmax(subs))
        flags: list[str] = []
        if subs[best_k] >= 1.0:
            lbl = names_4[best_k]
            flags.append(lbl)
            defect_counts[lbl] = defect_counts.get(lbl, 0) + 1
            defect_mass[lbl] = defect_mass.get(lbl, 0.0) + float(subs[best_k])

        timeline.append({
            "frame_index": t,
            "mean_luma": round(float(feats["mu_global"][t]), 2),
            "sharpness": round(float(feats["sh_global"][t]), 2),
            "anomaly_score": round(float(frame_scores[t]), 3),
            "sub_scores": {
                "blur": round(float(a_blur[t]), 3),
                "occlusion": round(float(a_occ[t]), 3),
                "exposure": round(float(a_exp[t]), 3),
                "freeze": round(float(a_freeze[t]), 3),
            },
            "flags": flags,
        })
        if flags:
            flagged_frames[t] = flags
        else:
            clean_indices.append(t)

    min_confirm = 2 if n >= 40 else 1
    confirmed = sorted(d for d, cnt in defect_counts.items() if cnt >= min_confirm)
    dominant_defect = (
        max(confirmed, key=lambda d: (defect_counts.get(d, 0), defect_mass.get(d, 0.0)))
        if confirmed
        else "clean"
    )
    k_top = 2 if n >= 40 else 1
    seq_score = float(np.sort(frame_scores)[-k_top])

    return {
        "has_defect": len(confirmed) > 0,
        "seq_score": round(seq_score, 4),
        "dominant_defect": dominant_defect,
        "defect_types": confirmed,
        "flagged_frames": flagged_frames,
        "clean_indices": clean_indices,
        "frame_scores": frame_scores,
        "sharpness_curve": feats["sh_global"],
        "timeline": timeline,
    }
