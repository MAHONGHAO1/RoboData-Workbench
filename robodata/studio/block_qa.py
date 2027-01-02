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
    moving_blur_retention_start: float = 0.62
    moving_blur_retention_full: float = 0.42
    moving_blur_peak_tile_ret_max: float = 0.65
    moving_occ_sd_ratio_max: float = 0.42
    moving_occ_sharp_max: float = 120.0


DEFAULT_BLOCK_QA_CONFIG = BlockQAConfig()


def _compute_shannon_entropy_batch(q_batch: np.ndarray) -> np.ndarray:
    n = q_batch.shape[0]
    inv_size = 1.0 / float(q_batch[0].size)
    out = np.zeros(n, dtype=np.float64)
    for t in range(n):
        hist = np.bincount(q_batch[t].ravel(), minlength=32)
        p = hist[hist > 0].astype(np.float64) * inv_size
        out[t] = float(-np.sum(p * np.log2(p)))
    return out


def _compute_grad_map_and_sharpness(
    stack: np.ndarray,
    sobel_weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    """In-place 3x3 reflect-padded Laplacian + Sobel energy to minimize heap churn across threads."""
    p = np.pad(stack, ((0, 0), (1, 1), (1, 1)), mode="reflect")
    buf = np.empty_like(stack)
    tmp = np.empty_like(stack)

    # Laplacian: 2*(NW+NE+SW+SE) - 8*C
    np.add(p[:, :-2, :-2], p[:, :-2, 2:], out=buf)
    buf += p[:, 2:, :-2]
    buf += p[:, 2:, 2:]
    buf *= np.float32(2.0)
    np.multiply(p[:, 1:-1, 1:-1], np.float32(8.0), out=tmp)
    buf -= tmp
    lap_mean = buf.mean(axis=(1, 2), dtype=np.float64)
    grad_map = np.multiply(buf, buf, out=tmp)  # grad_map aliases tmp = lap^2
    lap_sq_mean = grad_map.mean(axis=(1, 2), dtype=np.float64)
    sh_global = np.maximum(0.0, lap_sq_mean - lap_mean * lap_mean)

    # Sobel gx: (NE + 2*E + SE) - (NW + 2*W + SW)
    np.multiply(p[:, 1:-1, 2:], np.float32(2.0), out=buf)
    buf += p[:, :-2, 2:]
    buf += p[:, 2:, 2:]
    buf -= p[:, :-2, :-2]
    buf -= p[:, 2:, :-2]
    buf -= p[:, 1:-1, :-2]
    buf -= p[:, 1:-1, :-2]
    buf *= buf
    buf *= np.float32(sobel_weight)
    grad_map += buf

    # Sobel gy: (SW + 2*S + SE) - (NW + 2*N + NE)
    np.multiply(p[:, 2:, 1:-1], np.float32(2.0), out=buf)
    buf += p[:, 2:, :-2]
    buf += p[:, 2:, 2:]
    buf -= p[:, :-2, :-2]
    buf -= p[:, :-2, 2:]
    buf -= p[:, :-2, 1:-1]
    buf -= p[:, :-2, 1:-1]
    buf *= buf
    buf *= np.float32(sobel_weight)
    grad_map += buf
    return grad_map, sh_global


def _compute_block_qa_features(grays: list[np.ndarray], cfg: BlockQAConfig) -> dict[str, np.ndarray]:
    stack = np.asarray(grays, dtype=np.float32)
    n, h, w = stack.shape
    th, tw = max(1, h // cfg.grid_rows), max(1, w // cfg.grid_cols)
    n_tiles = cfg.grid_rows * cfg.grid_cols
    ch, cw = cfg.grid_rows * th, cfg.grid_cols * tw

    stack_sq = stack * stack
    mu_global = stack.mean(axis=(1, 2), dtype=np.float64)
    sd_global = np.sqrt(np.maximum(0.0, stack_sq.mean(axis=(1, 2), dtype=np.float64) - mu_global * mu_global))
    p99_global = mu_global.copy()
    for t in np.flatnonzero(mu_global < 12.0):
        p99_global[int(t)] = float(np.percentile(stack[int(t)], 99))

    q_batch = np.clip(stack, 0.0, 255.0).astype(np.uint8) >> 3
    ent_global = _compute_shannon_entropy_batch(q_batch)
    hi_ratio = np.mean(stack >= 245.0, axis=(1, 2), dtype=np.float64)
    lo_ratio = np.mean(stack <= 10.0, axis=(1, 2), dtype=np.float64)

    grad_map, sh_global = _compute_grad_map_and_sharpness(stack, cfg.grad_sobel_weight)

    tiles_g = stack[:, :ch, :cw].reshape(n, cfg.grid_rows, th, cfg.grid_cols, tw)
    tiles_g2 = stack_sq[:, :ch, :cw].reshape(n, cfg.grid_rows, th, cfg.grid_cols, tw)
    tiles_e = grad_map[:, :ch, :cw].reshape(n, cfg.grid_rows, th, cfg.grid_cols, tw)
    tile_mu = tiles_g.mean(axis=(2, 4), dtype=np.float64).reshape(n, n_tiles)
    tile_sq_mu = tiles_g2.mean(axis=(2, 4), dtype=np.float64).reshape(n, n_tiles)
    tile_sd = np.sqrt(np.maximum(0.0, tile_sq_mu - tile_mu * tile_mu))
    tile_en = tiles_e.mean(axis=(2, 4), dtype=np.float64).reshape(n, n_tiles)

    diff_l1 = np.zeros(n, dtype=np.float64)
    if n > 1:
        diff_buf = np.subtract(stack[1:], stack[:-1], out=stack_sq[:-1])
        np.abs(diff_buf, out=diff_buf)
        diff_l1[1:] = diff_buf.mean(axis=(1, 2), dtype=np.float64)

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
    ref_med_peak_tile: float,
    s_global: float,
    luma_shift: float,
    d_hi: float,
    a_exp_t: float,
    cfg: BlockQAConfig,
) -> tuple[float, float]:
    """Coordinate-invariant blur & near-lens occlusion scoring for moving (e.g. wrist/ego) cameras."""
    k = min(cfg.active_tile_count, int(tile_en_t.size))
    top_en_sum = float(np.sum(np.sort(tile_en_t)[-k:])) if k > 0 else 0.0
    peak_ret = (float(np.max(tile_en_t)) / ref_med_peak_tile) if (tile_en_t.size > 0 and ref_med_peak_tile > 1e-4) else 0.0
    blur_sc = 0.0
    if (
        ref_med_topk >= cfg.blur_ref_energy_min
        and sh_t < cfg.moving_blur_abs_sharp_max
        and peak_ret < cfg.moving_blur_peak_tile_ret_max
        and abs(s_global) < cfg.blur_max_global_shift
        and abs(luma_shift) < cfg.blur_max_luma_shift
    ):
        focus_ret = top_en_sum / ref_med_topk
        blur_sc = max(
            0.0,
            (cfg.moving_blur_retention_start - focus_ret)
            / (cfg.moving_blur_retention_start - cfg.moving_blur_retention_full),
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
    med_sh = float(np.median(sh_global[valid_mask]))
    med_hi = float(np.median(hi_ratio[valid_mask]))
    med_lo = float(np.median(lo_ratio[valid_mask]))
    med_ent = float(np.median(ent_global[valid_mask]))

    med_tile_mu = np.median(tile_mu[valid_mask], axis=0)
    tile_delta_all = tile_mu - med_tile_mu
    shift_pcts = np.percentile(tile_delta_all, [cfg.shift_low_pct, cfg.shift_high_pct], axis=1)
    s_pos_all = np.maximum(0.0, shift_pcts[0])
    s_neg_all = np.minimum(0.0, shift_pcts[1])
    s_global_all = s_pos_all + s_neg_all
    # Illumination-compensated spatial MAD prevents stationary AE ramps from spoofing moving_view
    mad_tile_mu = 1.4826 * np.median(np.abs(tile_delta_all[valid_mask] - s_global_all[valid_mask, None]), axis=0)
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
    ref_med_peak_tile = (
        float(np.median(np.max(tile_en[valid_mask], axis=1))) + 1e-4
        if moving_view
        else 1.0
    )

    a_exp = np.zeros(n, dtype=np.float64)
    a_occ = np.zeros(n, dtype=np.float64)
    a_blur = np.zeros(n, dtype=np.float64)
    active_en_all = tile_en[:, active_tiles]
    active_rets_all = active_en_all / np.maximum(med_tile_en[active_tiles], 12.0)
    q75_active_all = np.percentile(active_rets_all, 75, axis=1)
    focus_ret_all = np.sum(active_en_all, axis=1) / ref_med_active
    mad_denom = np.maximum(mad_tile_mu, cfg.occ_mad_floor)
    sd_denom = np.maximum(med_tile_sd, 4.5)
    en_denom = np.maximum(med_tile_en, 12.0)

    for t in range(n):
        if a_freeze[t] >= 1.0:
            continue
        s_pos = float(s_pos_all[t])
        s_neg = float(s_neg_all[t])
        s_global = s_pos + s_neg
        local_residual = tile_delta_all[t] - s_global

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
                ref_med_peak_tile=ref_med_peak_tile,
                s_global=s_global,
                luma_shift=luma_shift,
                d_hi=d_hi,
                a_exp_t=a_exp[t],
                cfg=cfg,
            )
            a_blur[t], a_occ[t] = float(b_sc), float(o_sc)
            continue

        focus_ret = float(focus_ret_all[t])
        q75_active_ret = float(q75_active_all[t])
        if (
            ref_med_active >= cfg.blur_ref_energy_min
            and (med_sh <= 1e-4 or (float(sh_global[t]) / med_sh) < 0.55)
            and abs(s_global) < cfg.blur_max_global_shift
            and abs(luma_shift) < cfg.blur_max_luma_shift
        ):
            a_blur[t] = max(
                0.0,
                (cfg.blur_retention_start - focus_ret) / (cfg.blur_retention_start - cfg.blur_retention_full),
            )

        z_local = np.abs(local_residual) / mad_denom
        struct_ret = np.minimum(tile_sd[t] / sd_denom, tile_en[t] / en_denom)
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
