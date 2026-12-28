"""Motion-inflection keyframe sampling and lightweight Pillow/NumPy visual descriptors."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


def _sobel_mag_gray(gray: np.ndarray) -> np.ndarray:
    p = np.pad(gray.astype(np.float32, copy=False), 1, mode="reflect")
    gx = (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    return np.hypot(gx, gy)


def compute_lightweight_visual_embeddings(frame_jpegs: list[bytes]) -> np.ndarray:
    """Decode JPEG bytes into L2-normalized 768-D (16x12 RGB+Sobel) descriptors via Pillow + NumPy."""
    if not frame_jpegs:
        return np.zeros((0, 768), dtype=np.float32)
    vecs: list[np.ndarray] = []
    for raw in frame_jpegs:
        if not raw:
            vecs.append(np.zeros(768, dtype=np.float32))
            continue
        try:
            with Image.open(io.BytesIO(raw)) as im:
                rgb = np.asarray(im.convert("RGB").resize((16, 12), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
        except (OSError, ValueError, Image.DecompressionBombError):
            vecs.append(np.zeros(768, dtype=np.float32))
            continue
        mag = _sobel_mag_gray(gray) * 0.5
        feat = np.concatenate([rgb.ravel(), mag.ravel()], axis=0)
        feat /= float(np.linalg.norm(feat)) + 1e-8
        vecs.append(feat.astype(np.float32, copy=False))
    return np.stack(vecs, axis=0)


def _snap_to_clean_idx(
    target_idx: int,
    clean_set: set[int],
    sharpness: np.ndarray,
    n_frames: int,
    window: int,
) -> int:
    target = max(0, min(n_frames - 1, int(target_idx)))
    if target in clean_set:
        return target
    candidates = [c for c in clean_set if abs(c - target) <= window] or sorted(clean_set)
    if not candidates:
        return target
    max_sh = max(1.0, float(np.percentile(sharpness, 95))) if len(sharpness) > 0 else 1.0
    return int(min(candidates, key=lambda c: abs(c - target) - 2.5 * (float(sharpness[c]) / max_sh)))


def _dedup_targets_distance(raw_targets: list[int], n: int, k: int) -> list[int]:
    chosen: list[int] = []
    used: set[int] = set()
    all_idx = set(range(n))
    zero_sharp = np.zeros(n, dtype=np.float64)
    for tgt in raw_targets:
        t_c = max(0, min(n - 1, int(tgt)))
        avail = (all_idx - used) if len(all_idx - used) >= k else all_idx
        picked = _snap_to_clean_idx(t_c, avail, zero_sharp, n, n)
        chosen.append(picked)
        used.add(picked)
    chosen = sorted(set(chosen))
    while len(chosen) < min(k, n):
        rem = [i for i in range(n) if i not in chosen]
        if not rem:
            break
        best_c = max(rem, key=lambda c: min(abs(c - s) for s in chosen))
        chosen.append(int(best_c))
        chosen.sort()
    return chosen[:k]


def _substitute_flagged_locally(
    base_targets: list[int],
    clean_set: set[int],
    sharp: np.ndarray,
    n: int,
    k: int,
    snap_win: int,
) -> list[int]:
    if len(clean_set) >= n:
        return list(base_targets[:k])
    kept = [t for t in base_targets if t in clean_set]
    used: set[int] = set(kept)
    replaced = list(kept)
    for tgt in base_targets:
        if tgt in clean_set:
            continue
        avail = (clean_set - used) if (clean_set - used) else clean_set
        sub_idx = _snap_to_clean_idx(tgt, avail, sharp, n, snap_win)
        if sub_idx not in used:
            replaced.append(sub_idx)
            used.add(sub_idx)
    replaced = sorted(set(replaced))
    while len(replaced) < min(k, n):
        pool = sorted(clean_set - set(replaced)) or [i for i in range(n) if i not in replaced]
        if not pool:
            break
        best_c = max(pool, key=lambda c: min(abs(c - s) for s in replaced))
        replaced.append(int(best_c))
        replaced.sort()
    return replaced[:k]


def _compute_motion_speed_curve(
    n: int,
    *,
    state: np.ndarray | None,
    action: np.ndarray | None,
    visual_embeds: np.ndarray | None,
) -> np.ndarray:
    parts: list[np.ndarray] = []

    if visual_embeds is not None and visual_embeds.ndim == 2 and visual_embeds.shape[0] == n:
        work = np.nan_to_num(visual_embeds.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        v_vis = np.zeros(n, dtype=np.float64)
        v_vis[1:] = np.linalg.norm(work[1:] - work[:-1], axis=1)
        valid_vis = v_vis[1:]
        v_scale = max(1e-6, float(np.percentile(valid_vis, 95))) if len(valid_vis) > 0 else 1.0
        parts.append(v_vis / v_scale)

    mat = None
    if state is not None and state.ndim == 2 and state.shape[0] == n and state.shape[1] >= 1:
        mat = state
    elif action is not None and action.ndim == 2 and action.shape[0] == n and action.shape[1] >= 1:
        mat = action
    if mat is not None:
        arr = np.nan_to_num(mat.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        j_vel = np.linalg.norm(np.diff(arr, axis=0, prepend=arr[:1]), axis=1)
        j_scale = max(1e-6, float(np.percentile(j_vel, 95)))
        parts.append(j_vel / j_scale)

    if not parts:
        return np.ones(n, dtype=np.float64)
    if len(parts) == 2:
        return 0.50 * parts[0] + 0.50 * parts[1]
    return parts[0]


def select_motion_inflection_indices(
    n_frames: int,
    *,
    k: int = 9,
    fps: float = 30.0,
    state: np.ndarray | None = None,
    action: np.ndarray | None = None,
    visual_embeds: np.ndarray | None = None,
    clean_indices: list[int] | None = None,
    sharpness: np.ndarray | None = None,
) -> dict[str, Any]:
    """Select K chronological keyframes bracketing grasp and release deceleration valleys."""
    n = int(n_frames)
    k_eff = max(1, int(k))
    if n <= 0:
        return {"indices": [], "heuristic_cuts": []}
    if n <= k_eff:
        c1 = max(1, n // 3)
        c2 = max(c1 + 1, (2 * n) // 3) if n >= 3 else max(1, n - 1)
        return {"indices": list(range(n)), "heuristic_cuts": [c1, c2, min(n - 1, c2 + 1)] if n >= 4 else [c1]}

    clean_set = {max(0, min(n - 1, int(i))) for i in clean_indices} if clean_indices else set(range(n))
    use_qa = clean_indices is not None and 0 < len(clean_set) < n
    if not clean_set:
        clean_set = set(range(n))
    sharp_arr = (
        np.asarray(sharpness, dtype=np.float64)
        if (sharpness is not None and len(sharpness) == n)
        else np.zeros(n, dtype=np.float64)
    )

    safe_fps = max(1.0, float(fps or 30.0))
    snap_win = max(6, int(round(0.85 * safe_fps)))
    if n < 7:
        c1 = max(1, n // 3)
        c2 = max(c1 + 1, (2 * n) // 3)
        c3 = min(n - 1, c2 + 1)
        raw_targets = [0, n // 2, n - 1] if k_eff == 3 else [int(round(v)) for v in np.linspace(0, n - 1, k_eff)]
        base_targets = _dedup_targets_distance(raw_targets, n, k_eff)
        selected = _substitute_flagged_locally(base_targets, clean_set, sharp_arr, n, k_eff, snap_win) if use_qa else base_targets
        return {"indices": selected, "heuristic_cuts": [c1, c2, c3]}

    speed_raw = _compute_motion_speed_curve(
        n,
        state=state,
        action=action,
        visual_embeds=visual_embeds,
    )
    win = max(3, int(round(0.25 * safe_fps)) | 1)
    speed = np.convolve(speed_raw, np.ones(win) / float(win), mode="same")

    active_rel = np.where(speed >= 0.16)[0]
    t_on = int(active_rel[0]) if len(active_rel) >= 4 else int(n * 0.08)
    t_off = int(active_rel[-1]) if len(active_rel) >= 4 else int(n * 0.92)
    span = max(max(8, k_eff), t_off - t_on)

    w1_lo = min(n - 6, t_on + int(span * 0.18))
    w1_hi = min(n - 4, max(w1_lo + 3, t_on + int(span * 0.48)))
    w1_hi = max(w1_lo + 1, min(n - 4, w1_hi))
    t_grasp = w1_lo + int(np.argmin(speed[w1_lo:w1_hi]))

    gap_min = max(3, int(0.15 * safe_fps))
    w2_lo = min(n - 4, max(t_grasp + gap_min, t_grasp + int(span * 0.20)))
    w2_hi = min(n - 2, max(w2_lo + 3, t_on + int(span * 0.86)))
    w2_hi = max(w2_lo + 1, min(n - 1, w2_hi))
    t_place = w2_lo + int(np.argmin(speed[w2_lo:w2_hi]))

    half_rel = max(2, int(round(0.22 * safe_fps)))
    t_rel_start = max(t_grasp + 2, t_place - half_rel)
    t_rel_end = min(n - 2, t_place + half_rel)
    tail_anchor = (t_rel_end + max(t_rel_end + 1, n - 1)) // 2 if (n - 1 - t_rel_end) > int(0.25 * n) else t_rel_end

    if k_eff == 9:
        raw_targets = [
            0,
            max(1, (t_on + t_grasp) // 2),
            max(2, t_grasp - max(2, half_rel)),
            min(n - 5, t_grasp + max(2, half_rel)),
            (t_grasp + t_rel_start) // 2,
            t_rel_start,
            t_place,
            tail_anchor,
            n - 1,
        ]
    elif k_eff == 4:
        raw_targets = [0, t_grasp, (t_grasp + t_place) // 2, n - 1]
    elif k_eff == 3:
        raw_targets = [0, t_grasp, n - 1]
    else:
        cum_arc = np.cumsum(np.maximum(speed, 0.08))
        goals = np.linspace(cum_arc[0], cum_arc[-1], k_eff)
        raw_targets = [int(np.searchsorted(cum_arc, g_val)) for g_val in goals]

    base_targets = _dedup_targets_distance(raw_targets, n, k_eff)
    selected = _substitute_flagged_locally(base_targets, clean_set, sharp_arr, n, k_eff, snap_win) if use_qa else base_targets
    return {
        "indices": selected,
        "heuristic_cuts": [int(t_grasp), int(t_rel_start), int(t_rel_end)],
    }


def _resolve_grid_shape(count: int, grid_shape: tuple[int, int] | None) -> tuple[int, int]:
    if grid_shape is not None:
        return max(1, int(grid_shape[0])), max(1, int(grid_shape[1]))
    if count == 3:
        return (1, 3)
    return (3, 3) if count > 4 else (2, 2)


def build_episode_montage_jpeg(
    frame_jpegs: list[bytes],
    frame_indices: list[int],
    *,
    tile_w: int = 320,
    tile_h: int = 240,
    grid_shape: tuple[int, int] | None = None,
) -> bytes:
    """Compose chronological keyframes into a labeled JPEG grid (1x3 for 3 frames, 2x2 for <=4, 3x3 for >4)."""
    rows, cols = _resolve_grid_shape(len(frame_jpegs), grid_shape)
    cap = rows * cols
    canvas = Image.new("RGB", (tile_w * cols, tile_h * rows), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    valid_count = 0
    for slot in range(min(cap, len(frame_jpegs))):
        raw = frame_jpegs[slot]
        if not raw:
            continue
        r, c = divmod(slot, cols)
        ox, oy = c * tile_w, r * tile_h
        try:
            with Image.open(io.BytesIO(raw)) as im:
                rgb = im.convert("RGB").resize((tile_w, tile_h), Image.Resampling.BILINEAR)
                canvas.paste(rgb, (ox, oy))
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
        draw.rectangle([ox, oy, ox + tile_w - 1, oy + tile_h - 1], outline=(45, 55, 72), width=1)
        f_num = frame_indices[slot] if slot < len(frame_indices) else slot
        show_slot_tag = cap > 4 or cap == 3
        label = f"T{slot + 1} #{f_num}" if show_slot_tag else f"#{f_num}"
        badge_w = 88 if show_slot_tag else 60
        draw.rectangle([ox + 6, oy + 6, ox + 6 + badge_w, oy + 26], fill=(15, 23, 42))
        draw.text((ox + 11, oy + 10), label, fill=(248, 250, 252))
        valid_count += 1
    if valid_count == 0:
        raise ValueError("未能解码任何有效关键帧，无法生成 VLM 拼图")
    out = io.BytesIO()
    canvas.save(out, format="JPEG", quality=82)
    return out.getvalue()


def find_bimanual_handoff_dp(
    left_energy: np.ndarray,
    right_energy: np.ndarray,
    *,
    fps: float = 30.0,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    """Exact O(T) 2-state change-point DP locating the Left-to-Right bimanual handoff frame."""
    n = min(len(left_energy), len(right_energy))
    if n <= 2:
        return max(0, n // 2)

    def _smooth_z(arr: np.ndarray) -> np.ndarray:
        x = np.nan_to_num(np.asarray(arr[:n], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        win = max(3, int(round(0.35 * max(1.0, float(fps or 30.0)))) | 1)
        if win > n:
            win = max(1, n - (1 - n % 2))
        sm = np.convolve(x, np.ones(win, dtype=np.float64) / float(win), mode="same") if win > 1 else x
        mu = float(np.mean(sm))
        sd = float(np.std(sm))
        return (sm - mu) / max(sd, 1e-6)

    contrast = _smooth_z(left_energy) - _smooth_z(right_energy)
    lo_i = max(1, int(round(0.15 * n))) if lo is None else max(1, min(n - 2, int(lo)))
    hi_i = min(n - 1, int(round(0.85 * n))) if hi is None else max(lo_i + 1, min(n - 1, int(hi)))
    seg = contrast[lo_i:hi_i]
    if seg.size < 2:
        return (lo_i + hi_i) // 2
    cs = np.cumsum(seg)
    return int(lo_i + int(np.argmax(2.0 * cs - cs[-1])))
