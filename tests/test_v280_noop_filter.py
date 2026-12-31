"""Unit tests for RoboData v2.8 mid-episode no-op frame filter (`robodata.studio.noop_filter`)."""

from __future__ import annotations

import numpy as np
import pytest

from robodata.studio.metrics import _empty_metrics, compute_quality_score
from robodata.studio.noop_filter import (
    build_mid_noop_issue,
    build_segment_pick_indices,
    detect_mid_noop_mask,
)
from robodata.studio.transforms import resample_indices

_LIBERO_ACTION_NAMES = ["dx", "dy", "dz", "drx", "dry", "drz", "gripper"]
_SO101_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


def _make_libero_delta_episode(
    n: int = 100,
    *,
    noop_spans: list[tuple[int, int]] = ((15, 24), (72, 81)),
    grip_flip_at: int = 50,
    grip_zero_window: tuple[int, int] | None = (47, 53),
    single_zero_at: int | None = 35,
) -> tuple[np.ndarray, np.ndarray]:
    """Build synthetic LIBERO 8D state + 7D delta EE action with controllable pauses & gripper actuation."""
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    # Smooth motion velocities starting/ending near 0
    envelope = np.sin(np.pi * t)
    action = np.zeros((n, 7), dtype=np.float64)
    action[:, 0] = 0.08 * envelope * np.cos(2.0 * np.pi * t)
    action[:, 1] = 0.06 * envelope * np.sin(3.0 * np.pi * t)
    action[:, 2] = 0.04 * envelope
    action[:, 3] = 0.02 * envelope * np.sin(2.0 * np.pi * t)
    action[:, 4] = -0.02 * envelope * np.cos(2.0 * np.pi * t)
    action[:, 5] = 0.03 * envelope
    # Keep endpoints non-trivial inside motion, near-zero at exact endpoints
    action[0, :6] = 0.0
    action[-1, :6] = 0.0

    # Ensure active moving frames stay well above delta_eps
    moving = np.max(np.abs(action[:, :6]), axis=1) < 1e-3
    action[moving, 2] = 0.03
    action[0, :6] = 0.0
    action[-1, :6] = 0.0

    action[:, 6] = -1.0
    action[grip_flip_at:, 6] = 1.0

    for r0, r1 in noop_spans:
        action[r0 : r1 + 1, :6] = 0.0
    if grip_zero_window is not None:
        g0, g1 = grip_zero_window
        action[g0 : g1 + 1, :6] = 0.0
    if single_zero_at is not None:
        action[single_zero_at, :6] = 0.0

    # Integrate 8D state: eef_pos[3] + axisangle[3] + gripper_qpos[2]
    state = np.zeros((n, 8), dtype=np.float64)
    state[1:, :6] = np.cumsum(action[:-1, :6], axis=0)
    grip_q = np.where(action[:, 6] > 0.0, 0.04, 0.0)
    state[:, 6] = grip_q
    state[:, 7] = -grip_q
    return state.astype(np.float32), action.astype(np.float32)


def _make_so101_position_episode(
    n: int = 120,
    *,
    stationary_span: tuple[int, int] | None = (25, 44),
    drift_span: tuple[int, int] | None = None,
    drift_step_rel: float = 0.003,
    grip_flip_at: int = 90,
    noise_std: float = 0.0,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Build synthetic SO-101 6D absolute-position state & lookahead action trajectory."""
    rng = np.random.default_rng(seed)
    steps = np.full(n - 1, 0.015, dtype=np.float64)
    if stationary_span is not None:
        s0, s1 = stationary_span
        steps[s0:s1] = 0.0
    if drift_span is not None:
        d0, d1 = drift_span
        # Temporary placeholder; rescaled below once total span is known
        steps[d0:d1] = 0.0

    prog = np.concatenate(([0.0], np.cumsum(steps)))
    prog = prog / max(float(prog[-1]), 1e-6)

    if drift_span is not None:
        d0, d1 = drift_span
        # Build exact per-step drift < abs_rel_eps yet cumulative drift > max_splice_drift_rel
        raw_steps = np.diff(prog)
        raw_steps[d0:d1] = drift_step_rel
        prog = np.concatenate(([0.0], np.cumsum(raw_steps)))
        prog = prog / max(float(prog[-1]), 1e-6)

    state = np.zeros((n, 6), dtype=np.float64)
    scales = [1.0, 0.85, 0.70, 0.60, 0.50]
    for j, sc in enumerate(scales):
        state[:, j] = sc * prog
    if noise_std > 0.0:
        state[:, :5] += rng.normal(0.0, noise_std, size=(n, 5))

    state[:, 5] = 0.0
    state[grip_flip_at:, 5] = 1.0
    action = np.vstack([state[1:], state[-1:]])
    return state.astype(np.float32), action.astype(np.float32)


def test_delta_ee_libero_drops_mid_noops_and_preserves_gripper_actuation():
    state, action = _make_libero_delta_episode(
        n=100,
        noop_spans=[(15, 24), (72, 81)],
        grip_flip_at=50,
        grip_zero_window=(47, 53),
        single_zero_at=35,
    )
    res = detect_mid_noop_mask(
        state,
        action,
        feature_names=_LIBERO_ACTION_NAMES,
        fps=20.0,
    )
    assert res["space"] == "delta"
    keep = res["keep_mask"]
    assert keep.dtype == np.bool_
    assert keep.shape == (100,)
    assert res["active_frames"] == 100
    assert res["spans"] == [[15, 24], [72, 81]]
    assert res["dropped_count"] == 20
    assert res["mid_noop_ratio"] == pytest.approx(0.20, abs=1e-6)
    assert not keep[15:25].any()
    assert not keep[72:82].any()
    # Gripper open->close frame (50) and zero-XYZ frames inside transition pad MUST stay preserved
    assert keep[47:54].all()
    # Isolated 1-frame zero-delta (< min_run=2) and endpoints remain kept
    assert bool(keep[35]) is True
    assert bool(keep[0]) is True
    assert bool(keep[99]) is True

    # Pure action-only Delta EE (state=None) without feature_names must also classify delta & protect gripper
    res_a_only = detect_mid_noop_mask(None, action, feature_names=None, fps=20.0)
    assert res_a_only["space"] == "delta"
    assert res_a_only["spans"] == [[15, 24], [72, 81]]
    assert res_a_only["keep_mask"][47:54].all()


def test_delta_ee_small_gripper_change_strictly_preserved():
    """Even a tiny continuous gripper change (>= 1e-3) with zero XYZ delta is never dropped."""
    state, action = _make_libero_delta_episode(
        n=100, noop_spans=[(20, 29)], grip_flip_at=70, grip_zero_window=None, single_zero_at=None
    )
    # Inject a small continuous gripper ramp (+0.005/step >= 1e-3) inside frames 24..26
    action[24, 6] = -0.995
    action[25, 6] = -0.990
    action[26, 6] = -0.985
    action[27:70, 6] = -0.985

    res = detect_mid_noop_mask(state, action, feature_names=_LIBERO_ACTION_NAMES, fps=20.0)
    assert res["space"] == "delta"
    # Frames 24, 25, 26 had |a_grip[t] - a_grip[t-1]| = 0.005 >= 1e-3 so MUST be preserved
    assert res["keep_mask"][24:27].all()
    # Remaining stationary sub-runs [20, 23] and [27, 29] are dropped
    assert res["spans"] == [[20, 23], [27, 29]]


def test_absolute_position_so101_stationary_dropped_and_drifting_preserved():
    # 1) Stationary pause -> detected and dropped, with gripper flip preserved
    s_stat, a_stat = _make_so101_position_episode(
        n=120, stationary_span=(25, 44), drift_span=None, grip_flip_at=90, noise_std=1e-4
    )
    res_stat = detect_mid_noop_mask(s_stat, a_stat, feature_names=_SO101_NAMES, fps=30.0)
    assert res_stat["space"] == "position"
    assert res_stat["dropped_count"] >= 15
    assert len(res_stat["spans"]) == 1
    r0, r1 = res_stat["spans"][0]
    assert 25 <= r0 <= 27 and 42 <= r1 <= 44
    assert res_stat["keep_mask"][85:95].all()
    assert bool(res_stat["keep_mask"][0]) and bool(res_stat["keep_mask"][-1])

    # Scale invariance (e.g. radians -> 100x degrees)
    res_scaled = detect_mid_noop_mask(s_stat * 100.0, a_stat * 100.0, feature_names=_SO101_NAMES, fps=30.0)
    assert res_scaled["space"] == "position"
    assert np.array_equal(res_scaled["keep_mask"], res_stat["keep_mask"])
    assert res_scaled["spans"] == res_stat["spans"]

    # 2) Slow drifting pause: per-step < abs_rel_eps (0.005), total drift > max_splice_drift_rel (0.02)
    s_drift, a_drift = _make_so101_position_episode(
        n=120, stationary_span=None, drift_span=(30, 52), drift_step_rel=0.0025, grip_flip_at=95
    )
    # Sanity check: cumulative drift across (30..52) is ~22 * 0.0025 = 0.055 > 0.02
    res_drift = detect_mid_noop_mask(s_drift, a_drift, feature_names=_SO101_NAMES, fps=30.0)
    assert res_drift["space"] == "position"
    assert res_drift["dropped_count"] == 0
    assert res_drift["spans"] == []
    assert res_drift["keep_mask"].all()

    # 3) Mixed episode: stationary pause [20..35] dropped while drifting pause [55..75] preserved
    s_mix, a_mix = _make_so101_position_episode(
        n=140, stationary_span=(20, 36), drift_span=(55, 76), drift_step_rel=0.0025, grip_flip_at=115
    )
    res_mix = detect_mid_noop_mask(s_mix, a_mix, feature_names=_SO101_NAMES, fps=30.0)
    assert res_mix["space"] == "position"
    assert len(res_mix["spans"]) == 1
    assert res_mix["spans"][0][0] >= 20 and res_mix["spans"][0][1] <= 36
    assert res_mix["keep_mask"][55:77].all()

    # 4) Zero-lag position convention (action == state) also drops stationary pause cleanly
    res_zlag = detect_mid_noop_mask(s_stat, s_stat.copy(), feature_names=_SO101_NAMES, fps=30.0)
    assert res_zlag["space"] == "position"
    assert res_zlag["dropped_count"] >= 15
    assert res_zlag["keep_mask"][85:95].all()


def test_absolute_position_preserves_tracking_stall_where_action_moves():
    """If state stalls while action commands motion, frame is NOT a no-op."""
    s, a = _make_so101_position_episode(n=100, stationary_span=None, grip_flip_at=80)
    # Freeze state on 30..45 while action keeps moving smoothly
    s[30:46, :5] = s[30, :5]
    res = detect_mid_noop_mask(s, a, feature_names=_SO101_NAMES, fps=30.0)
    assert res["space"] == "position"
    assert res["dropped_count"] == 0
    assert res["keep_mask"].all()


def test_trim_boundaries_and_segment_endpoints_never_dropped():
    # Delta EE episode with idle head (0..19), idle tail (80..99), and stationary active edges
    s_d, a_d = _make_libero_delta_episode(
        n=100,
        noop_spans=[(0, 23), (45, 54), (76, 99)],
        grip_flip_at=65,
        grip_zero_window=None,
        single_zero_at=None,
    )
    res_d = detect_mid_noop_mask(s_d, a_d, feature_names=_LIBERO_ACTION_NAMES, fps=20.0, trim=[20, 79])
    assert res_d["space"] == "delta"
    assert res_d["active_frames"] == 60
    keep_d = res_d["keep_mask"]
    # Head/tail outside trim NEVER marked False
    assert keep_d[:20].all()
    assert keep_d[80:].all()
    # Active endpoints t_in=20 and t_out=79 ALWAYS anchored
    assert bool(keep_d[20]) is True
    assert bool(keep_d[79]) is True
    # Interior pauses (including 21..23, 45..54, 76..78) dropped; every span strictly inside (20, 79)
    assert [45, 54] in res_d["spans"]
    assert all(20 < r0 <= r1 < 79 for r0, r1 in res_d["spans"])

    # Position episode with idle head/tail outside trim=[15, 84]
    s_p, a_p = _make_so101_position_episode(n=100, stationary_span=(40, 55), grip_flip_at=72)
    s_p[:16, :5] = s_p[16, :5]
    a_p[:16, :5] = s_p[16, :5]
    s_p[84:, :5] = s_p[83, :5]
    a_p[84:, :5] = s_p[83, :5]
    res_p = detect_mid_noop_mask(s_p, a_p, feature_names=_SO101_NAMES, fps=30.0, trim=(15, 84))
    assert res_p["space"] == "position"
    assert res_p["active_frames"] == 70
    assert res_p["keep_mask"][:16].all()
    assert res_p["keep_mask"][84:].all()
    assert res_p["dropped_count"] >= 10
    assert all(15 < r0 <= r1 < 84 for r0, r1 in res_p["spans"])


def test_build_segment_pick_indices_with_and_without_resampling():
    # 1) keep_mask_full=None matches resample_indices directly
    p_none = build_segment_pick_indices(10, 49, keep_mask_full=None, src_fps=30.0, target_fps=None)
    assert p_none.dtype == np.int64
    assert np.array_equal(p_none, np.arange(40, dtype=np.int64))

    p_ds = build_segment_pick_indices(10, 49, keep_mask_full=None, src_fps=30.0, target_fps=15.0)
    assert p_ds.dtype == np.int64
    assert np.array_equal(p_ds, resample_indices(40, 30.0, 15.0))

    # 2) Prune [25..34] inside segment [c_in=10, c_out=69] (seg_len=60 -> 50 kept)
    mask = np.ones(100, dtype=bool)
    mask[25:35] = False
    dropped_rel = set(range(15, 25))

    p_pruned = build_segment_pick_indices(10, 69, keep_mask_full=mask, src_fps=30.0, target_fps=None)
    assert p_pruned.dtype == np.int64
    assert p_pruned.size == 50
    assert np.all(np.diff(p_pruned) > 0)
    assert set(p_pruned.tolist()).isdisjoint(dropped_rel)
    assert int(p_pruned[0]) == 0 and int(p_pruned[-1]) == 59

    # 3) Compose prune_noops + target_fps downsampling (30Hz -> 15Hz: 50 kept -> 25 frames)
    p_comp = build_segment_pick_indices(10, 69, keep_mask_full=mask, src_fps=30.0, target_fps=15.0)
    assert p_comp.dtype == np.int64
    assert p_comp.size == 25
    assert np.all(np.diff(p_comp) >= 0)
    assert set(p_comp.tolist()).isdisjoint(dropped_rel)

    # 4) Compose prune_noops + target_fps upsampling (10Hz -> 20Hz: 50 kept -> 100 frames)
    p_up = build_segment_pick_indices(10, 69, keep_mask_full=mask, src_fps=10.0, target_fps=20.0)
    assert p_up.dtype == np.int64
    assert p_up.size == 100
    assert np.all(np.diff(p_up) >= 0)
    assert set(p_up.tolist()).isdisjoint(dropped_rel)

    # 5) All-False mask falls back to [0] and empty range returns empty int64
    all_false = np.zeros(100, dtype=bool)
    p_fb = build_segment_pick_indices(10, 20, keep_mask_full=all_false, src_fps=30.0, target_fps=None)
    assert np.array_equal(p_fb, np.array([0], dtype=np.int64))

    p_empty = build_segment_pick_indices(20, 10, keep_mask_full=mask, src_fps=30.0, target_fps=None)
    assert p_empty.dtype == np.int64 and p_empty.size == 0


def test_build_mid_noop_issue_thresholds_and_score_impact():
    # Below 3% or zero dropped -> None
    assert build_mid_noop_issue({"dropped_count": 0, "mid_noop_ratio": 0.0, "spans": []}) is None
    assert build_mid_noop_issue({"dropped_count": 0, "mid_noop_ratio": 0.25, "spans": []}) is None
    assert (
        build_mid_noop_issue(
            {"space": "delta", "dropped_count": 2, "active_frames": 100, "mid_noop_ratio": 0.02, "spans": [[10, 11]]}
        )
        is None
    )
    assert (
        build_mid_noop_issue(
            {"space": "delta", "dropped_count": 2, "active_frames": 67, "mid_noop_ratio": 0.0299, "spans": [[10, 11]]}
        )
        is None
    )

    # 3% <= ratio < 12% -> info (zero score penalty!)
    for ratio in (0.03, 0.075, 0.1199):
        iss = build_mid_noop_issue(
            {
                "space": "position",
                "dropped_count": 8,
                "active_frames": 100,
                "mid_noop_ratio": ratio,
                "spans": [[20, 27]],
            }
        )
        assert iss is not None
        assert iss["rule"] == "mid_noop_frames"
        assert iss["severity"] == "info"
        assert iss["frame_index"] == 20
        assert iss["evidence"]["dropped_count"] == 8
        assert iss["evidence"]["mid_noop_ratio"] == pytest.approx(ratio, abs=1e-6)
        assert iss["evidence"]["spans"] == [[20, 27]]
        assert iss["message_zh"] and iss["message_en"]
        assert iss["message_zh"] in iss["message"] and iss["message_en"] in iss["message"]
        score, grade = compute_quality_score([iss], _empty_metrics())
        assert score == 100 and grade == "good"

    # ratio >= 12% -> warning
    for ratio in (0.12, 0.28):
        iss = build_mid_noop_issue(
            {
                "space": "delta",
                "dropped_count": 15,
                "active_frames": 100,
                "mid_noop_ratio": ratio,
                "spans": [[15, 24], [60, 64]],
            }
        )
        assert iss is not None
        assert iss["rule"] == "mid_noop_frames"
        assert iss["severity"] == "warning"
        assert iss["frame_index"] == 15
        assert iss["evidence"]["dropped_count"] == 15
        assert iss["evidence"]["mid_noop_ratio"] == pytest.approx(ratio, abs=1e-6)
        assert iss["evidence"]["spans"] == [[15, 24], [60, 64]]
        assert iss["message_zh"] and iss["message_en"]
        _, grade = compute_quality_score([iss], _empty_metrics())
        assert grade == "warn"


def test_edge_cases_empty_short_nan_and_ep_meta():
    res_none = detect_mid_noop_mask(None, None)
    assert res_none["keep_mask"].shape == (0,)
    assert res_none["dropped_count"] == 0
    assert res_none["active_frames"] == 0
    assert res_none["mid_noop_ratio"] == 0.0
    assert res_none["spans"] == []

    short_a = np.zeros((3, 7), dtype=np.float32)
    res_short = detect_mid_noop_mask(None, short_a)
    assert res_short["keep_mask"].shape == (3,)
    assert res_short["keep_mask"].all()
    assert res_short["dropped_count"] == 0

    # Active-slice NaN safely prevents drops, whereas NaN outside trim does not block active slice
    s_d, a_d = _make_libero_delta_episode(n=100, noop_spans=[(30, 39)], grip_flip_at=75, grip_zero_window=None)
    a_nan_in = a_d.copy()
    a_nan_in[50, 0] = np.nan
    res_nan_in = detect_mid_noop_mask(s_d, a_nan_in, feature_names=_LIBERO_ACTION_NAMES, fps=20.0)
    assert res_nan_in["dropped_count"] == 0
    assert res_nan_in["keep_mask"].all()

    a_nan_out = a_d.copy()
    a_nan_out[2, 0] = np.nan
    res_nan_out = detect_mid_noop_mask(
        s_d, a_nan_out, feature_names=_LIBERO_ACTION_NAMES, fps=20.0, trim=[10, 95]
    )
    assert res_nan_out["spans"] == [[30, 39]]
    assert res_nan_out["dropped_count"] == 10

    # Explicit ep_meta action_space="delta" forces delta mode even on 6-frame trajectory
    tiny_delta = np.array(
        [
            [0.05, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
            [0.05, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
            [0.05, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
        ],
        dtype=np.float32,
    )
    res_tiny = detect_mid_noop_mask(
        None,
        tiny_delta,
        ep_meta={"metrics": {"action_space": "delta"}},
        feature_names=_LIBERO_ACTION_NAMES,
    )
    assert res_tiny["space"] == "delta"
    assert res_tiny["spans"] == [[1, 3]]
    assert res_tiny["dropped_count"] == 3


def test_delta_ee_ignores_7d_joint_states_wrist_channel_as_gripper():
    """Regression (#18): 7D Panda joint_states[:, 6] (wrist joint, not gripper) must not mask delta no-ops."""
    n = 80
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    joints = np.zeros((n, 7), dtype=np.float32)
    for j in range(6):
        joints[:, j] = (0.5 + 0.1 * j) * np.sin(np.pi * t)
    # Wrist joint dim_6 spends >=55% in outer quartiles, which would fool bimodal heuristic if inspected
    joints[:, 6] = np.where(np.sin(6.0 * np.pi * t) >= 0.0, 0.9, -0.9)

    _, actions = _make_libero_delta_episode(
        n=n, noop_spans=[(12, 23), (56, 67)], grip_flip_at=40, grip_zero_window=(38, 42), single_zero_at=None,
    )
    res = detect_mid_noop_mask(joints, actions, feature_names=[f"dim_{i}" for i in range(7)], fps=20.0)
    assert res["space"] == "delta"
    assert res["spans"] == [[12, 23], [56, 67]]
    assert res["dropped_count"] == 24
    assert res["keep_mask"][38:43].all()

