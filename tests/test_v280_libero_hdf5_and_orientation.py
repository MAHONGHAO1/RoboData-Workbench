"""Tests for v2.8.0 PR-2: multi-file LIBERO/Robomimic HDF5 expansion & export image orientation transforms."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import av
import h5py
import numpy as np
import pytest

from robodata.mcp_server.export_ops import export_dataset_op
from robodata.studio.engine import StudioManager
from robodata.studio.exporters_extra import export_dataset_multiformat
from robodata.studio.hdf5_loader import (
    _discover_hdf5_episodes,
    _extract_hdf5_task_text,
    load_hdf5_dataset,
    probe_hdf5,
)
from robodata.studio.router_transforms_batch import TransformSpecModel
from robodata.studio.transforms import (
    VALID_IMAGE_ORIENTATIONS,
    apply_image_orientation,
    default_transform_spec,
    has_video_transform,
    normalize_transform_spec,
    resolve_camera_orientation,
    transform_rgb_frame,
)


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _quadrant_rgb_sequence(n: int, h: int = 64, w: int = 96) -> np.ndarray:
    """Create asymmetric 4-quadrant RGB frames (TL=Red, TR=Green, BL=Blue, BR=Yellow) for orientation verification."""
    arr = np.zeros((n, h, w, 3), dtype=np.uint8)
    hh, ww = h // 2, w // 2
    arr[:, :hh, :ww] = (240, 20, 20)
    arr[:, :hh, ww:] = (20, 240, 20)
    arr[:, hh:, :ww] = (20, 20, 240)
    arr[:, hh:, ww:] = (240, 240, 20)
    return arr


def _smooth_libero_traj(n: int) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    joint = np.zeros((n, 7), dtype=np.float32)
    joint[:, 0] = 0.6 * np.sin(np.pi * t)
    joint[:, 1] = -0.4 + 0.5 * np.cos(np.pi * t)
    joint[:, 2] = 0.3 * t
    actions = np.zeros((n, 7), dtype=np.float32)
    actions[:, 0] = 0.2 * np.cos(np.pi * t)
    actions[:, 6] = np.where(t < 0.5, 1.0, -1.0)
    return joint, actions


def _write_libero_hdf5(
    path: Path,
    *,
    num_demos: int = 3,
    n_frames: int = 20,
    root_attrs: dict[str, object] | None = None,
    data_attrs: dict[str, object] | None = None,
    demo_task_attrs: dict[int, object] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as hf:
        for k, v in (root_attrs or {}).items():
            hf.attrs[k] = v
        data_grp = hf.create_group("data")
        for k, v in (data_attrs or {}).items():
            data_grp.attrs[k] = v
        for idx in range(num_demos):
            demo = data_grp.create_group(f"demo_{idx}")
            if demo_task_attrs and idx in demo_task_attrs:
                demo.attrs["task"] = demo_task_attrs[idx]
            joint, actions = _smooth_libero_traj(n_frames)
            demo.create_dataset("actions", data=actions)
            demo.create_dataset("states", data=np.zeros((n_frames, 12 + idx), dtype=np.float32))
            obs = demo.create_group("obs")
            obs.create_dataset("joint_states", data=joint)
            obs.create_dataset("agentview_rgb", data=_quadrant_rgb_sequence(n_frames, 64, 96))
            obs.create_dataset("eye_in_hand_rgb", data=_quadrant_rgb_sequence(n_frames, 64, 96))
    return path


def _quadrant_means(rgb: np.ndarray) -> dict[str, np.ndarray]:
    h, w = rgb.shape[:2]
    hh, ww = h // 2, w // 2
    m = 6
    return {
        "tl": rgb[m : hh - m, m : ww - m].mean(axis=(0, 1)),
        "tr": rgb[m : hh - m, ww + m : w - m].mean(axis=(0, 1)),
        "bl": rgb[hh + m : h - m, m : ww - m].mean(axis=(0, 1)),
        "br": rgb[hh + m : h - m, ww + m : w - m].mean(axis=(0, 1)),
    }


def test_multifile_libero_hdf5_discovery_probe_load_and_task_extraction(tmp_path: Path):
    """Multi-file LIBERO directory expands all demos in natural sort order with accurate task extraction."""
    libero_dir = tmp_path / "libero_spatial"
    f1 = _write_libero_hdf5(
        libero_dir / "task_2_demo.hdf5",
        num_demos=3,
        root_attrs={"problem_info": json.dumps({"language_instruction": "pick up the black bowl on the stove"}).encode("utf-8")},
    )
    f2 = _write_libero_hdf5(
        libero_dir / "task_10_demo.hdf5",
        num_demos=3,
        data_attrs={
            "problem_info": json.dumps({
                "language_instruction": ['"put', "the", "red", "mug", 'on', 'the', 'plate"'],
                "bddl_file_name": "libero/bddl/KITCHEN_SCENE3_fallback.bddl",
            }),
        },
    )

    layout, entries = _discover_hdf5_episodes(libero_dir)
    assert layout == "hdf5_robomimic_dir"
    assert len(entries) == 6
    # Natural sort: task_2_demo.hdf5 comes before task_10_demo.hdf5
    assert [e[0].name for e in entries] == [f1.name] * 3 + [f2.name] * 3
    assert [e[1] for e in entries] == ["data/demo_0", "data/demo_1", "data/demo_2"] * 2

    probe = probe_hdf5(libero_dir)
    assert probe["layout"] == "hdf5_robomimic_dir"
    assert probe["preset"] == "robomimic_hdf5"
    assert probe["confident"] is True
    assert probe["episode_count"] == 6
    assert probe["suggested_mapping"]["fps"] == 20.0
    assert probe["suggested_mapping"]["action_key"] == "actions"
    assert probe["suggested_mapping"]["state_key"] == "obs/joint_states"
    assert set(probe["suggested_mapping"]["camera_keys"]) == {"obs/agentview_rgb", "obs/eye_in_hand_rgb"}

    loaded = load_hdf5_dataset(libero_dir, probe["suggested_mapping"])
    assert loaded["fps"] == 20.0
    assert len(loaded["episodes"]) == 6
    assert [ep["task"] for ep in loaded["episodes"][:3]] == ["pick up the black bowl on the stove"] * 3
    assert [ep["task"] for ep in loaded["episodes"][3:]] == ["put the red mug on the plate"] * 3

    # Verify lazy RGB frame provider works on both files and demos
    cam0 = loaded["cameras"][0]
    rgb0 = loaded["episodes"][0]["frame_providers"][cam0].get_rgb(0)
    rgb5 = loaded["episodes"][5]["frame_providers"][cam0].get_rgb(10)
    assert rgb0.shape == (64, 96, 3) and rgb0.dtype == np.uint8
    assert rgb5.shape == (64, 96, 3) and rgb5.dtype == np.uint8

    # Filename fallback (KITCHEN_SCENE3_ & LIVING_ROOM_SCENE1_ + trailing _demo) and BDDL fallback
    fb_dir = tmp_path / "libero_fallbacks"
    fb1 = _write_libero_hdf5(
        fb_dir / "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_demo.hdf5",
        num_demos=1,
    )
    fb2 = _write_libero_hdf5(
        fb_dir / "LIVING_ROOM_SCENE1_put_the_soup_in_the_basket_demo.hdf5",
        num_demos=1,
    )
    fb3 = _write_libero_hdf5(
        fb_dir / "raw_bddl_only_demo.hdf5",
        num_demos=1,
        data_attrs={"bddl_file_name": b"libero/bddl_files/KITCHEN_SCENE1_open_the_top_drawer.bddl"},
    )
    with h5py.File(fb1, "r") as hf:
        assert _extract_hdf5_task_text(hf, hf["data/demo_0"], fb1) == "turn on the stove and put the moka pot on it"
    with h5py.File(fb2, "r") as hf:
        assert _extract_hdf5_task_text(hf, hf["data/demo_0"], fb2) == "put the soup in the basket"
    with h5py.File(fb3, "r") as hf:
        assert _extract_hdf5_task_text(hf, hf["data/demo_0"], fb3) == "open the top drawer"

    # 1-level nested subdirectory expansion
    nested_root = tmp_path / "libero_nested"
    _write_libero_hdf5(nested_root / "suite_a" / "KITCHEN_SCENE2_lift_cup_demo.hdf5", num_demos=2)
    _write_libero_hdf5(nested_root / "suite_b" / "LIVING_ROOM_SCENE4_close_box_demo.hdf5", num_demos=2)
    nested_layout, nested_entries = _discover_hdf5_episodes(nested_root)
    assert nested_layout == "hdf5_robomimic_dir"
    assert len(nested_entries) == 4


def test_non_robomimic_hdf5_layouts_preserved(tmp_path: Path):
    """Existing hdf5_dir, hdf5_robomimic (single file), and hdf5_single behavior stays intact."""
    # 1. Single Robomimic file
    single_rm = _write_libero_hdf5(tmp_path / "single_libero.hdf5", num_demos=2)
    layout_rm, entries_rm = _discover_hdf5_episodes(single_rm)
    assert layout_rm == "hdf5_robomimic"
    assert len(entries_rm) == 2

    # 2. Non-Robomimic directory (ALOHA style)
    aloha_dir = tmp_path / "aloha_dir"
    aloha_dir.mkdir()
    for i in range(2):
        with h5py.File(aloha_dir / f"episode_{i}.hdf5", "w") as hf:
            hf.attrs["task"] = b"aloha task"
            hf.create_dataset("action", data=np.zeros((15, 6), dtype=np.float32))
            hf.create_dataset("observations/qpos", data=np.zeros((15, 6), dtype=np.float32))
    layout_aloha, entries_aloha = _discover_hdf5_episodes(aloha_dir)
    assert layout_aloha == "hdf5_dir"
    assert len(entries_aloha) == 2

    # 3. Single custom HDF5
    single_custom = tmp_path / "single_custom.hdf5"
    with h5py.File(single_custom, "w") as hf:
        hf.create_dataset("state", data=np.zeros((15, 4), dtype=np.float32))
    layout_single, entries_single = _discover_hdf5_episodes(single_custom)
    assert layout_single == "hdf5_single"
    assert len(entries_single) == 1


def test_image_orientation_transforms_overrides_and_validation():
    """Verify rotate_180, flip_h, flip_v, per-camera overrides, has_video_transform, and Pydantic validation."""
    assert VALID_IMAGE_ORIENTATIONS == {"none", "rotate_180", "flip_h", "flip_v"}
    dspec = default_transform_spec()
    assert dspec["image_orientation"] == "none"
    assert dspec["camera_orientations"] == {}
    assert has_video_transform(dspec, 20.0) is False

    frame = _quadrant_rgb_sequence(1, 32, 48)[0]

    r180 = apply_image_orientation(frame, "rotate_180")
    assert r180.flags["C_CONTIGUOUS"] and r180.dtype == np.uint8
    assert np.array_equal(r180, frame[::-1, ::-1])

    fh = apply_image_orientation(frame, "flip_h")
    assert fh.flags["C_CONTIGUOUS"] and fh.dtype == np.uint8
    assert np.array_equal(fh, frame[:, ::-1])

    fv = apply_image_orientation(frame, "flip_v")
    assert fv.flags["C_CONTIGUOUS"] and fv.dtype == np.uint8
    assert np.array_equal(fv, frame[::-1, :])

    assert np.array_equal(apply_image_orientation(frame, "none"), frame)

    # Validation checks
    with pytest.raises(ValueError):
        normalize_transform_spec({"image_orientation": "rotate_90"})
    with pytest.raises(ValueError):
        normalize_transform_spec({"camera_orientations": {"cam0": "upside_down"}})
    with pytest.raises(ValueError):
        normalize_transform_spec({"camera_orientations": "rotate_180"})  # type: ignore[dict-item]

    # Normalization omits redundant "none" entries when global is "none"
    norm_clean = normalize_transform_spec({
        "image_orientation": "none",
        "camera_orientations": {"cam_a": "none", "cam_b": "flip_h"},
    })
    assert norm_clean["camera_orientations"] == {"cam_b": "flip_h"}
    assert has_video_transform(norm_clean, 20.0) is True

    # Global + per-camera override (including explicit "none" override on one camera)
    spec = normalize_transform_spec({
        "image_orientation": "rotate_180",
        "camera_orientations": {
            "observation.images.eye_in_hand_rgb": "flip_h",
            "wrist_upright": "none",
        },
        "resize_width": 64,
        "resize_height": 64,
        "crop_mode": "center",
    })
    assert has_video_transform(spec, 20.0) is True
    assert resolve_camera_orientation(spec, "observation.images.agentview_rgb") == "rotate_180"
    assert resolve_camera_orientation(spec, "observation.images.eye_in_hand_rgb") == "flip_h"
    assert resolve_camera_orientation(spec, "observation.images.wrist_upright") == "none"

    # Orientation happens BEFORE resize/crop
    out_agent = transform_rgb_frame(frame, spec, cam="observation.images.agentview_rgb")
    out_wrist = transform_rgb_frame(frame, spec, cam="observation.images.eye_in_hand_rgb")
    assert out_agent.shape == (64, 64, 3)
    assert out_wrist.shape == (64, 64, 3)
    # In rotate_180: top-left pixel comes from original bottom-right (Yellow)
    assert out_agent[4, 4, 0] > 200 and out_agent[4, 4, 1] > 200 and out_agent[4, 4, 2] < 50
    # In flip_h: top-left pixel comes from original top-right (Green)
    assert out_wrist[4, 4, 0] < 50 and out_wrist[4, 4, 1] > 200 and out_wrist[4, 4, 2] < 50

    # Pydantic model accepts orientation fields and rejects invalid values
    model = TransformSpecModel(
        image_orientation="rotate_180",
        camera_orientations={"observation.images.eye_in_hand_rgb": "flip_v"},
    )
    assert model.image_orientation == "rotate_180"
    assert model.camera_orientations == {"observation.images.eye_in_hand_rgb": "flip_v"}


def test_end_to_end_libero_export_rotate_180_mp4_zero_pts_drift_and_readonly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Export multi-file LIBERO HDF5 with rotate_180 -> MP4 rotated 180 deg, 0.000s PTS drift, source untouched."""
    monkeypatch.setenv("ROBODATA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ROBODATA_DISABLE_HW_ENCODER", "1")

    libero_dir = tmp_path / "libero_raw"
    _write_libero_hdf5(
        libero_dir / "task_a_demo.hdf5",
        num_demos=2,
        n_frames=20,
        data_attrs={"problem_info": json.dumps({"language_instruction": "pick up the black bowl"})},
    )
    _write_libero_hdf5(
        libero_dir / "task_b_demo.hdf5",
        num_demos=1,
        n_frames=20,
        data_attrs={"problem_info": json.dumps({"language_instruction": "open the middle drawer"})},
    )
    hashes_before = _tree_hashes(libero_dir)

    manager = StudioManager(
        recipe_cache_root=tmp_path / "recipes",
        mapping_cache_root=tmp_path / "mappings",
    )
    session = manager.open_dataset(kind="local", path=str(libero_dir), start_deep_scan=False)
    assert len(session.episodes) == 3
    assert session.fps == 20.0

    session_meta, ep_cache, ep_list, recipe_copy = session.export_inputs()
    out_v3 = tmp_path / "libero_v3_rot180"
    res = export_dataset_multiformat(
        source_root=session.root_path,
        output_dir=out_v3,
        session_meta=session_meta,
        episodes_summary=ep_list,
        episodes_data=ep_cache,
        recipe=recipe_copy,
        export_format="lerobot_v3",
        mode="physical",
        min_frames=8,
        transforms={
            "image_orientation": "rotate_180",
            "camera_orientations": {"observation.images.eye_in_hand_rgb": "flip_h"},
        },
        auto_save_html=False,
    )
    assert res["episodes_exported"] == 3
    assert res["frames_exported"] == 60
    assert res["timestamp_verification"]["ok"] is True
    assert float(res["timestamp_verification"]["max_duration_drift_s"]) == 0.0

    # Decode exported agentview MP4 -> MUST be rotated 180 deg (TL=Yellow, TR=Blue, BL=Green, BR=Red)
    agent_mp4 = out_v3 / "videos" / "observation.images.agentview_rgb" / "chunk-000" / "file-000.mp4"
    assert agent_mp4.is_file()
    with av.open(str(agent_mp4)) as container:
        decoded_agent = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    assert len(decoded_agent) == 60
    q_agent = _quadrant_means(decoded_agent[0])
    assert np.allclose(q_agent["tl"], (240, 240, 20), atol=25)
    assert np.allclose(q_agent["tr"], (20, 20, 240), atol=25)
    assert np.allclose(q_agent["bl"], (20, 240, 20), atol=25)
    assert np.allclose(q_agent["br"], (240, 20, 20), atol=25)

    # Decode exported eye_in_hand MP4 -> overridden to flip_h (TL=Green, TR=Red, BL=Yellow, BR=Blue)
    wrist_mp4 = out_v3 / "videos" / "observation.images.eye_in_hand_rgb" / "chunk-000" / "file-000.mp4"
    assert wrist_mp4.is_file()
    with av.open(str(wrist_mp4)) as container:
        decoded_wrist = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    assert len(decoded_wrist) == 60
    q_wrist = _quadrant_means(decoded_wrist[0])
    assert np.allclose(q_wrist["tl"], (20, 240, 20), atol=25)
    assert np.allclose(q_wrist["tr"], (240, 20, 20), atol=25)
    assert np.allclose(q_wrist["bl"], (240, 240, 20), atol=25)
    assert np.allclose(q_wrist["br"], (20, 20, 240), atol=25)

    # Video-source (media_kind="video") orientation roundtrip: rotate_180 twice restores original quadrants!
    s_vid = manager.open_dataset(kind="local", path=str(out_v3), start_deep_scan=False)
    assert s_vid.media_kind == "video"
    v_meta, v_cache, v_list, v_recipe = s_vid.export_inputs()
    out_v3_roundtrip = tmp_path / "libero_v3_rot360"
    res_rt = export_dataset_multiformat(
        source_root=s_vid.root_path,
        output_dir=out_v3_roundtrip,
        session_meta=v_meta,
        episodes_summary=v_list,
        episodes_data=v_cache,
        recipe=v_recipe,
        export_format="lerobot_v3",
        mode="physical",
        min_frames=8,
        transforms={
            "image_orientation": "rotate_180",
            "camera_orientations": {"observation.images.eye_in_hand_rgb": "flip_h"},
        },
        auto_save_html=False,
    )
    assert float(res_rt["timestamp_verification"]["max_duration_drift_s"]) == 0.0
    for cam in ("observation.images.agentview_rgb", "observation.images.eye_in_hand_rgb"):
        mp4_rt = out_v3_roundtrip / "videos" / cam / "chunk-000" / "file-000.mp4"
        with av.open(str(mp4_rt)) as container:
            first_rt = next(container.decode(video=0)).to_ndarray(format="rgb24")
        q_rt = _quadrant_means(first_rt)
        assert np.allclose(q_rt["tl"], (240, 20, 20), atol=30)
        assert np.allclose(q_rt["tr"], (20, 240, 20), atol=30)
        assert np.allclose(q_rt["bl"], (20, 20, 240), atol=30)
        assert np.allclose(q_rt["br"], (240, 240, 20), atol=30)

    # MCP export_dataset_op accepts image_orientation / camera_orientations directly
    out_mcp = tmp_path / "libero_mcp_rot180"
    mcp_res = export_dataset_op(
        action="export",
        session_id=session.session_id,
        output_dir=str(out_mcp),
        export_format="lerobot_v3",
        min_frames=8,
        image_orientation="rotate_180",
        confirm=True,
        manager=manager,
    )
    assert mcp_res["ok"] is True
    assert mcp_res["transforms"]["image_orientation"] == "rotate_180"
    assert float(mcp_res["timestamp_verification"]["max_duration_drift_s"]) == 0.0

    # Source HDF5 directory 100% unmodified byte-for-byte
    assert _tree_hashes(libero_dir) == hashes_before
