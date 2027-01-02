"""Standard episode HDF5 lazy frame provider, schema sniffer, and dataset loader."""

from __future__ import annotations

from collections import OrderedDict
import io
import json
from pathlib import Path
import re
import threading
from typing import Any, Callable

import numpy as np
from PIL import Image

from .formats_common import (
    _bytes_to_rgb,
    _get_h5py,
    _is_compressed_image_dataset,
    _natural_sort_key,
    _normalize_per_frame_timestamps,
    _normalize_rgb_frame,
    _rgb_to_jpeg,
)
from .hdf5_per_frame import (
    _discover_per_frame_hdf5_episodes,
    _is_single_frame_hdf5_file,
    _load_per_frame_hdf5_dataset,
    _scan_per_frame_hdf5,
)
from .logging_utils import get_studio_logger

logger = get_studio_logger(__name__)


def decode_hdf5_raw_frame(item: Any, *, compressed: bool) -> np.ndarray:
    """Decode one raw item fetched from a standard multi-frame HDF5 image dataset."""
    if compressed:
        raw = (
            bytes(item)
            if isinstance(item, (bytes, bytearray, memoryview))
            else np.asarray(item, dtype=np.uint8).tobytes()
        )
        return _bytes_to_rgb(raw)
    return _normalize_rgb_frame(item)


class Hdf5FrameProvider:
    """Thread-safe lazy single-frame reader for an HDF5 image dataset (zero full-array RAM copy)."""

    def __init__(
        self,
        file_path: Path,
        dataset_path: str,
        *,
        compressed: bool,
        frame_count: int,
        width: int,
        height: int,
    ):
        self.file_path = Path(file_path).resolve()
        self.dataset_path = dataset_path
        self.compressed = compressed
        self.frame_count = frame_count
        self.width = width
        self.height = height
        self.codec = "jpeg" if compressed else "raw_rgb"
        self._lock = threading.Lock()
        self._jpeg_cache: OrderedDict[int, bytes] = OrderedDict()

    def _read_raw_item(self, frame_index: int) -> Any:
        if self.frame_count <= 0:
            raise ValueError(f"相机数据集 {self.dataset_path} 不包含任何图像帧")
        h5py = _get_h5py()
        idx = max(0, min(self.frame_count - 1, int(frame_index)))
        with h5py.File(self.file_path, "r") as hf:
            return hf[self.dataset_path][idx]

    def get_rgb(self, frame_index: int) -> np.ndarray:
        item = self._read_raw_item(frame_index)
        return decode_hdf5_raw_frame(item, compressed=self.compressed)

    def get_jpeg(self, frame_index: int) -> bytes:
        idx = max(0, min(self.frame_count - 1, int(frame_index)))
        with self._lock:
            cached = self._jpeg_cache.get(idx)
            if cached is not None:
                self._jpeg_cache.move_to_end(idx)
                return cached

        item = self._read_raw_item(idx)
        if self.compressed:
            raw = bytes(item) if isinstance(item, (bytes, bytearray, memoryview)) else np.asarray(item, dtype=np.uint8).tobytes()
            # Serve native JPEG straight through without re-encoding; convert PNG if needed
            if raw[:2] == b"\xff\xd8":
                jpeg_bytes = raw
            else:
                jpeg_bytes = _rgb_to_jpeg(_bytes_to_rgb(raw))
        else:
            jpeg_bytes = _rgb_to_jpeg(_normalize_rgb_frame(item))

        with self._lock:
            self._jpeg_cache[idx] = jpeg_bytes
            if len(self._jpeg_cache) > 96:
                self._jpeg_cache.popitem(last=False)
        return jpeg_bytes


def _scan_hdf5_group(group: Any, prefix: str = "") -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Recursively enumerate numeric time-series and image datasets inside one episode group."""
    h5py = _get_h5py()
    numeric: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []

    def visit(name: str, obj: Any) -> None:
        if not isinstance(obj, h5py.Dataset):
            return
        full_key = f"{prefix}/{name}".lstrip("/") if prefix else name
        shape = tuple(int(x) for x in obj.shape)
        if not shape or shape[0] == 0:
            return

        # 4D raw image sequence: (T, H, W, C) or (T, C, H, W)
        if len(shape) == 4 and obj.dtype.kind in ("u", "f") and (shape[3] in (1, 3, 4) or shape[1] in (1, 3, 4)):
            if shape[3] in (1, 3, 4):
                h, w = shape[1], shape[2]
            else:
                h, w = shape[2], shape[3]
            images.append({
                "key": full_key,
                "shape": list(shape),
                "dtype": str(obj.dtype),
                "length": shape[0],
                "compressed": False,
                "width": w,
                "height": h,
            })
            return

        # Compressed byte-stream image sequence (ALOHA style)
        if _is_compressed_image_dataset(obj):
            w, h = 0, 0
            try:
                sample = obj[0]
                raw = bytes(sample) if isinstance(sample, (bytes, bytearray, memoryview)) else np.asarray(sample, dtype=np.uint8).tobytes()
                with Image.open(io.BytesIO(raw)) as im:
                    w, h = im.size
            except Exception as exc:
                logger.debug("HDF5 compressed image probe size fallback: %s", exc)
            images.append({
                "key": full_key,
                "shape": list(shape),
                "dtype": "compressed_bytes",
                "length": shape[0],
                "compressed": True,
                "width": w,
                "height": h,
            })
            return

        # 1D / 2D numeric time-series
        if len(shape) in (1, 2) and obj.dtype.kind in ("f", "i", "u"):
            dim = 1 if len(shape) == 1 else shape[1]
            numeric.append({
                "key": full_key,
                "shape": list(shape),
                "dtype": str(obj.dtype),
                "length": shape[0],
                "dim": dim,
            })

    group.visititems(visit)
    numeric.sort(key=lambda x: x["key"])
    images.sort(key=lambda x: x["key"])
    return numeric, images


_ROBOMIMIC_STATE_KEYS = (
    "obs/robot0_joint_pos", "obs/robot0_eef_pos", "obs/joint_states", "obs/ee_states", "robot_states", "states",
)
_SCENE_PREFIX_RE = re.compile(r"^(?:[A-Z0-9]+_)*SCENE\d+_")
_TRAILING_DEMO_RE = re.compile(r"_demo$", re.IGNORECASE)
_TASK_EXT_RE = re.compile(r"\.(?:bddl|hdf5|h5)$", re.IGNORECASE)


def _list_robomimic_demos(file_path: Path, h5py: Any, *, require_demo_prefix: bool) -> list[str]:
    with h5py.File(file_path, "r") as hf:
        if "data" not in hf or not isinstance(hf["data"], h5py.Group):
            return []
        data_grp = hf["data"]
        demos = [
            k for k in data_grp.keys()
            if isinstance(data_grp[k], h5py.Group) and (not require_demo_prefix or k.lower().startswith("demo"))
        ]
    demos.sort(key=_natural_sort_key)
    return demos


def _decode_attr_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (bytes, bytearray, memoryview, np.bytes_)):
        return bytes(val).decode("utf-8", errors="ignore").strip()
    if isinstance(val, np.ndarray):
        if val.ndim == 0:
            return _decode_attr_text(val.item())
        return " ".join(p for p in (_decode_attr_text(x) for x in val.tolist()) if p).strip()
    return str(val).strip()


def _normalize_language_instruction(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, (list, tuple)):
        parts = [
            bytes(x).decode("utf-8", errors="ignore")
            if isinstance(x, (bytes, bytearray, memoryview, np.bytes_))
            else str(x)
            for x in raw if x is not None
        ]
        if not parts:
            return ""
        use_concat = len(parts) == 1 or all(len(p) <= 1 for p in parts) or any(p != p.strip() for p in parts)
        text = "".join(parts) if use_concat else " ".join(parts)
    else:
        text = _decode_attr_text(raw)
    return re.sub(r"\s+", " ", text.strip().strip('"').strip("'")).strip()


def _clean_task_stem(raw_name: str) -> str:
    base = re.split(r"[/\\]", raw_name.strip())[-1]
    base = _TRAILING_DEMO_RE.sub("", _SCENE_PREFIX_RE.sub("", _TASK_EXT_RE.sub("", base)))
    return re.sub(r"\s+", " ", base.replace("_", " ")).strip() or raw_name.strip()


def _extract_hdf5_task_text(hf: Any, grp: Any, file_path: Path) -> str:
    """Resolve task text from HDF5 task attrs, LIBERO problem_info JSON, BDDL name, or filename."""
    data_grp = hf["data"] if ("data" in hf and hasattr(hf["data"], "attrs")) else None
    attr_sources: list[Any] = []
    for src in (grp, hf, data_grp):
        if src is not None and hasattr(src, "attrs") and all(src is not prev for prev in attr_sources):
            attr_sources.append(src)
    for src in (grp, hf):
        task_text = _decode_attr_text(src.attrs.get("task")) if (src is not None and hasattr(src, "attrs")) else ""
        if task_text:
            return task_text

    bddl_from_info = ""
    for src in attr_sources:
        raw_info = _decode_attr_text(src.attrs.get("problem_info"))
        if not raw_info:
            continue
        try:
            info = json.loads(raw_info)
        except (ValueError, TypeError):
            continue
        if isinstance(info, dict):
            instr = _normalize_language_instruction(info.get("language_instruction"))
            if instr:
                return instr
            bddl_from_info = bddl_from_info or _decode_attr_text(info.get("bddl_file_name"))

    if bddl_from_info:
        return _clean_task_stem(bddl_from_info)
    for src in attr_sources:
        bddl_attr = _decode_attr_text(src.attrs.get("bddl_file_name"))
        if bddl_attr:
            return _clean_task_stem(bddl_attr)
    return _clean_task_stem(file_path.stem)


def _discover_hdf5_episodes(root: Path) -> tuple[str, list[tuple[Path, str]]]:
    """Return (layout_kind, [(file_path, group_prefix), ...])."""
    h5py = _get_h5py()
    resolved = Path(root).expanduser().resolve()
    if resolved.is_dir():
        files = sorted(
            [p for p in resolved.iterdir() if p.is_file() and p.suffix.lower() in {".hdf5", ".h5"}],
            key=lambda p: _natural_sort_key(p.name),
        )
        if not files:
            nested: list[Path] = []
            for sub in sorted(
                [p for p in resolved.iterdir() if p.is_dir() and not p.name.startswith(".")],
                key=lambda p: _natural_sort_key(p.name),
            ):
                nested.extend(sorted(
                    [p for p in sub.iterdir() if p.is_file() and p.suffix.lower() in {".hdf5", ".h5"}],
                    key=lambda p: _natural_sort_key(p.name),
                ))
            files = nested
        if not files:
            raise ValueError(f"目录 {resolved.name} 中未找到 .hdf5/.h5 文件")
        first_demos = _list_robomimic_demos(files[0], h5py, require_demo_prefix=True)
        if first_demos:
            entries = [(files[0], f"data/{d}") for d in first_demos]
            for fp in files[1:]:
                entries.extend((fp, f"data/{d}") for d in _list_robomimic_demos(fp, h5py, require_demo_prefix=True))
            return "hdf5_robomimic_dir", entries
        return "hdf5_dir", [(p, "") for p in files]

    demos = _list_robomimic_demos(resolved, h5py, require_demo_prefix=False)
    if demos:
        return "hdf5_robomimic", [(resolved, f"data/{d}") for d in demos]
    return "hdf5_single", [(resolved, "")]


def _pick_default_camera_keys(img_keys: list[str]) -> list[str]:
    """Prefer RGB cameras by default when both RGB and depth streams coexist."""
    rgb_keys = [k for k in img_keys if "depth" not in k.lower()]
    return rgb_keys if rgb_keys else list(img_keys)


def _heuristic_hdf5_fields(
    numeric: list[dict[str, Any]],
    *,
    state_tokens: tuple[str, ...],
    action_tokens: tuple[str, ...],
    exclude_timestamp_from_fallback: bool,
) -> tuple[str | None, str | None, str | None]:
    state_key: str | None = None
    action_key: str | None = None
    timestamp_key: str | None = None
    for item in numeric:
        low = item["key"].lower()
        if timestamp_key is None and ("timestamp" in low or low.endswith("time") or low == "t"):
            timestamp_key = item["key"]
            if exclude_timestamp_from_fallback:
                continue
        if state_key is None and any(tok in low for tok in state_tokens):
            state_key = item["key"]
        if action_key is None and any(tok in low for tok in action_tokens):
            action_key = item["key"]
    pool = [item["key"] for item in numeric if not (exclude_timestamp_from_fallback and item["key"] == timestamp_key)]
    if state_key is None and pool:
        state_key = pool[0]
    if action_key is None and pool:
        action_key = pool[1] if len(pool) > 1 else pool[0]
    return state_key, action_key, timestamp_key


def _probe_per_frame_hdf5(layout: str, groups: list[tuple[str, list[Path]]]) -> dict[str, Any]:
    sample_files = groups[0][1]
    sample_file = sample_files[0]
    for cand_f in sample_files[:3]:
        try:
            if cand_f.stat().st_size > 0 and _is_single_frame_hdf5_file(cand_f):
                sample_file = cand_f
                break
        except OSError:
            continue
    numeric, images = _scan_per_frame_hdf5(sample_file, frame_count=len(sample_files))
    num_keys = {item["key"] for item in numeric}
    img_keys = [item["key"] for item in images]

    if "puppet/joint_position" in num_keys and "master/joint_position" in num_keys:
        state_key: str | None = "puppet/joint_position"
        action_key: str | None = "master/joint_position"
        timestamp_key: str | None = "timestamps" if "timestamps" in num_keys else None
        default_fps, confident, preset = 20.0, True, "matching_cable_hdf5"
    else:
        state_key, action_key, timestamp_key = _heuristic_hdf5_fields(
            numeric,
            state_tokens=("puppet", "qpos", "state", "joint_pos", "obs"),
            action_tokens=("master", "action", "cmd", "command", "target"),
            exclude_timestamp_from_fallback=True,
        )
        default_fps, confident, preset = 30.0, False, "custom_per_frame_hdf5"

    return {
        "format_kind": "hdf5", "layout": layout, "preset": preset, "per_frame": True,
        "episode_count": len(groups), "total_frame_files": sum(len(fs) for _, fs in groups),
        "confident": confident, "numeric_candidates": numeric, "image_candidates": images,
        "suggested_mapping": {
            "state_key": state_key, "action_key": action_key,
            "camera_keys": _pick_default_camera_keys(img_keys), "timestamp_key": timestamp_key, "fps": default_fps,
        },
    }


def _probe_standard_hdf5(root: Path) -> dict[str, Any]:
    h5py = _get_h5py()
    layout, entries = _discover_hdf5_episodes(root)
    sample_file, sample_prefix = entries[0]

    with h5py.File(sample_file, "r") as hf:
        grp = hf[sample_prefix] if sample_prefix else hf
        numeric, images = _scan_hdf5_group(grp, prefix="")

    num_keys = {item["key"] for item in numeric}
    camera_keys = [item["key"] for item in images]
    confident, preset = False, "custom_hdf5"
    state_key: str | None = None
    action_key: str | None = None
    timestamp_key: str | None = None

    if "observations/qpos" in num_keys and "action" in num_keys:
        state_key, action_key, confident, preset = "observations/qpos", "action", True, "aloha_hdf5"
    elif "actions" in num_keys and any(k in num_keys for k in _ROBOMIMIC_STATE_KEYS):
        action_key = "actions"
        state_key = next(c for c in _ROBOMIMIC_STATE_KEYS if c in num_keys)
        confident, preset = True, "robomimic_hdf5"
    else:
        state_key, action_key, timestamp_key = _heuristic_hdf5_fields(
            numeric,
            state_tokens=("qpos", "state", "joint_pos", "obs"),
            action_tokens=("action", "cmd", "command", "target"),
            exclude_timestamp_from_fallback=False,
        )

    if timestamp_key is None:
        timestamp_key = next(
            (item["key"] for item in numeric if "timestamp" in item["key"].lower()),
            None,
        )

    return {
        "format_kind": "hdf5", "layout": layout, "preset": preset,
        "episode_count": len(entries), "confident": confident,
        "numeric_candidates": numeric, "image_candidates": images,
        "suggested_mapping": {
            "state_key": state_key, "action_key": action_key, "camera_keys": camera_keys, "timestamp_key": timestamp_key,
            "fps": 20.0 if (preset == "robomimic_hdf5" or layout in {"hdf5_robomimic", "hdf5_robomimic_dir"}) else 30.0,
        },
    }


def probe_hdf5(root: Path) -> dict[str, Any]:
    """Inspect an HDF5 file/directory (including per-frame episode dirs) and sniff fields."""
    _get_h5py()
    per_frame = _discover_per_frame_hdf5_episodes(root)
    if per_frame is not None:
        layout, groups = per_frame
        return _probe_per_frame_hdf5(layout, groups)
    return _probe_standard_hdf5(root)


def _infer_hdf5_feature_names(
    state_key: str, state_dim: int, mapping_names: Any = None
) -> list[str]:
    if isinstance(mapping_names, (list, tuple)) and len(mapping_names) == state_dim:
        cleaned = [str(n).strip() for n in mapping_names]
        if all(cleaned):
            return cleaned
    low_sk = state_key.lower()
    if low_sk.endswith(("ee_states", "eef_states")) and state_dim == 6:
        return ["ee_x", "ee_y", "ee_z", "ee_ori_x", "ee_ori_y", "ee_ori_z"]
    if low_sk.endswith(("ee_pos", "eef_pos")) and state_dim == 3:
        return ["ee_x", "ee_y", "ee_z"]
    if low_sk.endswith(("joint_states", "joint_pos", "qpos")) and state_dim > 0:
        return [f"joint_{i}" for i in range(state_dim)]
    if low_sk.endswith(("gripper_states", "gripper_qpos")) and state_dim > 0:
        return [f"gripper_{i}" for i in range(state_dim)]
    return [f"dim_{i}" for i in range(state_dim)]


def load_hdf5_dataset(
    root: Path,
    mapping: dict[str, Any],
    *,
    max_episodes: int | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Load HDF5 datasets (standard multi-frame or per-frame episode directories) with lazy frames."""
    per_frame = _discover_per_frame_hdf5_episodes(root)
    if per_frame is not None:
        layout, groups = per_frame
        return _load_per_frame_hdf5_dataset(
            root,
            layout,
            groups,
            mapping,
            max_episodes=max_episodes,
            progress_cb=progress_cb,
        )

    h5py = _get_h5py()
    layout, entries = _discover_hdf5_episodes(root)
    if max_episodes and max_episodes > 0:
        entries = entries[:max_episodes]
    state_key = str(mapping.get("state_key") or "").strip()
    action_key = str(mapping.get("action_key") or state_key).strip()
    camera_keys: list[str] = [str(k) for k in (mapping.get("camera_keys") or []) if str(k).strip()]
    timestamp_key = str(mapping.get("timestamp_key") or "").strip() or None
    fps = float(mapping.get("fps") or 30.0)
    if not state_key:
        raise ValueError("请指定状态字段 (state_key)")

    # Friendly normalized camera names (LeRobot style)
    cam_key_to_name: dict[str, str] = {}
    used_names: set[str] = set()
    for ckey in camera_keys:
        short = re.sub(r"[^a-zA-Z0-9_]+", "_", ckey.split("/")[-1]).strip("_") or "camera"
        cand = f"observation.images.{short}"
        idx = 2
        while cand in used_names:
            cand = f"observation.images.{short}_{idx}"
            idx += 1
        used_names.add(cand)
        cam_key_to_name[ckey] = cand

    cameras = [cam_key_to_name[k] for k in camera_keys]
    episodes_loaded: list[dict[str, Any]] = []

    def _to_2d(raw: np.ndarray) -> np.ndarray:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        elif arr.ndim > 2:
            arr = arr.reshape(arr.shape[0], -1)
        return arr

    for ep_idx, (file_path, prefix) in enumerate(entries):
        with h5py.File(file_path, "r") as hf:
            grp = hf[prefix] if prefix else hf
            if state_key not in grp:
                raise ValueError(f"{file_path.name} 中缺少状态字段 {state_key}")
            state_mat = _to_2d(grp[state_key][:])
            action_mat = _to_2d(grp[action_key][:]) if action_key in grp else state_mat.copy()
            n_frames = min(state_mat.shape[0], action_mat.shape[0])
            state_mat = state_mat[:n_frames]
            action_mat = action_mat[:n_frames]

            if timestamp_key and timestamp_key in grp:
                ts_raw = np.asarray(grp[timestamp_key][:n_frames], dtype=np.float64).reshape(-1)
                ts_arr = _normalize_per_frame_timestamps(ts_raw, fps) if len(ts_raw) > 0 else np.arange(n_frames, dtype=np.float64) / max(fps, 1.0)
            else:
                ts_arr = np.arange(n_frames, dtype=np.float64) / max(fps, 1.0)

            providers: dict[str, Hdf5FrameProvider] = {}
            cam_meta: dict[str, dict[str, Any]] = {}
            for ckey in camera_keys:
                cname = cam_key_to_name[ckey]
                if ckey not in grp:
                    cam_meta[cname] = {"width": 0, "height": 0, "fps": fps, "codec": "missing", "missing": True}
                    continue
                ds = grp[ckey]
                compressed = _is_compressed_image_dataset(ds)
                w, h = 0, 0
                if compressed and ds.shape[0] > 0:
                    try:
                        s0 = ds[0]
                        raw = bytes(s0) if isinstance(s0, (bytes, bytearray, memoryview)) else np.asarray(s0, dtype=np.uint8).tobytes()
                        with Image.open(io.BytesIO(raw)) as im:
                            w, h = im.size
                    except Exception as exc:
                        logger.debug("HDF5 episode image dimension fallback: %s", exc)
                elif ds.ndim == 4:
                    if ds.shape[3] in (1, 3, 4):
                        h, w = int(ds.shape[1]), int(ds.shape[2])
                    else:
                        h, w = int(ds.shape[2]), int(ds.shape[3])
                full_ds_path = f"{prefix}/{ckey}".lstrip("/") if prefix else ckey
                providers[cname] = Hdf5FrameProvider(
                    file_path, full_ds_path, compressed=compressed, frame_count=int(ds.shape[0]), width=w, height=h,
                )
                cam_meta[cname] = {
                    "width": w, "height": h, "fps": fps, "codec": "jpeg" if compressed else "raw_rgb", "missing": False,
                }

            task_text = _extract_hdf5_task_text(hf, grp, file_path)

        episodes_loaded.append({
            "episode_index": ep_idx,
            "task": task_text,
            "state": state_mat,
            "action": action_mat,
            "timestamps": ts_arr,
            "frame_indices": np.arange(n_frames, dtype=np.int64),
            "frame_providers": providers,
            "camera_meta": cam_meta,
        })
        if progress_cb:
            progress_cb(ep_idx + 1, len(entries), file_path.name)

    state_dim = episodes_loaded[0]["state"].shape[1] if episodes_loaded else 0
    feature_names = _infer_hdf5_feature_names(state_key, state_dim, mapping.get("feature_names"))
    return {
        "format_version": "HDF5 (native)",
        "robot": f"HDF5 ({layout})",
        "fps": fps,
        "cameras": cameras,
        "feature_names": feature_names,
        "episodes": episodes_loaded,
    }
