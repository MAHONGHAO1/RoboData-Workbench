"""FastAPI sub-router for v2.0.0: Pluggable VLM Assistant (Test, Visual Triage, Auto-Segment, Semantic Search)."""

from __future__ import annotations

import asyncio
import io
import threading

from fastapi import APIRouter, HTTPException
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from ..errors import explain_error
from .engine import get_studio_manager
from .fs import is_remote_browse_allowed
from .language_qc import vlm_check_task_conflict
from .logging_utils import get_studio_logger
from .metrics import effective_episode_score_and_grade
from .visual_qc import evaluate_block_qa_gate
from .vlm_engine import (
    select_motion_inflection_indices,
    semantic_search_episodes,
    test_vlm_connection,
    vlm_auto_segment_episode,
    vlm_runtime_config,
    vlm_triage_episode,
)

router_vlm = APIRouter(prefix="/api/studio", tags=["studio-vlm"])
logger = get_studio_logger(__name__)
_VLM_CONCURRENCY = threading.BoundedSemaphore(4)


class VlmEpisodeRequest(BaseModel):
    episode_index: int = Field(ge=0)
    camera: str | None = None


class VlmSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=240)
    limit: int = Field(default=20, ge=1, le=100)


def _decode_gray_320x180(raw: bytes) -> np.ndarray | None:
    try:
        with Image.open(io.BytesIO(raw)) as im:
            return np.asarray(im.convert("L").resize((320, 180), Image.Resampling.BILINEAR), dtype=np.float32)
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def _replace_flagged_slots_qa(
    fetcher,
    session_id: str,
    episode_index: int,
    cam: str,
    frames: list[bytes],
    valid_indices: list[int],
    lo: int,
    hi: int,
) -> tuple[list[bytes], list[int]]:
    if len(frames) < 3:
        return frames, valid_indices
    grays = [_decode_gray_320x180(raw) for raw in frames]
    if any(g is None for g in grays):
        return frames, valid_indices
    bqa = evaluate_block_qa_gate(grays, check_freeze=False)  # type: ignore[arg-type]
    flagged = bqa["flagged_frames"]
    if not flagged:
        return frames, valid_indices
    used = set(valid_indices)
    out_frames = list(frames)
    out_indices = list(valid_indices)
    for slot in sorted(flagged):
        orig_fi = out_indices[slot]
        best_fi, best_raw, best_score = orig_fi, out_frames[slot], float(bqa["frame_scores"][slot])
        for delta in (2, -2, 5, -5):
            cand_fi = max(lo, min(hi, orig_fi + delta))
            if cand_fi == orig_fi or cand_fi in used:
                continue
            try:
                cand_raw = fetcher(session_id, episode_index, cam, cand_fi)
            except Exception as exc:
                logger.debug("QA replacement candidate skipped (ep=%s cam=%s frame=%s): %s", episode_index, cam, cand_fi, exc)
                continue
            cand_g = _decode_gray_320x180(cand_raw)
            if cand_g is None:
                continue
            trial = list(grays)
            trial[slot] = cand_g
            cand_score = float(evaluate_block_qa_gate(trial, check_freeze=False)["frame_scores"][slot])  # type: ignore[arg-type]
            if cand_score < best_score:
                best_fi, best_raw, best_score = cand_fi, cand_raw, cand_score
                grays[slot] = cand_g
                if cand_score < 1.0:
                    break
        if best_fi != orig_fi:
            used.discard(orig_fi)
            used.add(best_fi)
            out_indices[slot] = best_fi
            out_frames[slot] = best_raw
    paired = sorted(zip(out_indices, out_frames), key=lambda x: x[0])
    return [p[1] for p in paired], [p[0] for p in paired]


def _sample_episode_keyframes(
    session_id: str,
    episode_index: int,
    camera: str | None,
    *,
    k: int = 9,
) -> tuple[list[bytes], list[int]]:
    manager = get_studio_manager()
    session = manager.get_session(session_id)
    with session._lock:
        ep = session.episodes.get(episode_index)
        ep_data = session.episodes_cache.get(episode_index) or {}
        if ep is None:
            raise KeyError(f"找不到轨迹 #{episode_index}")
        n = int(ep.get("row_count") or 0)
        trim = (session.recipe.get("trims") or {}).get(str(episode_index))
        cam = camera if (camera and camera in session.cameras) else (session.cameras[0] if session.cameras else None)
        fps = float(getattr(session, "fps", 30.0) or 30.0)
        state = ep_data.get("state")
        action = ep_data.get("action")
    if not cam or n <= 0:
        return [], []
    lo, hi = 0, n - 1
    if isinstance(trim, list) and len(trim) == 2:
        lo = max(0, min(n - 1, int(trim[0])))
        hi = max(lo, min(n - 1, int(trim[1])))
    span = hi - lo + 1
    if span <= k:
        indices = list(range(lo, hi + 1))
    else:
        st_slice = state[lo : hi + 1] if (state is not None and state.ndim == 2 and state.shape[0] > hi) else None
        ac_slice = action[lo : hi + 1] if (action is not None and action.ndim == 2 and action.shape[0] > hi) else None
        if st_slice is not None or ac_slice is not None:
            picked = select_motion_inflection_indices(span, k=k, fps=fps, state=st_slice, action=ac_slice)["indices"]
            indices = [lo + int(i) for i in picked]
        else:
            indices = sorted({lo + int(round(i * (span - 1) / max(1, k - 1))) for i in range(k)})
    fetcher = manager.get_frame_jpeg if session.media_kind == "frames" else manager.get_video_frame_jpeg
    frames: list[bytes] = []
    valid_indices: list[int] = []
    for fi in indices:
        try:
            frames.append(fetcher(session_id, episode_index, cam, fi))
            valid_indices.append(fi)
        except Exception as exc:
            logger.debug("VLM frame sample skipped (ep=%s cam=%s frame=%s): %s", episode_index, cam, fi, exc)
            continue
    return _replace_flagged_slots_qa(fetcher, session_id, episode_index, cam, frames, valid_indices, lo, hi)


@router_vlm.post("/vlm/test")
async def test_vlm_endpoint():
    if not is_remote_browse_allowed():
        raise HTTPException(status_code=403, detail="远程监听模式下默认禁止触发服务端对外 VLM 探测")
    try:
        return await asyncio.to_thread(test_vlm_connection)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=explain_error(exc)) from exc


@router_vlm.post("/sessions/{session_id}/vlm/triage")
async def vlm_triage_endpoint(session_id: str, request: VlmEpisodeRequest):
    manager = get_studio_manager()
    try:
        session = manager.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    vlm_ready = vlm_runtime_config()[0]
    if vlm_ready and not is_remote_browse_allowed():
        raise HTTPException(status_code=403, detail="远程监听模式下默认禁止触发服务端对外 VLM 推理")

    with session._lock:
        ep_sum = session.episodes.get(request.episode_index)
        if ep_sum is None:
            raise HTTPException(status_code=404, detail=f"找不到轨迹 #{request.episode_index}")
        eff_score, eff_grade = effective_episode_score_and_grade(ep_sum, session.recipe)
        ep_copy = {**dict(ep_sum), "score": eff_score, "grade": eff_grade}
        task = str((session.recipe.get("task_overrides") or {}).get(str(request.episode_index)) or ep_sum.get("task") or "robot demonstration")

    def _run():
        with _VLM_CONCURRENCY:
            # Skip video decoding entirely when VLM is disabled / offline heuristic mode
            frames, indices = _sample_episode_keyframes(session_id, request.episode_index, request.camera) if vlm_ready else ([], [])
            fb_reason = "未能解码视频关键帧，已自动降级为离线运动学复核" if (vlm_ready and not frames) else None
            res = vlm_triage_episode(ep_summary=ep_copy, task=task, frame_jpegs=frames, frame_indices=indices, fallback_reason=fb_reason)
            return {"episode_index": request.episode_index, "sampled_frames": indices, **res}

    try:
        return await asyncio.to_thread(_run)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=explain_error(exc)) from exc


@router_vlm.post("/sessions/{session_id}/vlm/auto-segment")
async def vlm_auto_segment_endpoint(session_id: str, request: VlmEpisodeRequest):
    manager = get_studio_manager()
    try:
        session = manager.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    vlm_ready = vlm_runtime_config()[0]
    if vlm_ready and not is_remote_browse_allowed():
        raise HTTPException(status_code=403, detail="远程监听模式下默认禁止触发服务端对外 VLM 推理")

    with session._lock:
        ep_sum = session.episodes.get(request.episode_index)
        ep_data = session.episodes_cache.get(request.episode_index)
        if ep_sum is None or ep_data is None:
            raise HTTPException(status_code=404, detail=f"找不到轨迹 #{request.episode_index}")
        n_frames = int(ep_sum.get("row_count") or 0)
        fps = float(getattr(session, "fps", 30.0) or 30.0)
        state = ep_data.get("state")
        action = ep_data.get("action")
        task = str((session.recipe.get("task_overrides") or {}).get(str(request.episode_index)) or ep_sum.get("task") or "robot demonstration")

    def _run():
        with _VLM_CONCURRENCY:
            frames, indices = _sample_episode_keyframes(session_id, request.episode_index, request.camera) if vlm_ready else ([], [])
            fb_reason = "未能解码视频关键帧，已自动降级为离线运动学分段" if (vlm_ready and not frames) else None
            res = vlm_auto_segment_episode(
                state=state, action=action, n_frames=n_frames, base_task=task,
                frame_jpegs=frames, frame_indices=indices, fallback_reason=fb_reason, fps=fps,
            )
            return {"episode_index": request.episode_index, "sampled_frames": indices, **res}

    try:
        return await asyncio.to_thread(_run)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=explain_error(exc)) from exc


@router_vlm.post("/sessions/{session_id}/vlm/task-conflict")
async def vlm_task_conflict_endpoint(session_id: str, request: VlmEpisodeRequest):
    manager = get_studio_manager()
    try:
        session = manager.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    vlm_ready = vlm_runtime_config()[0]
    if vlm_ready and not is_remote_browse_allowed():
        raise HTTPException(status_code=403, detail="远程监听模式下默认禁止触发服务端对外 VLM 推理")

    with session._lock:
        ep_sum = session.episodes.get(request.episode_index)
        ep_data = session.episodes_cache.get(request.episode_index)
        if ep_sum is None or ep_data is None:
            raise HTTPException(status_code=404, detail=f"找不到轨迹 #{request.episode_index}")
        task = str(
            (session.recipe.get("task_overrides") or {}).get(str(request.episode_index))
            or ep_sum.get("task")
            or ""
        )
        session_meta = {
            "root_path": str(session.root_path),
            "fps": float(getattr(session, "fps", 30.0) or 30.0),
            "cameras": list(session.cameras),
            "media_kind": session.media_kind,
        }
        ep_copy = dict(ep_sum)
        cached_copy = dict(ep_data)

    def _run():
        with _VLM_CONCURRENCY:
            res = vlm_check_task_conflict(
                session_meta, ep_copy, cached_copy, task=task, camera=request.camera,
            )
            return {"episode_index": request.episode_index, "task": task, **res}

    try:
        return await asyncio.to_thread(_run)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=explain_error(exc)) from exc


@router_vlm.post("/sessions/{session_id}/vlm/search")
def vlm_search_endpoint(session_id: str, request: VlmSearchRequest):
    manager = get_studio_manager()
    try:
        session = manager.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    with session._lock:
        eps = [dict(ep) for ep in session.episodes.values()]
        recipe = dict(session.recipe)
    try:
        return semantic_search_episodes(query=request.query, episodes=eps, recipe=recipe, limit=request.limit)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
