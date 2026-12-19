"""CLEVRER clip plans, video decoding and entry masks.

This is a clean-room reimplementation of the official-layout protocol:
eight frames per clip, ``start + k * stride``, non-overlapping starts, and
entry positions masked because a newly visible object cannot be predicted from
the history.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..util import canonical_json, sha256_text

FRAMES = 8
RAW_FRAMES = 128
RAW_SIZE = (480, 320)
MAX_DECODE_WORKERS = 12
SUPERVISED = (3, 4, 5, 6, 7)
# 2: first-frame enter/exit and first-three-frame exits are ignored.
FILTER_VERSION = 2
POSITIONS = len(SUPERVISED)
SPLIT_RANGE = {
    "train": (0, 10000),
    "validation": (10000, 15000),
    "test": (15000, 20000),
}
SPLITS = tuple(SPLIT_RANGE)
ANNOTATED_SPLITS = ("train", "validation")


def split_range(split: str) -> tuple[int, int]:
    if split not in SPLIT_RANGE:
        raise ValueError(f"unknown CLEVRER split {split!r}")
    return SPLIT_RANGE[split]


def video_path(root: Path, split: str, scene: int) -> Path:
    split_range(split)
    low = (scene // 1000) * 1000
    return (root / "videos" / split / f"video_{low:05d}-{low + 1000:05d}"
            / f"video_{scene:05d}.mp4")


def annotation_path(root: Path, split: str, scene: int) -> Path:
    if split not in ANNOTATED_SPLITS:
        raise ValueError(f"CLEVRER {split!r} has no motion annotations")
    low = (scene // 1000) * 1000
    return (root / "annotations" / split
            / f"annotation_{low:05d}-{low + 1000:05d}"
            / f"annotation_{scene:05d}.json")


def load_annotation(root: Path, split: str, scene: int) -> dict[str, Any]:
    path = annotation_path(root, split, scene)
    if not path.is_file():
        raise FileNotFoundError(f"missing CLEVRER annotation: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class ClipSpec:
    split: str
    scene: int
    start: int
    stride: int
    index: int
    video: Path
    root: Path

    @property
    def frames(self) -> tuple[int, ...]:
        return tuple(self.start + k * self.stride for k in range(FRAMES))

    @property
    def supervised(self) -> tuple[int, ...]:
        return self.frames[3:]


def clip_starts(stride: int = 4, non_overlapping: bool = True) -> list[int]:
    if stride <= 0:
        raise ValueError("stride must be positive")
    span = (FRAMES - 1) * stride
    if span >= RAW_FRAMES:
        raise ValueError(f"stride {stride} spans {span} >= {RAW_FRAMES}")
    step = (((span + 1) + stride - 1) // stride) * stride if non_overlapping else 16
    return list(range(0, RAW_FRAMES - span + 1, step))


def total_clips(split: str, stride: int = 4,
                non_overlapping: bool = True) -> int:
    low, high = split_range(split)
    return (high - low) * len(clip_starts(stride, non_overlapping))


def make_plan(count: int | None = None, split: str = "train",
              seed: int = 20261127, stride: int = 4, root: Path | None = None,
              non_overlapping: bool = True) -> list[ClipSpec]:
    low, high = split_range(split)
    starts = clip_starts(stride, non_overlapping)
    per_video = len(starts)
    available = (high - low) * per_video
    if count is None:
        count = available
    if count <= 0 or count > available:
        raise ValueError(f"requested {count} {split} clips, available {available}")
    scenes = np.arange(low, high)
    np.random.default_rng(seed).shuffle(scenes)
    root_path = Path(root) if root is not None else Path(".")
    plan: list[ClipSpec] = []
    for index in range(count):
        scene = int(scenes[index // per_video])
        start = starts[index % per_video]
        plan.append(ClipSpec(
            split=split, scene=scene, start=start, stride=stride, index=index,
            video=video_path(root_path, split, scene), root=root_path))
    return plan


def decode_video(path: Path, stride: int = 4, size: int = 256,
                 starts: Iterable[int] | None = None) -> dict[int, np.ndarray]:
    if starts is None:
        starts = clip_starts(stride)
    needed = {start + k * stride for start in starts for k in range(FRAMES)}
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open CLEVRER video: {path}")
    frames: dict[int, np.ndarray] = {}
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index in needed:
                frame = cv2.resize(frame, (size, size),
                                   interpolation=cv2.INTER_AREA)
                frames[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            index += 1
    finally:
        capture.release()
    if index != RAW_FRAMES:
        raise RuntimeError(f"{path}: expected {RAW_FRAMES} frames, got {index}")
    missing = sorted(needed - frames.keys())
    if missing:
        raise RuntimeError(f"{path}: missing frames {missing[:8]}")
    return frames


def _decode_worker_count(requested: int | None, videos: int) -> int:
    """Concurrent video decoders, capped by the 12-vCPU budget."""
    limit = max(1, min(MAX_DECODE_WORKERS, os.cpu_count() or 1, videos))
    if requested is None:
        return limit
    try:
        value = int(requested)
    except (TypeError, ValueError) as exc:
        raise ValueError("workers must be a positive integer") from exc
    if value <= 0:
        raise ValueError("workers must be a positive integer")
    return min(value, limit)


def load_group(plan: Iterable[ClipSpec], stride: int | None = None,
               size: int = 256, progress: bool = False,
               workers: int | None = None) -> np.ndarray:
    plan = list(plan)
    if not plan:
        return np.empty((0, FRAMES, size, size, 3), dtype=np.uint8)
    if stride is None:
        stride = plan[0].stride
    if any(spec.stride != stride for spec in plan):
        raise ValueError("all clips in a group must share one stride")

    by_video: dict[Path, list[tuple[int, ClipSpec]]] = {}
    for slot, spec in enumerate(plan):
        by_video.setdefault(spec.video, []).append((slot, spec))

    pixels = np.empty((len(plan), FRAMES, size, size, 3), dtype=np.uint8)
    tasks: list[tuple[Path, list[int]]] = []
    for video, entries in by_video.items():
        starts = sorted({spec.start for _, spec in entries})
        tasks.append((video, starts))

    def decode_one(task: tuple[Path, list[int]]
                   ) -> tuple[Path, dict[int, np.ndarray]]:
        video, starts = task
        return video, decode_video(video, stride, size, starts=starts)

    worker_count = _decode_worker_count(workers, len(tasks))
    decoded_clips = 0
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = [pool.submit(decode_one, task) for task in tasks]
        for future in as_completed(futures):
            video, cache = future.result()
            entries = by_video[video]
            for slot, spec in entries:
                pixels[slot] = np.stack([cache[index] for index in spec.frames])
            decoded_clips += len(entries)
            if progress and (decoded_clips % 100 == 0
                             or decoded_clips == len(plan)):
                print(f"    decoded {decoded_clips}/{len(plan)} clips",
                      flush=True)
    return pixels


def decode_clip(spec: ClipSpec, size: int = 256) -> np.ndarray:
    return load_group([spec], size=size)[0]


def _entry_position(spec: ClipSpec, frame: int) -> int:
    offset = frame - spec.start
    return (offset + spec.stride - 1) // spec.stride


def entry_positions(spec: ClipSpec, annotation: dict[str, Any] | None = None
                    ) -> tuple[int, ...]:
    """Supervised positions invalidated by an object entering the frame."""
    if annotation is None:
        annotation = load_annotation(spec.root, spec.split, spec.scene)
    trajectory = annotation["motion_trajectory"]
    n_obj = len(annotation["object_property"])
    start = spec.start
    stop = start + (FRAMES - 1) * spec.stride
    invalid: set[int] = set()
    for t in range(start + 1, stop + 1):
        before = trajectory[t - 1]["objects"]
        after = trajectory[t]["objects"]
        for oid in range(n_obj):
            visible_before = bool(before[oid]["inside_camera_view"])
            visible_after = bool(after[oid]["inside_camera_view"])
            if visible_before or not visible_after:
                continue
            position = _entry_position(spec, t)
            if not SUPERVISED[0] <= position <= SUPERVISED[-1]:
                continue
            sampled = start + position * spec.stride
            if trajectory[sampled]["objects"][oid]["inside_camera_view"]:
                invalid.add(position)
    return tuple(sorted(invalid))


def entry_valid_mask(plan: Iterable[ClipSpec], include_entry: bool = False
                     ) -> np.ndarray:
    """Supervision mask for clean clips, including the enter horizon."""
    plan = list(plan)
    valid = np.ones((len(plan), POSITIONS), dtype=bool)
    if include_entry:
        return valid
    cached_path: Path | None = None
    annotation: dict[str, Any] | None = None
    for row, spec in enumerate(plan):
        if spec.video != cached_path:
            annotation = load_annotation(spec.root, spec.split, spec.scene)
            cached_path = spec.video
        clean, mask = clip_supervision(spec, annotation)
        valid[row] = (
            mask if clean and mask.any()
            else np.zeros(POSITIONS, dtype=bool))
    return valid


CLEAN_FIRST_POSITIONS = 3
ENTER_MASK_HORIZON = 2


def clip_event_positions(spec: ClipSpec, annotation: dict[str, Any],
                         stride: int | None = None
                         ) -> dict[str, tuple[int, ...]]:
    """Map raw CLEVRER events to 0-based clip sample positions.

    ``collision`` is explicit in the annotation.  ``enter`` and ``exit`` are
    derived from ``inside_camera_view`` transitions.  An event between two
    samples is assigned to the next sample (ceil), matching
    ``entry_positions``.  The transition into the first sampled frame is not
    returned: the protocol treats the first frame as initialization.
    """
    step = spec.stride if stride is None else int(stride)
    span = (FRAMES - 1) * step
    start = spec.start
    stop = start + span
    collisions: set[int] = set()
    for event in annotation.get("collision") or []:
        frame = int(event["frame_id"])
        if start <= frame <= stop:
            position = (frame - start + step - 1) // step
            collisions.add(min(FRAMES - 1, max(0, position)))

    enters: set[int] = set()
    exits: set[int] = set()
    trajectory = annotation["motion_trajectory"]
    n_objects = len(trajectory[0]["objects"])
    for t in range(start + 1, stop + 1):
        before_objects = trajectory[t - 1]["objects"]
        after_objects = trajectory[t]["objects"]
        for oid in range(n_objects):
            before = bool(before_objects[oid]["inside_camera_view"])
            after = bool(after_objects[oid]["inside_camera_view"])
            if before == after:
                continue
            position = (t - start + step - 1) // step
            position = min(FRAMES - 1, max(0, position))
            (enters if after else exits).add(position)
    return {
        "collision": tuple(sorted(collisions)),
        "enter": tuple(sorted(enters)),
        "exit": tuple(sorted(exits)),
    }


def _blocking_event_positions(events: dict[str, tuple[int, ...]]
                              ) -> tuple[int, ...]:
    """Positions that make a clip unclean under the current protocol.

    Collisions in the first three sampled frames block.  An enter at sampled
    position 0 is initialization and is ignored; enters at positions 1-2
    block.  Exits never block: exits in the first three sampled frames are
    ignored, and later exits are allowed.
    """
    blocking = set(events["collision"])
    blocking.update(position for position in events["enter"] if position > 0)
    return tuple(sorted(blocking))


def clip_is_clean(spec: ClipSpec, annotation: dict[str, Any],
                  stride: int | None = None) -> bool:
    """True when no blocking event occurs in the first three sampled frames."""
    events = clip_event_positions(spec, annotation, stride)
    return all(position >= CLEAN_FIRST_POSITIONS
               for position in _blocking_event_positions(events))


def _events_loss_mask(events: dict[str, tuple[int, ...]]) -> np.ndarray:
    mask = np.ones(POSITIONS, dtype=bool)
    first = SUPERVISED[0]
    last = SUPERVISED[-1]
    for position in events["enter"]:
        if position < first:
            continue
        lo = max(first, position)
        hi = min(last, position + ENTER_MASK_HORIZON)
        if lo <= hi:
            mask[lo - first:hi - first + 1] = False
    return mask


def clip_supervision(spec: ClipSpec, annotation: dict[str, Any],
                     stride: int | None = None
                     ) -> tuple[bool, np.ndarray]:
    """Return ``(clean, loss_mask)`` for one clip.

    ``clean`` is False when a collision or a non-initial enter occurs in the
    first three sampled frames.  First-frame enter/exit is ignored, and exits
    in the first three sampled frames are ignored.  ``loss_mask`` covers
    supervised positions 3..7 and may be all False when enter events cover
    the whole supervised window.
    """
    events = clip_event_positions(spec, annotation, stride)
    clean = all(position >= CLEAN_FIRST_POSITIONS
                for position in _blocking_event_positions(events))
    if not clean:
        return False, np.zeros(POSITIONS, dtype=bool)
    return True, _events_loss_mask(events)


def enter_loss_mask(spec: ClipSpec, annotation: dict[str, Any],
                    stride: int | None = None) -> np.ndarray:
    """Boolean mask over supervised positions 3..7 (True = compute loss)."""
    events = clip_event_positions(spec, annotation, stride)
    return _events_loss_mask(events)


def filter_clean_plan(plan: Iterable[ClipSpec],
                      count: int | None = None) -> list[ClipSpec]:
    """Keep clips with a clean first three frames and usable supervision.

    ``count`` is a cap, not a hard requirement: when fewer clean usable clips
    exist, every such clip is returned.  Returned ``index`` values are
    renumbered.
    """
    if count is not None and int(count) < 0:
        raise ValueError("count must be non-negative")
    cap = None if count is None else int(count)
    cache: dict[Path, dict[str, Any]] = {}
    out: list[ClipSpec] = []
    for spec in plan:
        annotation = cache.get(spec.video)
        if annotation is None:
            annotation = load_annotation(spec.root, spec.split, spec.scene)
            cache[spec.video] = annotation
        clean, mask = clip_supervision(spec, annotation)
        if not clean or not mask.any():
            continue
        out.append(replace(spec, index=len(out)))
        if cap is not None and len(out) >= cap:
            break
    return out


def make_filtered_plan(count: int | None, split: str = "train",
                       seed: int = 20261127, stride: int = 4,
                       root: Path | None = None) -> list[ClipSpec]:
    """Shuffle candidates like ``make_plan`` and keep only clean clips."""
    if root is None:
        raise ValueError("make_filtered_plan requires a dataset root")
    candidates = make_plan(total_clips(split, stride), split, seed, stride, root)
    return filter_clean_plan(candidates, count)


def plan_digest(plan: Iterable[ClipSpec]) -> str:
    payload = [[int(spec.scene), int(spec.start), int(spec.stride),
                spec.split] for spec in plan]
    return sha256_text(canonical_json(payload))


__all__ = [
    "ANNOTATED_SPLITS",
    "FILTER_VERSION",
    "FRAMES",
    "MAX_DECODE_WORKERS",
    "POSITIONS",
    "RAW_FRAMES",
    "RAW_SIZE",
    "SPLITS",
    "SUPERVISED",
    "ClipSpec",
    "annotation_path",
    "clip_event_positions",
    "clip_is_clean",
    "clip_starts",
    "clip_supervision",
    "decode_clip",
    "decode_video",
    "enter_loss_mask",
    "entry_positions",
    "entry_valid_mask",
    "filter_clean_plan",
    "load_annotation",
    "load_group",
    "make_filtered_plan",
    "make_plan",
    "plan_digest",
    "split_range",
    "total_clips",
    "video_path",
]
