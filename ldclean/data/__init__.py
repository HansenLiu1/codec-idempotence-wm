"""Data contracts for the clean-room experiments."""

from __future__ import annotations

from .clevrer import (
    ANNOTATED_SPLITS,
    FRAMES,
    POSITIONS,
    RAW_FRAMES,
    SPLITS,
    SUPERVISED,
    ClipSpec,
    annotation_path,
    clip_starts,
    decode_clip,
    decode_video,
    entry_positions,
    entry_valid_mask,
    load_annotation,
    load_group,
    make_plan,
    plan_digest,
    split_range,
    total_clips,
    video_path,
)

__all__ = [
    "ANNOTATED_SPLITS",
    "FRAMES",
    "POSITIONS",
    "RAW_FRAMES",
    "SPLITS",
    "SUPERVISED",
    "ClipSpec",
    "annotation_path",
    "clip_starts",
    "decode_clip",
    "decode_video",
    "entry_positions",
    "entry_valid_mask",
    "load_annotation",
    "load_group",
    "make_plan",
    "plan_digest",
    "split_range",
    "total_clips",
    "video_path",
]
