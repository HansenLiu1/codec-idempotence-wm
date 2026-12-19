"""Push-T data access, clean-room splits, clip plans and action alignment."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import torch

from .config import (
    ACTION_DIM, ACTION_SHUFFLE_SEED, DECODER_CLIP_SEED, DECODER_CLIPS,
    F0_CLIP_SEED, F0_CLIPS, FRAMES, FRAMESKIP, MIN_EPISODE_LEN, SEED,
    SIGMA_CLIP_SEED, SIGMA_CLIPS, SIZE, SPLIT_SEED, VAL_EPISODES,
    VAL_FRAMES, VAL_START_SEED,
)


def _sha256_json(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def plan_digest(plan: list[dict[str, Any]]) -> str:
    return _sha256_json({
        "frames": sorted({int(item["frames"]) for item in plan}),
        "frameskip": FRAMESKIP,
        "size": SIZE,
        "clips": [[int(item["episode"]), int(item["start"])] for item in plan],
    })


def _accum_corr():
    sums = {"x": 0.0, "y": 0.0, "xx": 0.0, "yy": 0.0, "xy": 0.0, "n": 0}

    def add(x: np.ndarray, y: np.ndarray) -> None:
        x = x.reshape(-1).astype(np.float64)
        y = y.reshape(-1).astype(np.float64)
        sums["x"] += float(x.sum())
        sums["y"] += float(y.sum())
        sums["xx"] += float((x * x).sum())
        sums["yy"] += float((y * y).sum())
        sums["xy"] += float((x * y).sum())
        sums["n"] += int(x.size)

    def result() -> float | None:
        n = sums["n"]
        if n < 2:
            return None
        cov = sums["xy"] - sums["x"] * sums["y"] / n
        vx = sums["xx"] - sums["x"] ** 2 / n
        vy = sums["yy"] - sums["y"] ** 2 / n
        denom = (vx * vy) ** 0.5
        if denom <= 1e-12:
            return None
        return float(cov / denom)

    return sums, add, result


class PushTData:
    """Push-T dataset access with episode-level split helpers."""

    def __init__(self, root: Path | str):
        self.root = Path(root)
        train_dir = self.root / "train"
        if not train_dir.is_dir():
            raise FileNotFoundError(f"missing Push-T train split: {train_dir}")
        with open(train_dir / "seq_lengths.pkl", "rb") as handle:
            self.seq_lengths = [int(x) for x in pickle.load(handle)]
        self.n_episodes = len(self.seq_lengths)

        self.dtypes: dict[str, str] = {}

        def _load(name: str) -> torch.Tensor:
            raw = torch.load(train_dir / f"{name}.pth", map_location="cpu",
                             weights_only=False)
            self.dtypes[name] = str(raw.dtype)
            return raw.float()

        self.states = _load("states")
        self.velocities = _load("velocities")
        self.rel_actions = _load("rel_actions")
        self.abs_actions = _load("abs_actions")
        self.max_frames_padded = int(self.states.shape[1])
        self._split_cache: dict[str, Any] = {}
        self._action_stats_cache: dict[str, Any] | None = None

    # ------------------------------------------------------------------ split
    def build_split(self, split_seed: int = SPLIT_SEED,
                    val_episodes: int = VAL_EPISODES,
                    min_len: int = MIN_EPISODE_LEN) -> dict[str, Any]:
        key = f"{split_seed}:{val_episodes}:{min_len}"
        if key in self._split_cache:
            return self._split_cache[key]
        lengths = np.asarray(self.seq_lengths)
        eligible = np.nonzero(lengths >= min_len)[0]
        rng = np.random.default_rng(split_seed)
        perm = rng.permutation(eligible)
        val = np.sort(perm[:val_episodes]).astype(int)
        train = np.sort(perm[val_episodes:]).astype(int)
        ignored = np.nonzero(lengths < min_len)[0]
        info = {
            "split_seed": int(split_seed),
            "min_episode_len": int(min_len),
            "val_episodes": [int(x) for x in val],
            "train_episodes": [int(x) for x in train],
            "ignored_episodes": [int(x) for x in ignored],
            "val_count": int(len(val)),
            "train_count": int(len(train)),
            "ignored_count": int(len(ignored)),
            "train_sha256": _sha256_json([int(x) for x in train]),
            "val_sha256": _sha256_json([int(x) for x in val]),
            "split_sha256": _sha256_json({
                "split_seed": int(split_seed),
                "min_len": int(min_len),
                "val": [int(x) for x in val],
                "train": [int(x) for x in train],
            }),
        }
        self._split_cache[key] = info
        return info

    # ----------------------------------------------------------- clip plans
    def _windows(self, episodes: Iterable[int], frames: int = FRAMES
                 ) -> tuple[np.ndarray, np.ndarray]:
        eps = np.asarray(list(episodes), dtype=int)
        lengths = np.asarray([self.seq_lengths[int(ep)] for ep in eps])
        span = (frames - 1) * FRAMESKIP
        counts = np.maximum(0, lengths - span).astype(np.int64)
        return eps, counts

    def sample_clips(self, episodes: Iterable[int], count: int, seed: int,
                     frames: int = FRAMES) -> list[dict[str, Any]]:
        eps, counts = self._windows(episodes, frames)
        total = int(counts.sum())
        if count > total:
            raise ValueError(
                f"requested {count} clips but only {total} valid windows")
        rng = np.random.default_rng(int(seed))
        chosen = np.sort(rng.choice(total, size=int(count), replace=False))
        cumulative = np.cumsum(counts)
        plan: list[dict[str, Any]] = []
        starts = np.concatenate([np.zeros(1, dtype=np.int64),
                                 cumulative[:-1]])
        positions = np.searchsorted(cumulative, chosen, side="right")
        for index, ep_index in zip(chosen.tolist(), positions.tolist()):
            ep = int(eps[ep_index])
            offset = int(index - starts[ep_index])
            plan.append({"episode": ep, "start": offset, "frames": int(frames)})
        plan.sort(key=lambda item: (item["episode"], item["start"]))
        return plan

    def val_plan(self, split: dict[str, Any],
                 start_seed: int = VAL_START_SEED) -> list[dict[str, Any]]:
        rng = np.random.default_rng(int(start_seed))
        plan: list[dict[str, Any]] = []
        span = (VAL_FRAMES - 1) * FRAMESKIP
        for ep in split["val_episodes"]:
            length = int(self.seq_lengths[ep])
            choices = length - span  # starts 0..length-span-1
            if choices <= 0:
                raise ValueError(
                    f"val episode {ep} length {length} too short for "
                    f"{VAL_FRAMES} frames at frameskip {FRAMESKIP}")
            start = int(rng.integers(0, choices))
            plan.append({"episode": int(ep), "start": start,
                         "frames": int(VAL_FRAMES)})
        plan.sort(key=lambda item: (item["episode"], item["start"]))
        return plan

    def make_plans(self, split: dict[str, Any] | None = None
                   ) -> dict[str, Any]:
        if split is None:
            split = self.build_split()
        train_eps = split["train_episodes"]
        f0_train = self.sample_clips(train_eps, F0_CLIPS, F0_CLIP_SEED)
        decoder_train = self.sample_clips(
            train_eps, DECODER_CLIPS, DECODER_CLIP_SEED)
        sigma = self.sample_clips(train_eps, SIGMA_CLIPS, SIGMA_CLIP_SEED)
        val = self.val_plan(split)
        return {
            "f0_train": f0_train,
            "decoder_train": decoder_train,
            "sigma": sigma,
            "val": val,
            "hashes": {
                "f0_train_sha256": plan_digest(f0_train),
                "decoder_train_sha256": plan_digest(decoder_train),
                "sigma_sha256": plan_digest(sigma),
                "val_sha256": plan_digest(val),
            },
        }

    # -------------------------------------------------------------- actions
    def macro_actions_raw(self, plan: list[dict[str, Any]],
                          n_blocks: int) -> torch.Tensor:
        """Raw concatenated macro-actions ``[N, n_blocks, 10]``."""
        out = torch.empty((len(plan), n_blocks, ACTION_DIM),
                          dtype=torch.float32)
        for index, item in enumerate(plan):
            ep = int(item["episode"])
            start = int(item["start"])
            length = n_blocks * FRAMESKIP
            raw = self.rel_actions[ep, start:start + length].reshape(
                n_blocks, FRAMESKIP, 2).reshape(n_blocks, ACTION_DIM)
            out[index] = raw
        return out

    def action_stats(self, train_episodes: Iterable[int]
                     ) -> dict[str, Any]:
        key = hashlib.sha256(
            json.dumps([int(x) for x in train_episodes]).encode()).hexdigest()
        if self._action_stats_cache is not None and \
                self._action_stats_cache.get("episode_sha256") == key:
            return self._action_stats_cache
        total = np.zeros(ACTION_DIM, dtype=np.float64)
        total_sq = np.zeros(ACTION_DIM, dtype=np.float64)
        count = 0
        rel_np = self.rel_actions.numpy()
        for ep in train_episodes:
            length = int(self.seq_lengths[int(ep)])
            if length < FRAMESKIP:
                continue
            r = rel_np[int(ep), :length].astype(np.float64)
            # windows of FRAMESKIP consecutive raw actions, step-major
            windows = np.lib.stride_tricks.sliding_window_view(
                r, (FRAMESKIP, 2))[:, 0, :, :]  # [T-K+1, K, 2]
            windows = windows.reshape(windows.shape[0], ACTION_DIM)
            total += windows.sum(axis=0)
            total_sq += (windows * windows).sum(axis=0)
            count += windows.shape[0]
        mean = total / max(count, 1)
        var = np.maximum(total_sq / max(count, 1) - mean * mean, 1e-12)
        std = np.maximum(np.sqrt(var), 1e-6)
        stats = {
            "action_mean": mean.astype(np.float32).tolist(),
            "action_std": std.astype(np.float32).tolist(),
            "blocks": int(count),
            "episode_sha256": key,
            "definition": (
                "concat of 5 consecutive raw rel_actions (step-major, 10-D) "
                "over every valid frame-aligned block in the training episodes"),
        }
        self._action_stats_cache = stats
        return stats

    @staticmethod
    def normalise_actions(actions: torch.Tensor,
                          stats: dict[str, Any]) -> torch.Tensor:
        mean = torch.as_tensor(stats["action_mean"], dtype=torch.float32)
        std = torch.as_tensor(stats["action_std"], dtype=torch.float32)
        return (actions.float() - mean) / std

    # --------------------------------------------------------------- pixels
    def _video_path(self, episode: int) -> Path:
        return self.root / "train" / "obses" / f"episode_{int(episode):03d}.mp4"

    def load_pixels(self, plan: list[dict[str, Any]], *,
                    workers: int | None = None,
                    progress: bool = False) -> np.ndarray:
        """Decode clips to uint8 ``[N, frames, 256, 256, 3]`` RGB."""
        if not plan:
            raise ValueError("empty plan")
        n_frames = int(plan[0]["frames"])
        if any(int(item["frames"]) != n_frames for item in plan):
            raise ValueError("all clips in a group must have the same frames")
        by_episode: dict[int, list[int]] = {}
        for slot, item in enumerate(plan):
            by_episode.setdefault(int(item["episode"]), []).append(slot)
        needed: dict[int, list[int]] = {}
        for ep, slots in by_episode.items():
            indices = sorted({
                int(plan[slot]["start"]) + k * FRAMESKIP
                for slot in slots for k in range(n_frames)
            })
            needed[ep] = indices

        pixels = np.empty((len(plan), n_frames, SIZE, SIZE, 3),
                          dtype=np.uint8)

        def decode_episode(ep: int):
            cv2.setNumThreads(1)
            required = set(needed[ep])
            max_index = max(required)
            capture = cv2.VideoCapture(str(self._video_path(ep)))
            if not capture.isOpened():
                raise RuntimeError(
                    f"cannot open Push-T video {self._video_path(ep)}")
            found: dict[int, np.ndarray] = {}
            index = 0
            try:
                while index <= max_index:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if index in required:
                        frame = cv2.resize(
                            frame, (SIZE, SIZE),
                            interpolation=cv2.INTER_CUBIC)
                        found[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    index += 1
            finally:
                capture.release()
            missing = sorted(required - set(found))
            if missing:
                raise RuntimeError(
                    f"episode {ep}: missing frames {missing[:8]} "
                    f"(read {index}, needed {max_index})")
            return ep, found

        worker_count = min(int(workers or min(8, os.cpu_count() or 1)),
                           len(needed))
        completed = 0
        with ThreadPoolExecutor(max_workers=max(1, worker_count)) as pool:
            futures = [pool.submit(decode_episode, ep) for ep in needed]
            for future in as_completed(futures):
                ep, found = future.result()
                for slot in by_episode[ep]:
                    item = plan[slot]
                    start = int(item["start"])
                    pixels[slot] = np.stack(
                        [found[start + k * FRAMESKIP]
                         for k in range(n_frames)])
                completed += 1
                if progress and (completed % 200 == 0
                                 or completed == len(needed)):
                    print(f"    decoded {completed}/{len(needed)} episodes",
                          flush=True)
        return pixels

    # ---------------------------------------------------------------- audit
    def official_val_summary(self) -> dict[str, Any]:
        val_dir = self.root / "val"
        with open(val_dir / "seq_lengths.pkl", "rb") as handle:
            lengths = [int(x) for x in pickle.load(handle)]
        states = torch.load(val_dir / "states.pth", map_location="cpu",
                            weights_only=False)
        rel = torch.load(val_dir / "rel_actions.pth", map_location="cpu",
                         weights_only=False)
        return {
            "episodes": len(lengths),
            "length_min": int(min(lengths)),
            "length_max": int(max(lengths)),
            "length_mean": round(float(np.mean(lengths)), 2),
            "states_shape": list(states.shape),
            "rel_actions_shape": list(rel.shape),
            "used_in_training": False,
            "role": "official val, extra sanity check only",
        }

    def causal_alignment_report(self, train_episodes: Iterable[int]
                                ) -> dict[str, Any]:
        """Phase 0 action-displacement causality checks on train episodes."""
        rel = self.rel_actions.numpy()
        abs_a = self.abs_actions.numpy()
        states = self.states.numpy()
        corr_rel_t, add_rel_t, res_rel_t = _accum_corr()
        corr_rel_t1, add_rel_t1, res_rel_t1 = _accum_corr()
        corr_abs_t, add_abs_t, res_abs_t = _accum_corr()
        corr_abs_t1, add_abs_t1, res_abs_t1 = _accum_corr()
        corr_diff_same, add_diff_same, res_diff_same = _accum_corr()
        corr_diff_shift, add_diff_shift, res_diff_shift = _accum_corr()
        abs_minus_state_rel = []
        abs_match_cur = []
        abs_match_next = []
        rel_minus_dp_mean = []
        rel_mean = []
        dp_mean = []
        n_episodes_used = 0
        for ep in train_episodes:
            length = int(self.seq_lengths[int(ep)])
            if length < 3:
                continue
            p = states[int(ep), :length, :2].astype(np.float64)
            r = rel[int(ep), :length].astype(np.float64)
            a = abs_a[int(ep), :length].astype(np.float64)
            dp = p[1:] - p[:-1]
            rt = r[:-1]
            rt1 = r[1:]
            at = a[:-1] - p[:-1]
            at1 = a[1:] - p[:-1]
            add_rel_t(rt, dp)
            add_rel_t1(rt1, dp)
            add_abs_t(at, dp)
            add_abs_t1(at1, dp)
            abs_minus_state_rel.append(np.abs((a[:-1] - p[:-1]) - rt).mean())
            abs_match_cur.append(np.abs(a[:-1] - p[1:]).mean())
            abs_match_next.append(np.abs(a[1:] - p[1:]).mean())
            rel_minus_dp_mean.append(np.abs(rt - dp).mean())
            rel_mean.append(np.abs(rt).mean())
            dp_mean.append(np.abs(dp).mean())
            if length >= 4:
                dr = r[1:-1] - r[:-2]
                ddp = dp[1:] - dp[:-1]
                add_diff_same(dr, ddp)
                dr_shift = r[2:] - r[1:-1]
                add_diff_shift(dr_shift, ddp)
            n_episodes_used += 1
        result = {
            "episodes_checked": n_episodes_used,
            "corr_rel_t__dp_t": res_rel_t(),
            "corr_rel_t1__dp_t": res_rel_t1(),
            "corr_abs_minus_pos_t__dp_t": res_abs_t(),
            "corr_abs_minus_pos_t1__dp_t": res_abs_t1(),
            "diff_corr_same_index": res_diff_same(),
            "diff_corr_next_index": res_diff_shift(),
            "mean_abs_abs_cur_minus_next_agent": float(
                np.mean(abs_match_cur)),
            "mean_abs_abs_next_minus_next_agent": float(
                np.mean(abs_match_next)),
            "mean_abs_abs_minus_pos_minus_rel": float(
                np.mean(abs_minus_state_rel)),
            "mean_abs_rel_minus_dp": float(np.mean(rel_minus_dp_mean)),
            "mean_abs_rel": float(np.mean(rel_mean)),
            "mean_abs_dp": float(np.mean(dp_mean)),
            "action_scale_raw_units": 100.0,
            "chosen_action_field": "rel_actions.pth",
            "field_note": (
                "actions.pth does not exist in the release; rel_actions.pth "
                "and abs_actions.pth both exist. rel_actions[t] drives raw "
                "frame t -> t+1; raw units are action_scale=100 times the "
                "environment action; 5 consecutive raw actions are "
                "concatenated into a 10-D macro-action."),
        }
        return result

    def array_summary(self) -> dict[str, Any]:
        return {
            "data_root": str(self.root),
            "files": sorted(p.name for p in (self.root / "train").iterdir()),
            "states_shape": list(self.states.shape),
            "states_dtype": self.dtypes.get("states"),
            "velocities_shape": list(self.velocities.shape),
            "velocities_dtype": self.dtypes.get("velocities"),
            "rel_actions_shape": list(self.rel_actions.shape),
            "rel_actions_dtype": self.dtypes.get("rel_actions"),
            "abs_actions_shape": list(self.abs_actions.shape),
            "abs_actions_dtype": self.dtypes.get("abs_actions"),
            "seq_lengths": {
                "n": len(self.seq_lengths),
                "min": int(min(self.seq_lengths)),
                "max": int(max(self.seq_lengths)),
                "median": float(np.median(self.seq_lengths)),
                "mean": round(float(np.mean(self.seq_lengths)), 2),
                "count_ge_36": int(sum(x >= 36 for x in self.seq_lengths)),
                "count_ge_61": int(sum(x >= 61 for x in self.seq_lengths)),
            },
            "padded_length": self.max_frames_padded,
            "state_columns": ["agent_x", "agent_y", "block_x", "block_y",
                              "block_angle"],
            "velocity_columns": ["agent_vx", "agent_vy"],
            "action_columns": ["action_x", "action_y"],
        }

    def episode_states(self, episode: int, n_frames: int,
                       start: int) -> np.ndarray:
        """GT states at the sampled frames of a clip (for calibration)."""
        indices = [int(start) + k * FRAMESKIP for k in range(n_frames)]
        return self.states[int(episode), indices].numpy()


__all__ = ["PushTData", "plan_digest"]
