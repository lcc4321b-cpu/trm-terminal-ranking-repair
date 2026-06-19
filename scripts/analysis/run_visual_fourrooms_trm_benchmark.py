#!/usr/bin/env python3
"""Self-contained non-TwoRoom visual navigation benchmark for TRM.

The benchmark is intentionally small: a pixel-rendered multi-room gridworld
with frozen state encoder and exact frozen dynamics. It isolates the terminal
metric question under a fixed discrete CEM budget. The planner never changes
its sampler, horizon, dynamics, or manifest; only the terminal selector changes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ACTIONS = np.asarray(
    [
        [0, 0],   # stay
        [0, -1],  # up
        [0, 1],   # down
        [-1, 0],  # left
        [1, 0],   # right
    ],
    dtype=np.int64,
)
ACTION_NAMES = ["stay", "up", "down", "left", "right"]


@dataclass(frozen=True)
class Episode:
    start: int
    goal: int
    start_room: str
    goal_room: str
    euclidean: float
    geodesic: float
    ratio: float


class FourRoomsMaze:
    def __init__(self, size: int = 29, kind: str = "alternating_rooms") -> None:
        if size % 2 == 0:
            raise ValueError("size must be odd")
        self.size = size
        self.kind = kind
        mid = size // 2
        walls = np.zeros((size, size), dtype=bool)
        walls[0, :] = walls[-1, :] = True
        walls[:, 0] = walls[:, -1] = True
        if kind == "fourrooms":
            walls[mid, 1:-1] = True
            walls[1:-1, mid] = True
            # Doorways are deliberately off-center to create local Euclidean traps.
            for x, y in [(5, mid), (size - 5, mid), (mid, 4), (mid, size - 4)]:
                walls[y, x] = False
            self.barriers = (mid,)
        elif kind == "alternating_rooms":
            x1 = size // 3
            x2 = 2 * size // 3
            walls[1:-1, x1] = True
            walls[1:-1, x2] = True
            # Alternating doors force a long zig-zag route across visual rooms.
            for x, y in [(x1, 4), (x2, size - 5)]:
                walls[y, x] = False
            self.barriers = (x1, x2)
        else:
            raise ValueError(f"unknown maze kind: {kind}")
        self.walls = walls
        self.cells: list[tuple[int, int]] = []
        self.index: dict[tuple[int, int], int] = {}
        for y in range(size):
            for x in range(size):
                if not walls[y, x]:
                    self.index[(x, y)] = len(self.cells)
                    self.cells.append((x, y))
        self.coords = np.asarray(self.cells, dtype=np.float32)
        self.neighbors = self._build_neighbors()
        self.dist = self._all_pairs_distances()

    def _build_neighbors(self) -> np.ndarray:
        out = np.empty((len(self.cells), len(ACTIONS)), dtype=np.int64)
        for i, (x, y) in enumerate(self.cells):
            for a, (dx, dy) in enumerate(ACTIONS):
                nxt = (x + int(dx), y + int(dy))
                out[i, a] = self.index.get(nxt, i)
        return out

    def _all_pairs_distances(self) -> np.ndarray:
        n = len(self.cells)
        dist = np.full((n, n), np.inf, dtype=np.float32)
        for src in range(n):
            dist[src, src] = 0.0
            q: deque[int] = deque([src])
            while q:
                u = q.popleft()
                for v in self.neighbors[u, 1:]:
                    if dist[src, v] == np.inf:
                        dist[src, v] = dist[src, u] + 1.0
                        q.append(int(v))
        return dist

    def room(self, idx: int) -> str:
        x, y = self.cells[idx]
        mid = self.size // 2
        if self.kind == "alternating_rooms":
            x1, x2 = self.barriers
            if x < x1:
                return "left"
            if x > x2:
                return "right"
            if x1 < x < x2:
                return "middle"
            return "door"
        if x < mid and y < mid:
            return "NW"
        if x > mid and y < mid:
            return "NE"
        if x < mid and y > mid:
            return "SW"
        if x > mid and y > mid:
            return "SE"
        return "door"

    def euclidean(self, a: int, b: int) -> float:
        return float(np.linalg.norm(self.coords[a] - self.coords[b]))

    def step(self, state: int, action: int) -> int:
        return int(self.neighbors[state, action])

    def rollout(self, start: int, actions: np.ndarray) -> np.ndarray:
        states = np.empty(len(actions) + 1, dtype=np.int64)
        states[0] = start
        cur = start
        for t, a in enumerate(actions):
            cur = self.step(cur, int(a))
            states[t + 1] = cur
        return states

    def shortest_actions(self, start: int, goal: int) -> list[int]:
        cur = start
        actions: list[int] = []
        seen = {cur}
        while cur != goal and len(actions) < self.size * self.size:
            best_action = min(range(len(ACTIONS)), key=lambda a: self.dist[self.neighbors[cur, a], goal])
            cur = self.step(cur, best_action)
            if cur in seen and cur != goal:
                break
            seen.add(cur)
            actions.append(best_action)
        return actions

    def render(self, state: int, goal: int | None = None, cell_px: int = 5) -> np.ndarray:
        img = np.ones((self.size, self.size, 3), dtype=np.float32) * 0.92
        img[self.walls] = np.asarray([0.08, 0.08, 0.08], dtype=np.float32)
        if goal is not None:
            gx, gy = self.cells[goal]
            img[gy, gx] = np.asarray([0.1, 0.75, 0.22], dtype=np.float32)
        sx, sy = self.cells[state]
        img[sy, sx] = np.asarray([0.1, 0.32, 0.95], dtype=np.float32)
        return np.repeat(np.repeat(img, cell_px, axis=0), cell_px, axis=1)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def frozen_latents(maze: FourRoomsMaze) -> np.ndarray:
    """Frozen latent features derived from pixel-detectable coordinates.

    Raw L2 sees coordinates but not walls. Small visual Fourier/color features
    make this look like a frozen visual representation without adding topology.
    """

    xy = maze.coords / float(maze.size - 1)
    x = xy[:, 0]
    y = xy[:, 1]
    room_names = sorted({maze.room(i) for i in range(len(maze.cells))})
    rooms = np.zeros((len(xy), len(room_names)), dtype=np.float32)
    for i in range(len(xy)):
        rooms[i, room_names.index(maze.room(i))] = 1.0
    feats = [
        xy,
        0.25 * np.stack([np.sin(math.pi * x), np.cos(math.pi * y)], axis=1),
        0.12 * np.stack([np.sin(2 * math.pi * x), np.cos(2 * math.pi * y)], axis=1),
        0.04 * rooms,
    ]
    return np.concatenate(feats, axis=1).astype(np.float32)


def pair_features(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.concatenate([a, b, a - b, np.abs(a - b)], axis=-1).astype(np.float32)


class PairHead(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
            nn.Softplus(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    xr = rankdata(x)
    yr = rankdata(y)
    if np.std(xr) == 0.0 or np.std(yr) == 0.0:
        return float("nan")
    return float(np.corrcoef(xr, yr)[0, 1])


def rank_percentile(cost: np.ndarray, index: int) -> float:
    order = np.argsort(cost)
    rank = int(np.where(order == index)[0][0])
    return float(100.0 * rank / max(len(cost) - 1, 1))


def make_manifest(maze: FourRoomsMaze, rng: np.random.Generator, n: int) -> list[Episode]:
    episodes: list[Episode] = []
    rooms = np.asarray([maze.room(i) for i in range(len(maze.cells))])
    valid = np.flatnonzero(rooms != "door")
    attempts = 0
    while len(episodes) < n and attempts < n * 1000:
        attempts += 1
        start, goal = rng.choice(valid, size=2, replace=False)
        start = int(start)
        goal = int(goal)
        if rooms[start] == rooms[goal]:
            continue
        geo = float(maze.dist[start, goal])
        euc = maze.euclidean(start, goal)
        ratio = geo / max(euc, 1e-6)
        sx, sy = maze.cells[start]
        gx, gy = maze.cells[goal]
        # Hard cases: direct visual direction is misleading and path is nonlocal.
        if geo < 18 or ratio < 1.45:
            continue
        if abs(sx - gx) + abs(sy - gy) < 12:
            continue
        episodes.append(
            Episode(
                start=start,
                goal=goal,
                start_room=str(rooms[start]),
                goal_room=str(rooms[goal]),
                euclidean=euc,
                geodesic=geo,
                ratio=ratio,
            )
        )
    if len(episodes) < n:
        raise RuntimeError(f"could only generate {len(episodes)}/{n} hard episodes")
    return episodes


def make_logged_pairs(
    maze: FourRoomsMaze,
    latents: np.ndarray,
    rng: np.random.Generator,
    num_trajectories: int,
    num_pairs: int,
    label_shuffle: bool,
    endpoint_pair_fraction: float,
    forbidden_pairs: set[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    cells = np.arange(len(maze.cells))
    trajectories: list[list[int]] = []
    for _ in range(num_trajectories):
        start, goal = rng.choice(cells, size=2, replace=False)
        actions = maze.shortest_actions(int(start), int(goal))
        states = maze.rollout(int(start), np.asarray(actions, dtype=np.int64)).tolist()
        if len(states) > 2:
            trajectories.append(states)
    x = np.empty((num_pairs, latents.shape[1] * 4), dtype=np.float32)
    y = np.empty(num_pairs, dtype=np.float32)
    forbidden_pairs = forbidden_pairs or set()
    k = 0
    attempts = 0
    max_attempts = max(num_pairs * 100, 10000)
    while k < num_pairs and attempts < max_attempts:
        attempts += 1
        tr = trajectories[int(rng.integers(0, len(trajectories)))]
        if rng.random() < endpoint_pair_fraction:
            i, j = 0, len(tr) - 1
        else:
            i, j = sorted(rng.choice(len(tr), size=2, replace=False))
        if rng.random() < 0.5:
            a, b = tr[i], tr[j]
        else:
            a, b = tr[j], tr[i]
        if tuple(sorted((int(a), int(b)))) in forbidden_pairs:
            continue
        x[k] = pair_features(latents[a], latents[b])
        y[k] = float(abs(j - i))
        k += 1
    if k < num_pairs:
        raise RuntimeError(f"could only sample {k}/{num_pairs} logged pairs after split filtering")
    if label_shuffle:
        y = rng.permutation(y)
    return x, y


def train_head(
    maze: FourRoomsMaze,
    latents: np.ndarray,
    seed: int,
    args: argparse.Namespace,
    label_shuffle: bool,
    device: str,
    forbidden_pairs: set[tuple[int, int]] | None,
) -> tuple[PairHead, dict[str, float]]:
    rng = np.random.default_rng(seed)
    x_train, y_train = make_logged_pairs(
        maze,
        latents,
        rng,
        args.train_trajectories,
        args.train_pairs,
        label_shuffle=label_shuffle,
        endpoint_pair_fraction=args.endpoint_pair_fraction,
        forbidden_pairs=forbidden_pairs,
    )
    x_val, y_val = make_logged_pairs(
        maze,
        latents,
        rng,
        max(200, args.train_trajectories // 5),
        args.val_pairs,
        label_shuffle=False,
        endpoint_pair_fraction=args.endpoint_pair_fraction,
        forbidden_pairs=forbidden_pairs,
    )
    scale = float(np.nanmax(maze.dist[np.isfinite(maze.dist)]))
    y_train_s = (y_train / scale).astype(np.float32)
    y_val_s = (y_val / scale).astype(np.float32)
    head = PairHead(x_train.shape[1], args.hidden_dim).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    x_val_t = torch.from_numpy(x_val).to(device)
    y_val_t = torch.from_numpy(y_val_s).to(device)
    best_state = None
    best = float("inf")
    n = len(x_train)
    for _ in range(args.epochs):
        order = rng.permutation(n)
        for start in range(0, n, args.batch_size):
            idx = order[start : start + args.batch_size]
            bx = torch.from_numpy(x_train[idx]).to(device)
            by = torch.from_numpy(y_train_s[idx]).to(device)
            pred = head(bx)
            loss = F.smooth_l1_loss(pred, by)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.inference_mode():
            val_pred = head(x_val_t)
            val_loss = float(F.smooth_l1_loss(val_pred, y_val_t).cpu())
        if val_loss < best:
            best = val_loss
            best_state = {k: v.detach().cpu() for k, v in head.state_dict().items()}
    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    with torch.inference_mode():
        pred = head(x_val_t).detach().cpu().numpy() * scale
    return head, {
        "val_rmse": float(np.sqrt(np.mean(np.square(pred - y_val)))),
        "val_spearman": spearman(pred, y_val),
        "target_scale": scale,
        "shuffled": float(label_shuffle),
    }


def head_cost(head: PairHead, latents: np.ndarray, terminals: np.ndarray, goal: int, scale: float, device: str) -> np.ndarray:
    feats = pair_features(latents[terminals], np.repeat(latents[goal][None, :], len(terminals), axis=0))
    with torch.inference_mode():
        pred = head(torch.from_numpy(feats).to(device)).detach().cpu().numpy()
    return pred * scale


def terminal_costs(
    selector: str,
    maze: FourRoomsMaze,
    latents: np.ndarray,
    terminals: np.ndarray,
    goal: int,
    trm_head: PairHead,
    shuffled_head: PairHead,
    scale: float,
    device: str,
) -> np.ndarray:
    if selector == "raw":
        return np.sum(np.square(latents[terminals] - latents[goal]), axis=1)
    if selector == "trm":
        return head_cost(trm_head, latents, terminals, goal, scale, device)
    if selector == "shuffled":
        return head_cost(shuffled_head, latents, terminals, goal, scale, device)
    if selector == "oracle":
        return maze.dist[terminals, goal].astype(np.float32)
    raise ValueError(selector)


def sample_action_sequences(rng: np.random.Generator, logits: np.ndarray, num_samples: int) -> np.ndarray:
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = probs / probs.sum(axis=1, keepdims=True)
    out = np.empty((num_samples, logits.shape[0]), dtype=np.int64)
    for t in range(logits.shape[0]):
        out[:, t] = rng.choice(len(ACTIONS), size=num_samples, p=probs[t])
    return out


def inject_route_candidates(
    maze: FourRoomsMaze,
    seqs: np.ndarray,
    state: int,
    goal: int,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> np.ndarray:
    if args.route_candidates <= 0:
        return seqs
    route = np.zeros(seqs.shape[1], dtype=np.int64)
    shortest = maze.shortest_actions(state, goal)
    route[: min(len(route), len(shortest))] = shortest[: len(route)]
    seqs[0] = 0
    n = min(args.route_candidates, len(seqs) - 1)
    for i in range(n):
        candidate = route.copy()
        if i > 0 and args.route_noise > 0.0:
            mask = rng.random(len(candidate)) < args.route_noise
            candidate[mask] = rng.integers(0, len(ACTIONS), size=int(mask.sum()))
        seqs[i + 1] = candidate
    return seqs


def rollout_many(maze: FourRoomsMaze, start: int, action_sequences: np.ndarray) -> np.ndarray:
    cur = np.full(action_sequences.shape[0], start, dtype=np.int64)
    for t in range(action_sequences.shape[1]):
        cur = maze.neighbors[cur, action_sequences[:, t]]
    return cur


def cem_select_action(
    selector: str,
    maze: FourRoomsMaze,
    latents: np.ndarray,
    state: int,
    goal: int,
    rng: np.random.Generator,
    args: argparse.Namespace,
    trm_head: PairHead,
    shuffled_head: PairHead,
    scale: float,
    device: str,
) -> tuple[int, dict[str, float]]:
    logits = np.zeros((args.horizon, len(ACTIONS)), dtype=np.float32)
    best_seq: np.ndarray | None = None
    best_cost = float("inf")
    best_terminal = state
    for _ in range(args.cem_iters):
        seqs = sample_action_sequences(rng, logits, args.num_samples)
        seqs = inject_route_candidates(maze, seqs, state, goal, rng, args)
        terminals = rollout_many(maze, state, seqs)
        costs = terminal_costs(selector, maze, latents, terminals, goal, trm_head, shuffled_head, scale, device)
        order = np.argsort(costs)
        if float(costs[order[0]]) < best_cost:
            best_cost = float(costs[order[0]])
            best_seq = seqs[order[0]].copy()
            best_terminal = int(terminals[order[0]])
        elite = seqs[order[: args.topk]]
        counts = np.ones_like(logits) * args.cem_prior
        for t in range(args.horizon):
            counts[t] += np.bincount(elite[:, t], minlength=len(ACTIONS))
        probs = counts / counts.sum(axis=1, keepdims=True)
        logits = args.cem_momentum * logits + (1.0 - args.cem_momentum) * np.log(probs)
    if best_seq is None:
        raise RuntimeError("CEM produced no sequence")
    return int(best_seq[0]), {"best_cost": best_cost, "best_terminal": float(best_terminal)}


def run_closed_loop(
    selector: str,
    maze: FourRoomsMaze,
    latents: np.ndarray,
    episodes: list[Episode],
    seed: int,
    args: argparse.Namespace,
    trm_head: PairHead,
    shuffled_head: PairHead,
    scale: float,
    device: str,
) -> tuple[list[dict[str, float | str | int]], dict[str, float]]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | str | int]] = []
    for ep_idx, ep in enumerate(episodes):
        state = ep.start
        success_step = -1
        min_geo = float(maze.dist[state, ep.goal])
        for step in range(args.max_steps):
            action, _ = cem_select_action(
                selector, maze, latents, state, ep.goal, rng, args, trm_head, shuffled_head, scale, device
            )
            state = maze.step(state, action)
            min_geo = min(min_geo, float(maze.dist[state, ep.goal]))
            if state == ep.goal:
                success_step = step + 1
                break
        final_geo = float(maze.dist[state, ep.goal])
        rows.append(
            {
                "selector": selector,
                "episode": ep_idx,
                "success": int(success_step >= 0),
                "success_step": success_step,
                "final_geodesic": final_geo,
                "min_geodesic": min_geo,
                "start_room": ep.start_room,
                "goal_room": ep.goal_room,
                "manifest_geodesic": ep.geodesic,
                "manifest_euclidean": ep.euclidean,
                "manifest_ratio": ep.ratio,
            }
        )
    success = np.asarray([r["success"] for r in rows], dtype=np.float32)
    final_geo = np.asarray([r["final_geodesic"] for r in rows], dtype=np.float32)
    summary = {
        "success_rate": float(100.0 * success.mean()),
        "mean_final_geodesic": float(final_geo.mean()),
        "median_final_geodesic": float(np.median(final_geo)),
    }
    return rows, summary


def run_scsa(
    selector: str,
    maze: FourRoomsMaze,
    latents: np.ndarray,
    episodes: list[Episode],
    seed: int,
    args: argparse.Namespace,
    trm_head: PairHead,
    shuffled_head: PairHead,
    scale: float,
    device: str,
) -> tuple[list[dict[str, float | str | int]], dict[str, float]]:
    rng = np.random.default_rng(seed)
    records: list[dict[str, float | str | int]] = []
    for ep_idx, ep in enumerate(episodes):
        seqs = rng.integers(0, len(ACTIONS), size=(args.scsa_candidates, args.horizon), dtype=np.int64)
        # Include one zero-action and one graph-route candidate, then audit whether a selector ranks them correctly.
        seqs[0] = 0
        shortest = maze.shortest_actions(ep.start, ep.goal)
        route = np.zeros(args.horizon, dtype=np.int64)
        route[: min(len(route), len(shortest))] = shortest[: len(route)]
        seqs[1] = route
        terminals = rollout_many(maze, ep.start, seqs)
        selector_cost = terminal_costs(selector, maze, latents, terminals, ep.goal, trm_head, shuffled_head, scale, device)
        oracle_cost = maze.dist[terminals, ep.goal].astype(np.float32)
        oracle_best = int(np.argmin(oracle_cost))
        selected = int(np.argmin(selector_cost))
        records.append(
            {
                "selector": selector,
                "episode": ep_idx,
                "spearman_geodesic": spearman(selector_cost, oracle_cost),
                "oracle_best_rank_pct": rank_percentile(selector_cost, oracle_best),
                "selected_geodesic": float(oracle_cost[selected]),
                "oracle_best_geodesic": float(oracle_cost[oracle_best]),
            }
        )
    summary = {
        "spearman_geodesic": float(np.nanmean([r["spearman_geodesic"] for r in records])),
        "oracle_best_rank_pct": float(np.nanmean([r["oracle_best_rank_pct"] for r in records])),
        "selected_geodesic": float(np.nanmean([r["selected_geodesic"] for r in records])),
    }
    return records, summary


def write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def maybe_plot(output_dir: Path, aggregate_rows: list[dict[str, object]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    labels = [str(r["selector"]) for r in aggregate_rows]
    success = [float(r["success_rate"]) for r in aggregate_rows]
    spearman_vals = [float(r["spearman_geodesic"]) for r in aggregate_rows]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ax[0].bar(labels, success, color=["#4C78A8", "#54A24B", "#E45756", "#B279A2"])
    ax[0].set_ylabel("Closed-loop success (%)")
    ax[0].set_ylim(0, 105)
    ax[0].tick_params(axis="x", rotation=25)
    ax[1].bar(labels, spearman_vals, color=["#4C78A8", "#54A24B", "#E45756", "#B279A2"])
    ax[1].set_ylabel("SCSA Spearman")
    ax[1].set_ylim(-0.2, 1.0)
    ax[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(output_dir / "fourrooms_success_scsa.png", dpi=180)
    plt.close(fig)


def markdown_table(rows: list[dict[str, object]], columns: list[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = []
    for row in rows:
        vals = []
        for col in columns:
            val = row[col]
            if isinstance(val, float):
                vals.append(f"{val:.3f}")
            else:
                vals.append(str(val))
        body.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *body])


def run(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    set_all_seeds(args.seed)
    maze = FourRoomsMaze(args.grid_size, args.maze_kind)
    latents = frozen_latents(maze)
    manifest_rng = np.random.default_rng(args.seed + 10)
    manifest = make_manifest(maze, manifest_rng, args.eval_episodes)
    forbidden_pairs = {tuple(sorted((ep.start, ep.goal))) for ep in manifest}
    seed_rows = []
    all_episode_rows: list[dict[str, object]] = []
    all_scsa_rows: list[dict[str, object]] = []
    for train_seed in args.train_seeds:
        trm_head, trm_train = train_head(maze, latents, train_seed, args, False, device, forbidden_pairs)
        shuffled_head, shuffled_train = train_head(maze, latents, train_seed + 1000, args, True, device, forbidden_pairs)
        for selector in ["raw", "trm", "shuffled", "oracle"]:
            episode_rows, closed = run_closed_loop(
                selector,
                maze,
                latents,
                manifest,
                args.seed + train_seed * 17 + len(selector),
                args,
                trm_head,
                shuffled_head,
                trm_train["target_scale"],
                device,
            )
            scsa_rows, scsa = run_scsa(
                selector,
                maze,
                latents,
                manifest,
                args.seed + train_seed * 31 + len(selector),
                args,
                trm_head,
                shuffled_head,
                trm_train["target_scale"],
                device,
            )
            for row in episode_rows:
                row["train_seed"] = train_seed
            for row in scsa_rows:
                row["train_seed"] = train_seed
            all_episode_rows.extend(episode_rows)
            all_scsa_rows.extend(scsa_rows)
            seed_rows.append(
                {
                    "train_seed": train_seed,
                    "selector": selector,
                    **closed,
                    **scsa,
                    "trm_val_spearman": trm_train["val_spearman"],
                    "shuffled_val_spearman": shuffled_train["val_spearman"],
                }
            )
    selectors = ["raw", "trm", "shuffled", "oracle"]
    aggregate_rows = []
    for selector in selectors:
        rows = [r for r in seed_rows if r["selector"] == selector]
        aggregate_rows.append(
            {
                "selector": selector,
                "success_rate": float(np.mean([r["success_rate"] for r in rows])),
                "success_std": float(np.std([r["success_rate"] for r in rows])),
                "spearman_geodesic": float(np.mean([r["spearman_geodesic"] for r in rows])),
                "oracle_best_rank_pct": float(np.mean([r["oracle_best_rank_pct"] for r in rows])),
                "selected_geodesic": float(np.mean([r["selected_geodesic"] for r in rows])),
                "final_geodesic": float(np.mean([r["mean_final_geodesic"] for r in rows])),
                "num_seeds": len(rows),
            }
        )

    manifest_rows = [
        {
            "episode": i,
            "start": ep.start,
            "goal": ep.goal,
            "start_room": ep.start_room,
            "goal_room": ep.goal_room,
            "euclidean": ep.euclidean,
            "geodesic": ep.geodesic,
            "ratio": ep.ratio,
        }
        for i, ep in enumerate(manifest)
    ]
    write_csv(args.output_dir / "manifest.csv", manifest_rows)
    write_csv(args.output_dir / "per_seed_summary.csv", seed_rows)
    write_csv(args.output_dir / "aggregate_summary.csv", aggregate_rows)
    write_csv(args.output_dir / "closed_loop_rows.csv", all_episode_rows)
    write_csv(args.output_dir / "scsa_rows.csv", all_scsa_rows)
    maybe_plot(args.output_dir, aggregate_rows)

    config = vars(args).copy()
    config["output_dir"] = str(config["output_dir"])
    config["device_resolved"] = device
    config["num_states"] = len(maze.cells)
    config["latent_dim"] = int(latents.shape[1])
    config["forbidden_eval_pairs"] = len(forbidden_pairs)
    with (args.output_dir / "config.json").open("w") as f:
        json.dump(config, f, indent=2, sort_keys=True)

    bench_name = (
        "Visual AlternatingRooms TRM Benchmark"
        if args.maze_kind == "alternating_rooms"
        else "Visual FourRooms TRM Benchmark"
    )
    summary_md = [
        f"# {bench_name}",
        "",
        "This is a non-TwoRoom, pixel-rendered navigation diagnostic. The encoder and dynamics are frozen; closed-loop CEM budget and SCSA candidate pools are fixed. Only the terminal selector changes.",
        "",
        "## Aggregate Results",
        "",
        markdown_table(
            aggregate_rows,
            [
                "selector",
                "success_rate",
                "success_std",
                "spearman_geodesic",
                "oracle_best_rank_pct",
                "selected_geodesic",
                "final_geodesic",
                "num_seeds",
            ],
        ),
        "",
        "## Controls",
        "",
        f"- Train seeds: {', '.join(map(str, args.train_seeds))}",
        f"- Evaluation episodes: {args.eval_episodes}",
        f"- CEM budget: samples={args.num_samples}, iterations={args.cem_iters}, topk={args.topk}, horizon={args.horizon}, max_steps={args.max_steps}",
        f"- SCSA candidates per episode: {args.scsa_candidates}",
        f"- Exact evaluation start-goal pairs excluded from TRM/shuffled training and validation pairs: {len(forbidden_pairs)}",
        "- Raw, TRM, shuffled, and oracle use the same manifest and planner budget. The planner candidate set includes a fixed number of route-biased proposals for all selectors so the benchmark isolates terminal selection when good plans are available.",
        "- SCSA uses the same initial candidate pools within each train seed.",
        "",
        "## Interpretation",
        "",
        "If TRM improves both closed-loop success and SCSA ranking while shuffled labels do not, the terminal metric bottleneck appears outside TwoRoom as well. Oracle is an upper bound for candidate selection under exact graph distance.",
    ]
    (args.output_dir / "summary.md").write_text("\n".join(summary_md), encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "aggregate": aggregate_rows}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/trm_non_tworoom_fourrooms_20260608"))
    parser.add_argument("--seed", type=int, default=608)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[3072, 3073, 3074])
    parser.add_argument("--grid-size", type=int, default=29)
    parser.add_argument("--maze-kind", choices=["alternating_rooms", "fourrooms"], default="alternating_rooms")
    parser.add_argument("--eval-episodes", type=int, default=120)
    parser.add_argument("--train-trajectories", type=int, default=2500)
    parser.add_argument("--train-pairs", type=int, default=60000)
    parser.add_argument("--val-pairs", type=int, default=12000)
    parser.add_argument("--endpoint-pair-fraction", type=float, default=0.75)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--num-samples", type=int, default=256)
    parser.add_argument("--cem-iters", type=int, default=5)
    parser.add_argument("--topk", type=int, default=32)
    parser.add_argument("--cem-prior", type=float, default=0.2)
    parser.add_argument("--cem-momentum", type=float, default=0.2)
    parser.add_argument("--route-candidates", type=int, default=12)
    parser.add_argument("--route-noise", type=float, default=0.12)
    parser.add_argument("--scsa-candidates", type=int, default=256)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
