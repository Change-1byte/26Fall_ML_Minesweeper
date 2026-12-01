# Experiment 5: full-game evaluation. Each agent plays the same boards, always revealing its lowest-risk covered cell.
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from data import COVERED, Board, frontier
from model import CNN, density, encode
from solver import exact_probabilities


def load_agent(name):
    """Return f(visible, num_mines) -> probabilities [H,W] (NaN on revealed cells)."""
    if name == "solver":
        return exact_probabilities
    if name == "density":
        return density
    from main import DEVICE

    ck = torch.load(f"outputs/checkpoints/{name}.pt", map_location="cpu")
    net = CNN(ck["width"], ck["global_pool"], ck.get("dilated", False), ck.get("recurrent", False), ck.get("steps", 8))
    net.load_state_dict(ck["state_dict"])
    net.to(DEVICE).eval()

    def cnn(v, m):
        with torch.no_grad():
            p = torch.sigmoid(net(encode(v[None], m).to(DEVICE)))[0].cpu().numpy().astype(float)
        # The CNNs are trained on frontier cells only, so their output elsewhere is meaningless:
        # covered cells with no revealed neighbour get the density prior instead.
        p = np.where(frontier(v), p, density(v, m))
        return np.where(v == COVERED, p, np.nan)

    return cnn


def play(agent, g, seed, h, w, mines):
    """One game; returns (won, per-move [safest, excess], first-loss move index or -1)."""
    b = Board.new_game(h, w, mines, seed=np.random.default_rng([seed, g]))
    ties = np.random.default_rng([seed, g, 1])
    safest, excess, loss = [], [], -1
    while not (b.lost or b.won):
        v = b.visible()
        p = agent(v, mines)
        best = np.argwhere(p == np.nanmin(p))
        r, c = best[ties.integers(len(best))]
        t = exact_probabilities(v, mines)  # the truth the choice is judged by
        excess.append(t[r, c] - np.nanmin(t))
        safest.append(excess[-1] <= 1e-9)
        if b.reveal(r, c):
            loss = len(excess) - 1
    return b.won, safest, excess, loss


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--num-games", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--height", type=int, default=16)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--mines", type=int, default=40)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.makedirs("outputs/metrics", exist_ok=True)
    n, rows, wins = a.num_games, [], {}
    for name in a.models:
        agent, t0 = load_agent(name), time.perf_counter()
        res = [play(agent, g, a.seed, a.height, a.width, a.mines) for g in range(n)]
        sec = (time.perf_counter() - t0) / n
        won = np.array([r[0] for r in res], int)
        safest = np.concatenate([r[1] for r in res])
        excess = np.concatenate([r[2] for r in res])
        wins[name] = won
        lo, hi = wilson(won.sum(), n)
        with open(f"outputs/metrics/play_{name}{a.tag}.json", "w") as f:
            json.dump({"agent": name, "won": won.tolist(), "moves": [len(r[1]) for r in res], "first_loss_move": [r[3] for r in res],
                       "safest": [list(map(bool, r[1])) for r in res], "excess": [list(map(float, r[2])) for r in res]}, f)
        rows.append(dict(agent=name, games=n, wins=int(won.sum()), win_rate=won.mean(), ci_lo=lo, ci_hi=hi,
                         safest_rate=safest.mean(), mean_excess=excess.mean()))
        print(f"{name}: win {won.mean():.3f} [{lo:.3f}, {hi:.3f}]  safest {safest.mean():.3f}  excess {excess.mean():.4f}"
              f"  moves {safest.size / n:.1f}  {sec:.2f} s/game")
    with open(f"outputs/metrics/play_summary{a.tag}.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    if "solver" in wins:
        rng = np.random.default_rng(0)
        for name in a.models:
            if name != "solver":
                d = wins[name] - wins["solver"]
                m = np.sort([d[rng.integers(n, size=n)].mean() for _ in range(1000)])
                print(f"{name} - solver win rate: {d.mean():+.3f}  95% CI [{m[25]:+.3f}, {m[974]:+.3f}]")
