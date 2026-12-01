# Training + evaluation + results
import glob
import json
import os

import numpy as np
import torch
from torch import nn

from data import COVERED, frontier, split_mask
from solver import LABELS, SAFE_EPS

# Intel GPU if torch has it; MS_DEVICE=cpu (or any torch device) overrides
DEVICE = os.environ.get("MS_DEVICE") or ("xpu" if getattr(torch, "xpu", None) and torch.xpu.is_available() else "cpu")
EXP1_MODELS = ("density", "window", "local", "global", "local_bal", "dilated", "dilated_bal", "recurrent", "recurrent_bal")  # report() order = colour slot
TIE_EPS = 1e-9  # exact risks closer than this count as tied


def _err(pred, probs, m):
    """Calculate prediction errors for cells selected by the mask."""
    d = pred[m] - probs[m]
    n = int(m.sum())
    if n == 0:
        return {"n": 0, "mae": None, "brier": None}
    mae = float(np.abs(d).mean())
    brier = float((d ** 2).mean())
    return {"n": n, "mae": mae, "brier": brier}


def probability_metrics(pred, d):
    """MAE / Brier vs solver probabilities on frontier cells, overall and by cell and state label."""
    fr = np.array([frontier(v) for v in d["visible"]])
    out = {"frontier": _err(pred, d["probs"], fr),
           "unconstrained": _err(pred, d["probs"], (d["visible"] == COVERED) & ~fr)}
    for i, name in enumerate(LABELS):
        out[f"cell_{name}"] = _err(pred, d["probs"], fr & (d["cell_labels"] == i))
        out[f"state_{name}"] = _err(pred, d["probs"], fr & (d["state_label"] == i)[:, None, None])
        if name in ("GLOBAL", "MINE_COUNT"):  # error analysis: are the decided-but-missed cells mines or safe?
            for kind, v in [("safe", 0), ("mine", 1)]:
                m = fr & (d["cell_labels"] == i) & (d["probs"] == v)
                out[f"cell_{name}_{kind}"] = _err(pred, d["probs"], m) | {
                    "wrong_side": float(((pred[m] > 0.5) != v).mean()) if m.any() else None}
    return out


def calibration(pred, d, bins=10):
    """Per probability bin of the prediction (frontier cells): count, mean prediction, mean solver p, mine rate."""
    fr = np.array([frontier(v) for v in d["visible"]])
    p, s, mine = pred[fr], d["probs"][fr], d["mines"][fr]
    b = np.minimum((p * bins).astype(int), bins - 1)
    return [{"bin": f"{i / bins:.1f}-{(i + 1) / bins:.1f}", "n": int((b == i).sum()),
             "pred": float(p[b == i].mean()), "solver": float(s[b == i].mean()), "mine_rate": float(mine[b == i].mean())}
            for i in range(bins) if (b == i).any()]


def decide(pred, probs, candidates, rng):
    """Model picks argmin predicted risk among candidates (random tie-break).

    Returns (chosen exact risk, best exact risk) per state; NaN where a state has no candidate.
    """
    chosen, best = np.full(len(pred), np.nan), np.full(len(pred), np.nan)
    for i, (p, s, c) in enumerate(zip(pred, probs, candidates)):
        if c.any():
            ties = np.argwhere(c & (p == p[c].min()))
            chosen[i] = s[tuple(ties[rng.integers(len(ties))])]
            best[i] = s[c].min()
    return chosen, best


def _decision_summary(chosen, best, m):
    m = m & ~np.isnan(best)
    if not m.any():
        return {"n": 0}
    excess = chosen[m] - best[m]
    has_safe = best[m] <= SAFE_EPS
    # reasoning-error rate = 1 - safest_move_acc, so it is not reported separately
    return {"n": int(m.sum()), "safest_move_acc": float((excess <= TIE_EPS).mean()),
            "mean_excess_risk": float(excess.mean()),
            "missed_safe_rate": float((chosen[m][has_safe] > SAFE_EPS).mean()) if has_safe.any() else None}


def decision_states(pred, d, seed=0):
    """Per-state (mode, chosen risk, best risk, group), twice: choosing from all covered cells, and with LOCAL
    cells removed from the choice (the hard decision; grouped by the label of the most local safe cell left)."""
    rng = np.random.default_rng(seed)
    covered, cells = d["visible"] == COVERED, d["cell_labels"]
    for name, cand in [("all", covered), ("no_local", covered & (cells != 0))]:
        chosen, best = decide(pred, d["probs"], cand, rng)
        safe_left = cand & (d["probs"] <= SAFE_EPS)
        yield name, chosen, best, np.where(safe_left, cells, 3).min(axis=(1, 2))  # 3 = UNDETERMINED: nothing safe left


def decision_metrics(pred, d, seed=0):
    """Decision quality per state label, for each mode of decision_states."""
    out = {}
    for name, chosen, best, group in decision_states(pred, d, seed):
        out[name] = {"overall": _decision_summary(chosen, best, np.ones(len(group), bool))}
        out[name] |= {lab: _decision_summary(chosen, best, group == i) for i, lab in enumerate(LABELS)}
    return out


def board_stats(pred, d):
    """Per test board (sum, count) for frontier MAE by cell label and safest-move accuracy, so report() can
    bootstrap over boards: states of one game are correlated, so boards, not states, are the sampling unit."""
    boards, inv = np.unique(d["board_id"], return_inverse=True)
    per_board = lambda x: np.bincount(inv, x, len(boards)).tolist()
    fr = np.array([frontier(v) for v in d["visible"]])
    err = np.abs(np.nan_to_num(pred - d["probs"]))
    out = {}
    for name, m in [("frontier_mae", fr)] + [(f"{lab.lower()}_cell_mae", fr & (d["cell_labels"] == i))
                                             for i, lab in enumerate(LABELS)]:
        out[name] = [per_board((err * m).sum(axis=(1, 2))), per_board(m.sum(axis=(1, 2)))]
    for mode, chosen, best, group in decision_states(pred, d):
        ok, valid = chosen - best <= TIE_EPS, ~np.isnan(best)  # NaN compares False, so ok excludes no-candidate states
        for name, g in [("overall", valid)] + [(lab.lower(), valid & (group == i)) for i, lab in enumerate(LABELS)]:
            out[f"{mode}_{name}_safest_move_acc"] = [per_board(ok & g), per_board(g)]
    return out


def bootstrap(res, ref="local", n=1000, seed=0):
    """95% CIs from resampling boards, the same resamples for every model so differences vs. ref are paired.
    res: {model: board_stats}. Returns rows of (model, metric, point, lo, hi); resamples where a group is empty are dropped."""
    num_boards = len(next(iter(next(iter(res.values())).values()))[0])
    idx = np.random.default_rng(seed).integers(num_boards, size=(n, num_boards))
    w = np.stack([np.bincount(i, minlength=num_boards) for i in idx])  # [n, boards] resample weights
    est = lambda s, c: (np.sum(s) / np.sum(c), (w @ np.array(s)) / (w @ np.array(c)))
    rows = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for m, stats in res.items():
            for k, (s, c) in stats.items():
                if np.sum(c) == 0:
                    continue
                point, boot = est(s, c)
                rows.append((m, k, point, *np.nanpercentile(boot, [2.5, 97.5])))
                if m != ref and ref in res:
                    p0, b0 = est(*res[ref][k])
                    rows.append((f"{m}-{ref}", k, point - p0, *np.nanpercentile(boot - b0, [2.5, 97.5])))
    return rows


def evaluate(pred, d):
    return {"probability": probability_metrics(pred, d), "calibration": calibration(pred, d),
            "decisions": decision_metrics(pred, d), "boards": board_stats(pred, d)}


def load(path, split):
    z = np.load(path)
    m = split_mask(z["board_id"], split)
    return {k: z[k][m] if z[k].ndim else z[k].item() for k in z.files}


def predict(model, d, batch=512):
    """Mine probabilities [N,H,W] from a CNN; NaN on revealed cells like the solver output."""
    from model import encode

    model.to(DEVICE).eval()
    with torch.no_grad():
        p = torch.cat([torch.sigmoid(model(encode(d["visible"][i:i + batch], d["num_mines"]).to(DEVICE))).cpu()
                       for i in range(0, len(d["visible"]), batch)]).numpy().astype(float)
    return np.where(d["visible"] == COVERED, p, np.nan)


def first_boards(d, frac):
    """Keep only the states of the first round(frac * n_boards) boards (sorted board_id; independent of seed)."""
    ids = np.unique(d["board_id"])
    assert 0 < frac <= 1 and round(frac * len(ids)) >= 1, "frac must keep at least one board"
    keep = np.isin(d["board_id"], ids[:round(frac * len(ids))])
    return {k: v[keep] if isinstance(v, np.ndarray) and v.ndim else v for k, v in d.items()}


def targets(d, labels):
    """Training target: solver probabilities or the actual mine indicator (NaN on revealed cells -> 0)."""
    return torch.nan_to_num(torch.from_numpy(d["probs" if labels == "solver" else "mines"]).float())


def train(name, global_pool, data, epochs, batch, lr, weight_decay, width, seed, dilated=False, balance=False, recurrent=False,
          labels="solver", frac=1.0):
    """Train on solver probabilities or actual mines (BCE on covered cells); keep the best val frontier MAE vs solver
    (labels=solver) or the best val frontier BCE vs actual mines (labels=mines, never sees solver output).
    balance: weight each covered cell by 1 / frequency of its cell label, so every label carries equal total loss."""
    from model import CNN, encode

    if labels == "mines" and balance:
        raise SystemExit("balanced loss uses solver cell labels; not allowed with --labels mines")
    print("device:", DEVICE)
    torch.manual_seed(seed)
    np.random.seed(seed)
    # Load training and validation states from different boards.
    tr, va = first_boards(load(data, "train"), frac), load(data, "val")
    # Prepare CNN inputs and use the chosen labels as training targets
    x, y = encode(tr["visible"], tr["num_mines"]), targets(tr, labels)
    covered = torch.from_numpy(tr["visible"] == COVERED)
    fr_va = np.array([frontier(v) for v in va["visible"]])
    print("checkpoint criterion:", "val frontier MAE vs solver" if labels == "solver" else "val frontier BCE vs actual mines")
    cell_w = torch.ones(len(LABELS))
    if balance:
        freq = np.bincount(tr["cell_labels"][tr["visible"] == COVERED], minlength=len(LABELS)) / covered.sum().item()
        cell_w = torch.from_numpy(1 / (len(LABELS) * freq)).float()
        print("label weights", dict(zip(LABELS, cell_w.tolist())))
    w = cell_w[torch.from_numpy(tr["cell_labels"]).clamp(min=0).long()]  # revealed (-1) cells are masked out anyway
    model = CNN(width, global_pool, dilated, recurrent).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{name}: {n_params} parameters, {len(x)} train states")
    best = float("inf")
    os.makedirs("outputs/checkpoints", exist_ok=True)
    for ep in range(epochs):        # Train the CNN using only covered cells
        model.train()
        perm, total = torch.randperm(len(x)), 0.0
        for i in range(0, len(x), batch):
            j = perm[i:i + batch]
            m = covered[j]
            xb, yb, m, wb = x[j].to(DEVICE), y[j].to(DEVICE), m.to(DEVICE), w[j].to(DEVICE)
            loss = nn.functional.binary_cross_entropy_with_logits(model(xb)[m], yb[m], weight=wb[m])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(j)
        # Evaluate after each epoch;
        # Save the model with the lowest criterion (val MAE for solver labels, val BCE for mines)
        pred = predict(model, va)
        mae = probability_metrics(pred, va)["frontier"]["mae"]    # validation frontier MAE
        if labels == "solver":
            crit = mae
        else:
            p = np.clip(pred[fr_va], 1e-7, 1 - 1e-7)
            t = va["mines"][fr_va]
            crit = float(-(t * np.log(p) + (1 - t) * np.log(1 - p)).mean())
        print(f"epoch {ep + 1}: train loss {total / len(x):.4f}  val frontier MAE {mae:.4f}  criterion {crit:.4f}")
        if crit < best:
            best = crit
            torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "width": width, "global_pool": global_pool, "dilated": dilated,
                        "recurrent": recurrent, "steps": model.steps,
                        "params": n_params, "val_mae": mae, "epoch": ep + 1, "labels": labels, "frac": frac}, f"outputs/checkpoints/{name}.pt")


def curve(model, split="test"):
    """Experiment 3: frontier MAE vs solver against training fraction, one line per label type."""
    import csv
    import re

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for p in glob.glob(f"outputs/metrics/{model}*_{split}.json"):
        mt = re.fullmatch(re.escape(model) + rf"(_mines)?(?:_f(\d+))?(?:_s(\d+))?_{split}\.json", os.path.basename(p))
        if mt:
            pr = json.load(open(p))["probability"]
            rows.append({"labels": "mines" if mt[1] else "solver", "frac": int(mt[2] or 100), "seed": int(mt[3] or 0),
                         "frontier_mae": pr["frontier"]["mae"]} | {f"{g.lower()}_cell_mae": pr[f"cell_{g}"]["mae"] for g in LABELS})
    rows.sort(key=lambda r: (r["labels"], r["frac"], r["seed"]))
    os.makedirs("outputs/metrics", exist_ok=True)
    os.makedirs("outputs/figures", exist_ok=True)
    with open("outputs/metrics/exp3_curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]) if rows else ["labels"])
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for lab, c in [("solver", "#2a78d6"), ("mines", "#eb6834")]:
        r = [x for x in rows if x["labels"] == lab]
        fr = sorted({x["frac"] for x in r})
        if fr:
            ax.plot([f for f in fr for x in r if x["frac"] == f], [x["frontier_mae"] for f in fr for x in r if x["frac"] == f],
                    "o", ms=4, alpha=0.4, color=c)
            ax.plot(fr, [np.mean([x["frontier_mae"] for x in r if x["frac"] == f]) for f in fr], "-o", lw=2, color=c,
                    label=f"{lab} labels")
    ax.set(title=f"{model}: frontier MAE vs solver by training data", xlabel="% of training boards", ylabel="frontier MAE")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"outputs/figures/exp3_curve_{split}.png", dpi=150)
    print(f"outputs/metrics/exp3_curve.csv, outputs/figures/exp3_curve_{split}.png ({len(rows)} runs)")


def transfer(models=("density", "window", "local", "global", "dilated", "recurrent")):  # colour = report()'s colour for that model
    """Experiment 4: models trained on 16x16/40 evaluated on other boards, from the saved metric JSONs
    (seed-0 file plus any _s<seed> files, averaged)."""
    import csv

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    settings = [("16x16/40 (train)", "test"), ("30x16/75", "all_wide"), ("16x16/53", "all_dense")]
    groups = ["LOCAL", "GLOBAL", "MINE_COUNT", "UNDETERMINED"]
    cols = ["frontier"] + [f"cell_{g}" for g in groups]
    rows = {}
    for m in models:
        for s, suffix in settings:
            paths = [p for p in [f"outputs/metrics/{m}_{suffix}.json"] + sorted(glob.glob(f"outputs/metrics/{m}_s[0-9]*_{suffix}.json"))
                     if os.path.exists(p)]
            if not paths:
                print(f"skip {m} / {s}: no outputs/metrics/{m}_{suffix}.json")
                continue
            ps = [json.load(open(p))["probability"] for p in paths]
            rows[m, s] = [np.nanmean([np.nan if p[c]["mae"] is None else p[c]["mae"] for p in ps]) for c in cols] + [ps[0]["frontier"]["n"], len(ps)]
    os.makedirs("outputs/metrics", exist_ok=True)
    os.makedirs("outputs/figures", exist_ok=True)
    with open("outputs/metrics/exp4_transfer.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "setting", "frontier_mae"] + [f"{g.lower()}_cell_mae" for g in groups] + ["n_frontier_cells", "n_seeds"])
        w.writerows([m, s, *v] for (m, s), v in rows.items())

    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#8c564b", "#17becf"]  # same slots as report
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), sharey=True)
    x, bw = np.arange(len(cols)), 0.8 / len(models)
    for a, (s, _) in zip(ax, settings):
        for k, m in enumerate(models):
            if (m, s) in rows:
                a.bar(x + k * bw, rows[m, s][:len(cols)], bw - 0.02, color=colors[EXP1_MODELS.index(m)], label=m)
        a.set(title=f"Frontier MAE vs solver, {s}", xticks=x + bw * (len(models) - 1) / 2,
              xticklabels=["overall"] + [g.replace("_", "\n") for g in groups])
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e5e5e5", lw=0.8)
        a.set_axisbelow(True)
    ax[0].set_ylabel("mean |p_model - p_solver|")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    handles = {l: h for a in ax for h, l in zip(*a.get_legend_handles_labels())}
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=len(models), frameon=False)
    fig.savefig("outputs/figures/exp4_transfer.png", dpi=150)
    print(f"outputs/metrics/exp4_transfer.csv, outputs/figures/exp4_transfer.png ({len(rows)} model/setting rows)")


def report(split="test", models=EXP1_MODELS):
    """Experiment 1 comparison: summary CSV + figure from the saved metric JSONs."""
    import csv

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def summary_row(m, r):
        p, d = r["probability"], r["decisions"]
        row = {"model": m, "frontier_mae": p["frontier"]["mae"], "frontier_brier": p["frontier"]["brier"]}
        row |= {f"{lab.lower()}_cell_mae": p[f"cell_{lab}"]["mae"] for lab in LABELS}
        for mode in d:
            for g, v in d[mode].items():
                if v["n"]:
                    for k in ("safest_move_acc", "mean_excess_risk", "missed_safe_rate"):
                        row[f"{mode}_{g.lower()}_{k}"] = v[k]
        return row

    res = {m: json.load(open(f"outputs/metrics/{m}_{split}.json")) for m in models}
    rows = [summary_row(m, r) for m, r in res.items()]
    # training-seed spread: seed 0 is the unsuffixed run, seeds 1+ are <model>_s<seed> (see `train --seed`)
    seed_rows = []
    for m, r in res.items():
        runs = [summary_row(m, r)] + [summary_row(m, json.load(open(p))) for p in
                                      sorted(glob.glob(f"outputs/metrics/{m}_s[0-9]*_{split}.json"))]
        for k in list(runs[0])[1:] if len(runs) > 1 else []:  # [1:] skips "model"
            vals = np.array([x.get(k) for x in runs], dtype=float)  # missing -> NaN
            if not np.isnan(vals).any():
                seed_rows.append((m, k, len(vals), vals.mean(), vals.std(ddof=1), vals.min(), vals.max()))
    with open(f"outputs/metrics/seeds_{split}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "metric", "n_seeds", "mean", "std", "min", "max"])
        w.writerows(seed_rows)
    os.makedirs("outputs/figures", exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"outputs/metrics/summary_{split}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    with open(f"outputs/metrics/bootstrap_{split}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "metric", "point", "ci_lo", "ci_hi"])
        w.writerows(bootstrap({m: r["boards"] for m, r in res.items()}))

    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#8c564b", "#17becf"]  # categorical slots 1-9, fixed per model
    groups = ["LOCAL", "GLOBAL", "MINE_COUNT", "UNDETERMINED"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    x, bw = np.arange(len(groups)), 0.8 / len(models)
    for k, (m, r) in enumerate(res.items()):
        ax[0].bar(x + k * bw, [r["probability"][f"cell_{g}"]["mae"] for g in groups], bw - 0.02, color=colors[k], label=m)
        dec = r["decisions"]["no_local"]
        ax[1].bar(x[1:] + k * bw, [dec[g].get("safest_move_acc", np.nan) for g in groups[1:]], bw - 0.02, color=colors[k], label=m)
        cal = r["calibration"]
        ax[2].plot([c["pred"] for c in cal], [c["solver"] for c in cal], "-o", lw=2, ms=6, color=colors[k], label=m)
    ax[0].set(title="Frontier MAE vs solver, by cell label", ylabel="mean |p_model - p_solver|", xticks=x + bw * (len(models) - 1) / 2, xticklabels=[g.replace("_", "\n") for g in groups])
    ax[1].set(title="Safest-move accuracy, LOCAL cells removed", ylabel="fraction of states", xticks=x[1:] + bw * (len(models) - 1) / 2,
              xticklabels=[f"{g}\n(n={res[models[0]]['decisions']['no_local'][g]['n']})" for g in groups[1:]], ylim=(0, 1))
    ax[2].plot([0, 1], [0, 1], color="#999999", lw=1, ls="--")
    ax[2].set(title="Calibration (frontier cells)", xlabel="mean predicted p (per bin)", ylabel="mean solver p", xlim=(0, 1), ylim=(0, 1))
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e5e5e5", lw=0.8)
        a.set_axisbelow(True)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=len(models), frameon=False)
    fig.savefig(f"outputs/figures/experiment1_{split}.png", dpi=150)
    print(f"outputs/metrics/summary_{split}.csv, outputs/metrics/bootstrap_{split}.csv, outputs/metrics/seeds_{split}.csv, outputs/figures/experiment1_{split}.png")


if __name__ == "__main__":
    import argparse

    from model import CNN, density

    ap = argparse.ArgumentParser(description="python main.py train local|global|dilated|recurrent[_bal] | eval density|window|<trained name> | report. "
                                             "Train names set the model: 'global' adds pooling, 'dilated' widens the view, 'recurrent' iterates one shared 3x3 conv, 'bal' balances the loss")
    ap.add_argument("cmd", choices=["train", "eval", "report", "curve", "transfer"])
    ap.add_argument("model", nargs="?")
    ap.add_argument("--split", default="test")
    ap.add_argument("--tag", default="", help="suffix of the eval metrics file, e.g. _wide")
    ap.add_argument("--data", default="data/states.npz")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--width", type=int, help="default 64; 108 for recurrent (~120k params like the others)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--labels", choices=["solver", "mines"], default="solver", help="training target: solver probabilities or actual mines (Experiment 3)")
    ap.add_argument("--frac", type=float, default=1.0, help="fraction of train boards used")
    args = ap.parse_args()
    if args.cmd == "train":
        name = (args.model + ("_mines" if args.labels == "mines" else "") + (f"_f{round(args.frac * 100)}" if args.frac < 1 else "")
                + (f"_s{args.seed}" if args.seed else ""))  # seed 0 keeps the plain name
        parts = args.model.split("_")  # whole tokens: "bal" is a substring of "global"
        dil = next((tuple(int(d) for d in p[7:]) for p in parts if p.startswith("dilated") and p[7:].isdigit()), "dilated" in parts)  # dilated1122 -> (1, 1, 2, 2)
        train(name, "global" in parts, args.data, args.epochs, args.batch_size, args.lr,
              args.weight_decay, args.width or (108 if "recurrent" in parts else 64), args.seed,
              dil, "bal" in parts, "recurrent" in parts, args.labels, args.frac)
        raise SystemExit
    if args.cmd == "curve":
        curve(args.model, args.split)
        raise SystemExit
    if args.cmd == "report":
        report(args.split)
        raise SystemExit
    if args.cmd == "transfer":
        transfer()
        raise SystemExit
    if args.data != "data/states.npz" and not args.tag:
        raise SystemExit("--data other than the default needs --tag, or it overwrites the default metrics")
    d = load(args.data, args.split)
    if args.model == "density":
        pred = density(d["visible"], d["num_mines"])
    elif args.model == "window":
        from solver import window_probabilities
        pred = np.array([window_probabilities(v, d["num_mines"]) for v in d["visible"]])
    else:
        print("device:", DEVICE)
        ck = torch.load(f"outputs/checkpoints/{args.model}.pt", map_location="cpu")
        net = CNN(ck["width"], ck["global_pool"], ck.get("dilated", False), ck.get("recurrent", False), ck.get("steps", 8))
        net.load_state_dict(ck["state_dict"])
        pred = predict(net, d)
    res = evaluate(pred, d)
    os.makedirs("outputs/metrics", exist_ok=True)
    path = f"outputs/metrics/{args.model}_{args.split}{args.tag}.json"
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    p, dec = res["probability"], res["decisions"]
    print(path)
    print("frontier MAE", round(p["frontier"]["mae"], 4), "| by cell label:",
          {k[5:]: round(v["mae"], 4) for k, v in p.items() if k.startswith("cell_") and v["n"]})
    for name in dec:
        print(f"decisions[{name}]:", {k: v for k, v in dec[name].items() if v["n"]})
