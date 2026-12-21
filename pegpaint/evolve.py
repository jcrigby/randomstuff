#!/usr/bin/env python3
"""Evolve the peg painter's planning algorithm.

The planner's tunable parts ("genes", see DEFAULT_GENES in pegpaint.py) are
optimised with a small evolution strategy: keep the best few gene sets, breed
and mutate them, score every child by running the full planner on the training
images, repeat.

Fitness (lower is better) for one image:

    perceived error  +  error_per_hour * machine hours

  * perceived error: OKLab error of the finished board against the target,
    half measured sharp and half blurred (seen from a distance), as a
    fraction of the bare board's error.
  * machine hours: pegs * sec_per_peg + passes * sec_per_pass.

A gene set's fitness is the mean over all training images, so it has to work
in general rather than on one picture.
"""
import argparse
import json
import math
import multiprocessing as mp

import cv2
import numpy as np
from PIL import Image

import pegpaint as P

# gene: (low, high, log-scaled?, integer?)
SPEC = {
    "thresh_mul": (0.2, 5.0, True, False),
    "pass_mul": (0.1, 10.0, True, False),
    "size_exp": (-1.0, 1.0, False, False),
    "harm": (0.3, 3.0, True, False),
    "pass_alpha": (0.0, 1.0, False, False),
    "jitter": (0.0, 0.5, False, False),
    "size_curve": (0.4, 2.5, True, False),
    "rounds": (1, 3, False, True),
    "round_decay": (0.3, 1.0, False, False),
    "dt_overhang": (0.0, 0.6, False, False),
    "dt_min_new": (0.05, 0.9, False, False),
    "dt_hug": (0.0, 0.5, False, False),
}
NAMES = list(SPEC)


def to_unit(genes):
    """Gene dict -> vector in [0, 1] so every gene mutates on the same scale."""
    v = []
    for n in NAMES:
        lo, hi, log, _ = SPEC[n]
        x = min(max(genes[n], lo), hi)
        v.append((math.log(x / lo) / math.log(hi / lo)) if log else (x - lo) / (hi - lo))
    return np.array(v)


def from_unit(v):
    g = {}
    for n, u in zip(NAMES, np.clip(v, 0, 1)):
        lo, hi, log, integer = SPEC[n]
        x = lo * (hi / lo) ** u if log else lo + (hi - lo) * u
        g[n] = int(round(x)) if integer else round(float(x), 4)
    return g


_W = {}


def _init(images, base, opts):
    cv2.setNumThreads(1)
    _W.update(images=images, base=base, opts=opts)


def _score(job):
    genes, idx = job
    target, palette = _W["images"][idx]
    cfg = P.Config(**_W["base"])
    cfg.palette, cfg.genes = palette, dict(genes)
    passes, canvas = P.plan(target, cfg, log=lambda *a, **k: None)
    f, e, hrs = P.fitness(target, canvas, passes, cfg, **_W["opts"])
    return f, e, hrs, len(passes), sum(len(p.holes) for p in passes)


def evaluate(pool, population, n_images):
    jobs = [(g, i) for g in population for i in range(n_images)]
    res = pool.map(_score, jobs)
    rows = [res[k * n_images:(k + 1) * n_images] for k in range(len(population))]
    return [float(np.mean([r[0] for r in row])) for row in rows], rows


def load(paths, base, n_colors):
    out = []
    for p in paths:
        src = P.demo_image() if p == "demo" else np.asarray(Image.open(p).convert("RGB"))
        w = int(round(base["board_width"] * base["px_per_mm"]))
        h = int(round(w * src.shape[0] / src.shape[1]))
        target = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA)
        pal = P.palette_from_image(src, n_colors) if n_colors else dict(P.CRAYOLA_8_PLUS_WHITE)
        out.append((target, pal))
    return out


def table(title, paths, row):
    print(title)
    for p, (f, e, hrs, npass, npeg) in zip(paths, row):
        print(f"  {p[-28:]:28s} fitness {f * 100:6.2f}  error {e * 100:5.2f}%  "
              f"{hrs:5.1f} h  {npass:3d} passes  {npeg:5d} pegs")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", action="append", required=True,
                    help='training image; repeat for several ("demo" = built-in scene)')
    ap.add_argument("--holdout", action="append", default=[],
                    help="image not trained on, scored before and after as a check")
    ap.add_argument("-o", "--out", default="genes.json")
    ap.add_argument("--generations", type=int, default=12)
    ap.add_argument("--parents", type=int, default=5)
    ap.add_argument("--children", type=int, default=15)
    ap.add_argument("--sigma", type=float, default=0.15, help="starting mutation size (0..1 gene scale)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--auto-palette", type=int, default=9, metavar="N",
                    help="colours picked per image; 0 = Crayola 8 + white")
    ap.add_argument("--sec-per-peg", type=float, default=4.0)
    ap.add_argument("--sec-per-pass", type=float, default=60.0)
    ap.add_argument("--error-per-hour", type=float, default=0.001,
                    help="perceived error one machine hour is worth (0.001 = 0.1 %% point)")
    for k in ("density", "min_dia", "max_dia", "board_width", "px_per_mm", "gap", "edge_margin"):
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=getattr(P.Config(), k))
    ap.add_argument("--sizes", type=int, default=P.Config().n_sizes)
    ap.add_argument("--max-passes", type=int, default=200)
    for k in ("dt", "refine", "sectors", "compact"):
        ap.add_argument("--" + k, action="store_true", help=f"evolve with the planner's --{k} mode on")
    ap.add_argument("--start", help="JSON gene file to start from instead of the defaults")
    a = ap.parse_args()

    base = dict(density=a.density, n_sizes=a.sizes, min_dia=a.min_dia, max_dia=a.max_dia,
                board_width=a.board_width, px_per_mm=a.px_per_mm, gap=a.gap, edge_margin=a.edge_margin,
                max_passes=a.max_passes, seed=a.seed,
                dt=a.dt, refine=a.refine, sectors=a.sectors, compact=a.compact)
    opts = dict(sec_per_peg=a.sec_per_peg, sec_per_pass=a.sec_per_pass,
                error_per_hour=a.error_per_hour)
    paths = a.image + a.holdout
    images = load(paths, base, a.auto_palette)
    n_train = len(a.image)
    rng = np.random.default_rng(a.seed)

    # spawn, not fork: OpenCV threads started in this process would deadlock forked workers
    with mp.get_context("spawn").Pool(initializer=_init, initargs=(images, base, opts)) as pool:
        default = dict(P.DEFAULT_GENES)
        if a.start:
            loaded = json.load(open(a.start))
            default.update(loaded.get("genes", loaded))
        _, rows = evaluate(pool, [default], len(paths))
        base_row = rows[0]
        table("before (starting genes):", paths, base_row)

        # Start from the default plus random variations of it.
        pop = [default] + [from_unit(to_unit(default) + rng.normal(0, 2 * a.sigma, len(NAMES)))
                           for _ in range(a.parents + a.children - 1)]
        fit, _ = evaluate(pool, pop, n_train)
        sigma, history = a.sigma, []
        for gen in range(1, a.generations + 1):
            order = np.argsort(fit)[:a.parents]
            parents, pfit = [pop[i] for i in order], [fit[i] for i in order]
            kids = []
            for _ in range(a.children):
                m, d = rng.choice(a.parents, 2, replace=False)
                pm, pd = to_unit(parents[m]), to_unit(parents[d])
                child = np.where(rng.random(len(NAMES)) < 0.5, pm, pd)      # crossover
                kids.append(from_unit(child + rng.normal(0, sigma, len(NAMES))))  # mutation
            kfit, _ = evaluate(pool, kids, n_train)
            # Widen the search while children keep winning, narrow it when they stop.
            better = sum(k < pfit[0] for k in kfit) / len(kfit)
            sigma = float(np.clip(sigma * (1.25 if better > 0.2 else 0.85), 0.02, 0.4))
            pop, fit = parents + kids, pfit + kfit     # parents survive: never get worse
            best = int(np.argmin(fit))
            history.append(fit[best])
            print(f"gen {gen:2d}: best fitness {fit[best] * 100:.3f}  "
                  f"(children better than best parent: {better:.0%}, sigma {sigma:.2f})", flush=True)
        best = pop[int(np.argmin(fit))]
        _, rows = evaluate(pool, [best], len(paths))
        table("after (evolved genes):", paths, rows[0])

    print("genes:", json.dumps(best))
    mean = lambda row, lo, hi: float(np.mean([r[0] for r in row[lo:hi]])) if hi > lo else None
    with open(a.out, "w") as f:
        json.dump({"genes": best, "fitness_settings": opts,
                   "modes": [k for k in ("dt", "refine", "sectors", "compact") if getattr(a, k)],
                   "train": a.image, "holdout": a.holdout,
                   "train_fitness": {"before": mean(base_row, 0, n_train), "after": mean(rows[0], 0, n_train)},
                   "holdout_fitness": {"before": mean(base_row, n_train, len(paths)),
                                       "after": mean(rows[0], n_train, len(paths))},
                   "best_by_generation": history}, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
