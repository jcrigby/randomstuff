#!/usr/bin/env python3
"""Compare planner variants on a set of images using the fitness function."""
import argparse
import json
import time

import numpy as np

import pegpaint as P
from evolve import load

VARIANTS = {
    "baseline": {},
    "refine": dict(refine=True),
    "sectors": dict(sectors=True),
    "compact": dict(compact=True),
    "dt": dict(dt=True),
    "dt+compact": dict(dt=True, compact=True),
    "refine+compact": dict(refine=True, compact=True),
    "sectors+compact": dict(sectors=True, compact=True),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", action="append", required=True, help='"demo" = built-in scene')
    ap.add_argument("--genes", help="JSON gene file to use for every variant")
    ap.add_argument("--auto-palette", type=int, default=9)
    ap.add_argument("--max-passes", type=int, default=200)
    ap.add_argument("--variant", action="append", choices=list(VARIANTS))
    a = ap.parse_args()
    d = P.Config()
    images = load(a.image, dict(board_width=d.board_width, px_per_mm=d.px_per_mm), a.auto_palette)
    genes = dict(P.DEFAULT_GENES)
    if a.genes:
        loaded = json.load(open(a.genes))
        genes.update(loaded.get("genes", loaded))
    print(f"{'variant':16s} {'fitness':>7s} {'error%':>7s} {'hours':>6s} {'passes':>6s} {'pegs':>6s} {'secs':>5s}")
    for name in a.variant or VARIANTS:
        rows, t0 = [], time.time()
        for target, pal in images:
            cfg = P.Config(max_passes=a.max_passes, **VARIANTS[name])
            cfg.palette, cfg.genes = pal, dict(genes)
            passes, canvas = P.plan(target, cfg, log=lambda *x, **k: None)
            f, e, hrs = P.fitness(target, canvas, passes, cfg)
            rows.append((f * 100, e * 100, hrs, len(passes), sum(len(p.holes) for p in passes)))
        m = np.mean(rows, axis=0)
        print(f"{name:16s} {m[0]:7.2f} {m[1]:7.2f} {m[2]:6.1f} {m[3]:6.0f} {m[4]:6.0f} "
              f"{(time.time() - t0) / len(images):5.1f}", flush=True)


if __name__ == "__main__":
    main()
