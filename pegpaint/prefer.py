#!/usr/bin/env python3
"""Tune the peg planner from human choices.

Each round shows a few candidate results for one picture, made by different
gene sets. A person says which looks best. Two things learn from that:

  * the champion: the chosen candidate's genes become the parent of the next
    round's candidates (interactive evolution);
  * a preference model: a small set of weights over measurable features of a
    result (error, machine time, wasted pegs, repair pegs, bare board lost)
    is fitted so that it would have made the same choices. It is used to
    screen a larger pool of unseen candidates each round, so the ones put in
    front of the person are already the promising ones.

  prefer.py start --image a.png --image b.png [--auto-palette 10] [--wood auto]
  prefer.py next          # writes prefs/round_N.png with candidates A, B, C, D
  prefer.py pick B        # records the choice and updates champion and model
  prefer.py status

The champion's genes are kept in prefs/genes.json (use with pegpaint.py --genes).
"""
import argparse
import json
import multiprocessing as mp
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw

import pegpaint as P
from evolve import SPEC, NAMES, to_unit, from_unit

FEATURES = ["error", "hours", "wasted", "repair", "bare_lost"]
FEATURE_HELP = {
    "error": "perceived error against the target",
    "hours": "machine time",
    "wasted": "share of pegs with under a quarter still showing",
    "repair": "share of pegs that are board-coloured",
    "bare_lost": "share of the area meant to stay bare board that got pegged",
}
PRIOR = np.array([1.0, 0.5, 0.2, 0.2, 0.2])     # starting belief about what matters
LETTERS = "ABCDEFGH"


def setup(spec):
    """Config and target for one picture description {path, colors, wood}."""
    src = P.demo_image() if spec["path"] == "demo" else np.asarray(Image.open(spec["path"]).convert("RGB"))
    cfg = P.Config(max_passes=200)
    pal = P.palette_from_image(src, spec["colors"]) if spec["colors"] else dict(P.CRAYOLA_8_PLUS_WHITE)
    if spec.get("wood"):
        cfg.wood = next(iter(P.palette_from_image(src, spec["colors"] or 9).values())) \
            if spec["wood"] == "auto" else spec["wood"]
        wl = P.oklab(P.hex_rgb(cfg.wood))
        pal = {n: c for n, c in pal.items() if np.linalg.norm(P.oklab(P.hex_rgb(c)) - wl) >= 0.05}
        pal[cfg.wood] = cfg.wood
    cfg.palette = pal
    return cfg, P.fit_target(src, cfg)


_W = {}


def _init(spec):
    cv2.setNumThreads(1)
    _W["cfg"], _W["target"] = setup(spec)


def _run(genes):
    cfg, target = _W["cfg"], _W["target"]
    cfg.genes = {**P.DEFAULT_GENES, **genes}
    passes, canvas = P.plan(target, cfg, log=lambda *a, **k: None)
    n = sum(len(p.holes) for p in passes)
    vis = P.visible_fractions(passes, target.shape, cfg)
    inside = P.edge_weight(target.shape, cfg) > 0
    bare_lost = 0.0
    if cfg.wood in cfg.palette:
        err_c, _ = P.error_maps(target, cfg)
        names = list(cfg.palette)
        want = (np.argmin(np.stack([err_c[c] for c in names]), 0) == names.index(cfg.wood)) & inside
        covered = np.zeros(target.shape[:2], bool)
        for p in passes:
            xy, r = P.to_px(p, cfg)
            kern = P.disc(r)
            k = kern.shape[0] // 2
            for x, y in xy:
                covered[y - k:y + k + 1, x - k:x + k + 1] |= kern
        bare_lost = float((covered & want).sum() / max(want.sum(), 1))
    feats = dict(
        error=P.perceived_error(target, canvas, cfg),
        hours=P.machine_hours(passes, 4.0, 60.0),
        wasted=float((vis < 0.25).mean()) if n else 0.0,
        repair=sum(len(p.holes) for p in passes if p.color == cfg.wood) / max(n, 1),
        bare_lost=bare_lost)
    return feats, dict(pegs=n, passes=len(passes)), passes


def fit_weights(rounds):
    """Weights under which the person's past choices are most likely.

    Each round's features are compared in units of that round's spread. A
    candidate's score is minus the weighted sum of its features, the chance
    of choosing it is a softmax over the scores, and the weights are pulled
    gently towards PRIOR so a handful of choices cannot swing them wildly.
    """
    data = [(np.array(r["z"]), r["shown"].index(r["choice"])) for r in rounds if r.get("choice") is not None]
    w = PRIOR.copy()
    for _ in range(2000):
        grad = -0.1 * (w - PRIOR)
        for z, c in data:
            s = -z @ w
            p = np.exp(s - s.max())
            p /= p.sum()
            grad += -z[c] + p @ z
        w = np.clip(w + 0.02 * grad, 0, 10)
    return w


def load(d):
    return json.load(open(os.path.join(d, "prefs.json")))


def save(d, st):
    json.dump(st, open(os.path.join(d, "prefs.json"), "w"), indent=1)
    json.dump({"genes": st["champion"]}, open(os.path.join(d, "genes.json"), "w"), indent=1)


def cmd_start(a):
    os.makedirs(a.dir, exist_ok=True)
    genes = dict(P.DEFAULT_GENES)
    if a.genes:
        loaded = json.load(open(a.genes))
        genes.update(loaded.get("genes", loaded))
    st = dict(images=[dict(path=p, colors=a.auto_palette, wood=a.wood) for p in a.image],
              champion=genes, rounds=[], weights=PRIOR.tolist(), seed=a.seed)
    save(a.dir, st)
    print(f"started with {len(a.image)} picture(s); now run: prefer.py next")


def cmd_next(a):
    st = load(a.dir)
    if st["rounds"] and st["rounds"][-1].get("choice") is None:
        st["rounds"].pop()                       # re-deal an unanswered round
    n = len(st["rounds"])
    spec = st["images"][n % len(st["images"])]
    rng = np.random.default_rng(st["seed"] + n)
    sigma = max(0.18 * 0.93 ** n, 0.07)
    base = to_unit(st["champion"])
    pool = [dict(st["champion"])]
    for _ in range(a.pool - 1):
        step = rng.normal(0, sigma, len(NAMES)) * (rng.random(len(NAMES)) < 0.5)   # change about half the genes
        pool.append({**st["champion"], **from_unit(base + step)})
    with mp.get_context("spawn").Pool(initializer=_init, initargs=(spec,)) as pool_:
        res = pool_.map(_run, pool)
    F = np.array([[r[0][k] for k in FEATURES] for r in res])
    Z = (F - F[0]) / (F.std(0) + 1e-9)            # relative to the champion, in pool spreads
    score = -Z @ np.array(st["weights"])
    # Show the champion plus the candidates the model likes most that are
    # also clearly different from those already picked.
    U = np.array([to_unit(g) for g in pool])
    shown = [0]
    liked = [i for i in np.argsort(-score) if i != 0][:max(a.pool // 2, a.show)]
    while len(shown) < a.show and liked:
        best = max(liked, key=lambda i: min(np.abs(F[i] - F[j]).sum() / (F.std(0).sum() + 1e-9) +
                                             np.linalg.norm(U[i] - U[j]) for j in shown))
        shown.append(best)
        liked.remove(best)
    order = [int(i) for i in rng.permutation(shown)]          # so the champion is not always A
    cfg, target = setup(spec)
    cfg.show_bare = a.show_bare      # bare board in a loud colour: pegged or not is then obvious
    tiles = []
    for i in order:
        cfg.genes = {**P.DEFAULT_GENES, **pool[i]}
        tiles.append(P.render_board(target, cfg, res[i][2]))
    tw = 1000
    th = round(tw * tiles[0].shape[0] / tiles[0].shape[1])
    cols = 2
    rows = -(-len(tiles) // cols)
    sheet = Image.new("RGB", (cols * (tw + 16) + 16, rows * (th + 64) + 16), (24, 26, 30))
    d = ImageDraw.Draw(sheet)
    for k, i in enumerate(order):
        x, y = 16 + (k % cols) * (tw + 16), 16 + (k // cols) * (th + 64)
        m = res[i][1]
        d.text((x, y), LETTERS[k], font=P.font(44, True), fill=(255, 255, 255))
        d.text((x + 56, y + 14), f"{m['pegs']:,} pegs   {res[i][0]['hours']:.1f} h   {m['passes']} passes",
               font=P.font(26), fill=(200, 200, 200))
        sheet.paste(Image.fromarray(tiles[k]).resize((tw, th), Image.LANCZOS), (x, y + 56))
    out = os.path.join(a.dir, f"round_{n + 1}.png")
    sheet.save(out)
    st["rounds"].append(dict(image=spec["path"], shown=order, z=Z[order].tolist(),
                             features=[res[i][0] for i in order], stats=[res[i][1] for i in order],
                             genes=[pool[i] for i in order], champion_was=LETTERS[order.index(0)],
                             choice=None))
    save(a.dir, st)
    print(f"round {n + 1} on {os.path.basename(spec['path'])}: {out}")
    for k, i in enumerate(order):
        f = res[i][0]
        print(f"  {LETTERS[k]}{'*' if i == 0 else ' '} {res[i][1]['pegs']:5d} pegs {f['hours']:4.1f} h "
              f"{res[i][1]['passes']:3d} passes  error {f['error'] * 100:5.2f}%  wasted {f['wasted']:.0%}  "
              f"repair {f['repair']:.0%}  bare lost {f['bare_lost']:.0%}   model score {score[i]:+.2f}")
    print("  (* = current champion; the person is not told which)")


def cmd_pick(a):
    st = load(a.dir)
    r = st["rounds"][-1]
    k = LETTERS.index(a.letter.upper())
    r["choice"] = r["shown"][k]
    st["champion"] = r["genes"][k]
    st["weights"] = fit_weights(st["rounds"]).tolist()
    save(a.dir, st)
    kept = "kept the champion" if a.letter.upper() == r["champion_was"] else "new champion"
    print(f"round {len(st['rounds'])}: picked {a.letter.upper()} ({kept})")
    cmd_status(a)


def cmd_status(a):
    st = load(a.dir)
    done = [r for r in st["rounds"] if r.get("choice") is not None]
    print(f"{len(done)} choices so far. What the choices say matters (prior in brackets):")
    for k, w, p in zip(FEATURES, st["weights"], PRIOR):
        print(f"  {k:10s} {w:5.2f} ({p:.1f})  {FEATURE_HELP[k]}")
    changed = {k: v for k, v in st["champion"].items() if abs(v - P.DEFAULT_GENES.get(k, v)) > 1e-9}
    print("champion genes:", json.dumps(st["champion"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="prefs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--image", action="append", required=True)
    s.add_argument("--auto-palette", type=int, default=10)
    s.add_argument("--wood", help='board colour (#rrggbb or "auto")')
    s.add_argument("--genes", help="gene file to start from")
    s.add_argument("--seed", type=int, default=1)
    s = sub.add_parser("next")
    s.add_argument("--pool", type=int, default=16, help="candidates evaluated per round")
    s.add_argument("--show", type=int, default=4, help="candidates shown per round")
    s.add_argument("--show-bare", default="#00FFFF", metavar="COLOUR",
                   help='colour to draw bare board in ("" = its real colour)')
    s = sub.add_parser("pick")
    s.add_argument("letter")
    sub.add_parser("status")
    a = ap.parse_args()
    {"start": cmd_start, "next": cmd_next, "pick": cmd_pick, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
