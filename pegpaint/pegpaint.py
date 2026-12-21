#!/usr/bin/env python3
"""Peg painter simulator.

Simulates a machine that paints a picture on a wooden board by drilling holes
and poking coloured pegs into them, and renders the process as an mp4.

Rules the planner obeys:
  * every pass uses exactly one colour and one peg size
  * holes within a pass never intersect (later passes may drill through
    earlier pegs, e.g. white over a big colour field to bring back background)

Holes are not placed at random: for each candidate pass the planner scores
every possible hole centre by how much it would reduce the error against the
target picture, then takes the best non-intersecting ones.
"""
import argparse
import json
import math
import subprocess
import sys
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# The original 1903 Crayola eight, plus white.
CRAYOLA_8_PLUS_WHITE = {
    "red": "#EE204D",
    "orange": "#FF7538",
    "yellow": "#FCE883",
    "green": "#1CAC78",
    "blue": "#1F75FE",
    "violet": "#926EAE",
    "brown": "#B4674D",
    "black": "#232323",
    "white": "#FFFFFF",
}
WOOD = "#D9B88A"

# Tunable parts of the planning algorithm (what evolve.py optimises).
DEFAULT_GENES = {
    "thresh_mul": 1.0,    # scales the gain a peg needs to be placed
    "pass_mul": 1.0,      # scales the gain a whole pass needs to be run
    "size_exp": 0.0,      # >0: smaller pegs need less gain each, <0: more
    "harm": 1.0,          # weight on pixels a peg makes worse (<1 tolerates overshoot)
    "pass_alpha": 0.0,    # 0: choose pass by total gain, 1: by gain per peg
    "jitter": 0.15,       # randomness mixed into hole choice
    "size_curve": 1.0,    # spacing of peg sizes between max and min
    "rounds": 1,          # times to sweep large->small through the sizes
    "round_decay": 0.6,   # threshold multiplier for each later round
    "prune": 1.0,         # clean-up removes a peg whose visible part earns less than this
                          # multiple of what a peg must earn to be placed
    "best_frac": 0.9,     # a peg's colour must earn at least this fraction of what the
                          # best colour would earn at that spot (0 = any colour that helps)
    # Used only by the distance-transform fill (--dt):
    "dt_overhang": 0.15,  # fraction of its radius a peg may poke out of its colour region
    "dt_min_new": 0.3,    # fraction of a peg's area that must be newly covered
    "dt_hug": 0.1,        # preference for pegs that touch the region's edge
}


@dataclass
class Config:
    palette: dict = field(default_factory=lambda: dict(CRAYOLA_8_PLUS_WHITE))
    density: float = 0.6        # 0..1: how small an improvement still earns a peg
    n_sizes: int = 4            # number of distinct peg diameters
    min_dia: float = 6.0        # mm
    max_dia: float = 48.0       # mm
    board_width: float = 600.0  # mm
    px_per_mm: float = 1.0      # simulation resolution
    gap: float = 0.5            # mm of wood left between holes of one pass
    edge_margin: float = 24.0   # mm of extra board around the picture, trimmed off afterwards
    max_passes: int = 80
    max_passes_per_size: int = 30
    seed: int = 1
    wood: str = WOOD            # colour of the bare board
    show_bare: str = ""         # draw bare board in this colour instead, to make it stand out
    refine: bool = False        # nudge each hole's position and size after picking it
    sectors: bool = False       # pick one hole per grid cell instead of greedy packing
    sector_scale: float = 1.25  # grid cell side, in peg diameters
    compact: bool = True        # afterwards prune pegs that barely show and merge passes
    dt: bool = False            # start with a distance-transform fill of each colour region
    genes: dict = field(default_factory=lambda: dict(DEFAULT_GENES))


@dataclass
class Pass:
    color: str
    dia: float          # mm
    holes: np.ndarray   # (n, 2) x, y in mm, in drilling order
    err_after: float    # remaining error, fraction of the bare board's


# ---------------------------------------------------------------- colour ----

def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def oklab(rgb):
    """sRGB uint8 (..., 3) -> OKLab float32, a perceptually even space."""
    c = np.asarray(rgb, np.float32) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                   [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]], np.float32)
    m2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                   [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]], np.float32)
    return np.cbrt(c @ m1.T) @ m2.T


def palette_from_image(rgb, n, seed=1):
    """Pick n peg colours from the picture: k-means clusters in OKLab."""
    small = cv2.resize(rgb, (200, max(1, round(200 * rgb.shape[0] / rgb.shape[1]))),
                       interpolation=cv2.INTER_AREA).reshape(-1, 3)
    cv2.setRNGSeed(seed)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
    _, labels, _ = cv2.kmeans(oklab(small).astype(np.float32), n, None, crit, 8,
                              cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    pal = {}
    for i in np.argsort(-np.bincount(labels, minlength=n)):      # biggest area first
        if (labels == i).any():
            r, g, b = np.median(small[labels == i], axis=0).astype(int)
            pal["#%02x%02x%02x" % (r, g, b)] = "#%02x%02x%02x" % (r, g, b)
    return pal


# --------------------------------------------------------------- planner ----

def disc(r):
    k = int(math.ceil(r))
    y, x = np.mgrid[-k:k + 1, -k:k + 1]
    return (x * x + y * y <= r * r)


def peg_sizes(cfg):
    if cfg.n_sizes <= 1:
        return [cfg.max_dia]
    # size_curve 1 = geometric spacing; >1 bunches sizes near the largest,
    # <1 bunches them near the smallest.
    t = np.linspace(0, 1, cfg.n_sizes) ** cfg.genes["size_curve"]
    return list(cfg.max_dia * (cfg.min_dia / cfg.max_dia) ** t)


def choose_holes(score, thresh, r, gap_px):
    """Greedy pick of best-scoring centres whose discs do not intersect."""
    h, w = score.shape
    ys, xs = np.nonzero(score > thresh)
    if len(ys) == 0:
        return []
    order = np.argsort(-score[ys, xs], kind="stable")
    ys, xs = ys[order], xs[order]
    excl = disc(2 * r + gap_px)   # centres closer than this would intersect
    k = excl.shape[0] // 2
    blocked = np.zeros((h, w), bool)
    out = []
    for y, x in zip(ys.tolist(), xs.tolist()):
        if blocked[y, x]:
            continue
        out.append((x, y))
        y0, y1, x0, x1 = max(y - k, 0), min(y + k + 1, h), max(x - k, 0), min(x + k + 1, w)
        blocked[y0:y1, x0:x1] |= excl[y0 - y + k:y1 - y + k, x0 - x + k:x1 - x + k]
    return out


def drill_order(holes, r):
    """Serpentine ordering so the simulated head sweeps instead of hopping."""
    if not holes:
        return holes
    band = max(4 * r, 1)
    return sorted(holes, key=lambda p: (int(p[1] // band),
                                        p[0] if int(p[1] // band) % 2 == 0 else -p[0]))


def choose_sectors(score, thresh, r, gap_px, scale, rng):
    """One hole per grid cell, kept wholly inside its cell, so holes can
    never intersect. The grid gets a random offset each pass so cell borders
    do not line up from pass to pass."""
    h, w = score.shape
    m = int(math.ceil(r + gap_px / 2))                 # centre's margin inside a cell
    cell = max(2 * m + 1, int(round(scale * (2 * r + gap_px))))
    oy, ox = (int(v) for v in rng.integers(0, cell, 2))
    ny, nx = -(-(h + oy) // cell), -(-(w + ox) // cell)
    pad = np.zeros((ny * cell, nx * cell), np.float32)
    pad[oy:oy + h, ox:ox + w] = score
    loc = np.arange(cell)
    inner = (loc >= m) & (loc <= cell - 1 - m)
    cells = pad.reshape(ny, cell, nx, cell).transpose(0, 2, 1, 3)
    cells = np.where(inner[:, None] & inner[None, :], cells, 0).reshape(ny, nx, cell * cell)
    arg = cells.argmax(-1)
    val = np.take_along_axis(cells, arg[..., None], -1)[..., 0]
    cy, cx = np.nonzero(val > thresh)
    order = np.argsort(-val[cy, cx], kind="stable")
    a = arg[cy, cx]
    xs = cx * cell + a % cell - ox
    ys = cy * cell + a // cell - oy
    return [(int(xs[i]), int(ys[i])) for i in order]


def refine(holes, si, sz, gmaps, thr_sum, gap_px):
    """Nudge each chosen hole: try nearby positions and the next size up or
    down, keeping a change when it gains more and still clears every other
    hole in the pass. Returns {size index: [holes]}."""
    n = len(holes)
    px = np.array(holes, np.float32).reshape(n, 2)
    rad = np.full(n, sz[si]["r"], np.float32)
    sidx = [si] * n
    h, w = gmaps[si].shape
    half = int(math.ceil(sz[si]["r"] / 2))
    r_big = max(sz[j]["r"] for j in (si - 1, si, si + 1) if 0 <= j < len(sz))
    for i in range(n):
        x, y = int(px[i, 0]), int(px[i, 1])
        best = (float(gmaps[si][y, x]) * 1.02, x, y, si)
        d = np.hypot(px[:, 0] - x, px[:, 1] - y)
        near = d < rad + r_big + half + gap_px + 1
        near[i] = False
        ox, oy, orad = px[near, 0], px[near, 1], rad[near]
        y0, y1, x0, x1 = max(y - half, 0), min(y + half + 1, h), max(x - half, 0), min(x + half + 1, w)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        for sj in (si - 1, si, si + 1):
            if not 0 <= sj < len(sz) or gmaps[sj] is None:
                continue
            win = gmaps[sj][y0:y1, x0:x1]
            ok = win > thr_sum[sj]
            if len(ox):
                clear = ((xx[..., None] - ox) ** 2 + (yy[..., None] - oy) ** 2
                         >= (sz[sj]["r"] + orad + gap_px) ** 2)
                ok &= clear.all(-1)
            if not ok.any():
                continue
            j = int(np.where(ok, win, -np.inf).argmax())
            v = float(win.flat[j])
            if v > best[0]:
                best = (v, x0 + j % win.shape[1], y0 + j // win.shape[1], sj)
        px[i] = best[1], best[2]
        rad[i] = sz[best[3]]["r"]
        sidx[i] = best[3]
    groups = {}
    for i in range(n):
        groups.setdefault(sidx[i], []).append((int(px[i, 0]), int(px[i, 1])))
    return groups


def edge_weight(shape, cfg):
    """1 over the picture, 0 over the trim margin around it.

    The board is made larger than the picture by cfg.edge_margin on every
    side and that strip is cut off afterwards. Nothing in it is scored, so
    pegs along the picture's edge may hang out into it freely.
    """
    wgt = np.ones(shape[:2], np.float32)
    m = trim_px(cfg)
    if m > 0:
        wgt[:m], wgt[-m:], wgt[:, :m], wgt[:, -m:] = 0, 0, 0, 0
    return wgt


def fit_target(src_rgb, cfg):
    """Scale a picture to the finished size and add the trim margin round it."""
    w = int(round(cfg.board_width * cfg.px_per_mm))
    h = int(round(w * src_rgb.shape[0] / src_rgb.shape[1]))
    target = cv2.resize(src_rgb, (w, h), interpolation=cv2.INTER_AREA)
    m = trim_px(cfg)
    return cv2.copyMakeBorder(target, m, m, m, m, cv2.BORDER_REPLICATE) if m else target


def trim_px(cfg):
    return max(int(round(cfg.edge_margin * cfg.px_per_mm)), 0)


def error_maps(target_rgb, cfg):
    """Per-pixel squared OKLab error under each palette colour, and bare."""
    tgt = oklab(target_rgb)
    wgt = edge_weight(target_rgb.shape, cfg)
    err_c = {n: ((tgt - oklab(hex_rgb(c))) ** 2).sum(-1) * wgt for n, c in cfg.palette.items()}
    return err_c, ((tgt - oklab(hex_rgb(cfg.wood))) ** 2).sum(-1) * wgt


def to_px(p, cfg):
    """A pass's holes as integer simulation pixels, and its peg radius."""
    xy = np.rint(np.asarray(p.holes) * cfg.px_per_mm - 0.5).astype(int).reshape(-1, 2)
    return xy, p.dia * cfg.px_per_mm / 2


def simulate(passes, target_rgb, cfg):
    """Replay passes: returns the finished canvas and fills in err_after."""
    err_c, err = error_maps(target_rgb, cfg)
    err0 = float(err.sum())
    canvas = np.empty(target_rgb.shape, np.uint8)
    canvas[:] = hex_rgb(cfg.wood)
    for p in passes:
        xy, r = to_px(p, cfg)
        kern = disc(r)
        k = kern.shape[0] // 2
        rgb = hex_rgb(cfg.palette[p.color])
        for x, y in xy:
            sl = (slice(y - k, y + k + 1), slice(x - k, x + k + 1))
            err[sl][kern] = err_c[p.color][sl][kern]
            canvas[sl][kern] = rgb
        p.err_after = float(err.sum()) / err0
    return canvas


def visible_fractions(passes, shape, cfg):
    """For every peg, in order, the fraction of it still showing at the end
    (counting only the part inside the picture, not the trim margin)."""
    top = np.full(shape[:2], -1, np.int32)
    inside = edge_weight(shape, cfg) > 0
    spots, i = [], 0
    for p in passes:
        xy, r = to_px(p, cfg)
        kern = disc(r)
        k = kern.shape[0] // 2
        for x, y in xy:
            sl = (slice(y - k, y + k + 1), slice(x - k, x + k + 1))
            top[sl][kern] = i
            spots.append((sl, kern))
            i += 1
    out = np.zeros(i)
    for j, (sl, kern) in enumerate(spots):
        area = (kern & inside[sl]).sum()
        out[j] = ((top[sl] == j) & kern & inside[sl]).sum() / area if area else 0.0
    return out


def compact(passes, target_rgb, cfg, worth):
    """Fewer pegs and passes for (nearly) the same picture.

    First prunes pegs that are not pulling their weight: for each peg, look
    at the part of it still showing at the end and at what would show there
    if it were left out. If leaving it out costs less error than a peg of its
    size must earn to be placed (worth[dia]), it goes. That removes pegs
    completely covered by later ones and pegs with only a sliver left showing.

    Then regroups the rest into fewer one-colour one-size passes where it can.
    Wherever two pegs of different colours overlap the later one stays later;
    pegs in a pass must still not intersect.
    """
    xs, ys, rs, cols, dias, slots = [], [], [], [], [], []
    kinds = [(p.color, p.dia) for p in passes]
    for s, p in enumerate(passes):
        xy, r = to_px(p, cfg)
        for x, y in xy:
            xs.append(x); ys.append(y); rs.append(r); cols.append(p.color); dias.append(p.dia)
            slots.append(s)
    n = len(xs)
    names = list(cfg.palette)
    err_c, err_bare = error_maps(target_rgb, cfg)
    stack = np.stack([err_c[c] for c in names] + [err_bare])     # last layer = bare wood
    cidx = np.array([names.index(c) for c in cols] + [len(names)])   # [-1] -> wood
    need = np.array([worth[d] for d in dias])
    spots = []
    for i in range(n):
        kern = disc(rs[i])
        k = kern.shape[0] // 2
        spots.append(((slice(ys[i] - k, ys[i] + k + 1), slice(xs[i] - k, xs[i] + k + 1)), kern))
    alive = np.ones(n, bool)
    for _ in range(8):
        top = np.full(target_rgb.shape[:2], -1, np.int32)     # peg showing at each pixel
        under = np.full(target_rgb.shape[:2], -1, np.int32)   # peg that would show without it
        for i in np.nonzero(alive)[0]:
            sl, kern = spots[i]
            t, u = top[sl], under[sl]
            u[kern] = t[kern]
            t[kern] = i
        gain = (np.take_along_axis(stack, cidx[under][None], 0)[0]
                - np.take_along_axis(stack, cidx[top][None], 0)[0])
        shown = top >= 0
        earns = np.bincount(top[shown], weights=gain[shown], minlength=n)
        gone, guard = set(), set()
        for i in np.argsort(earns):
            if earns[i] > need[i]:
                break
            if not alive[i] or i in guard:
                continue
            sl, kern = spots[i]
            below = set(np.unique(under[sl][(top[sl] == i) & kern]).tolist())
            if below & gone:      # what is under it is changing this round; look again next round
                continue
            alive[i] = False
            gone.add(int(i))
            guard |= below
        if not gone:
            break
    keep = np.nonzero(alive)[0]
    x, y, r = (np.array(v, np.float32)[keep] for v in (xs, ys, rs))
    col = [cols[i] for i in keep]
    dia = [dias[i] for i in keep]
    slot = [slots[i] for i in keep]     # original pass of each surviving peg
    n = len(keep)
    gap = cfg.gap * cfg.px_per_mm
    # Walk the pegs in their original order and pull each one forward into the
    # earliest earlier pass of its own colour and size that comes after every
    # differently coloured peg it must cover and where it touches nothing.
    members = {}                        # pass slot -> pegs now in it
    for j in range(n):
        d = np.hypot(x[:j] - x[j], y[:j] - y[j])
        touch = np.nonzero(d <= r[:j] + r[j] + gap)[0]
        under = [i for i in touch if col[i] != col[j] and d[i] <= r[i] + r[j]]
        floor = max((slot[i] for i in under), default=-1)
        clash = {slot[i] for i in touch if col[i] == col[j] and dia[i] == dia[j]}
        for s in sorted(members):
            if s >= slot[j]:
                break
            if s > floor and s not in clash and kinds[s] == (col[j], dia[j]):
                slot[j] = s
                break
        members.setdefault(slot[j], []).append(j)
    out = []
    for s in sorted(members):
        batch = members[s]
        holes = drill_order([(float(x[i]), float(y[i])) for i in batch], r[batch[0]])
        mm = (np.array(holes, np.float32) + 0.5) / cfg.px_per_mm
        out.append(Pass(kinds[s][0], kinds[s][1], mm, 0.0))
    return out


def plan(target_rgb, cfg, log=print):
    """target_rgb: (H, W, 3) uint8 at simulation resolution.

    Returns ([Pass], canvas) where canvas is the finished board's colours at
    simulation resolution.
    """
    g = cfg.genes
    rng = np.random.default_rng(cfg.seed)
    h, w = target_rgb.shape[:2]
    names = list(cfg.palette)
    err_c, err = error_maps(target_rgb, cfg)
    err0 = float(err.sum())
    canvas = np.empty((h, w, 3), np.uint8)
    canvas[:] = hex_rgb(cfg.wood)

    # density 0 -> only pegs that fix glaring errors; 1 -> nearly any gain.
    base_thresh = 0.03 * (0.01 ** cfg.density) * g["thresh_mul"]
    base_pass_gain = err0 * 0.004 * (0.05 ** cfg.density) * g["pass_mul"]
    gap_px = cfg.gap * cfg.px_per_mm
    sz = []
    for dia in peg_sizes(cfg):
        r = dia * cfg.px_per_mm / 2
        kern = disc(r)
        if kern.shape[0] <= min(h, w):
            sz.append(dict(dia=float(dia), r=r, kern=kern, k=kern.shape[0] // 2,
                           kf=kern.astype(np.float32), area=float(kern.sum())))
    r_max = max(s["r"] for s in sz)
    passes = []
    shown = np.full((h, w), 255, np.uint8)     # palette index visible at each pixel

    def gain_map(n, s):
        """Total error reduction for a peg of this colour and size at each centre."""
        delta = err - err_c[n]
        if g["harm"] != 1:               # weigh pixels a peg would make worse
            delta = np.where(delta < 0, delta * g["harm"], delta)
        gm = cv2.filter2D(delta, -1, s["kf"], borderType=cv2.BORDER_CONSTANT)
        k = s["k"]
        gm[:k], gm[-k:], gm[:, :k], gm[:, -k:] = 0, 0, 0, 0
        return gm

    def apply(n, s, holes):
        holes = drill_order(holes, s["r"])
        kern, k = s["kern"], s["k"]
        rgb = hex_rgb(cfg.palette[n])
        for x, y in holes:
            sl = (slice(y - k, y + k + 1), slice(x - k, x + k + 1))
            err[sl][kern] = err_c[n][sl][kern]
            canvas[sl][kern] = rgb
            shown[sl][kern] = names.index(n)
        frac = float(err.sum()) / err0
        mm = (np.array(holes, np.float32) + 0.5) / cfg.px_per_mm
        passes.append(Pass(n, s["dia"], mm, frac))
        log(f"pass {len(passes):3d}: {n:7s} {s['dia']:5.1f}mm  {len(holes):5d} pegs"
            f"  error left {frac * 100:5.1f}%")

    if cfg.dt:
        # Distance-transform fill. Snap every pixel to its best palette colour
        # (or bare wood). Within one colour's region the distance transform is
        # the radius of the largest circle centred there that stays inside the
        # region, so it says directly which peg sizes fit where. Fill each
        # region with pegs that fit, largest size first; the usual error-driven
        # passes below then finish whatever this leaves.
        labels = np.argmin(np.stack([err_c[n] for n in names] + [err]), 0).astype(np.uint8)
        labels = cv2.medianBlur(labels, 5)            # drop speckle
        inside = edge_weight((h, w), cfg) > 0
        regions = []
        for ci in range(len(names)):
            mask = labels == ci
            if mask.sum() >= sz[-1]["area"]:
                framed = np.pad(mask, 1).astype(np.uint8)    # board edge is a boundary too
                dist = cv2.distanceTransform(framed, cv2.DIST_L2, 5)[1:-1, 1:-1]
                regions.append((int(mask.sum()), ci, mask, dist))
        regions.sort(key=lambda t: -t[0])
        for s in sz:
            r, k = s["r"], s["k"]
            for _, ci, mask, dist in regions:
                fits = dist >= r * (1 - g["dt_overhang"])
                if not fits.any():
                    continue
                hug = 1 + g["dt_hug"] * np.clip(1 - (dist - r) / r, 0, 1)
                for _ in range(3):
                    if len(passes) >= cfg.max_passes:
                        break
                    todo = (mask & inside & (shown != ci)).astype(np.float32)
                    new = cv2.filter2D(todo, -1, s["kf"], borderType=cv2.BORDER_CONSTANT) / s["area"]
                    new[:k], new[-k:], new[:, :k], new[:, -k:] = 0, 0, 0, 0
                    holes = choose_holes(np.where(fits, new * hug, 0), g["dt_min_new"], r, gap_px)
                    covered = sum(float(new[y, x]) for x, y in holes) * s["area"]
                    if covered < max(1.5 * s["area"], 0.0005 * h * w):
                        break
                    apply(names[ci], s, holes)

    for rnd in range(int(round(g["rounds"]))):
        decay = g["round_decay"] ** rnd
        thr = [base_thresh * (s["r"] / r_max) ** g["size_exp"] * decay for s in sz]
        for si, s in enumerate(sz):
            # Small pegs earn less each, so a pass of them needs less to be worth it.
            min_pass_gain = base_pass_gain * s["r"] / r_max * decay
            for _ in range(cfg.max_passes_per_size):
                if len(passes) >= cfg.max_passes:
                    break
                noise = (1 + g["jitter"] * rng.standard_normal((h, w)).astype(np.float32)
                         if g["jitter"] else 1)
                best = None
                gms = {n: gain_map(n, s) for n in names}
                if g["best_frac"] > 0:
                    # Do not lay a colour that is merely better than what is there
                    # when another colour is the right one: it would only be
                    # drilled out and covered again later.
                    floor = g["best_frac"] * np.maximum.reduce(list(gms.values()))
                for n in names:
                    gm = gms[n]
                    score = gm / s["area"] * noise    # mean gain over the disc
                    if g["best_frac"] > 0:
                        score = np.where(gm >= floor, score, 0)
                    if cfg.sectors:
                        holes = choose_sectors(score, thr[si], s["r"], gap_px, cfg.sector_scale, rng)
                    else:
                        holes = choose_holes(score, thr[si], s["r"], gap_px)
                    if not holes:
                        continue
                    total = sum(float(gm[y, x]) for x, y in holes)
                    # pass_alpha 0 = pick the pass with most total gain,
                    # 1 = the pass with the best gain per peg.
                    key = total / len(holes) ** g["pass_alpha"]
                    if best is None or key > best[0]:
                        best = (key, n, holes, total, gm)
                if best is None or best[3] < min_pass_gain:
                    break
                _, n, holes, _, gm = best
                if cfg.refine:
                    gmaps = [gm if j == si else gain_map(n, sz[j]) if abs(j - si) == 1 else None
                             for j in range(len(sz))]
                    groups = refine(holes, si, sz, gmaps,
                                    [t * q["area"] for t, q in zip(thr, sz)], gap_px)
                    for sj in sorted(groups):         # one colour, largest size first
                        apply(n, sz[sj], groups[sj])
                else:
                    apply(n, s, holes)
    if cfg.compact and passes:
        before = len(passes), sum(len(p.holes) for p in passes)
        worth = {q["dia"]: g["prune"] * base_thresh * (q["r"] / r_max) ** g["size_exp"] * q["area"]
                 for q in sz}
        passes = compact(passes, target_rgb, cfg, worth)
        canvas = simulate(passes, target_rgb, cfg)
        log(f"compacted {before[0]} passes / {before[1]} pegs -> "
            f"{len(passes)} passes / {sum(len(p.holes) for p in passes)} pegs")
    return passes, canvas


# ---------------------------------------------------------------- fitness ---

def perceived_error(target_rgb, canvas, cfg):
    """How wrong the board looks, as a fraction of the bare board's error.

    Half is the error seen close up, half the error seen from a distance
    (both pictures blurred), so colour mixing by neighbouring pegs counts.
    """
    tgt, got = oklab(target_rgb), oklab(canvas)
    bare = np.empty_like(tgt)
    bare[:] = oklab(hex_rgb(cfg.wood))
    sigma = cfg.board_width * cfg.px_per_mm / 200
    wgt = edge_weight(target_rgb.shape, cfg)
    # Blur the difference using only pixels inside the margin, so nothing in
    # the unscored edge strip leaks into the score.
    norm = np.maximum(cv2.GaussianBlur(wgt, (0, 0), sigma), 1e-6)[..., None]
    blur = lambda d: cv2.GaussianBlur(d * wgt[..., None], (0, 0), sigma) / norm
    mse = lambda d: float(((d ** 2).sum(-1) * wgt).mean())
    return (0.5 * mse(got - tgt) / mse(bare - tgt)
            + 0.5 * mse(blur(got - tgt)) / mse(blur(bare - tgt)))


def machine_hours(passes, sec_per_peg, sec_per_pass):
    return (sum(len(p.holes) for p in passes) * sec_per_peg + len(passes) * sec_per_pass) / 3600


def fitness(target_rgb, canvas, passes, cfg, sec_per_peg=4.0, sec_per_pass=60.0,
            error_per_hour=0.001):
    """Lower is better: perceived error plus machine time priced in error.

    error_per_hour is the exchange rate: how much perceived error (as a
    fraction, 0.001 = 0.1 percentage points) one more machine hour must buy.
    """
    e = perceived_error(target_rgb, canvas, cfg)
    hrs = machine_hours(passes, sec_per_peg, sec_per_pass)
    return e + error_per_hour * hrs, e, hrs


# -------------------------------------------------------------- rendering ---

def wood_texture(h, w, rng, color=WOOD):
    base = np.array(hex_rgb(color), np.float32)
    grain = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32),
                             (0, 0), sigmaX=max(w / 12, 1), sigmaY=1.2)
    grain /= (np.abs(grain).max() + 1e-6)
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    rings = 0.5 * np.sin(y * 70 + 6 * cv2.GaussianBlur(grain, (0, 0), 8))
    shade = 1 + 0.10 * grain + 0.035 * rings
    return np.clip(base[None, None] * shade[..., None], 0, 255).astype(np.uint8)


def font(size, bold=False):
    path = "/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else "")
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


class Renderer:
    SHIFT = 4   # sub-pixel bits for anti-aliased circles

    def __init__(self, target_rgb, cfg, passes, size=(1920, 1080)):
        self.cfg, self.passes = cfg, passes
        self.W, self.H = size
        self.panel_w = int(self.W * 0.25)
        th, tw = target_rgb.shape[:2]
        pad = 30
        self.scale = min((self.W - self.panel_w - 2 * pad) / tw, (self.H - 2 * pad) / th)
        self.bw, self.bh = int(tw * self.scale), int(th * self.scale)
        self.bx = pad + (self.W - self.panel_w - 2 * pad - self.bw) // 2
        self.by = (self.H - self.bh) // 2
        self.mm = self.scale * cfg.px_per_mm          # render px per mm
        self.board = wood_texture(self.bh, self.bw, np.random.default_rng(cfg.seed), cfg.show_bare or cfg.wood)
        tw2 = self.panel_w - 40
        m = trim_px(cfg)
        self.trim = int(round(m * self.scale))        # margin in render pixels
        if m:
            target_rgb, th, tw = target_rgb[m:-m, m:-m], th - 2 * m, tw - 2 * m
        self.thumb = Image.fromarray(target_rgb).resize(
            (tw2, int(tw2 * th / tw)), Image.LANCZOS)
        self.counts = {n: 0 for n in cfg.palette}
        self.total = 0
        self.still_at, self.stills = {}, []   # peg count -> percent; captured boards
        self.clean = None
        self.f_big, self.f_mid, self.f_sm = font(34, True), font(24), font(18)

    def _circle(self, img, x, y, r, color, thickness=-1):
        s = 1 << self.SHIFT
        cv2.circle(img, (int(round(x * s)), int(round(y * s))), int(round(r * s)),
                   color, thickness, cv2.LINE_AA, self.SHIFT)

    def hole(self, x_mm, y_mm, dia):
        x, y, r = x_mm * self.mm, y_mm * self.mm, dia * self.mm / 2
        self._circle(self.board, x, y, r, (38, 24, 14))
        self._circle(self.board, x + r * 0.12, y + r * 0.12, r * 0.8, (20, 12, 7))

    def peg(self, x_mm, y_mm, dia, name):
        rgb = hex_rgb(self.cfg.palette[name])
        x, y, r = x_mm * self.mm, y_mm * self.mm, dia * self.mm / 2
        rim = tuple(int(c * 0.72) for c in rgb)
        # self.clean is a pegs-only copy for stills: it never shows open holes.
        for img in (self.board, self.clean) if self.clean is not None else (self.board,):
            self._circle(img, x, y, r, rim)
            self._circle(img, x, y, max(r - max(1.0, r * 0.10), 0.5), rgb)
        self.counts[name] += 1
        self.total += 1
        if self.total in self.still_at:
            self.stills.append((self.still_at[self.total], self.total, self.trimmed(self.clean).copy()))

    def trimmed(self, board):
        t = self.trim
        return board[t:-t, t:-t] if t else board

    def frame(self, pass_i=None, phase="", done=0, err=1.0, head=None, cut=False):
        img = np.full((self.H, self.W, 3), (24, 26, 30), np.uint8)
        t = self.trim
        if cut:        # the finished piece, margin sawn off
            img[self.by + t:self.by + self.bh - t, self.bx + t:self.bx + self.bw - t] = self.trimmed(self.board)
        else:
            img[self.by:self.by + self.bh, self.bx:self.bx + self.bw] = self.board
            if t:      # trim line
                cv2.rectangle(img, (self.bx + t, self.by + t),
                              (self.bx + self.bw - t - 1, self.by + self.bh - t - 1),
                              (255, 255, 255), 1, cv2.LINE_AA)
        if head is not None:
            hx, hy = int(self.bx + head[0] * self.mm), int(self.by + head[1] * self.mm)
            cv2.line(img, (hx, self.by), (hx, self.by + self.bh), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(img, (self.bx, hy), (self.bx + self.bw, hy), (255, 255, 255), 1, cv2.LINE_AA)
        pil = Image.fromarray(img)
        d = ImageDraw.Draw(pil)
        x = self.W - self.panel_w + 10
        y = 30
        d.text((x, y), "PEG PAINTER", font=self.f_big, fill=(240, 240, 240)); y += 56
        d.text((x, y), "target", font=self.f_sm, fill=(150, 150, 150)); y += 26
        pil.paste(self.thumb, (x, y)); y += self.thumb.height + 28
        if pass_i is not None:
            p = self.passes[pass_i]
            d.text((x, y), f"Pass {pass_i + 1} / {len(self.passes)}",
                   font=self.f_mid, fill=(240, 240, 240)); y += 38
            d.rounded_rectangle((x, y, x + 44, y + 44), 6, fill=hex_rgb(self.cfg.palette[p.color]),
                                outline=(90, 90, 90))
            d.text((x + 58, y - 2), p.color, font=self.f_mid, fill=(240, 240, 240))
            d.text((x + 58, y + 26), f"\u2300 {p.dia:.1f} mm", font=self.f_sm, fill=(170, 170, 170))
            y += 60
            d.text((x, y), f"{phase}  {done} / {len(p.holes)}", font=self.f_mid,
                   fill=(255, 200, 90) if phase == "drilling" else (140, 220, 160))
            y += 44
        else:
            y += 142
        d.text((x, y), f"pegs placed: {self.total}", font=self.f_mid, fill=(240, 240, 240)); y += 34
        d.text((x, y), f"error left: {err * 100:.1f}%", font=self.f_mid, fill=(240, 240, 240)); y += 48
        top = max(max(self.counts.values()), 1)
        bar_w = self.panel_w - 190
        for n, hx in self.cfg.palette.items():
            d.rectangle((x, y + 3, x + 18, y + 21), fill=hex_rgb(hx), outline=(90, 90, 90))
            d.text((x + 28, y), n, font=self.f_sm, fill=(190, 190, 190))
            bw = int(bar_w * self.counts[n] / top)
            if bw:
                d.rectangle((x + 100, y + 6, x + 100 + bw, y + 18), fill=hex_rgb(hx))
            d.text((x + 106 + bw, y), str(self.counts[n]), font=self.f_sm, fill=(150, 150, 150))
            y += 28
        return np.asarray(pil)


def render_board(target_rgb, cfg, passes, size=(1920, 1080)):
    """The finished, trimmed board as an image, without making a video."""
    rd = Renderer(target_rgb, cfg, passes, size)
    for p in passes:
        for x, y in p.holes:
            rd.peg(x, y, p.dia, p.color)
    return rd.trimmed(rd.board)


def save_stills(stills, folder):
    """Write each captured board plus one labelled contact sheet."""
    import os
    os.makedirs(folder, exist_ok=True)
    cols = min(5, len(stills))
    rows = math.ceil(len(stills) / cols)
    tw = 640
    th = round(tw * stills[0][2].shape[0] / stills[0][2].shape[1])
    sheet = Image.new("RGB", (cols * (tw + 12) + 12, rows * (th + 44) + 12), (24, 26, 30))
    d = ImageDraw.Draw(sheet)
    for i, (pct, count, board) in enumerate(stills):
        im = Image.fromarray(board)
        im.save(os.path.join(folder, f"still_{pct:03d}pct.png"))
        x, y = 12 + (i % cols) * (tw + 12), 12 + (i // cols) * (th + 44)
        d.text((x, y), f"{pct}%  ({count} pegs)", font=font(24, True), fill=(240, 240, 240))
        sheet.paste(im.resize((tw, th), Image.LANCZOS), (x, y + 34))
    sheet.save(os.path.join(folder, "contact_sheet.png"))


def render_video(target_rgb, cfg, passes, out, fps=30, seconds=45, size=(1920, 1080), log=print,
                 stills=None, still_step=10):
    rd = Renderer(target_rgb, cfg, passes, size)
    if stills:
        rd.clean = rd.board.copy()
        total = sum(len(p.holes) for p in passes)
        for pct in sorted(set(range(still_step, 100, still_step)) | {100}):
            rd.still_at[max(1, math.ceil(total * pct / 100))] = pct
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", out],
        stdin=subprocess.PIPE)
    write = lambda f, n=1: [ff.stdin.write(f.tobytes()) for _ in range(n)]

    write(rd.frame(), fps)                       # one second of bare board
    # Share the running time between passes: busier passes get more frames.
    weights = [math.sqrt(len(p.holes)) + 2 for p in passes]
    budget = max(seconds - 4, 1) * fps
    err_prev = 1.0
    for i, p in enumerate(passes):
        nf = max(2, round(budget * weights[i] / sum(weights) / 2))   # frames per phase
        n = len(p.holes)
        for phase in ("drilling", "pegging"):
            done = 0
            for f in range(1, nf + 1):
                upto = round(n * f / nf)
                for x, y in p.holes[done:upto]:
                    rd.hole(x, y, p.dia) if phase == "drilling" else rd.peg(x, y, p.dia, p.color)
                done = upto
                e = err_prev if phase == "drilling" else err_prev + (p.err_after - err_prev) * done / n
                write(rd.frame(i, phase, done, e, head=p.holes[done - 1] if 0 < done < n else None))
        err_prev = p.err_after
        log(f"rendered pass {i + 1}/{len(passes)}", end="\r")
    write(rd.frame(err=err_prev), fps)           # the whole board, then trimmed
    final = rd.frame(err=err_prev, cut=True)
    write(final, 3 * fps)                        # hold the finished piece
    ff.stdin.close()
    if ff.wait():
        sys.exit("ffmpeg failed")
    log("")
    if stills and rd.stills:
        save_stills(rd.stills, stills)
    return final, rd.trimmed(rd.board)


def load_image(path, width=1600):
    """Read a picture as RGB. SVG files are drawn at the given pixel width."""
    if path.lower().endswith(".svg"):
        try:
            import cairosvg
        except ImportError:
            sys.exit("reading SVG needs the cairosvg package: pip install cairosvg")
        import io
        png = cairosvg.svg2png(url=path, output_width=width, background_color="white")
        return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    return np.asarray(Image.open(path).convert("RGB"))


# ------------------------------------------------------------------ demo ----

def demo_image(w=800, h=600):
    """A simple sunset scene, used when no --image is given."""
    img = np.zeros((h, w, 3), np.uint8)
    hz = int(h * 0.58)
    t = np.linspace(0, 1, hz)[:, None, None]
    sky = (1 - t) * np.array([40, 90, 230]) + t * np.array([255, 150, 60])
    img[:hz] = sky
    cv2.circle(img, (int(w * 0.62), int(h * 0.44)), int(h * 0.13), (252, 232, 131), -1, cv2.LINE_AA)
    for cx, cy, s in [(0.2, 0.16, 1.0), (0.78, 0.12, 0.7), (0.45, 0.26, 0.5)]:
        for dx, dy, r in [(-0.05, 0, 0.035), (0, -0.012, 0.05), (0.055, 0.004, 0.038)]:
            cv2.circle(img, (int(w * (cx + dx * s)), int(h * (cy + dy * s))), int(h * r * s * 1.3),
                       (255, 255, 255), -1, cv2.LINE_AA)
    xs = np.arange(w)
    far = hz - (h * 0.10 * (0.6 + 0.4 * np.sin(xs / w * 7 + 1))).astype(int)
    for x in xs:
        img[far[x]:hz, x] = (146, 110, 174)
    img[hz:] = (31, 117, 254)
    for i in range(14):                         # sun glints on the water
        y = hz + 8 + i * int(h * 0.028)
        half = int(w * (0.03 + 0.012 * i))
        cv2.line(img, (int(w * 0.62) - half, y), (int(w * 0.62) + half, y), (255, 190, 90), 3, cv2.LINE_AA)
    near = h - (h * 0.20 * (0.55 + 0.45 * np.sin(xs / w * 4 + 4))).astype(int)
    for x in xs:
        img[near[x]:, x] = (28, 172, 120)
    tx, ty = int(w * 0.17), near[int(w * 0.17)] + 10   # a tree
    cv2.rectangle(img, (tx - 9, ty - int(h * 0.30)), (tx + 9, ty), (120, 70, 50), -1)
    for dx, dy, r in [(0, -0.36, 0.11), (-0.07, -0.30, 0.08), (0.07, -0.30, 0.08)]:
        cv2.circle(img, (tx + int(w * dx), ty + int(h * dy)), int(h * r), (35, 35, 35), -1, cv2.LINE_AA)
    return img


# ------------------------------------------------------------------- main ---

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = Config()
    ap.add_argument("--image", help="target picture, bitmap or SVG (default: built-in demo scene)")
    ap.add_argument("-o", "--out", default="pegpaint.mp4")
    ap.add_argument("--palette", help='JSON file or string {"name": "#rrggbb", ...} '
                                      "(default: original Crayola 8 + white)")
    ap.add_argument("--auto-palette", type=int, metavar="N",
                    help="pick N peg colours from the image itself instead of --palette")
    ap.add_argument("--wood", help='bare board colour as #rrggbb, or "auto" to take the image\'s '
                                   "most common colour so that area can stay unpegged")
    ap.add_argument("--show-bare", metavar="COLOUR", default="",
                    help="draw the bare board in this colour (e.g. #00ffff) so unpegged areas stand "
                         "out from board-coloured pegs; display only, planning is unaffected")
    ap.add_argument("--density", type=float, default=d.density, help="0..1 (default %(default)s)")
    ap.add_argument("--sizes", type=int, default=d.n_sizes, help="number of distinct peg sizes")
    ap.add_argument("--min-dia", type=float, default=d.min_dia, help="smallest peg, mm")
    ap.add_argument("--max-dia", type=float, default=d.max_dia, help="largest peg, mm")
    ap.add_argument("--board-width", type=float, default=d.board_width, help="mm")
    ap.add_argument("--px-per-mm", type=float, default=d.px_per_mm, help="simulation resolution")
    ap.add_argument("--gap", type=float, default=d.gap, help="mm of wood kept between holes in a pass")
    ap.add_argument("--edge-margin", type=float,
                    help="mm of extra board around the picture that pegs may spill into and that "
                         "is trimmed off afterwards (default: half the largest peg; 0 = none)")
    ap.add_argument("--jitter", type=float, help="randomness in hole choice (default 0.15)")
    ap.add_argument("--genes", help="JSON file of planner genes, e.g. written by evolve.py")
    ap.add_argument("--max-passes", type=int, default=d.max_passes)
    ap.add_argument("--refine", action="store_true",
                    help="nudge each hole's position and size after picking it")
    ap.add_argument("--sectors", action="store_true",
                    help="pick one hole per grid cell instead of greedy packing")
    ap.add_argument("--dt", action="store_true",
                    help="start with a distance-transform fill of each colour region")
    ap.add_argument("--no-compact", action="store_true",
                    help="skip the clean-up that prunes barely visible pegs and merges passes")
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--seconds", type=float, default=45, help="approximate video length")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--plan", help="also write the hole list (JSON) for the machine")
    ap.add_argument("--stills", metavar="DIR", help="save the board at every --still-step percent "
                                                    "of the final peg count, plus a contact sheet")
    ap.add_argument("--still-step", type=int, default=10, help="percent between stills (default 10)")
    ap.add_argument("--png", help="also write the finished board as an image")
    a = ap.parse_args()

    cfg = Config(density=min(max(a.density, 0), 1), n_sizes=a.sizes, min_dia=a.min_dia,
                 max_dia=a.max_dia, board_width=a.board_width, px_per_mm=a.px_per_mm,
                 gap=a.gap, max_passes=a.max_passes, seed=a.seed,
                 refine=a.refine, sectors=a.sectors, compact=not a.no_compact, dt=a.dt)
    cfg.show_bare = ("#" + a.show_bare.lstrip("#")) if a.show_bare else ""
    cfg.edge_margin = a.max_dia / 2 if a.edge_margin is None else max(a.edge_margin, 0)
    if a.genes:
        loaded = json.load(open(a.genes))
        cfg.genes.update(loaded.get("genes", loaded))
    if a.jitter is not None:
        cfg.genes["jitter"] = a.jitter
    if a.palette:
        s = a.palette
        cfg.palette = json.loads(s if s.lstrip().startswith("{") else open(s).read())

    src = load_image(a.image) if a.image else demo_image()
    if a.auto_palette:
        cfg.palette = palette_from_image(src, a.auto_palette, cfg.seed)
        print("palette from image:", " ".join(cfg.palette))
    if a.wood and a.wood != "auto":
        cfg.wood = "#" + a.wood.lstrip("#")
    if a.wood == "auto":
        # palette_from_image lists colours by area, so its first is the commonest.
        cfg.wood = next(iter(palette_from_image(src, a.auto_palette or 9, cfg.seed).values()))
        print("board colour from image:", cfg.wood)
    if a.wood:
        # Peg colours almost identical to the board would only chase its grain.
        # Fold them into one colour equal to the board, kept for covering
        # pegs of other colours that spill onto the bare area.
        wood_lab = oklab(hex_rgb(cfg.wood))
        near = [n for n, c in cfg.palette.items()
                if np.linalg.norm(oklab(hex_rgb(c)) - wood_lab) < 0.05]
        if near:
            cfg.palette = {n: c for n, c in cfg.palette.items() if n not in near}
            cfg.palette[cfg.wood] = cfg.wood
            print("palette colours folded into the board colour:", " ".join(near))
    target = fit_target(src, cfg)
    h, w = target.shape[:2]
    raw = (w / cfg.px_per_mm, h / cfg.px_per_mm)
    print(f"picture {raw[0] - 2 * cfg.edge_margin:.0f} x {raw[1] - 2 * cfg.edge_margin:.0f} mm on a "
          f"{raw[0]:.0f} x {raw[1]:.0f} mm board ({cfg.edge_margin:.0f} mm trim margin), "
          f"sizes {', '.join(f'{s:.1f}' for s in peg_sizes(cfg))} mm, density {cfg.density}")

    passes, canvas = plan(target, cfg)
    if not passes:
        sys.exit("no pegs planned - try a higher --density")
    f, e, hrs = fitness(target, canvas, passes, cfg)
    vis = visible_fractions(passes, target.shape, cfg)
    print(f"pegs fully hidden at the end: {(vis == 0).sum()}, under a quarter showing: "
          f"{(vis < 0.25).sum()}, of {len(vis)}")
    print(f"{len(passes)} passes, {sum(len(p.holes) for p in passes)} pegs, "
          f"perceived error {e * 100:.2f}%, machine time {hrs:.1f} h, fitness {f * 100:.2f}")

    if a.plan:
        with open(a.plan, "w") as f:
            json.dump({"board_mm": list(raw), "trim_margin_mm": cfg.edge_margin, "palette": cfg.palette,
                       "passes": [{"color": p.color, "dia_mm": round(p.dia, 2),
                                   "holes_mm": np.round(p.holes, 2).tolist()} for p in passes]}, f)
    _, board = render_video(target, cfg, passes, a.out, a.fps, a.seconds,
                            stills=a.stills, still_step=max(1, a.still_step))
    if a.png:
        Image.fromarray(board).save(a.png)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
