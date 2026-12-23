#!/usr/bin/env python3
"""Lay out a flower head as round patterned wafers ("floret discs").

Each disc is a slice of a round billet: four petal dowels and a small centre
dowel set in tinted resin. Discs go into drilled flat-bottomed recesses, and a
later recess may cut into an earlier disc, so florets overlap like the real
thing. The layout is found by matching rendered discs against the picture:
the best-matching (front) florets are chosen first and later ones are slid in
underneath them, so only the part of a disc that would still show is scored.

Reports where every disc goes, the drilling order, and how many wafers each
billet (colour x size) must yield.
"""
import argparse
import json
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw

import pegpaint as P

PETAL_R = 1 / (1 + math.sqrt(2))      # four equal circles tangent to each other and the rim
PETAL_D = 1 - PETAL_R                 # their distance from the centre
CENTRE_R = PETAL_D - PETAL_R          # the circle that just fits in the middle gap


def masks(rgb):
    """Flower head, and the leaves/stems that discs must not cover."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    head = (h >= 100) & (h <= 165) & (s > 25)
    leaf = (h >= 25) & (h <= 60) & (v < 150)
    k = np.ones((9, 9), np.uint8)
    head = cv2.morphologyEx(head.astype(np.uint8), cv2.MORPH_CLOSE, k)
    head = cv2.morphologyEx(head, cv2.MORPH_OPEN, k).astype(bool)
    leaf = cv2.morphologyEx(leaf.astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool) & ~head
    return head, leaf


def colourways(rgb, head, n):
    """Petal colours (k-means over the head, darkest pixels set aside) and the ground colour."""
    px = rgb[head].astype(np.float32)
    lum = px @ np.array([0.3, 0.6, 0.1], np.float32)
    dark = lum < np.percentile(lum, 25)
    ground = np.median(px[dark], axis=0)
    cv2.setRNGSeed(1)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
    sample = px[~dark][::7]
    lab = P.oklab(sample.astype(np.uint8)).astype(np.float32)
    # Cluster finely, then keep the n clusters that are furthest apart, so the
    # colourways span the picture's range instead of averaging towards the middle.
    _, lbl, cen = cv2.kmeans(lab, 3 * n, None, crit, 8, cv2.KMEANS_PP_CENTERS)
    count = np.bincount(lbl.ravel(), minlength=3 * n)
    keep = [int(count.argmax())]
    while len(keep) < n:
        dist = np.min([np.linalg.norm(cen - cen[k], axis=1) for k in keep], axis=0) * (count > 0.02 * count.sum())
        keep.append(int(dist.argmax()))
    cols = [np.median(sample[lbl.ravel() == i], axis=0) for i in keep]
    cols.sort(key=lambda c: -c.sum())
    return [tuple(int(v) for v in c) for c in cols], tuple(int(v) for v in ground)


def draw_disc(img, x, y, r, rot, petal, ground, centre, scale=1.0, outline=True):
    """Draw one floret disc (anti-aliased) onto an RGB image."""
    s = 16
    c = lambda px, py, pr, col, th=-1: cv2.circle(
        img, (int(round(px * scale * s)), int(round(py * scale * s))), int(round(pr * scale * s)),
        col, th, cv2.LINE_AA, 4)
    c(x, y, r, ground)
    for q in range(4):
        a = rot + math.pi / 4 + q * math.pi / 2
        px, py = x + PETAL_D * r * math.cos(a), y + PETAL_D * r * math.sin(a)
        c(px, py, PETAL_R * r, petal)
        if outline:
            c(px, py, PETAL_R * r, tuple(int(v * 0.82) for v in petal), max(1, int(scale)))
    c(x, y, CENTRE_R * r, centre)


def template(r, rot, petal, ground, centre):
    k = int(math.ceil(r))
    img = np.zeros((2 * k + 1, 2 * k + 1, 3), np.uint8)
    draw_disc(img, k, k, r, rot, petal, ground, centre, outline=False)
    return P.oklab(img).astype(np.float32), P.disc(r).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("-o", "--out", default="florets.png")
    ap.add_argument("--plan", help="write the disc list as JSON")
    ap.add_argument("--width-mm", type=float, default=300, help="finished picture width")
    ap.add_argument("--discs-mm", default="56,46,36,28", help="disc diameters to offer, mm")
    ap.add_argument("--colours", type=int, default=5, help="number of petal colourways (billets per size)")
    ap.add_argument("--rotations", type=int, default=4, help="rotation steps tried per disc (within 90 degrees)")
    ap.add_argument("--min-visible", type=float, default=0.3, help="least fraction of a disc that must show")
    ap.add_argument("--wafer-mm", type=float, default=2.0)
    ap.add_argument("--kerf-mm", type=float, default=0.6)
    ap.add_argument("--sim", type=int, default=480, help="working resolution, px wide")
    a = ap.parse_args()

    src = P.load_image(a.image)
    H0, W0 = src.shape[:2]
    w = a.sim
    h = round(w * H0 / W0)
    rgb = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA)
    head, leaf = masks(rgb)
    wood = np.median(rgb[~head & ~leaf], axis=0)
    cols, ground = colourways(rgb, head, a.colours)
    centre = tuple(min(255, int(v * 1.12)) for v in cols[0])
    ppm = w / a.width_mm
    sizes = [float(s) for s in a.discs_mm.split(",")]

    tgt = P.oklab(rgb).astype(np.float32)
    cur = np.empty_like(tgt)
    cur[:] = P.oklab(wood.astype(np.uint8))
    cur[leaf] = tgt[leaf]                       # leaves and stems are made separately: covering them only costs
    err = ((cur - tgt) ** 2).sum(-1)
    tgt2 = (tgt ** 2).sum(-1)
    free = np.ones((h, w), np.float32)          # 1 where no disc is showing yet
    headf = head.astype(np.float32)
    f2d = lambda img, ker: cv2.filter2D(img, -1, ker, borderType=cv2.BORDER_CONSTANT)

    temps = []
    for si, d in enumerate(sizes):
        r = d * ppm / 2
        for ci, col in enumerate(cols):
            for ri in range(a.rotations):
                rot = ri * (math.pi / 2) / a.rotations
                t, m = template(r, rot, col, ground, centre)
                temps.append(dict(si=si, ci=ci, rot=rot, r=r, m=m, k=m.shape[0] // 2,
                                  t=[t[..., c] * m for c in range(3)], t2=(t ** 2).sum(-1) * m))
    discs = []
    while len(discs) < 200:
        per_size = {}
        for si, d in enumerate(sizes):
            m = next(t["m"] for t in temps if t["si"] == si)
            per_size[si] = (f2d(free * err, m), f2d(free * tgt2, m), f2d(free, m) / m.sum())
        ft = [free * tgt[..., c] for c in range(3)]
        best = None
        for t in temps:
            now, b, vis = per_size[t["si"]]
            cost = f2d(free, t["t2"]) - 2 * sum(f2d(ft[c], t["t"][c]) for c in range(3)) + b
            # A disc must show enough to be worth a wafer, and sit on the flower head.
            ok = (vis >= a.min_visible) & head & (f2d(headf, t["m"]) >= 0.7 * t["m"].sum())
            gain = np.where(ok, now - cost, -1e9)
            k = t["k"]
            gain[:k], gain[-k:], gain[:, :k], gain[:, -k:] = -1e9, -1e9, -1e9, -1e9
            y, x = np.unravel_index(int(gain.argmax()), gain.shape)
            if best is None or gain[y, x] > best[0]:
                best = (float(gain[y, x]), x, y, t, float(vis[y, x]))
        g, x, y, t, vis = best
        if g < 0.004 * t["m"].sum():
            break
        k = t["k"]
        free[y - k:y + k + 1, x - k:x + k + 1][t["m"] > 0] = 0
        discs.append(dict(x=x, y=y, si=t["si"], ci=t["ci"], rot=t["rot"], visible=vis))
        print(f"disc {len(discs):2d}: {sizes[t['si']]:.0f} mm colour {t['ci'] + 1} at "
              f"({x / ppm:.0f}, {y / ppm:.0f}) mm, {vis:.0%} showing", flush=True)

    order = discs[::-1]      # the first chosen are in front, so they are drilled and set last
    up = W0 / w
    mock = src.copy()
    big_head = cv2.resize(cv2.dilate(head.astype(np.uint8), np.ones((5, 5), np.uint8)), (W0, H0)) > 0
    mock[big_head] = wood.astype(np.uint8)
    for d in order:
        draw_disc(mock, d["x"] + 0.5, d["y"] + 0.5, sizes[d["si"]] * ppm / 2, d["rot"],
                  cols[d["ci"]], ground, centre, scale=up)
    sheet = Image.new("RGB", (2 * W0 + 48, H0 + 96), (24, 26, 30))
    dr = ImageDraw.Draw(sheet)
    for i, (im, label) in enumerate(((src, "picture"), (mock, f"{len(discs)} floret discs"))):
        dr.text((16 + i * (W0 + 16), 20), label, font=P.font(40, True), fill=(240, 240, 240))
        sheet.paste(Image.fromarray(im), (16 + i * (W0 + 16), 80))
    sheet.save(a.out)
    Image.fromarray(mock).save(a.out.replace(".png", "_mock.png"))

    covered = 1 - float((free * head).sum() / head.sum())
    print(f"\n{len(discs)} discs cover {covered:.0%} of the flower head")
    print("ground (tinted resin): #%02x%02x%02x   centre dowel: #%02x%02x%02x" % (ground + centre))
    print(f"{'billet':28s} {'wafers':>6s} {'petal dowel':>12s} {'centre':>8s} {'billet length':>14s}")
    table = []
    for si, d in enumerate(sizes):
        for ci, col in enumerate(cols):
            n = sum(1 for q in discs if q["si"] == si and q["ci"] == ci)
            if n:
                length = n * (a.wafer_mm + a.kerf_mm)
                table.append(dict(disc_mm=d, colour="#%02x%02x%02x" % col, wafers=n, billet_mm=round(length, 1)))
                print(f"{d:.0f} mm disc, petals #%02x%02x%02x {n:6d} {PETAL_R * d:9.1f} mm {CENTRE_R * d:5.1f} mm "
                      f"{length:11.0f} mm" % col)
    if a.plan:
        json.dump(dict(picture_mm=[a.width_mm, a.width_mm * H0 / W0], wafer_mm=a.wafer_mm,
                       billets=table,
                       discs_in_drilling_order=[dict(x_mm=round(d["x"] / ppm, 1), y_mm=round(d["y"] / ppm, 1),
                                                     disc_mm=sizes[d["si"]], colour="#%02x%02x%02x" % cols[d["ci"]],
                                                     rotation_deg=round(math.degrees(d["rot"]), 1))
                                                for d in order]), open(a.plan, "w"), indent=1)


if __name__ == "__main__":
    main()
