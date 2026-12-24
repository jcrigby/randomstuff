#!/usr/bin/env python3
"""Plan a picture billet built by adding and cutting on a 4th (rotary) axis.

The billet is a long block whose cross-section is the picture; slices across it
are copies. It is built one piece at a time:

  1. on the rotary axis, cut the body so far to its exact outline;
  2. on the bed, mill the mating face of the next piece into an oversize blank;
  3. glue the blank on, then cut away everything that is not the piece.

This program splits the picture into pieces, searches for a build order, and
simulates every cut in cross-section with a flat end mill of a given diameter.
Rules checked for each piece:

  * outline: the cutter, coming straight in from any angle, must be able to
    remove all the waste around the body (no undercuts, no slots it can't enter);
  * mating face: the seat for the body must be millable into the blank from one
    side, which also means the blank can be brought straight on to the body;
  * rounds: pieces glued in the same round must not touch one another.

Writes an mp4 of the cross-section growing, a sheet of stills, and a JSON plan.
"""
import argparse
import json
import math
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

import pegpaint as P


def segment(rgb, edge):
    """Split the picture into pieces. Returns a label map (0 = background)."""
    sm = rgb.copy()
    for _ in range(4):
        sm = cv2.bilateralFilter(sm, 9, 18, 7)
    lab = P.oklab(sm).astype(np.float32)
    bg = rgb.astype(int).min(-1) > 235
    bg = cv2.morphologyEx(bg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
    g = np.zeros(rgb.shape[:2], np.float32)
    for c in range(3):
        g += cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1) ** 2
    g = np.sqrt(g)
    flat = cv2.erode(((g < edge) & ~bg).astype(np.uint8), np.ones((3, 3), np.uint8))
    n, mk = cv2.connectedComponents(flat)
    small = np.bincount(mk.ravel()) < 60
    mk[small[mk]] = 0
    mk = mk.astype(np.int32)
    mk[bg] = n + 1
    g8 = np.clip(g / g.max() * 1020, 0, 255).astype(np.uint8)
    ws = cv2.watershed(cv2.cvtColor(g8, cv2.COLOR_GRAY2BGR), mk)
    ws[ws == n + 1] = 0
    ids = [i for i in np.unique(ws) if i > 0]
    lbl = np.zeros(ws.shape, np.int32)
    for k, i in enumerate(ids, 1):
        lbl[ws == i] = k
    lines = ws == -1                              # watershed lines: give each to a neighbouring piece
    while lines.any():
        grown = cv2.dilate(lbl.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32)
        fill = lines & (grown > 0)
        if not fill.any():
            break
        lbl[fill] = grown[fill]
        lines &= ~fill
    return lbl


SHAPES = {"path", "rect", "circle", "ellipse", "polygon", "polyline"}
NOT_DRAWN = {"defs", "clipPath", "mask", "symbol", "pattern", "marker", "linearGradient", "radialGradient"}


def svg_pieces(path, width):
    """Read the pieces straight from an SVG: every filled shape is one piece, and where
    shapes overlap the one drawn later wins, as on screen. Returns (picture, label map)."""
    import io
    import xml.etree.ElementTree as ET
    try:
        import cairosvg
    except ImportError:
        raise SystemExit("reading SVG needs the cairosvg package: pip install cairosvg")
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    draw = lambda data: np.asarray(Image.open(io.BytesIO(cairosvg.svg2png(
        bytestring=data, output_width=width, background_color="white"))).convert("RGB"))
    rgb = draw(open(path, "rb").read())
    root = ET.parse(path).getroot()
    count = 0
    names = {}

    def walk(el):
        nonlocal count
        tag = el.tag.split("}")[-1]
        if tag in NOT_DRAWN:
            return
        if tag in SHAPES:
            style = el.get("style", "") + ";" + el.get("fill", "")
            if "fill:none" in style.replace(" ", "") or el.get("fill") == "none":
                el.set("style", "display:none")          # an outline only: not a piece
                return
            count += 1
            names[count] = el.get("id") or str(count)    # give the shape a colour that encodes its number
            code = "#%06x" % (count * 37)
            el.set("style", f"fill:{code};stroke:none;opacity:1;fill-opacity:1;filter:none")
            el.set("shape-rendering", "crispEdges")
        for child in el:
            walk(child)

    walk(root)
    ids = draw(ET.tostring(root)).astype(np.int64)
    code = (ids[..., 0] << 16) | (ids[..., 1] << 8) | ids[..., 2]
    lbl = np.where((code % 37 == 0) & (code // 37 <= count), code // 37, -1).astype(np.int32)
    lbl[code == 0xFFFFFF] = 0
    # a shape that reaches all four corners is the background, not a piece
    for i in np.unique(lbl):
        if i > 0 and all(lbl[y, x] == i for y in (0, -1) for x in (0, -1)):
            lbl[lbl == i] = 0
    # blended edge pixels and hairline gaps between shapes go to the nearest piece
    n, comp = cv2.connectedComponents((lbl == 0).astype(np.uint8))
    border = np.unique(np.concatenate([comp[0], comp[-1], comp[:, 0], comp[:, -1]]))
    outside = np.isin(comp, border[border > 0])
    loose = (lbl <= 0) & ~outside
    if loose.any():
        _, near = cv2.distanceTransformWithLabels(loose.astype(np.uint8), cv2.DIST_L2, 3,
                                                  labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros(near.max() + 1, np.int32)
        lut[near[~loose]] = lbl[~loose]
        lbl[loose] = lut[near[loose]]
    lbl[lbl < 0] = 0
    small = np.bincount(lbl.ravel()) < 12                # specks left by blending
    small[0] = False
    lbl[small[lbl]] = 0
    return rgb, lbl, names


def write_svg(path, lbl, colour, mm_per_px, names):
    """Save the pieces as an SVG, one closed path per piece, sized in millimetres."""
    h, w = lbl.shape
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w * mm_per_px:.2f}mm" height="{h * mm_per_px:.2f}mm" '
           f'viewBox="0 0 {w} {h}">']
    for i in sorted(colour):
        cs, _ = cv2.findContours((lbl == i).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        d = ""
        for c in cs:
            c = cv2.approxPolyDP(c, 0.6, True).reshape(-1, 2)
            if len(c) >= 3:
                d += "M" + " L".join(f"{x + 0.5:.1f} {y + 0.5:.1f}" for x, y in c) + "Z "
        fill = "#%02x%02x%02x" % tuple(int(v) for v in colour[i])
        out.append(f'<path id="{names[i]}" fill="{fill}" stroke="{fill}" stroke-width="0.8" fill-rule="evenodd" d="{d.strip()}"/>')
    open(path, "w").write("\n".join(out + ["</svg>"]))


class Cutter:
    """Flat end mill seen in cross-section: a strip of the cutter's width that
    comes straight down from one side until its end touches something."""

    def __init__(self, size, radius_px, n_angles):
        self.n, self.r = size, max(1, int(round(radius_px)))
        c = (size - 1) / 2
        self.mats = [cv2.getRotationMatrix2D((c, c), 360.0 * i / n_angles, 1.0) for i in range(n_angles)]
        self.rows = np.arange(size, dtype=np.float32)[:, None]
        self.ker = np.ones((1, 2 * self.r + 1), np.uint8)

    def direction(self, i):
        """Unit vector, in picture coordinates, that the cutter travels along."""
        return self.mats[i][:2, :2].T @ np.array([0.0, 1.0])

    def removed_from(self, keep, i):
        """Everything cut away when approaching from angle i without touching `keep`."""
        m = self.mats[i]
        rot = cv2.warpAffine(keep.astype(np.uint8), m, (self.n, self.n), flags=cv2.INTER_NEAREST)
        first = np.where(rot.any(0), rot.argmax(0), self.n).astype(np.float32)[None, :]
        reach = cv2.dilate(cv2.erode(first, self.ker), self.ker)      # end of the cutter, then what it sweeps
        cut = (self.rows < reach).astype(np.uint8)
        back = cv2.warpAffine(cut, m, (self.n, self.n), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                              borderValue=1)
        return back.astype(bool) & ~keep

    def removed(self, keep):
        out = np.zeros_like(keep)
        for i in range(len(self.mats)):
            out |= self.removed_from(keep, i)
        return out


def tidy(mask):
    """Drop one-pixel slivers that come from rotating the grid."""
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("-o", "--out", default="billet.mp4")
    ap.add_argument("--plan", help="write the build order as JSON")
    ap.add_argument("--trace", metavar="SVG", help="save the pieces as an SVG to edit and feed back in, then stop")
    ap.add_argument("--diameter-mm", type=float, default=150, help="finished width of the picture")
    ap.add_argument("--cutter-mm", type=float, default=3.0, help="end mill diameter")
    ap.add_argument("--blank-mm", type=float, default=4.0, help="waste left round each piece on its blank")
    ap.add_argument("--angles", type=int, default=72, help="rotary positions tried")
    ap.add_argument("--tolerance-mm2", type=float, default=1.0, help="uncut waste allowed per piece")
    ap.add_argument("--edge", type=float, default=0.02, help="colour step that counts as a piece boundary")
    ap.add_argument("--start", default="centre", help="'centre', 'edge', or a piece number")
    ap.add_argument("--no-split", action="store_true", help="never split a piece that breaks a rule")
    ap.add_argument("--one-at-a-time", action="store_true", help="glue a single piece per round")
    ap.add_argument("--sim", type=int, default=640, help="working resolution, px")
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()

    side = a.sim
    if a.image.lower().endswith(".svg"):
        rgb0, lbl0, names = svg_pieces(a.image, side)    # the shapes are the pieces
    else:
        src = P.load_image(a.image)
        rgb0 = cv2.resize(src, (side, round(side * src.shape[0] / src.shape[1])), interpolation=cv2.INTER_AREA)
        lbl0 = segment(rgb0, a.edge)                     # guess the pieces from colour steps
        names = {int(i): f"piece{i}" for i in np.unique(lbl0) if i}
    ys, xs = np.nonzero(lbl0)
    ppm = (xs.max() - xs.min() + 1) / a.diameter_mm
    mm2 = 1 / ppm ** 2
    n = int(math.ceil(math.hypot(*lbl0.shape) + 8 * a.blank_mm * ppm))        # room to rotate
    oy, ox = (n - lbl0.shape[0]) // 2, (n - lbl0.shape[1]) // 2
    lbl = np.zeros((n, n), np.int32)
    lbl[oy:oy + lbl0.shape[0], ox:ox + lbl0.shape[1]] = lbl0
    rgb = np.full((n, n, 3), 255, np.uint8)
    rgb[oy:oy + rgb0.shape[0], ox:ox + rgb0.shape[1]] = rgb0
    ids = [int(i) for i in np.unique(lbl) if i]
    mask = {i: lbl == i for i in ids}
    colour = {i: np.median(rgb[mask[i]], axis=0).astype(np.uint8) for i in ids}
    if a.trace:
        write_svg(a.trace, lbl[oy:oy + lbl0.shape[0], ox:ox + lbl0.shape[1]], colour, 1 / ppm, names)
        print(f"{len(ids)} pieces written to {a.trace}")
        return
    cen = {i: np.array([np.nonzero(mask[i])[1].mean(), np.nonzero(mask[i])[0].mean()]) for i in ids}
    k3 = np.ones((3, 3), np.uint8)
    grow = lambda m, px: cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * int(round(px)) + 1,) * 2)).astype(bool)
    touch = {i: set(int(j) for j in np.unique(lbl[grow(mask[i], 1)]) if j and j != i) for i in ids}
    blank = {i: grow(mask[i], a.blank_mm * ppm) for i in ids}
    cutter = Cutter(n, a.cutter_mm * ppm / 2, a.angles)
    flower = lbl > 0
    mid = np.array([np.nonzero(flower)[1].mean(), np.nonzero(flower)[0].mean()])
    if a.start == "centre":
        first = min(ids, key=lambda i: np.linalg.norm(cen[i] - mid))
    elif a.start == "edge":
        first = max(ids, key=lambda i: np.linalg.norm(cen[i] - mid))
    else:
        first = int(a.start)
    origin = cen[first]
    print(f"{len(ids)} pieces, {ppm:.2f} px/mm, cutter {a.cutter_mm} mm, start at piece {first}", flush=True)

    body = np.zeros((n, n), bool)         # material actually on the rotary axis
    made = np.zeros((n, n), np.int32)     # which piece's wood each bit of it is
    done, rounds, info = [], [], {}

    def assess_shape(shape, target, on):
        """Uncut waste if `shape` is added to the body `on`, and the best side to mill its mating face from."""
        want = target | shape
        waste = tidy(~cutter.removed(want) & ~want & ~on).sum() * mm2
        seat = on & grow(shape, a.blank_mm * ppm) & ~shape
        best = (0.0, 0)
        if seat.any():
            best = min((tidy(seat & ~cutter.removed_from(shape, k)).sum() * mm2, k) for k in range(a.angles))
        return waste, best[0], best[1]

    def assess(i, target):
        return assess_shape(mask[i], target, body)

    def one_part(shape):
        return cv2.connectedComponents(shape.astype(np.uint8))[0] == 2

    def find_split(i, target):
        """Look for a straight cut through piece i such that one part can go on now and the
        other straight after it. Of the cuts that work, the most even one is used."""
        ys, xs = np.nonzero(mask[i])
        least = max(25.0, 0.15 * len(xs) * mm2)
        best = None
        for ang in np.linspace(0, math.pi, 12, endpoint=False):
            proj = (xs - cen[i][0]) * math.cos(ang) + (ys - cen[i][1]) * math.sin(ang)
            for q in (35, 50, 65):
                side = np.zeros_like(body)
                side[ys, xs] = proj <= np.percentile(proj, q)
                for now, later in ((side, mask[i] & ~side), (mask[i] & ~side, side)):
                    small = min(now.sum(), later.sum()) * mm2
                    if small < least or not (one_part(now) and one_part(later)):
                        continue
                    if not (grow(now, 1) & target).any():
                        continue
                    waste, misfit, _ = assess_shape(now, target, body)
                    if waste + misfit > a.tolerance_mm2:
                        continue
                    w2, m2, _ = assess_shape(later, target | now, body | now)
                    if w2 + m2 <= a.tolerance_mm2 and (best is None or small > best[0]):
                        best = (small, now, later)
        return best

    def split(i, now, later):
        j = max(ids) + 1
        lbl[later] = j
        ids.append(j)
        colour[j] = colour[i]
        names[i], names[j] = names[i] + "a", names[i] + "b"
        for k in (i, j):
            mask[k] = lbl == k
            cen[k] = np.array([np.nonzero(mask[k])[1].mean(), np.nonzero(mask[k])[0].mean()])
            blank[k] = grow(mask[k], a.blank_mm * ppm)
        for k in {i, j} | touch[i]:
            touch[k] = set(int(t) for t in np.unique(lbl[grow(mask[k], 1)]) if t and t != k)
        return j

    splits = 0
    tried = set()                         # a piece is cut at most once, and only tried once

    def hollow(shape):
        """How far the shape is from having no notches: its convex hull's area minus its own, mm2.
        Pieces that keep this small are preferred, so the body stays compact and easy to cut."""
        pts = cv2.findNonZero(shape.astype(np.uint8))
        return round((cv2.contourArea(cv2.convexHull(pts)) - shape.sum()) * mm2 / 20)

    def hemmed(i, target):
        """Tenths of piece i's edge already touching the body. Pieces that are being closed
        in go on first, before a neighbour turns their place into a pocket."""
        edge = mask[i] & ~cv2.erode(mask[i].astype(np.uint8), k3).astype(bool)
        return int(10 * (edge & grow(target, 1)).sum() / max(1, edge.sum()))

    while len(done) < len(ids):
        target = np.isin(lbl, done)
        todo = [i for i in ids if i not in done]
        cands = [i for i in todo if touch[i] & set(done)] if done else [first]
        if not cands:                     # a piece not connected to the rest
            cands = [min(todo, key=lambda i: np.linalg.norm(cen[i] - origin))]
        scored = []
        for i in cands:
            waste, misfit, k = assess(i, target)
            scored.append((waste + misfit > a.tolerance_mm2, (-hemmed(i, target), hollow(target | mask[i])),
                           i, waste, misfit, k))
        scored.sort(key=lambda s: (s[0], s[1], np.linalg.norm(cen[s[2]] - origin)))
        if scored[0][0] and done and not a.no_split and splits < 24:
            # nothing can go on as it is: try cutting one of the candidates in two
            cut = None
            for s in sorted(scored, key=lambda s: s[3] + s[4]):
                if s[2] in tried:
                    continue
                tried.add(s[2])
                cut = find_split(s[2], target)
                if cut:
                    old = names[s[2]]
                    j = split(s[2], cut[1], cut[2])
                    tried.add(j)
                    splits += 1
                    print(f"          split {old} into {names[s[2]]} and {names[j]}", flush=True)
                    break
            if cut:
                continue
        chosen = []
        for bad, _, i, waste, misfit, k in scored:
            if chosen and (bad or a.one_at_a_time):
                break
            if any(j in touch[i] or (blank[i] & blank[j]).any() for j in chosen):
                continue
            chosen.append(i)
            info[i] = dict(waste=waste, misfit=misfit, angle=k, flagged=bool(bad))
        new = np.isin(lbl, chosen)
        # seat cut: clear anything left on the body where the new pieces go
        stale = body & new
        if stale.any():
            body &= ~(stale & cutter.removed(body & ~new))
        glued = body.copy()
        owner = np.zeros((n, n), np.int32)
        for i in chosen:
            add = blank[i] & ~glued
            owner[add] = i
            glued |= add
        target |= new
        # in the simulation the blank is as large as it needs to be: anything the cutter
        # cannot reach stays, and is counted as the nearest new piece's wood
        kept = ~cutter.removed(target) & (grow(target, 2 * a.cutter_mm * ppm))
        kept |= target
        fresh = kept & ~body
        if (fresh & (owner == 0)).any():
            _, near = cv2.distanceTransformWithLabels((~new).astype(np.uint8), cv2.DIST_L2, 3,
                                                      labelType=cv2.DIST_LABEL_PIXEL)
            lut = np.zeros(near.max() + 1, np.int32)
            lut[near[new]] = lbl[new]
            owner = np.where((owner == 0) & fresh, lut[near], owner)
        owner[new] = lbl[new]
        made[fresh] = owner[fresh]
        made[~kept] = 0
        rounds.append(dict(pieces=chosen, glued=glued, owner_glue=np.where(body, made, owner), state=made.copy()))
        body = kept
        done += chosen
        msg = ", ".join(names[i] + ("!" if info[i]["flagged"] else "") for i in chosen)
        print(f"round {len(rounds):2d}: piece{'s' if len(chosen) > 1 else ''} {msg}", flush=True)

    wrong = ((made != lbl) & (flower | (made > 0))).sum() / flower.sum()
    flagged = [i for i in done if info[i]["flagged"]]
    print(f"\n{len(ids)} pieces ({splits} from splitting) in {len(rounds)} glue rounds; {len(flagged)} pieces break a rule "
          f"({', '.join(names[i] for i in flagged) or 'none'}); {wrong:.1%} of the picture ends up as the wrong piece")

    # ---------------------------------------------------------------- pictures
    def paint(owner, glue=None):
        img = np.full((n, n, 3), 255, np.uint8)
        for i in ids:
            img[owner == i] = colour[i]
        edges = (cv2.dilate(owner.astype(np.float32), k3) != cv2.erode(owner.astype(np.float32), k3)) & (owner > 0)
        img[edges] = (img[edges] * 0.55).astype(np.uint8)
        if glue is not None:              # waste part of the blanks, drawn pale and hatched
            yy, xx = np.nonzero(glue)
            pale = (img[yy, xx].astype(int) + 255) // 2
            img[yy, xx] = np.where(((yy + xx) % 6 < 2)[:, None], pale * 0.8, pale).astype(np.uint8)
        return img

    crop = slice(max(0, oy - 20), min(n, oy + lbl0.shape[0] + 20)), slice(max(0, ox - 20), min(n, ox + lbl0.shape[1] + 20))
    ph, pw = crop[0].stop - crop[0].start, crop[1].stop - crop[1].start
    W, Hh = 2 * pw + 48, ph + 120
    W += W % 2
    Hh += Hh % 2
    f_big, f_small = P.font(28, True), P.font(20)

    def frame(right, title, sub, arrows=()):
        im = Image.new("RGB", (W, Hh), (24, 26, 30))
        im.paste(Image.fromarray(rgb[crop]), (16, 60))
        im.paste(Image.fromarray(right[crop]), (pw + 32, 60))
        d = ImageDraw.Draw(im)
        d.text((16, 16), "picture", font=f_big, fill=(240, 240, 240))
        d.text((pw + 32, 16), title, font=f_big, fill=(240, 240, 240))
        d.text((16, ph + 76), sub, font=f_small, fill=(190, 190, 190))
        for i in arrows:                  # the way each blank is brought on
            v = -cutter.direction(info[i]["angle"])
            tip = cen[i] - np.array([crop[1].start, crop[0].start]) + np.array([pw + 32, 60])
            tail = tip + v * 46
            d.line([tuple(tail), tuple(tip)], fill=(20, 20, 20), width=3)
            for s in (0.5, -0.5):
                w = np.array([v[0] * math.cos(s) - v[1] * math.sin(s), v[0] * math.sin(s) + v[1] * math.cos(s)])
                d.line([tuple(tip), tuple(tip + w * 12)], fill=(20, 20, 20), width=3)
        return np.asarray(im)

    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{Hh}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-crf", "20", a.out], stdin=subprocess.PIPE)
    hold = lambda f, sec: ff.stdin.write(f.tobytes() * max(1, int(sec * a.fps)))
    stills = []
    count = 0
    for r, rd in enumerate(rounds, 1):
        count += len(rd["pieces"])
        label = ", ".join(names[i] for i in rd["pieces"])
        waste = rd["glued"] & ~np.isin(lbl, done[:count])
        hold(frame(paint(rd["owner_glue"] * rd["glued"], waste), f"round {r} of {len(rounds)}: glue",
                   f"blank{'s' if len(rd['pieces']) > 1 else ''} for {label} glued on (hatched = waste)",
                   rd["pieces"]), 0.8)
        cut = paint(rd["state"])
        hold(frame(cut, f"round {r} of {len(rounds)}: cut", f"cut back to the outline   {count} of {len(ids)} pieces"), 0.7)
        stills.append(cut[crop])
    hold(frame(paint(made), "finished cross-section",
               f"{len(ids)} pieces, {len(rounds)} glue rounds, {len(flagged)} pieces break a rule, "
               f"{wrong:.1%} wrong"), 3)
    ff.stdin.close()
    ff.wait()

    cols = min(6, len(stills))
    rws = math.ceil(len(stills) / cols)
    t = 300
    sheet = Image.new("RGB", (cols * (t + 8) + 8, rws * (t + 36) + 8), (24, 26, 30))
    d = ImageDraw.Draw(sheet)
    for k, s in enumerate(stills):
        x, y = 8 + (k % cols) * (t + 8), 8 + (k // cols) * (t + 36)
        sheet.paste(Image.fromarray(s).resize((t, round(t * s.shape[0] / s.shape[1])), Image.LANCZOS), (x, y + 28))
        d.text((x, y), f"round {k + 1}", font=f_small, fill=(230, 230, 230))
    sheet.save(a.out.rsplit(".", 1)[0] + "_rounds.png")

    common = names[ids[0]]
    for i in ids:
        while not names[i].startswith(common):
            common = common[:-1]
    write_svg(a.out.rsplit(".", 1)[0] + "_pieces.svg", lbl[oy:oy + lbl0.shape[0], ox:ox + lbl0.shape[1]],
              colour, 1 / ppm, names)
    num = np.asarray(Image.fromarray(paint(lbl)[crop]))
    im = Image.fromarray(num)
    d = ImageDraw.Draw(im)
    for i in ids:
        p = cen[i] - np.array([crop[1].start, crop[0].start])
        d.text(tuple(p - 8), names[i][len(common):], font=f_small, fill=(120, 0, 0) if info[i]["flagged"] else (0, 0, 0))
    im.save(a.out.rsplit(".", 1)[0] + "_pieces.png")

    if a.plan:
        json.dump(dict(diameter_mm=a.diameter_mm, cutter_mm=a.cutter_mm, rounds=[
            [dict(piece=names[i], colour="#%02x%02x%02x" % tuple(colour[i]), area_mm2=round(float(mask[i].sum() * mm2), 1),
                  bring_on_from_deg=round(360.0 * info[i]["angle"] / a.angles, 1),
                  uncut_waste_mm2=round(float(info[i]["waste"]), 2), seat_misfit_mm2=round(float(info[i]["misfit"]), 2),
                  breaks_a_rule=info[i]["flagged"]) for i in rd["pieces"]] for rd in rounds]), open(a.plan, "w"), indent=1)


if __name__ == "__main__":
    main()
