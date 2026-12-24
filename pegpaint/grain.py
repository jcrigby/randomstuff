#!/usr/bin/env python3
"""Add a grain-direction overlay to a petal SVG.

Each petal is cut from wood with one straight grain direction, pointing away
from the flower's heart through the middle of the petal. This draws that grain
as fine hatch lines clipped to each petal (group id="grain"), and reports how
far the straight grain strays from truly radial at the petal's extremes. Petals
that stray more than --limit degrees are hatched in a contrasting colour: those
are the long curved ones where straight grain fights the shape and the tips
become short-grain and fragile.

Works on a plain petal SVG or on one already shaded by shade.py.
"""
import argparse
import io
import math
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from shade import SVG, SHAPES, points


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("svg")
    ap.add_argument("-o", "--out", default="grain.svg")
    ap.add_argument("--centre", help="x,y of the flower's heart in SVG units (default: middle of the smallest petal)")
    ap.add_argument("--spacing", type=float, default=0.9, help="gap between hatch lines, percent of picture width")
    ap.add_argument("--limit", type=float, default=30, help="degrees off radial that count as fighting the shape")
    a = ap.parse_args()

    ET.register_namespace("", SVG)
    tree = ET.parse(a.svg)
    root = tree.getroot()
    petals = [el for el in root.iter() if el.tag.split("}")[-1] in SHAPES
              and (el.get("fill") or "").startswith("#") and len(points(el)) >= 3]
    allpts = np.vstack([points(el) for el in petals])
    width = np.ptp(allpts[:, 0])
    gap = a.spacing / 100 * width
    if a.centre:
        centre = np.array([float(v) for v in a.centre.split(",")])
    else:
        centre = points(min(petals, key=lambda el: np.ptp(points(el), axis=0).prod())).mean(0)

    defs = ET.SubElement(root, f"{{{SVG}}}defs")
    layer = ET.SubElement(root, f"{{{SVG}}}g", {"id": "grain", "fill": "none", "stroke-width": f"{width / 900:.2f}"})
    rows = []
    for n, el in enumerate(petals, 1):
        pts = points(el)
        mid = pts.mean(0)
        out = mid - centre
        lo, hi = pts.min(0), pts.max(0)
        holds_heart = bool(np.all(centre > lo) and np.all(centre < hi) and np.linalg.norm(out) < 0.35 * np.ptp(pts, axis=0).max())
        if holds_heart:
            out, stray = np.array([0.0, 1.0]), 0.0
        else:
            out = out / np.linalg.norm(out)
            ang = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0]) - math.atan2(out[1], out[0])
            stray = float(np.degrees(np.abs((ang + math.pi) % (2 * math.pi) - math.pi)).max())
        clip = ET.SubElement(defs, f"{{{SVG}}}clipPath", {"id": f"grainclip{n}"})
        shape = ET.SubElement(clip, el.tag)
        for key in ("d", "points", "transform"):
            if el.get(key):
                shape.set(key, el.get(key))
        fights = stray > a.limit
        g = ET.SubElement(layer, f"{{{SVG}}}g", {"clip-path": f"url(#grainclip{n})",
                                                  "stroke": "#1b3a8a" if fights else "#5a2a1a",
                                                  "stroke-opacity": "0.7" if fights else "0.42"})
        side = np.array([-out[1], out[0]])
        reach = np.linalg.norm(hi - lo)
        d = ""
        for k in range(-int(reach / gap) - 1, int(reach / gap) + 2):
            p = mid + side * k * gap
            p1, p2 = p - out * reach, p + out * reach
            d += f"M{p1[0]:.1f} {p1[1]:.1f}L{p2[0]:.1f} {p2[1]:.1f}"
        ET.SubElement(g, f"{{{SVG}}}path", {"d": d})
        rows.append((stray, el.get("id") or f"shape{n}", math.degrees(math.atan2(out[1], out[0])) % 360, fights))
    tree.write(a.out, xml_declaration=True, encoding="UTF-8")

    import cairosvg
    draw = lambda p: Image.open(io.BytesIO(cairosvg.svg2png(url=p, output_width=1000, background_color="white"))).convert("RGB")
    draw(a.out).save(a.out.rsplit(".", 1)[0] + ".png")
    print(f"{len(petals)} petals, heart at ({centre[0]:.0f}, {centre[1]:.0f}); wrote {a.out}")
    print(f"{sum(r[3] for r in rows)} petals stray more than {a.limit:.0f} degrees from radial at their extremes:")
    for stray, name, ang, fights in sorted(rows, reverse=True):
        print(f"  {name:12s} grain at {ang:5.0f} deg   strays up to {stray:3.0f} deg" + ("   <-- fights the shape" if fights else ""))


if __name__ == "__main__":
    main()
