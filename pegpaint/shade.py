#!/usr/bin/env python3
"""Add a shading overlay to a petal SVG.

Each filled shape gets a darker copy of itself on top, faded with a gradient that
is strongest on the side facing the centre of the flower and gone part-way across,
as if the petal were coming out from under the one inside it. The original shapes
are untouched; the overlay is a separate group (id="shading") that can be deleted
or hidden. Also writes a PNG preview: original next to shaded.
"""
import argparse
import io
import re
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

SVG = "http://www.w3.org/2000/svg"
SHAPES = {"path", "polygon"}


def points(el):
    nums = [float(v) for v in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", el.get("d") or el.get("points") or "")]
    return np.array(nums[:len(nums) // 2 * 2]).reshape(-1, 2)


def darker(hex_colour, amount):
    r, g, b = (int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
    # darken and push slightly towards red-brown, the way a shadow on a warm petal reads
    return "#%02x%02x%02x" % (int(r * (1 - amount)), int(g * (1 - amount * 1.15)), int(b * (1 - amount * 1.2)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("svg")
    ap.add_argument("-o", "--out", default="shaded.svg")
    ap.add_argument("--centre", help="x,y of the flower's heart in SVG units (default: middle of the smallest petal)")
    ap.add_argument("--strength", type=float, default=0.6, help="opacity of the shade at its darkest, 0-1")
    ap.add_argument("--reach", type=float, default=0.55, help="how far across each petal the shade fades out, 0-1")
    ap.add_argument("--dark", type=float, default=0.45, help="how much darker than the petal the shade colour is, 0-1")
    a = ap.parse_args()

    ET.register_namespace("", SVG)
    tree = ET.parse(a.svg)
    root = tree.getroot()
    petals = [el for el in root.iter() if el.tag.split("}")[-1] in SHAPES
              and (el.get("fill") or "").startswith("#") and len(points(el)) >= 3]
    if a.centre:
        centre = np.array([float(v) for v in a.centre.split(",")])
    else:
        centre = points(min(petals, key=lambda el: np.ptp(points(el), axis=0).prod())).mean(0)

    defs = ET.SubElement(root, f"{{{SVG}}}defs")
    layer = ET.SubElement(root, f"{{{SVG}}}g", {"id": "shading", "stroke": "none"})
    for n, el in enumerate(petals, 1):
        pts = points(el)
        out = pts.mean(0) - centre
        if np.linalg.norm(out) < 1e-6:           # the heart itself: shade from its top edge
            out = np.array([0.0, 1.0])
        out /= np.linalg.norm(out)
        along = (pts - centre) @ out             # how far each point is from the centre, along the petal
        start, end = along.min(), along.min() + a.reach * (along.max() - along.min())
        p1, p2 = centre + out * start, centre + out * end
        shade = darker(el.get("fill"), a.dark)
        grad = ET.SubElement(defs, f"{{{SVG}}}linearGradient", {
            "id": f"shade{n}", "gradientUnits": "userSpaceOnUse",
            "x1": f"{p1[0]:.1f}", "y1": f"{p1[1]:.1f}", "x2": f"{p2[0]:.1f}", "y2": f"{p2[1]:.1f}"})
        for off, op in ((0, a.strength), (0.45, a.strength * 0.45), (1, 0)):
            ET.SubElement(grad, f"{{{SVG}}}stop", {"offset": str(off), "stop-color": shade, "stop-opacity": f"{op:.2f}"})
        copy = ET.SubElement(layer, el.tag, {"fill": f"url(#shade{n})"})
        for key in ("d", "points", "fill-rule", "transform"):
            if el.get(key):
                copy.set(key, el.get(key))
    tree.write(a.out, xml_declaration=True, encoding="UTF-8")

    import cairosvg
    draw = lambda p: Image.open(io.BytesIO(cairosvg.svg2png(url=p, output_width=900, background_color="white"))).convert("RGB")
    before, after = draw(a.svg), draw(a.out)
    sheet = Image.new("RGB", (before.width * 2 + 16, before.height), "white")
    sheet.paste(before, (0, 0))
    sheet.paste(after, (before.width + 16, 0))
    sheet.save(a.out.rsplit(".", 1)[0] + "_preview.png")
    print(f"{len(petals)} shapes shaded towards ({centre[0]:.0f}, {centre[1]:.0f}); wrote {a.out}")


if __name__ == "__main__":
    main()
