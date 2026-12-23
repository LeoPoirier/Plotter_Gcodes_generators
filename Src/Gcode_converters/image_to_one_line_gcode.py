#!/usr/bin/env python3
"""
image_to_one_line_gcode.py - draws a photo with a single line, never lifting the pen

Two styles:
  - Wandering line: scatters points, denser where the photo is dark, then finds
    a short way through all of them (the "travelling salesman" problem).
  - Spiral: one spiral from the middle to the edge, that shakes where it's dark.

Usage:
    python image_to_one_line_gcode.py input.jpg output.gcode [options]
    python image_to_one_line_gcode.py --get-params
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np


def number(name, label, default, low, high, step, unit, description, kind="float"):
    return {"name": name, "flag": "--" + name.replace("_", "-"), "type": kind,
            "default": default, "min": low, "max": high, "step": step, "unit": unit,
            "label": label, "description": description}


def switch(name, label, default, description):
    return {"name": name, "flag": "--" + name.replace("_", "-"), "type": "bool",
            "default": default, "label": label, "description": description}


CONVERTER_INFO = {
    "name": "Photo in One Line",
    "description": (
        "Draws a photo with a single line, without ever lifting the pen: either a line "
        "that wanders through the picture and gets denser in the dark parts, or a "
        "spiral that shakes where it's dark. Works best with strong contrasts."
    ),
    "author": "Plotter",
    "version": "1.0",
    "parameters": [
        number("width_mm", "Output Width", 150.0, 20.0, 1000.0, 1.0, "mm",
               "Width of the drawing. The height follows from the photo"),
        number("points", "Points", 6000, 500, 20000, 100, "",
               "Points the line goes through. More gives more detail and a longer plot. "
               "Not used by the spiral", "int"),
        switch("spiral", "Spiral", False,
               "Draw a shaking spiral instead of a wandering line. Crops to a circle"),
        number("spiral_spacing", "Spiral Spacing", 2.0, 0.5, 10.0, 0.1, "mm",
               "Distance between the turns of the spiral"),
        number("contrast", "Contrast", 1.5, 0.3, 4.0, 0.1, "",
               "Higher leaves the light parts emptier"),
        switch("invert", "Invert", False, "Draw the light parts, for a white pen on black paper"),
        number("draw_speed", "Drawing Speed", 3000, 100, 10000, 100, "mm/min",
               "Feed rate when drawing", "int"),
        number("travel_speed", "Travel Speed", 5000, 100, 15000, 100, "mm/min",
               "Feed rate on the way to the start and back", "int"),
        number("z_speed", "Z Speed", 3000, 100, 10000, 100, "mm/min",
               "Feed rate for the pen up/down movements", "int"),
        number("pen_down_z", "Pen Down Z", -1.0, -50.0, 50.0, 0.5, "mm",
               "Z position when the pen is down (drawing)"),
        number("pen_up_z", "Pen Up Z", 3.0, -50.0, 50.0, 0.5, "mm",
               "Z position when the pen is up"),
        number("origin_x", "Origin X Offset", 0.0, 0.0, 500.0, 1.0, "mm",
               "Move the drawing to the right"),
        number("origin_y", "Origin Y Offset", 0.0, 0.0, 500.0, 1.0, "mm",
               "Move the drawing up"),
    ],
}


def load_darkness(path, longest, contrast, invert):
    """The photo as an array from 0 (leave empty) to 1 (as dark as possible)."""
    from PIL import Image, ImageOps
    image = ImageOps.exif_transpose(Image.open(path))
    if image.mode.startswith("I"):      # 16-bit grey: Pillow would cut it at 255
        image = Image.fromarray((np.asarray(image).clip(0, 65535) / 257).astype(np.uint8))
    image = image.convert("RGBA")
    image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image).convert("L")
    k = longest / max(image.size)
    image = image.resize([max(2, round(s * k)) for s in image.size], Image.LANCZOS)
    grey = np.asarray(image, dtype=float)
    # Stretch the greys, so that a pale photo works too.
    low, high = np.percentile(grey, (1, 99))
    if high - low > 8:
        grey = np.clip((grey - low) / (high - low), 0, 1)
    else:
        grey = grey / 255
    return (grey if invert else 1 - grey) ** contrast


# ===================================================================
# WANDERING LINE
# ===================================================================

def scatter(darkness, count, rounds=25):
    """
    Spread points over the picture: evenly, but closer together in the dark.
    (Weighted Voronoi stippling: every point moves to the middle of the ink that
    is nearer to it than to any other point.)
    """
    import cv2
    rng = np.random.default_rng(1)      # the same photo always gives the same drawing
    h, w = darkness.shape
    ink = darkness.ravel()
    start = rng.choice(len(ink), size=count, replace=False, p=ink / ink.sum())
    points = np.stack([start % w, start // w], axis=1).astype(float)
    xs, ys = np.tile(np.arange(w), h), np.repeat(np.arange(h), w)
    for _ in range(rounds):
        empty = np.ones((h, w), np.uint8)
        col, row = np.round(points).astype(int).T
        empty[np.clip(row, 0, h - 1), np.clip(col, 0, w - 1)] = 0
        _, nearest = cv2.distanceTransformWithLabels(
            empty, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        nearest = nearest.ravel()
        n = nearest.max() + 1
        total = np.bincount(nearest, ink, n)
        has_ink = total > 1e-9
        points = np.stack([np.bincount(nearest, ink * xs, n)[has_ink] / total[has_ink],
                           np.bincount(nearest, ink * ys, n)[has_ink] / total[has_ink]], axis=1)
    return points


def near_neighbours(points, k):
    """The k nearest other points of every point, nearest first."""
    n = len(points)
    k = min(k, n - 1)
    out = np.empty((n, k), dtype=int)
    for i in range(0, n, 500):
        away = ((points[i:i + 500, None] - points[None]) ** 2).sum(axis=2)
        away[np.arange(len(away)), np.arange(i, i + len(away))] = np.inf
        part = np.argpartition(away, k - 1, axis=1)[:, :k]
        order = np.argsort(np.take_along_axis(away, part, axis=1), axis=1)
        out[i:i + 500] = np.take_along_axis(part, order, axis=1)
    return out


def short_way(points, seconds):
    """A short way through all the points: first any way, then undo its crossings (2-opt)."""
    n = len(points)
    # Start: nearest point not visited yet.
    left = np.ones(n, dtype=bool)
    i = int(np.argmin(points.sum(axis=1)))
    tour = [i]
    left[i] = False
    for _ in range(n - 1):
        away = ((points - points[i]) ** 2).sum(axis=1)
        away[~left] = np.inf
        i = int(np.argmin(away))
        left[i] = False
        tour.append(i)

    neighbours = near_neighbours(points, 8).tolist()
    x, y = points[:, 0].tolist(), points[:, 1].tolist()
    at = [0] * n
    for i, p in enumerate(tour):
        at[p] = i

    def far(a, b):
        return math.hypot(x[a] - x[b], y[a] - y[b])

    def turn_around(i, j):
        tour[i:j + 1] = tour[i:j + 1][::-1]
        for m in range(i, j + 1):
            at[tour[m]] = m

    deadline = time.monotonic() + seconds
    better = True
    while better and time.monotonic() < deadline:
        better = False
        for a in range(n):
            if a % 200 == 0 and time.monotonic() > deadline:
                break
            i = at[a]
            if i + 1 < n:       # replace a-b and c-d by a-c and b-d
                b = tour[i + 1]
                ab = far(a, b)
                for c in neighbours[a]:
                    ac = far(a, c)
                    if ac >= ab:
                        break
                    j = at[c]
                    if j + 1 >= n:
                        continue
                    d = tour[j + 1]
                    if ac + far(b, d) < ab + far(c, d) - 1e-9:
                        turn_around(min(i, j) + 1, max(i, j))
                        better = True
                        break
            i = at[a]
            if i > 0:           # the same with the lines before a and c
                b = tour[i - 1]
                ab = far(a, b)
                for c in neighbours[a]:
                    ac = far(a, c)
                    if ac >= ab:
                        break
                    j = at[c]
                    if j == 0:
                        continue
                    d = tour[j - 1]
                    if ac + far(b, d) < ab + far(c, d) - 1e-9:
                        turn_around(min(i, j), max(i, j) - 1)
                        better = True
                        break
    return tour


def wandering_line(darkness, count, seconds=60):
    """The line in pixels, x to the right and y down."""
    count = min(count, int((darkness > 0.01).sum() // 4))
    if count < 3:
        return None
    points = scatter(darkness, count)
    print(f"Placed {len(points)} points, looking for a short way through them...")
    return points[short_way(points, seconds)]


# ===================================================================
# SPIRAL
# ===================================================================

def spiral_line(darkness, size_mm, spacing):
    """The line in mm, from the middle outwards, y down."""
    h, w = darkness.shape
    k = w / size_mm[0]
    middle = np.array(size_mm) / 2
    radius = min(size_mm) / 2 - spacing / 2
    wave = spacing * 0.45                   # one shake per this many mm: two moves
    turns = radius / spacing
    # Points at equal distances along the spiral r = spacing * angle / 2 pi
    steps = np.arange(int(math.pi * turns ** 2 * spacing / (wave / 2)))
    r = np.sqrt(steps * (wave / 2) * spacing / math.pi)
    angle = 2 * math.pi * r / spacing
    direction = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    centre = middle + r[:, None] * direction
    col = np.clip((centre[:, 0] * k).astype(int), 0, w - 1)
    row = np.clip((centre[:, 1] * k).astype(int), 0, h - 1)
    shake = darkness[row, col] * spacing * 0.48 * np.where(steps % 2, 1, -1)
    return centre + shake[:, None] * direction


# ===================================================================
# OUTPUT
# ===================================================================

def convert(args):
    from svg_to_plotter_gcode import simplify_path

    if not os.path.isfile(args.input):
        sys.exit(f"ERROR: Input file not found: {args.input}")
    print(f"Loading: {args.input}")
    try:
        darkness = load_darkness(args.input, 1000, args.contrast, args.invert)
    except Exception as e:
        sys.exit(f"ERROR: Could not read this photo: {e}")
    h, w = darkness.shape
    size = (args.width_mm, args.width_mm * h / w)

    if args.spiral:
        line = spiral_line(darkness, size, args.spiral_spacing)
    else:
        if darkness.sum() < 1:
            sys.exit("ERROR: Nothing to draw: the photo is empty")
        line = wandering_line(darkness, args.points)
        if line is not None:
            line = line * args.width_mm / w
    if line is None or len(line) < 2:
        sys.exit("ERROR: Nothing to draw")

    line = simplify_path(line, 0.03)
    line = np.stack([line[:, 0] + args.origin_x, size[1] - line[:, 1] + args.origin_y], axis=1)
    line = np.round(line, 3)
    length = np.hypot(*np.diff(line, axis=0).T).sum()

    out = [
        "; ==========================================",
        "; Photo in one line",
        f"; Input: {os.path.basename(args.input)}",
        f"; Size: {size[0]:.1f} x {size[1]:.1f} mm",
        f"; Style: {'spiral' if args.spiral else 'wandering line'}, {length / 1000:.1f} m of ink",
        "; ==========================================",
        "", "G21          ; Millimetres", "G90          ; Absolute positioning",
        "G28          ; Home", "",
        f"G1 Z{args.pen_up_z} F{args.z_speed}   ; Pen up",
        f"G0 X{line[0][0]:.3f} Y{line[0][1]:.3f} F{args.travel_speed}",
        f"G1 Z{args.pen_down_z} F{args.z_speed}   ; Pen down",
        *(f"G1 X{x:.3f} Y{y:.3f} F{args.draw_speed}" for x, y in line[1:]),
        f"G1 Z{args.pen_up_z} F{args.z_speed}   ; Pen up", "",
        f"G0 X0 Y0 F{args.travel_speed}   ; Return to origin",
        "M18              ; Disable motors",
    ]
    with open(args.output, "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"Output size: {size[0]:.1f} x {size[1]:.1f} mm")
    print(f"One line of {length / 1000:.1f} m, {len(line) - 1} moves, no pen lifts")
    print(f"G-code written to: {args.output}")


def yes_or_no(text):
    if text.lower() in ("true", "1", "yes", "on"):
        return True
    if text.lower() in ("false", "0", "no", "off"):
        return False
    raise argparse.ArgumentTypeError("use true or false")


def main():
    if "--get-params" in sys.argv:
        print(json.dumps(CONVERTER_INFO, indent=2))
        return
    parser = argparse.ArgumentParser(description=CONVERTER_INFO["description"])
    parser.add_argument("input", help="Input photo")
    parser.add_argument("output", nargs="?", default="output.gcode", help="Output G-code")
    kinds = {"int": int, "float": float, "bool": yes_or_no}
    for p in CONVERTER_INFO["parameters"]:
        parser.add_argument(p["flag"], type=kinds[p["type"]], default=p["default"],
                            help=p["description"].replace("%", "%%"))
    convert(parser.parse_args())


if __name__ == "__main__":
    main()
