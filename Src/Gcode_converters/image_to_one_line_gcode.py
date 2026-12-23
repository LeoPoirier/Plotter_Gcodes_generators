#!/usr/bin/env python3
"""
image_to_one_line_gcode.py - draws a photo with a single line, without lifting the pen

Three styles:
  - Wandering line: scatters points, denser where the photo is dark, then finds
    a short way through all of them (the "travelling salesman" problem).
  - Spiral: one spiral from the middle to the edge, that shakes where it's dark.
  - Maze: fills the dark parts with a maze. One line for each separate dark part.

Usage:
    python image_to_one_line_gcode.py input.jpg output.gcode [options]
    python image_to_one_line_gcode.py --get-params
"""

import argparse
import json
import math
import os
import random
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
        "that wanders through the picture and gets denser in the dark parts, a spiral "
        "that shakes where it's dark, or a maze that fills the dark parts. "
        "Works best with strong contrasts."
    ),
    "author": "Plotter",
    "version": "1.0",
    "parameters": [
        number("width_mm", "Output Width", 150.0, 20.0, 1000.0, 1.0, "mm",
               "Width of the drawing. The height follows from the photo"),
        number("points", "Points", 6000, 500, 20000, 100, "",
               "Points the line goes through. More gives more detail and a longer plot. "
               "Only for the wandering line", "int"),
        switch("spiral", "Spiral", False,
               "Draw a shaking spiral instead of a wandering line. Crops to a circle"),
        number("spiral_spacing", "Spiral Spacing", 2.0, 0.5, 10.0, 0.1, "mm",
               "Distance between the turns of the spiral"),
        switch("maze", "Maze", False,
               "Fill the dark parts with a maze instead. If the photo has several separate "
               "dark parts, the pen is lifted between them"),
        number("maze_cell", "Maze Corridor", 3.0, 0.5, 20.0, 0.1, "mm",
               "Width of the corridors. Smaller shows more detail and takes longer"),
        number("maze_darkness", "Maze Darkness", 0.35, 0.05, 0.95, 0.05, "",
               "How dark a part must be to be filled. Lower fills more of the photo"),
        number("maze_pattern", "Maze Pattern", 1, 1, 4, 1, "",
               "1 = long winding corridors, 2 = many short branches, 3 = diagonal, "
               "4 = horizontal", "int"),
        number("maze_number", "Maze Number", 1, 1, 9999, 1, "",
               "Another number gives another maze", "int"),
        switch("maze_walls", "Maze Walls", False,
               "Draw the walls, like a maze to solve, instead of one line. Lifts the pen often"),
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
# MAZE
# ===================================================================

def dark_parts(dark):
    """The separate dark parts of the grid, as lists of (row, column)."""
    left = set(zip(*(i.tolist() for i in np.nonzero(dark))))
    parts = []
    for first in sorted(left):
        if first not in left:
            continue
        left.discard(first)
        part = [first]
        for r, c in part:               # grows while we walk through it
            for cell in ((r, c + 1), (r + 1, c), (r, c - 1), (r - 1, c)):
                if cell in left:
                    left.discard(cell)
                    part.append(cell)
        parts.append(part)
    return parts


def open_corridors(part, pattern, rng):
    """
    Turn one dark part into a maze: the pairs of cells without a wall between
    them. There is exactly one way from any cell to any other.
    """
    cells = set(part)

    def beside(cell):
        r, c = cell
        return [n for n in ((r, c + 1), (r + 1, c), (r, c - 1), (r - 1, c)) if n in cells]

    opened = set()
    if pattern in (1, 2):               # walk on from the last cell, or from any cell
        first = rng.choice(part)
        seen, active = {first}, [first]
        while active:
            i = -1 if pattern == 1 else rng.randrange(len(active))
            new = [n for n in beside(active[i]) if n not in seen]
            if new:
                cell = rng.choice(new)
                opened.add(frozenset((active[i], cell)))
                seen.add(cell)
                active.append(cell)
            else:
                active[i] = active[-1]
                active.pop()
        return opened

    group = {cell: cell for cell in cells}

    def find(cell):
        while group[cell] != cell:
            group[cell] = group[group[cell]]
            cell = group[cell]
        return cell

    def connect(a, b):
        if find(a) != find(b):
            group[find(a)] = find(b)
            opened.add(frozenset((a, b)))

    run = []
    for r, c in sorted(cells):
        up, right = (r - 1, c), (r, c + 1)
        if pattern == 3:                # every cell opens up or to the left
            ways = [n for n in (up, (r, c - 1)) if n in cells]
            if ways:
                connect((r, c), rng.choice(ways))
        else:                           # rows, with one way up from every stretch
            run.append((r, c))
            ups = [(y, x) for y, x in run if (y - 1, x) in cells]
            if right in cells and not (ups and rng.random() < 0.3):
                connect((r, c), right)
            else:
                if ups:
                    y, x = rng.choice(ups)
                    connect((y, x), (y - 1, x))
                run = []
    # In a part with an odd shape those two leave pieces apart: connect them.
    rest = [(cell, n) for cell in sorted(cells) for n in beside(cell)]
    rng.shuffle(rest)
    for a, b in rest:
        connect(a, b)
    return opened


def around_corridors(part, opened):
    """
    One closed line that goes around all corridors, along both sides of each,
    so it never crosses itself or draws anything twice. Points are (x, y) in cells.
    """
    links = {}

    def link(a, b):
        links.setdefault(a, []).append(b)
        links.setdefault(b, []).append(a)

    # Every cell has four corners: (2 * row + 0 or 1, 2 * column + 0 or 1)
    for r, c in part:
        y, x = 2 * r, 2 * c
        if frozenset(((r, c), (r, c + 1))) in opened:
            link((y, x + 1), (y, x + 2))
            link((y + 1, x + 1), (y + 1, x + 2))
        else:
            link((y, x + 1), (y + 1, x + 1))
        if frozenset(((r, c), (r + 1, c))) in opened:
            link((y + 1, x), (y + 2, x))
            link((y + 1, x + 1), (y + 2, x + 1))
        else:
            link((y + 1, x), (y + 1, x + 1))
        if frozenset(((r, c), (r, c - 1))) not in opened:
            link((y, x), (y + 1, x))
        if frozenset(((r, c), (r - 1, c))) not in opened:
            link((y, x), (y, x + 1))
    first = (2 * part[0][0], 2 * part[0][1])
    line, before, here = [first], None, first
    while True:
        a, b = links[here]
        before, here = here, (b if a == before else a)
        line.append(here)
        if here == first:
            break
    return np.array([(x / 2 + 0.25, y / 2 + 0.25) for y, x in line])


def maze_walls(part, opened):
    """The walls between and around the corridors, as straight lines in cells."""
    down, across = {}, {}               # x -> rows, y -> columns
    for r, c in part:
        for other, lines, at, place in (((r, c - 1), down, c, r), ((r, c + 1), down, c + 1, r),
                                        ((r - 1, c), across, r, c), ((r + 1, c), across, r + 1, c)):
            if frozenset(((r, c), other)) not in opened:
                lines.setdefault(at, set()).add(place)
    walls = []
    for lines, upright in ((down, True), (across, False)):
        for at, places in sorted(lines.items()):
            for start in sorted(p for p in places if p - 1 not in places):
                end = start
                while end in places:
                    end += 1
                ends = ((at, start), (at, end)) if upright else ((start, at), (end, at))
                walls.append(np.array(ends, dtype=float))
    return walls


def maze_lines(darkness, size_mm, cell, how_dark, pattern, number, walls):
    """The lines in mm, x to the right and y down."""
    import cv2
    from svg_to_plotter_gcode import join_touching_paths, optimize_travel_order
    cols, rows = (max(1, round(s / cell)) for s in size_mm)
    if cols * rows > 400_000:
        sys.exit("ERROR: Too many corridors. Raise Maze Corridor")
    dark = cv2.resize(darkness, (cols, rows), interpolation=cv2.INTER_AREA) > how_dark
    parts = dark_parts(dark)
    parts = [p for p in parts if len(p) >= 4] or parts      # leave out specks
    rng = random.Random(number)
    lines = []
    for part in parts:
        opened = open_corridors(part, pattern, rng)
        if walls:
            lines += maze_walls(part, opened)
        else:
            lines.append(around_corridors(part, opened))
    scale = np.array([size_mm[0] / cols, size_mm[1] / rows])
    print(f"Maze of {sum(map(len, parts))} cells in {len(parts)} part(s)")
    lines = [line * scale for line in lines]
    return optimize_travel_order(join_touching_paths(lines) if walls else lines,
                                 start=(0.0, size_mm[1]))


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

    if args.maze:
        style = "maze"
        lines = maze_lines(darkness, size, args.maze_cell, args.maze_darkness,
                           args.maze_pattern, args.maze_number, args.maze_walls)
    elif args.spiral:
        style = "spiral"
        lines = [spiral_line(darkness, size, args.spiral_spacing)]
    else:
        style = "wandering line"
        if darkness.sum() < 1:
            sys.exit("ERROR: Nothing to draw: the photo is empty")
        line = wandering_line(darkness, args.points)
        lines = [] if line is None else [line * args.width_mm / w]
    lines = [simplify_path(line, 0.03) for line in lines if len(line) > 1]
    if not lines:
        sys.exit("ERROR: Nothing to draw")
    lines = [np.round(np.stack([line[:, 0] + args.origin_x,
                                size[1] - line[:, 1] + args.origin_y], axis=1), 3)
             for line in lines]
    length = sum(np.hypot(*np.diff(line, axis=0).T).sum() for line in lines)
    moves = sum(len(line) - 1 for line in lines)

    out = [
        "; ==========================================",
        "; Photo in one line",
        f"; Input: {os.path.basename(args.input)}",
        f"; Size: {size[0]:.1f} x {size[1]:.1f} mm",
        f"; Style: {style}, {length / 1000:.1f} m of ink",
        "; ==========================================",
        "", "G21          ; Millimetres", "G90          ; Absolute positioning",
        "G28          ; Home", "",
        f"G1 Z{args.pen_up_z} F{args.z_speed}   ; Pen up",
    ]
    for line in lines:
        out += [
            f"G0 X{line[0][0]:.3f} Y{line[0][1]:.3f} F{args.travel_speed}",
            f"G1 Z{args.pen_down_z} F{args.z_speed}   ; Pen down",
            *(f"G1 X{x:.3f} Y{y:.3f} F{args.draw_speed}" for x, y in line[1:]),
            f"G1 Z{args.pen_up_z} F{args.z_speed}   ; Pen up",
        ]
    out += [
        "", f"G0 X0 Y0 F{args.travel_speed}   ; Return to origin",
        "M18              ; Disable motors",
    ]
    with open(args.output, "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"Output size: {size[0]:.1f} x {size[1]:.1f} mm")
    lifts = f"{len(lines)} lines" if len(lines) > 1 else "one line, no pen lifts"
    print(f"{length / 1000:.1f} m in {moves} moves, {lifts}")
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
