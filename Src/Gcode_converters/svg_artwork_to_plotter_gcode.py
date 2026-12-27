#!/usr/bin/env python3
"""
svg_artwork_to_plotter_gcode.py - plots an SVG the way a browser shows it

The SVG is read by CairoSVG, which knows text, symbols, nested drawings,
clipping, dashes and styles. Instead of painting pixels, its drawing orders are
recorded here as pen paths.

Usage:
    python svg_artwork_to_plotter_gcode.py input.svg output.gcode [options]
    python svg_artwork_to_plotter_gcode.py --get-params
"""

import argparse
import bisect
import json
import math
import os
import sys

import numpy as np


def number(name, label, default, low, high, step, unit, description, kind="float"):
    return {"name": name, "flag": "--" + name.replace("_", "-"), "type": kind,
            "default": default, "min": low, "max": high, "step": step, "unit": unit,
            "label": label, "description": description}


def switch(name, label, default, description):
    return {"name": name, "flag": "--" + name.replace("_", "-"), "type": "bool",
            "default": default, "label": label, "description": description}


CONVERTER_INFO = {
    "name": "SVG Artwork (text, colours, shading)",
    "description": (
        "Plots an SVG the way a browser shows it: with its text, symbols, dashes and "
        "clipping, and without the lines hidden behind other shapes. Can shade the "
        "filled shapes with lines, and change pens between colours."
    ),
    "author": "Plotter",
    "version": "1.0",
    "input_types": [["SVG files", "*.svg"], ["All files", "*.*"]],
    "parameters": [
        number("draw_speed", "Drawing Speed", 3000, 100, 10000, 100, "mm/min",
               "Feed rate when the pen is down and drawing", "int"),
        number("travel_speed", "Travel Speed", 5000, 100, 15000, 100, "mm/min",
               "Feed rate when the pen is up and moving between shapes", "int"),
        number("z_speed", "Z Speed", 3000, 100, 10000, 100, "mm/min",
               "Feed rate for the pen up/down movements", "int"),
        number("pen_down_z", "Pen Down Z", -1.0, -50.0, 50.0, 0.5, "mm",
               "Z position when the pen is down (drawing)"),
        number("pen_up_z", "Pen Up Z", 3.0, -50.0, 50.0, 0.5, "mm",
               "Z position when the pen is up (travelling)"),
        number("width_mm", "Output Width", 100.0, 10.0, 1000.0, 1.0, "mm",
               "Width of the drawing. The height follows from its proportions"),
        switch("keep_svg_size", "Keep SVG Real Size", False,
               "Use the size written in the SVG and ignore Output Width"),
        switch("keep_margins", "Keep Page Margins", False,
               "Put the corner of the page at the origin instead of the corner of the "
               "drawing, to plot on paper of the same size. Output Width is then the "
               "width of the page"),
        number("origin_x", "Origin X Offset", 0.0, 0.0, 500.0, 1.0, "mm",
               "Move the drawing to the right"),
        number("origin_y", "Origin Y Offset", 0.0, 0.0, 500.0, 1.0, "mm",
               "Move the drawing up"),
        number("simplify", "Simplify Tolerance", 0.05, 0.0, 1.0, 0.01, "mm",
               "Remove points that change the drawing by less than this. A pen line is "
               "0.3 mm or more, so 0.05 can't be seen"),
        switch("hide_covered", "Hide Covered Lines", True,
               "Leave out the lines hidden behind a filled shape"),
        switch("skip_white", "Skip White", False,
               "Leave out white lines and the outline of white shapes. They still hide "
               "what is behind them"),
        switch("shade", "Shade Fills", False,
               "Fill the shapes with parallel lines: close together for dark colours, "
               "far apart for light ones, none for white"),
        number("shade_spacing", "Shade Spacing", 0.8, 0.2, 10.0, 0.1, "mm",
               "Distance between the lines for black. Lighter colours get more"),
        number("shade_angle", "Shade Angle", 45.0, 0.0, 180.0, 1.0, "\u00b0",
               "Direction of the shading lines (0 = horizontal, 90 = vertical)"),
        switch("pause_colours", "Pause Between Colours", False,
               "Draw one colour after the other and stop in between (M0) to change the "
               "pen. The plotter needs a way to resume, like a button or a screen"),
        switch("split_colours", "One File Per Colour", False,
               "Write each colour to its own file, to change the pen between files. "
               "They all line up: don't move the paper"),
    ],
}


# ===================================================================
# GEOMETRY. A path is a numpy array of shape (n, 2)
# ===================================================================

def crossings(points, edges, even_odd):
    """Which points are inside the shape made of these edges (m, 2, 2)?"""
    inside = np.zeros(len(points), dtype=bool)
    a, b = edges[:, 0], edges[:, 1]
    for i in range(0, len(points), max(1, 2_000_000 // max(len(edges), 1))):
        p = points[i:i + max(1, 2_000_000 // max(len(edges), 1))]
        y = p[:, 1:2]
        up = (a[:, 1] <= y) & (b[:, 1] > y)
        down = (b[:, 1] <= y) & (a[:, 1] > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            x = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
        right = x > p[:, 0:1]
        if even_odd:
            inside[i:i + len(p)] = ((up | down) & right).sum(1) % 2 == 1
        else:
            inside[i:i + len(p)] = (up & right).sum(1) != (down & right).sum(1)
    return inside


class Shape:
    """A filled area: closed polygons and the rule that tells what is inside."""

    def __init__(self, polygons, even_odd=False):
        self.polygons = [p for p in polygons if len(p) > 2]
        self.even_odd = even_odd
        self.edges = np.empty((0, 2, 2))
        self.low = self.high = np.zeros(2)
        if self.polygons:
            self.edges = np.concatenate([
                np.stack([p, np.roll(p, -1, axis=0)], axis=1) for p in self.polygons])
            self.edges = self.edges[(self.edges[:, 0] != self.edges[:, 1]).any(axis=1)]
            points = np.concatenate(self.polygons)
            self.low, self.high = points.min(axis=0), points.max(axis=0)

    def contains(self, points):
        inside = ((points >= self.low) & (points <= self.high)).all(axis=1)
        if inside.any() and len(self.edges):
            inside[inside] = crossings(points[inside], self.edges, self.even_odd)
        else:
            inside[:] = False
        return inside

    def cut(self, path, keep_inside):
        """The pieces of a path that are inside the shape, or outside it."""
        if not len(self.edges):
            return [] if keep_inside else [path]
        low, high = path.min(axis=0), path.max(axis=0)
        if (low > self.high).any() or (high < self.low).any():
            return [] if keep_inside else [path]
        edges = self.edges
        near = ((edges.max(axis=1) >= low) & (edges.min(axis=1) <= high)).all(axis=1)
        a, b = edges[near, 0], edges[near, 1]
        s = b - a

        # Split the path where it crosses the border...
        pieces, where = [path[:1]], []
        starts, steps = path[:-1], np.diff(path, axis=0)
        block = max(1, 2_000_000 // max(len(a), 1))
        for i in range(0, len(starts), block):
            p, r = starts[i:i + block, None], steps[i:i + block, None]
            cross = r[..., 0] * s[:, 1] - r[..., 1] * s[:, 0]
            q = a - p
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (q[..., 0] * s[:, 1] - q[..., 1] * s[:, 0]) / cross
                u = (q[..., 0] * r[..., 1] - q[..., 1] * r[..., 0]) / cross
            hit = (cross != 0) & (t > 1e-9) & (t < 1 - 1e-9) & (u >= -1e-9) & (u <= 1 + 1e-9)
            for row, column in zip(*np.nonzero(hit)):
                where.append((i + row, t[row, column]))
        if where:
            where.sort()
            index = np.array([w[0] for w in where])
            t = np.array([w[1] for w in where])[:, None]
            path = np.insert(path, index + 1, starts[index] + t * steps[index], axis=0)

        # ...then every line is entirely on one side.
        keep = self.contains((path[:-1] + path[1:]) / 2) == keep_inside
        pieces, first = [], None
        for i, k in enumerate(np.append(keep, False)):
            if k and first is None:
                first = i
            elif not k and first is not None:
                pieces.append(path[first:i + 1])
                first = None
        # A closed path that was cut starts in the middle of a piece: mend it.
        if (len(pieces) > 1 and keep[0] and keep[-1] and np.array_equal(path[0], path[-1])):
            pieces[0] = np.concatenate([pieces.pop(), pieces[0][1:]])
        return pieces


def dashed(path, dashes, offset):
    """Cut a path into dashes."""
    if len(dashes) % 2:
        dashes = dashes * 2
    lengths = np.hypot(*np.diff(path, axis=0).T)
    total = lengths.sum()
    if not dashes or min(dashes) < 0 or sum(dashes) <= 0 or total / sum(dashes) > 20000:
        return [path]
    at = np.concatenate([[0], np.cumsum(lengths)])

    def point(d):
        return np.array([np.interp(d, at, path[:, 0]), np.interp(d, at, path[:, 1])])

    pieces, i, position = [], 0, -(offset % sum(dashes))
    while position < total:
        end = position + dashes[i % len(dashes)]
        if i % 2 == 0 and end > 0:
            a, b = max(position, 0), min(end, total)
            between = path[(at > a) & (at < b)]
            pieces.append(np.concatenate([[point(a)], between, [point(b)]]))
        position = end
        i += 1
    return pieces


def shading(shape, spacing, angle, shortest=0.05):
    """Parallel lines that fill a shape, linked at the border where possible."""
    if not len(shape.edges):
        return []
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    turn = np.array([[c, -s], [s, c]])      # points @ turn: the lines become horizontal
    turned = Shape([p @ turn for p in shape.polygons], shape.even_odd)
    a, b = turned.edges[:, 0], turned.edges[:, 1]

    def inside_at(y):
        """The parts of a horizontal line that are in the shape: [(from x, to x), ...]"""
        cut = (a[:, 1] <= y) != (b[:, 1] <= y)
        x = a[cut, 0] + (y - a[cut, 1]) * (b[cut, 0] - a[cut, 0]) / (b[cut, 1] - a[cut, 1])
        order = np.argsort(x)
        x = x[order]
        if shape.even_odd:
            inside = np.arange(1, len(x) + 1) % 2 == 1
        else:
            inside = np.cumsum(np.where(a[cut, 1] <= y, 1, -1)[order]) != 0
        spans, first = [], None
        for value, still_in in zip(x.tolist(), inside.tolist()):
            if first is None and still_in:
                first = value
            elif first is not None and not still_in:
                spans.append((first, value))
                first = None
        return spans

    chains, open_chains = [], []
    # How far along the border the next line may start: enough for a border that
    # makes 20 degrees with the lines.
    reach, slack = 2.8 * spacing, 0.15 * spacing
    # The same grid for the whole drawing, so that neighbours match.
    row = math.ceil(turned.low[1] / spacing)
    while row * spacing < turned.high[1]:
        y = row * spacing + 1e-7
        row += 1
        spans = [span for span in inside_at(y) if span[1] - span[0] > shortest]
        # A link to the line before must stay in the shape on its way, or very nearly.
        checks = [(part, inside_at(y - part * spacing)) for part in (0.5, 0.25, 0.75)]

        def stays_inside(start, here):
            for part, inside in checks:
                x = start + (here - start) * part
                i = bisect.bisect_right(inside, (x + slack, math.inf)) - 1
                if i < 0 or inside[i][1] < x - slack:
                    return False
            return True

        # Both ends of every span: (this end, its number, the other end).
        ends = sorted([(x0, i, x1) for i, (x0, x1) in enumerate(spans)]
                      + [(x1, i, x0) for i, (x0, x1) in enumerate(spans)])
        places = [end[0] for end in ends]
        free = [True] * len(spans)
        still_open = []
        for chain in open_chains:           # carry on from the line before
            near = []
            for backwards in (False, True):
                if backwards and len(chain) > 2:
                    break                   # only a single line can still turn around
                here = chain[0 if backwards else -1][0]
                near += [(abs(end[0] - here), backwards, end)
                         for end in ends[bisect.bisect_left(places, here - reach):
                                         bisect.bisect_right(places, here + reach)]
                         if free[end[1]] and stays_inside(end[0], here)]
            if near:
                _, backwards, (start, i, end) = min(near)
                if backwards:
                    chain.reverse()
                free[i] = False
                chain += [(start, y), (end, y)]
                still_open.append(chain)
        for (x0, x1), is_free in zip(spans, free):
            if is_free:
                chain = [(x0, y), (x1, y)]
                chains.append(chain)
                still_open.append(chain)
        open_chains = still_open
    return [np.array(chain) @ turn.T for chain in chains]


# ===================================================================
# READING: record what CairoSVG draws
# ===================================================================

class Drawing:
    """What the SVG draws, in order, in units of its own size."""

    def __init__(self):
        # (kind, geometry, colour, opaque, clips); kind is "line" or "fill"
        self.items = []
        self.images = 0
        self.page = None        # width and height


def make_pen_surface():
    """Build the CairoSVG surface here, so --get-params works without CairoSVG."""
    import cairocffi as cairo
    from cairosvg.surface import Surface

    class PenContext(cairo.Context):
        """Remembers lines and fills instead of painting them."""

        def start(self, drawing):
            self.drawing = drawing
            self.clips = []
            self.saved = []
            self.unstroked = []     # fills whose outline may still get its own line
            return self

        def paths(self, close):
            """The current path, as straight lines in device units."""
            paths = []
            for kind, p in self.copy_path_flat():
                if kind == cairo.PATH_MOVE_TO:
                    paths.append([p])
                elif kind == cairo.PATH_LINE_TO:
                    paths[-1].append(p)
                elif kind == cairo.PATH_CLOSE_PATH and paths[-1]:
                    paths[-1].append(paths[-1][0])
            if close:
                paths = [p + [p[0]] if p[0] != p[-1] else p for p in paths if len(p) > 1]
            return [np.array(p, dtype=float) for p in paths if len(p) > 1]

        def to_device(self, paths):
            xx, yx, xy, yy, x0, y0 = self.get_matrix().as_tuple()
            return [p @ np.array([[xx, yx], [xy, yy]]) + (x0, y0) for p in paths]

        def ink(self):
            """Colour and opacity. Gradients and patterns count as mid grey."""
            source = self.get_source()
            if isinstance(source, cairo.SolidPattern):
                r, g, b, alpha = source.get_rgba()
                return tuple(round(255 * v) for v in (r, g, b)), alpha
            return (128, 128, 128), 1.0

        def add(self, kind, geometry, colour, alpha):
            item = {"kind": kind, "geometry": geometry, "colour": colour,
                    "opaque": alpha > 0.99, "clips": list(self.clips), "outline": True}
            self.drawing.items.append(item)
            return item

        def fill_preserve(self):
            colour, alpha = self.ink()
            paths = self.to_device(self.paths(close=True))
            if alpha > 0 and paths:
                shape = Shape(paths, self.get_fill_rule() == cairo.FILL_RULE_EVEN_ODD)
                self.unstroked.append(self.add("fill", shape, colour, alpha))

        def fill(self):
            self.fill_preserve()
            self.new_path()

        def show_text(self, text):
            position = self.get_current_point()
            before = self.copy_path()
            self.new_path()
            self.move_to(*position)
            self.text_path(text)
            self.fill_preserve()
            self.new_path()
            self.append_path(before)

        def stroke(self):
            colour, alpha = self.ink()
            if alpha > 0 and self.get_line_width() > 0:
                paths = self.paths(close=False)
                dashes, offset = self.get_dash()
                if dashes:
                    paths = [d for p in paths for d in dashed(p, list(dashes), offset)]
                for path in self.to_device(paths):
                    self.add("line", path, colour, alpha)
                if paths:
                    for item in self.unstroked:
                        item["outline"] = False
            self.unstroked = []
            self.new_path()

        def clip(self):
            self.clips = self.clips + [Shape(self.to_device(self.paths(close=True)))]
            self.new_path()

        def save(self):
            self.saved.append(self.clips)
            super().save()

        def restore(self):
            self.clips = self.saved.pop()
            super().restore()

        # Opacity groups: what is in them is recorded straight away.
        def push_group(self):
            self.save()

        def pop_group_to_source(self):
            self.restore()

        def paint(self):
            pass

        def paint_with_alpha(self, alpha):
            pass

        def mask_surface(self, *args):
            pass

    class PenSurface(Surface):
        surface_class = cairo.RecordingSurface
        device_units_per_user_units = 1

        def __init__(self, tree, drawing, tolerance, scale):
            self.drawing, self.tolerance = drawing, tolerance
            super().__init__(tree, None, 96, scale=scale)

        def _create_surface(self, width, height):
            return (cairo.RecordingSurface(cairo.CONTENT_COLOR_ALPHA, None), width, height)

        def set_context_size(self, *args):
            if not isinstance(self.context, PenContext):
                self.context = PenContext(self.cairo).start(self.drawing)
                self.context.set_tolerance(self.tolerance)
                self.context.move_to(0, 0)
            super().set_context_size(*args)

    return PenSurface


def read_svg(path, tolerance_mm, width_mm):
    """Return the Drawing and how many mm one of its units is at the real size."""
    from cairosvg.parser import Tree
    from cairosvg.helpers import node_format

    class Size:         # just enough of a surface to ask for the size of the page
        dpi, font_size = 96, 16
        context_width = context_height = None

    PenSurface = make_pen_surface()
    with open(path, "rb") as f:
        data = f.read()
    tree = Tree(bytestring=data)
    width, height, _ = node_format(Size(), tree)
    if not width or not height:
        raise ValueError("the SVG has no size: it needs a viewBox, or a width and height")

    # Cairo keeps 8 bits after the point, so work on a big page.
    scale = 20000 / max(width, height)
    drawing = Drawing()
    drawing.page = np.array([width, height]) * scale
    drawing.images = sum(1 for node in walk(tree) if node.tag == "image")
    PenSurface(tree, drawing, max(tolerance_mm, 0.005) / 4 * 20000 / width_mm, scale)
    return drawing, 25.4 / 96 / scale


def walk(node):
    yield node
    for child in node.children:
        yield from walk(child)


# ===================================================================
# DRAWING: from recorded items to pen paths
# ===================================================================

def is_white(colour):
    return min(colour) >= 250


def darkness(colour):
    r, g, b = colour
    return 1 - (0.299 * r + 0.587 * g + 0.114 * b) / 255


def pen_paths(drawing, args, real_mm):
    """Return {colour: [paths in mm]}, bottom left of the drawing at the origin."""
    from svg_to_plotter_gcode import simplify_path

    everything = []
    for item in drawing.items:
        shape = item["geometry"]
        parts = [shape] if item["kind"] == "line" else shape.polygons
        for part in parts:
            for clip in item["clips"]:
                if (part.min(axis=0) < clip.low).any() or (part.max(axis=0) > clip.high).any():
                    part = np.clip(part, clip.low, clip.high)
            everything.append(part)
    if not everything:
        return {}, (0, 0)
    points = np.concatenate(everything)
    low, high = points.min(axis=0), points.max(axis=0)
    if args.keep_margins:
        low, high = np.zeros(2), drawing.page
    size = high - low
    scale = real_mm if args.keep_svg_size or size[0] == 0 else args.width_mm / size[0]
    origin = np.array([args.origin_x, args.origin_y])

    def to_mm(path):
        path = (path - low) * scale
        path[:, 1] = size[1] * scale - path[:, 1]       # an SVG counts down, the plotter up
        return simplify_path(np.round(path + origin, 4), args.simplify / 2)

    def shape_to_mm(shape):
        return Shape([to_mm(p) for p in shape.polygons], shape.even_odd)

    clips = {}
    drawn = []              # (colour, path, its bounding box), what is visible so far

    def with_box(colour, path):
        return colour, path, (*path.min(axis=0).tolist(), *path.max(axis=0).tolist())

    for item in drawing.items:
        colour = item["colour"]
        for clip in item["clips"]:
            if id(clip) not in clips:
                clips[id(clip)] = shape_to_mm(clip)
        item_clips = [clips[id(clip)] for clip in item["clips"]]
        invisible = args.skip_white and is_white(colour)
        if item["kind"] == "line":
            new = [] if invisible else [to_mm(item["geometry"])]
        else:
            shape = shape_to_mm(item["geometry"])
            new = []
            if args.shade and darkness(colour) > 0.03:
                new += shading(shape, args.shade_spacing / darkness(colour), args.shade_angle)
            if item["outline"] and not invisible:
                new += shape.polygons
            if args.hide_covered and item["opaque"] and len(shape.edges):
                x0, y0, x1, y1 = *shape.low.tolist(), *shape.high.tolist()
                still = []
                for entry in drawn:
                    box = entry[2]
                    if box[0] > x1 or box[2] < x0 or box[1] > y1 or box[3] < y0:
                        still.append(entry)
                    else:
                        still += [with_box(entry[0], piece)
                                  for piece in uncovered(entry[1], shape, item_clips)]
                drawn = still
        for clip in item_clips:
            new = [piece for path in new for piece in inside(clip, path)]
        drawn += [with_box(colour, path) for path in new]

    colours = {}
    for colour, path, _ in drawn:
        if len(path) > 1:
            colours.setdefault(colour, []).append(path)
    return colours, tuple(size * scale)


def inside(clip, path):
    return [path] if holds(clip, path) else clip.cut(path, keep_inside=True)


def uncovered(path, shape, clips):
    """The pieces of a path that a filled shape, itself clipped, leaves visible."""
    visible = shape.cut(path, keep_inside=False)
    if len(visible) == 1 and visible[0] is path:
        return visible
    behind = shape.cut(path, keep_inside=True)
    for clip in clips:
        visible += [q for p in behind if not holds(clip, p) for q in clip.cut(p, keep_inside=False)]
        behind = [q for p in behind for q in inside(clip, p)]
    return visible


def holds(clip, path):
    """Is the path certainly inside this clip? True for most: the page itself is one."""
    if len(clip.polygons) != 1 or len(clip.polygons[0]) != 5:
        return False
    corners = clip.polygons[0]
    straight = (np.diff(corners, axis=0) == 0).any(axis=1).all()
    return bool(straight and (path >= clip.low - 0.01).all() and (path <= clip.high + 0.01).all())


# ===================================================================
# G-CODE
# ===================================================================

def tidy(paths, args):
    from svg_to_plotter_gcode import join_touching_paths, optimize_travel_order, simplify_path
    paths = [np.round(p, 3) for p in paths]
    paths = [simplify_path(p, args.simplify / 2) for p in join_touching_paths(paths)]
    return optimize_travel_order(paths)


def write_gcode(output, layers, size, args):
    """layers: [(colour, tidy paths)]. Returns (moves, pen lifts)."""
    up = f"G1 Z{args.pen_up_z} F{args.z_speed}   ; Pen up"
    down = f"G1 Z{args.pen_down_z} F{args.z_speed}   ; Pen down"
    lines = [
        "; ==========================================",
        "; SVG artwork to plotter G-code",
        f"; Input: {os.path.basename(args.input)}",
        f"; Size: {size[0]:.1f} x {size[1]:.1f} mm",
        f"; Draw speed: {args.draw_speed} mm/min | Travel speed: {args.travel_speed} mm/min",
        f"; Colours: {' '.join('#%02x%02x%02x' % c for c, _ in layers)}",
        "; ==========================================",
        "", "G21          ; Millimetres", "G90          ; Absolute positioning",
        "G28          ; Home", "", up,
    ]
    moves = lifts = 0
    for i, (colour, paths) in enumerate(layers):
        name = "#%02x%02x%02x" % colour
        lines += ["", f"; Colour {name}"]
        if i and args.pause_colours:
            lines += [f"G0 X0 Y0 F{args.travel_speed}",
                      f"M0 Change pen {name.lstrip('#')}   ; Waits until you resume"]
        here = None
        for path in paths:
            if here is None or math.dist(here, path[0]) > args.simplify:
                if here is not None:
                    lines.append(up)
                lines += [f"G0 X{path[0][0]:.3f} Y{path[0][1]:.3f} F{args.travel_speed}", down]
                lifts += 1
            lines += [f"G1 X{x:.3f} Y{y:.3f} F{args.draw_speed}" for x, y in path[1:]]
            moves += len(path) - 1
            here = path[-1]
        lines.append(up)
    lines += ["", f"G0 X0 Y0 F{args.travel_speed}   ; Return to origin",
              "M18              ; Disable motors"]
    with open(output, "w") as f:
        f.write("\n".join(lines) + "\n")
    return moves, lifts


def convert(args):
    if not os.path.isfile(args.input):
        sys.exit(f"ERROR: Input file not found: {args.input}")
    print(f"Loading: {args.input}")
    try:
        drawing, real_mm = read_svg(args.input, args.simplify, args.width_mm)
    except ImportError as e:
        sys.exit(f"ERROR: {e}. Install the requirements: pip install -r REQUIREMENTS")
    except Exception as e:
        sys.exit(f"ERROR: Could not read this SVG: {e}")
    print(f"Found {len(drawing.items)} lines and filled shapes")
    if drawing.images:
        print(f"WARNING: {drawing.images} picture(s) in the SVG can't be plotted. "
              "Use the image converter for those")

    colours, size = pen_paths(drawing, args, real_mm)
    if not colours:
        sys.exit("ERROR: Nothing to draw in this SVG")
    print(f"Output size: {size[0]:.1f} x {size[1]:.1f} mm")

    # Light pens first: a dark one can cover their ends, not the other way round.
    layers = [(c, tidy(colours[c], args)) for c in sorted(colours, key=darkness)]
    if args.split_colours and len(layers) > 1:
        base, extension = os.path.splitext(args.output)
        for i, layer in enumerate(layers, 1):
            name = f"{base}_{i}_{'%02x%02x%02x' % layer[0]}{extension}"
            moves, lifts = write_gcode(name, [layer], size, args)
            print(f"Colour #{'%02x%02x%02x' % layer[0]}: {moves} moves, {lifts} pen lifts "
                  f"-> {name}")
        print("This last file has all the colours together:")
    elif len(layers) > 1:
        for c, paths in layers:
            print(f"Colour #{'%02x%02x%02x' % c}: {len(paths)} paths")
    moves, lifts = write_gcode(args.output, layers, size, args)
    print(f"Drawing moves: {moves} | Pen lifts: {lifts}")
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
    parser.add_argument("input", help="Input SVG")
    parser.add_argument("output", nargs="?", default="output.gcode", help="Output G-code")
    kinds = {"int": int, "float": float, "bool": yes_or_no}
    for p in CONVERTER_INFO["parameters"]:
        parser.add_argument(p["flag"], type=kinds[p["type"]], default=p["default"],
                            help=p["description"].replace("%", "%%"))
    convert(parser.parse_args())


if __name__ == "__main__":
    main()
