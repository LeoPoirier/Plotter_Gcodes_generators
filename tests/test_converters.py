#!/usr/bin/env python3
"""
Runs the converters like the GUI does and checks the G-code they write.

    .venv/bin/python -m unittest discover tests -v
"""

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "Src"
CONVERTERS = SRC / "Gcode_converters"
sys.path.insert(0, str(SRC))

import matplotlib
import numpy as np
from PIL import Image
matplotlib.use("Agg")
from Gcode_viewer_generator import parse_gcode

sys.path.insert(0, str(CONVERTERS))
from png_to_plotter_gcode import connect_hatch_lines
from svg_artwork_to_plotter_gcode import Shape, shading
from svg_to_plotter_gcode import (join_touching_paths, optimize_travel_order, simplify_path,
                                  travel_length)

SHAPES = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="100mm" height="100mm">
<g fill="none" stroke="black">
<path d="M0 0H100V100H0Z"/><rect x="10" y="10" width="20" height="20"/>
<circle cx="60" cy="60" r="10"/></g></svg>"""


class ConverterTest(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.dir = Path(self._dir.name)
        self.addCleanup(self._dir.cleanup)

    def plot(self, converter, source, *options):
        """Convert a file, return its (pen down lines, pen up lines, G-code text)."""
        out = self.dir / "out.gcode"
        run = subprocess.run(
            [sys.executable, str(CONVERTERS / converter), str(source), str(out),
             *map(str, options)], capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        moves = parse_gcode(str(out))
        return ([m for m in moves if m["type"] == "G1"],
                [m for m in moves if m["type"] == "G0"], out.read_text())

    def svg(self, text):
        path = self.dir / "in.svg"
        path.write_text(text)
        return path

    def lifts(self, gcode):
        return sum(line.endswith("; Pen down") for line in gcode.splitlines())

    def assertBox(self, lines, x0, y0, x1, y1):
        xs = [p[0] for m in lines for p in (m["start"], m["end"])]
        ys = [p[1] for m in lines for p in (m["start"], m["end"])]
        for got, want in zip((min(xs), min(ys), max(xs), max(ys)), (x0, y0, x1, y1)):
            self.assertAlmostEqual(got, want, delta=0.05)


class EveryConverter(ConverterTest):
    def test_describes_itself(self):
        for script in sorted(CONVERTERS.glob("*.py")):
            with self.subTest(script.name):
                run = subprocess.run([sys.executable, str(script), "--get-params"],
                                     capture_output=True, text=True, timeout=60)
                info = json.loads(run.stdout)
                self.assertTrue(info["name"] and info["description"])
                for p in info["parameters"]:
                    self.assertTrue(p["flag"].startswith("--"), p)
                    if p["type"] in ("int", "float"):
                        self.assertLessEqual(p["min"], p["default"], p)
                        self.assertLessEqual(p["default"], p["max"], p)


class Svg(ConverterTest):
    CONVERTER = "svg_to_plotter_gcode.py"

    def test_size_and_ending(self):
        lines, _, text = self.plot(self.CONVERTER, self.svg(SHAPES), "--width-mm", 50)
        self.assertBox(lines, 0, 0, 50, 50)
        self.assertIn("G28", text)
        self.assertTrue(text.rstrip().splitlines()[-1].startswith("M18"))

    def test_origin_offset_moves_the_drawing(self):
        lines, _, _ = self.plot(self.CONVERTER, self.svg(SHAPES), "--width-mm", 50,
                                "--origin-x", 30, "--origin-y", 20)
        self.assertBox(lines, 30, 20, 80, 70)

    def test_offset_with_real_size(self):
        lines, _, _ = self.plot(self.CONVERTER, self.svg(SHAPES), "--keep-svg-size", "true",
                                "--origin-x", 5)
        self.assertBox(lines, 5, 0, 105, 100)

    def test_line_width_with_a_unit(self):
        for width in ('stroke-width="0.4mm"', 'style="stroke:#000;stroke-width:0.4mm;fill:none"',
                      'stroke-width="2"'):
            with self.subTest(width):
                lines, _, _ = self.plot(self.CONVERTER, self.svg(
                    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="100mm" '
                    f'height="100mm"><path stroke="#000" fill="none" {width} d="M0 0H50V50"/></svg>'),
                    "--keep-svg-size", "true")
                self.assertBox(lines, 0, 0, 50, 50)

    def test_travel_is_never_drawn(self):
        length = 400 + 80 + 2 * math.pi * 10
        for threshold in (0, 1, 10, 100):
            with self.subTest(threshold=threshold):
                lines, _, _ = self.plot(self.CONVERTER, self.svg(SHAPES), "--width-mm", 100,
                                        "--rapidmove", threshold)
                drawn = sum(math.dist(m["start"], m["end"]) for m in lines)
                self.assertAlmostEqual(drawn, length, delta=1)

    def test_far_fewer_moves_for_the_same_circle(self):
        circle = self.svg('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" '
                          'width="100mm" height="100mm"><circle cx="50" cy="50" r="40" '
                          'fill="none" stroke="#000"/></svg>')
        every, _, _ = self.plot(self.CONVERTER, circle, "--keep-svg-size", "true", "--simplify", 0)
        fewer, _, _ = self.plot(self.CONVERTER, circle, "--keep-svg-size", "true")
        self.assertLess(len(fewer), len(every) * 0.6)
        for m in fewer:
            middle = [(a + b) / 2 for a, b in zip(m["start"], m["end"])]
            for point in (m["start"], m["end"], middle):
                self.assertAlmostEqual(math.dist(point, (40, 40)), 40, delta=0.11)

    def test_touching_lines_are_drawn_in_one_go(self):
        _, _, text = self.plot(self.CONVERTER, self.svg(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="100mm" '
            'height="100mm"><g stroke="#000" fill="none"><path d="M0 0H50"/>'
            '<path d="M50 50V0"/><path d="M50 50L100 100"/></g></svg>'), "--keep-svg-size", "true")
        self.assertEqual(text.count("; Pen down\n"), 1)


    # A ring and two bars 1 mm apart, on 100 mm: 1 unit is 1 mm
    FILLED = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path d="'
              'M0 0H100V20H0Z M0 21H100V40H0Z '
              'M25 75A25 25 0 0 1 75 75A25 25 0 0 1 25 75Z '
              'M35 75A15 15 0 0 1 65 75A15 15 0 0 1 35 75Z"/></svg>')

    def test_hatching_hardly_lifts_the_pen(self):
        for angle in (0, 30, 90):
            lines, _, text = self.plot(self.CONVERTER, self.svg(self.FILLED), "--hatch-fill",
                                       "true", "--hatch-spacing", "1", "--hatch-angle", angle)
            self.assertGreater(len(lines), 150)
            self.assertLess(self.lifts(text), 20)
            for m in lines:         # nothing across the gap or the hole of the ring
                for t in np.linspace(0, 1, 9):
                    x, y = (np.array(m["start"]) * (1 - t) + np.array(m["end"]) * t)[:2]
                    self.assertFalse(79.2 < y < 79.8, m)
                    self.assertGreater(math.hypot(x - 50, y - 25), 14.6, m)


class ImageHatching(ConverterTest):
    CONVERTER = "png_to_plotter_gcode.py"

    def test_hardly_lifts_the_pen(self):
        """A black ring and a bar: all the black is filled, and nothing else."""
        y, x = np.mgrid[0:800, 0:800] / 8
        away = np.hypot(x - 40, y - 60)
        black = (away < 35) & (away > 15) | (y < 20)
        picture = self.dir / "in.png"
        Image.fromarray(np.where(black, 0, 255).astype(np.uint8)).save(picture)
        lines, _, text = self.plot(self.CONVERTER, picture, "--edges", "false", "--blur-radius", 0)
        self.assertGreater(len(lines), 400)
        self.assertLess(self.lifts(text), 30)
        drawn = np.zeros_like(black)
        for m in lines:
            a, b = np.array(m["start"][:2]), np.array(m["end"][:2])
            n = int(math.dist(a, b) * 8) + 2
            points = a + (b - a) * np.linspace(0, 1, n)[:, None]
            column, row = (points[:, 0] * 8).astype(int), ((100 - points[:, 1]) * 8).astype(int)
            drawn[row.clip(0, 799), column.clip(0, 799)] = True
        far = ((away > 35.4) | (away < 14.6)) & (y > 20.4)
        self.assertFalse((drawn & far).any())
        self.assertGreater(drawn[black].mean(), 0.25)       # lines 0.4 mm apart

    def test_every_line_is_still_drawn(self):
        rng = np.random.default_rng(5)
        lines = [[(x, y), (x + rng.uniform(1, 5), y)] for x in range(0, 60, 6)
                 for y in np.arange(0, 20, 0.4)]
        for allowed in (True, False):
            paths = connect_hatch_lines(lines, 1.0, 0.2, lambda a, b: allowed)
            pieces = {frozenset(pair) for p in paths for pair in zip(p[::2], p[1::2])}
            self.assertEqual(pieces, {frozenset(line) for line in lines})
            self.assertEqual(sum(len(p) for p in paths), 2 * len(lines))
            steps = [math.dist(p[i], p[i + 1]) for p in paths for i in range(1, len(p) - 1, 2)]
            self.assertLessEqual(max(steps, default=0), 1.0)
            self.assertLess(len(paths), 150) if allowed else self.assertEqual(len(paths), 500)


class SvgArtwork(ConverterTest):
    CONVERTER = "svg_artwork_to_plotter_gcode.py"

    def art(self, body, *options):
        """Plot this in a 100 mm frame that starts at (0, 0)."""
        return self.plot(self.CONVERTER, self.svg(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="100mm" '
            'height="100mm"><g fill="none" stroke="#000"><path d="M0 0H100V100H0Z"/>'
            f'{body}</g></svg>'), "--keep-svg-size", "true", *options)

    def drawn(self, lines):
        return sum(math.dist(m["start"], m["end"]) for m in lines) - 400

    def test_same_as_the_other_converter(self):
        for options in (("--width-mm", 50), ("--keep-svg-size", "true", "--origin-x", 7)):
            with self.subTest(options):
                one, _, _ = self.plot(self.CONVERTER, self.svg(SHAPES), *options)
                two, _, _ = self.plot(Svg.CONVERTER, self.svg(SHAPES), *options)
                length = [sum(math.dist(m["start"], m["end"]) for m in x) for x in (one, two)]
                self.assertAlmostEqual(*length, delta=0.5)

    def test_what_svg_can_contain(self):
        square = "M0 0h10v10h-10z"
        for name, body, length in (
            ("symbol", f'<defs><path id="a" d="{square}"/></defs><use href="#a" x="5"/>', 40),
            ("nested", '<svg x="20" y="20" width="50" height="50" viewBox="0 0 10 10">'
                       f'<path stroke-width=".1" d="M1 1h8v8h-8z"/></svg>', 160),
            ("clip", '<clipPath id="c"><rect x="40" y="0" width="20" height="100"/></clipPath>'
                     '<path clip-path="url(#c)" d="M10 50h80"/>', 20),
            ("dashes", '<path stroke-dasharray="4 1" d="M10 50h50"/>', 40),
            ("hidden", f'<path display="none" d="{square}"/>', 0),
            ("transparent", f'<path stroke-opacity="0" d="{square}"/>', 0),
            ("group", f'<g opacity=".5"><path transform="translate(9 9)" d="{square}"/></g>', 40),
            ("fill", f'<path stroke="none" fill="red" transform="translate(9 9)" d="{square}"/>', 40),
        ):
            with self.subTest(name):
                self.assertAlmostEqual(self.drawn(self.art(body)[0]), length, delta=0.2)

    def test_text(self):
        lines, _, _ = self.art('<text x="20" y="50" font-size="20">Hi</text>')
        self.assertGreater(self.drawn(lines), 50)

    def test_covered_lines_are_hidden(self):
        body = ('<path d="M10 50H90"/><rect x="40" y="40" width="20" height="20" fill="#fff"/>')
        self.assertAlmostEqual(self.drawn(self.art(body)[0]), 60 + 80, delta=0.2)
        self.assertAlmostEqual(self.drawn(self.art(body, "--hide-covered", "false")[0]),
                               80 + 80, delta=0.2)

    def test_shading_follows_the_colour(self):
        def shaded(colour):
            lines, _, _ = self.art('<rect x="20" y="20" width="50" height="50" stroke="none" '
                                   f'fill="{colour}"/>', "--shade", "true", "--shade-spacing", 1)
            return self.drawn(lines) - 200
        black, grey, white = shaded("#000"), shaded("#888"), shaded("#fff")
        self.assertAlmostEqual(black, 50 * 50, delta=250)   # one line per mm
        self.assertAlmostEqual(grey, black * 0.47, delta=150)
        self.assertAlmostEqual(white, 0, delta=0.2)

    def test_keep_page_margins(self):
        card = self.svg('<svg xmlns="http://www.w3.org/2000/svg" viewBox="-10 -10 100 200" '
                        'width="50mm" height="100mm"><path fill="none" stroke="#000" '
                        'd="M10 10H50V30H10Z"/></svg>')
        for options, box in ((("--keep-svg-size", "true"), (10, 80, 30, 90)),
                             (("--width-mm", 100), (20, 160, 60, 180))):
            lines, _, _ = self.plot(self.CONVERTER, card, "--keep-margins", "true", *options)
            self.assertBox(lines, *box)

    def test_colours(self):
        body = '<path stroke="red" d="M10 10h9"/><path stroke="blue" d="M10 20h9"/>'
        _, _, text = self.art(body, "--pause-colours", "true")
        self.assertEqual(sum(l.startswith("M0 ") for l in text.splitlines()), 2)
        self.assertNotIn("\nM0 ", self.art(body)[2])
        self.art(body, "--split-colours", "true")
        files = sorted(self.dir.glob("out_*.gcode"))
        self.assertEqual(len(files), 3)
        self.assertIn("X10.000 Y80.000", next(f for f in files if "0000ff" in f.name).read_text())

    def test_the_pen_never_moves_off_while_down(self):
        _, _, text = self.art('<text x="20" y="50" font-size="20">Hi</text>', "--shade", "true")
        down = False
        for line in text.splitlines():
            if line.startswith("G1 Z"):
                down = line.startswith("G1 Z-1")
            elif line.startswith("G0"):
                self.assertFalse(down, line)
            elif line.startswith("G1 X"):
                self.assertTrue(down, line)


class OneLine(ConverterTest):
    CONVERTER = "image_to_one_line_gcode.py"

    def photo(self):
        """Left half dark, right half light, twice as wide as high."""
        image = Image.new("L", (200, 100), 200)
        image.paste(20, (0, 0, 100, 100))
        path = self.dir / "in.png"
        image.save(path)
        return path

    def ink(self, lines, x0, x1):
        return sum(math.dist(m["start"], m["end"]) for m in lines
                   if x0 <= (m["start"][0] + m["end"][0]) / 2 < x1)

    def check(self, *options):
        lines, _, text = self.plot(self.CONVERTER, self.photo(), "--width-mm", 100,
                                   "--origin-x", 10, "--contrast", 1, *options)
        self.assertEqual(text.count("; Pen down\n"), 1)
        for m in lines:
            for x, y in (m["start"], m["end"]):
                self.assertTrue(9.99 <= x <= 110.01 and -0.01 <= y <= 50.01, (x, y))
        return lines

    def test_wandering_line(self):
        lines = self.check("--points", 1000)
        self.assertGreater(self.ink(lines, 10, 60), 5 * self.ink(lines, 60, 111))
        # Points spread evenly are at most 1.07 * sqrt(area / n) apart (honeycomb), so
        # a line that always goes to a neighbour is about n times that.
        self.assertLess(self.ink(lines, 0, 111), 1.07 * math.sqrt(1000 * 50 * 50))

    def test_invert(self):
        lines = self.check("--points", 1000, "--invert", "true")
        self.assertGreater(self.ink(lines, 60, 111), 5 * self.ink(lines, 10, 60))

    def test_spiral(self):
        lines = self.check("--spiral", "true")
        self.assertGreater(self.ink(lines, 35, 60), 1.3 * self.ink(lines, 60, 85))
        self.assertTrue(all(math.dist(m["end"], (60, 25)) <= 25.01 for m in lines))

    def test_maze_is_one_line_through_the_dark_part(self):
        for pattern in (1, 2, 3, 4):
            with self.subTest(pattern):
                lines = self.check("--maze", "true", "--maze-cell", 5, "--maze-pattern", pattern)
                self.assertEqual(self.ink(lines, 60, 111), 0)
                # 10 x 10 cells: every quarter of a cell once, 2.5 mm further each time
                self.assertAlmostEqual(self.ink(lines, 0, 60), 4 * 100 * 2.5, places=2)
                self.assertEqual(lines[0]["start"], lines[-1]["end"])
                dots = set()
                for m in lines:
                    n = round(math.dist(m["start"], m["end"]) / 2.5)
                    for i in range(n):
                        dots.add(tuple(round(a + (b - a) * i / n, 2) for a, b in zip(m["start"], m["end"])))
                self.assertEqual(len(dots), 400)        # so it never crosses itself

    def test_maze_walls(self):
        lines, _, _ = self.plot(self.CONVERTER, self.photo(), "--width-mm", 100, "--contrast", 1,
                                "--maze", "true", "--maze-walls", "true", "--maze-cell", 5)
        # 220 walls around 100 cells, and 99 of them opened
        self.assertAlmostEqual(self.ink(lines, -1, 101), (220 - 99) * 5, places=2)

    def test_maze_fills_every_dark_part(self):
        image = Image.new("L", (200, 100), 255)
        image.paste(0, (0, 0, 50, 100))
        image.paste(0, (150, 0, 200, 100))
        image.save(self.dir / "two.png")
        lines, _, text = self.plot(self.CONVERTER, self.dir / "two.png", "--width-mm", 100, "--maze", "true")
        self.assertEqual(text.count("; Pen down\n"), 2)
        self.assertAlmostEqual(self.ink(lines, 0, 50), self.ink(lines, 50, 101), delta=1)

    def test_same_photo_same_drawing(self):
        self.assertEqual(self.check("--points", 500), self.check("--points", 500))

    def test_empty_photo_says_so(self):
        path = self.dir / "white.png"
        Image.new("L", (50, 50), 255).save(path)
        run = subprocess.run([sys.executable, str(CONVERTERS / self.CONVERTER), str(path),
                              str(self.dir / "x.gcode")], capture_output=True, text=True)
        self.assertEqual(run.returncode, 1)
        self.assertIn("Nothing to draw", run.stderr)


class SPattern(ConverterTest):
    CONVERTER = "image_to_gcode_continuous_s.py"

    def picture(self, mode, size, colour, box=None):
        image = Image.new(mode, size, colour)
        if box:
            image.paste((0, 0, 0, 255), box)
        path = self.dir / "in.png"
        image.save(path)
        return path

    def waves(self, lines, x0, x1):
        """How high the waves are on the top line, between two places."""
        ys = [m["end"][1] for m in lines if x0 <= m["end"][0] <= x1 and m["end"][1] > 98.34]
        return max(ys) - min(ys)

    def test_black_is_equally_black_everywhere(self):
        black = self.picture("L", (50, 50), 0)
        for frequency, resolution in ((1, 2), (0.7, 2), (2, 2), (1, 10), (3, 0.5)):
            with self.subTest(frequency=frequency, resolution=resolution):
                lines, _, _ = self.plot(self.CONVERTER, black, "--frequency", frequency,
                                        "--resolution", resolution, "--max-amp", 0.8)
                for x in (2, 25, 50, 75, 94):
                    self.assertAlmostEqual(self.waves(lines, x, x + 4), 1.6, delta=0.01)

    def test_stays_on_the_page(self):
        lines, _, _ = self.plot(self.CONVERTER, self.picture("L", (50, 50), 0), "--width", 80)
        self.assertTrue(all(0 <= m["end"][0] <= 80 for m in lines))

    def test_transparent_is_paper(self):
        picture = self.picture("RGBA", (100, 100), (0, 0, 0, 0), (40, 0, 60, 100))
        lines, _, _ = self.plot(self.CONVERTER, picture)
        self.assertAlmostEqual(self.waves(lines, 5, 30), 0, delta=0.01)
        self.assertGreater(self.waves(lines, 45, 55), 1.5)


class Paths(unittest.TestCase):
    """The functions that make a plot shorter."""

    def test_simplify_stays_within_the_tolerance(self):
        rng = np.random.default_rng(1)
        for tolerance in (0.02, 0.05, 0.5):
            path = np.cumsum(rng.normal(size=(500, 2)) * 0.1, axis=0)
            short = simplify_path(path, tolerance)
            self.assertLess(len(short), len(path))
            np.testing.assert_array_equal(short[[0, -1]], path[[0, -1]])
            for point in path:
                a, ab = short[:-1], np.diff(short, axis=0)
                t = np.clip(((point - a) * ab).sum(1) / (ab ** 2).sum(1), 0, 1)
                nearest = np.hypot(*(a + t[:, None] * ab - point).T).min()
                self.assertLessEqual(nearest, tolerance + 1e-9)

    def test_simplify_keeps_what_matters(self):
        there_and_back = np.array([[0, 0], [10, 0], [5, 0]], float)
        self.assertEqual(len(simplify_path(there_and_back, 0.05)), 3)
        dot = np.array([[0, 0], [.01, .01], [.02, 0], [0, 0]], float)
        self.assertEqual(simplify_path(dot, 0.05).tolist(), [[0, 0], [.02, 0], [0, 0]])
        same_place = np.zeros((4, 2))
        self.assertEqual(len(simplify_path(same_place, 0.05)), 2)
        square = np.array([[0, 0], [9, 0], [9, 9], [0, 9], [0, 0]], float)
        np.testing.assert_array_equal(simplify_path(square, 0.05), square)

    def test_join(self):
        def lines(paths):
            """Every piece of line, whatever its direction."""
            return sorted(tuple(sorted((tuple(a), tuple(b))))
                          for p in paths for a, b in zip(p.tolist(), p[1:].tolist()))

        rng = np.random.default_rng(2)
        for _ in range(50):     # random lines on a small grid: they touch a lot
            paths = [rng.integers(0, 5, (rng.integers(2, 5), 2)).astype(float) for _ in range(12)]
            paths = [p for p in paths if (np.diff(p, axis=0) != 0).any(axis=1).all()]
            joined = join_touching_paths(paths)
            self.assertEqual(lines(joined), lines(paths))
            self.assertLess(len(joined), len(paths))
        dot = np.zeros((3, 2))
        self.assertEqual(len(join_touching_paths([dot])[0]), 2)
        self.assertEqual(join_touching_paths([]), [])

    def test_order_draws_everything_once_both_ways(self):
        lines = [np.array([[x, 0], [x, 100]], float) for x in range(10)]
        ordered = optimize_travel_order(lines)
        self.assertEqual(sorted(sorted(map(tuple, p)) for p in ordered),
                         sorted(sorted(map(tuple, p)) for p in lines))
        self.assertEqual(travel_length(ordered), 9)
        self.assertEqual(optimize_travel_order([]), [])


class Hatching(unittest.TestCase):
    def test_no_step_across_a_narrow_notch(self):
        """A notch between two lines: the pen steps on the other side, or lifts."""
        right, left = [(20, 0.3), (12, 0.5), (20, 0.7)], [(0, 0.7), (8, 0.5), (0, 0.3)]
        for on_the_left, strokes in (([], 1), (left, 2)):
            corners = [(0, 0), (20, 0), *right, (20, 8), (0, 8), *on_the_left]
            shape = Shape([np.array(corners, float)])
            paths = shading(shape, spacing=2, angle=0)
            self.assertEqual(len(paths), strokes)
            self.assertEqual(sum(len(p) for p in paths), 8)     # four lines, all drawn
            for path in paths:
                middle = path[1:-1:2] * 0.75 + path[2::2] * 0.25
                inside = np.clip(middle, (0.01, 0), (19.99, 8))
                self.assertTrue(shape.contains(inside).all(), path)


class AwkwardFilesTest(ConverterTest):
    PATH = '<path d="M10 10H90V60" fill="none" stroke="black"/>'

    def size(self, text):
        down, _, _ = self.plot("svg_to_plotter_gcode.py", self.svg(text))
        xs = [p[0] for m in down for p in (m["start"], m["end"])]
        ys = [p[1] for m in down for p in (m["start"], m["end"])]
        return max(xs) - min(xs), max(ys) - min(ys)

    def test_svg_with_a_picture(self):
        w, h = self.size('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="100mm" height="100mm">'
                         f'<image width="9" height="9" href="x.png"/>{self.PATH}</svg>')
        self.assertAlmostEqual(w / h, 80 / 50, places=1)

    def test_svg_without_a_size(self):
        w, h = self.size(f'<svg xmlns="http://www.w3.org/2000/svg">{self.PATH}</svg>')
        self.assertAlmostEqual(w / h, 80 / 50, places=1)

    def test_16_bit_grey(self):
        """The same picture in 8 and 16 bits must give the same drawing."""
        grey = np.tile(np.linspace(0, 255, 64).astype(np.uint8), (64, 1))
        Image.fromarray(grey).save(self.dir / "8.png")
        Image.fromarray(grey.astype(np.uint16) * 257).save(self.dir / "16.png")
        for converter in ("png_to_plotter_gcode.py", "image_to_gcode_continuous_s.py"):
            with self.subTest(converter):
                draw = [[m["end"] for m in self.plot(converter, self.dir / f)[0]] for f in ("8.png", "16.png")]
                self.assertTrue(draw[0])
                self.assertEqual(*draw)

    def test_broken_files_say_so(self):
        for name, converter in (("bad.svg", "svg_to_plotter_gcode.py"), ("bad.png", "png_to_plotter_gcode.py"),
                                ("bad.png", "image_to_gcode_continuous_s.py")):
            with self.subTest(converter):
                (self.dir / name).write_text("<svg")
                run = subprocess.run([sys.executable, str(CONVERTERS / converter), str(self.dir / name),
                                      str(self.dir / "out.gcode")], capture_output=True, text=True, timeout=60)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn("ERROR: Could not read", run.stderr)
                self.assertNotIn("Traceback", run.stderr)


if __name__ == "__main__":
    unittest.main()
