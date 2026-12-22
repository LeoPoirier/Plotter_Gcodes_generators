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
matplotlib.use("Agg")
from Gcode_viewer_generator import parse_gcode

sys.path.insert(0, str(CONVERTERS))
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


class OneLine(ConverterTest):
    CONVERTER = "image_to_one_line_gcode.py"

    def photo(self):
        """Left half dark, right half light, twice as wide as high."""
        from PIL import Image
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

    def test_same_photo_same_drawing(self):
        self.assertEqual(self.check("--points", 500), self.check("--points", 500))

    def test_empty_photo_says_so(self):
        from PIL import Image
        path = self.dir / "white.png"
        Image.new("L", (50, 50), 255).save(path)
        run = subprocess.run([sys.executable, str(CONVERTERS / self.CONVERTER), str(path),
                              str(self.dir / "x.gcode")], capture_output=True, text=True)
        self.assertEqual(run.returncode, 1)
        self.assertIn("Nothing to draw", run.stderr)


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


if __name__ == "__main__":
    unittest.main()
