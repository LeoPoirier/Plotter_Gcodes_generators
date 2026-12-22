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
matplotlib.use("Agg")
from Gcode_viewer_generator import parse_gcode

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


class SPattern(ConverterTest):
    CONVERTER = "Gcode_converters_image_to_gcode_continous_s.py"

    def picture(self, mode, size, colour, box=None):
        from PIL import Image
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


if __name__ == "__main__":
    unittest.main()
