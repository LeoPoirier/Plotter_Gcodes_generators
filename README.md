# Plotter G-code generators

Turns pictures and drawings into G-code for a pen plotter, from one window.

![The same picture with every photo converter](examples/photo_converters.png)

## Start

```bash
python -m venv .venv
.venv/bin/python -m pip install -r REQUIREMENTS
./run_plotter.sh
```

**On a network drive,** create the environment in `~/.local/share/plotter-gcodes/venv` instead of `.venv`, and start with `bash run_plotter.sh`.

On Windows, install the requirements and double-click `run_plotter.bat`. SVG files also need the Cairo library there.

Choose a converter, choose a file, press **Generate G-code**, then look at the result with the preview before you plot it. The program remembers your last settings.

## Converters

| Converter | For | |
|---|---|---|
| Continuous S-Pattern | Photos | Horizontal lines that wave where the photo is dark. No pen lifts |
| Photo in One Line | Photos | One wandering line, a spiral, or a maze. No pen lifts, except between separate parts of a maze |
| Image to Plotter | Photos, logos | Outlines and hatching |
| SVG to Plotter | SVG | Every path of the drawing, with optional hatching |
| SVG Artwork | SVG | What a browser shows: text, colours, shading, no hidden lines |

![SVG Artwork](Src/Gcode_converters/svg_artwork_to_plotter_gcode.png)

## The G-code

Millimetres, absolute positions. A file starts with `G28` (home), and ends at X0 Y0 with the motors off (`M18`). The pen moves up and down with Z: set *Pen Up Z* and *Pen Down Z* for your plotter. S-Pattern is the exception, it never moves Z: put the pen down yourself.

**Plots taking longer than expected?** Many plotters need a moment for every move, however short. Raise *Simplify Tolerance* to make fewer of them. Lifting the pen takes even longer, so hatching is drawn in long strokes: at the border the pen steps to the next line.

## Add a converter

Drop a Python file into `Src/Gcode_converters/` and it appears in the menu. See the [guide](docs/converter-guide.md).

```bash
.venv/bin/python -m unittest discover tests     # test all converters
```
