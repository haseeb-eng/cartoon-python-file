# Pikachu Turtle Art

![Python Version](https://img.shields.io/badge/python-3.x-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Dependencies](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen.svg)
![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)

A Python `turtle` graphics script that draws a stylized Pikachu wearing a red-and-charcoal cap with a green emblem.

## Features

- **Vector-style turtle drawing:** Uses arcs, heading angles, and filled shapes (`begin_fill` / `end_fill`) to render Pikachu's body, ears, limbs, lightning-shaped tail, and brown tail base.
- **Facial details:** Draws shaded eyes with highlights, a mouth with tongue and nose lines, and red cheeks.
- **Cap & emblem:** Adds a `#CD0000` cap, `#444444` brim/accent section, and `#228B22` green markings.
- **Drag coordinate helper:** Binds `ondrag` to `get_position(x, y)` to print coordinates while dragging the turtle.

## Requirements

- **Python 3** (standard library only; uses the built-in `turtle` module—no `pip install` required).
- A desktop/GUI environment capable of opening a Tkinter `turtle` window (on some Linux distributions, you may need `python3-tk`).

## Usage

Save the script (for example as `pikachu.py`) and run:

```bash
python3 pikachu.py
```

Or, if executable:

```bash
chmod +x pikachu.py
./pikachu.py
```

## Project Structure

- `get_position(x, y)` — Moves the module-level `turtle` cursor and prints drag coordinates to stdout.
- `Pikachu` — Encapsulates the drawing turtle (`self.t`) and methods for each part:
  - `body()` — Main yellow silhouette, hand lines, tail, tail pattern, and orchestration calls to facial/cap methods.
  - `cap(x, y)` — Draws the cap and green emblem.
  - `mouth(x, y)` — Draws lips, tongue, and nose segment.
  - `left_cheek(x, y)` / `right_cheek(x, y)` — Draws the red cheeks.
  - `color_left_ear(x, y)` / `color_right_ear(x, y)` — Fills the black ear tips.
  - `left_eye(x, y)` / `right_eye(x, y)` — Draws irises, pupils, and catchlights.
  - `no_trace_goto(x, y)` — Moves without drawing a connecting line.
- `main()` — Configures the canvas (`800x600` screensize, title `"Pikachu"`), runs `Pikachu().start()`, and starts `turtle.mainloop()`.

## Notes & Known Quirks

- **Tracer calls:** `left_cheek` and `right_cheek` toggle `turtle.tracer(False)` / `turtle.tracer(True)` on the module-level screen rather than `self.t.getscreen()`.
- **Drag callback target:** `get_position` moves the module-level `turtle` rather than `self.t`, and `ondrag` is only active while the turtle is visible (before `t.hideturtle()`).
- **Hardcoded offsets:** A few sub-features (such as tongue and nose coordinates inside `mouth`) use fixed coordinates rather than `x` and `y`.

## Contributing

Contributions are welcome! If you'd like to add a new character or scene drawn with Python's `turtle` module:

1. **Fork** this repository and create a new branch (e.g., `git checkout -b add-squirtle`).
2. **Add your script** as a standalone Python file using lowercase snake_case (e.g., `squirtle.py`).
3. **Stick to the standard library** (`turtle`, `math`, etc.) so others can run it without installing extra packages.
4. **Keep it runnable** with an `if __name__ == '__main__':` block that sets a clear window title and ends with `turtle.mainloop()`.
5. **Open a Pull Request** with a brief description of your drawing (a screenshot of the final output is a great bonus!).

## License

This project is licensed under the **MIT License**.

```text
MIT License

Copyright (c) 2026 [Your Name]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```