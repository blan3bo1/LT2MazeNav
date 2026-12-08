# Third-party software in the LT2 Maze Nav builds

LT2 Maze Nav itself is under the MIT license (LICENSE). The packaged apps also contain these libraries, each under
its own license; the full license texts are at the links below.

| Component | License | Source |
|---|---|---|
| Python | PSF License | https://www.python.org/ |
| NumPy | BSD-3-Clause | https://numpy.org/ |
| SciPy | BSD-3-Clause | https://scipy.org/ |
| mss | MIT | https://github.com/BoboTiG/python-mss |
| windows-capture (Windows) | MIT | https://github.com/NiiightmareXD/windows-capture |
| Qt 6 / PySide6 (Windows, Linux) | LGPL-3.0 | https://www.qt.io/ , https://code.qt.io/ |
| python-xlib (Linux) | LGPL-2.1 | https://github.com/python-xlib/python-xlib |
| PyObjC (macOS) | MIT | https://github.com/ronaldoussoren/pyobjc |

Qt and python-xlib are LGPL: they are shipped as separate, unmodified shared libraries / modules inside the app
folder, so you can replace them with your own builds; their source code is available at the links above.

## Map of Lumberland

The whole-Lumberland map (`data/worldmap.jpg`) is the top-down map from the Lumber Tycoon 2 Wiki
(https://lumber-tycoon-2.fandom.com/wiki/File:MapLumberland2025.png, by Trainsparency), scaled and lined up with game
coordinates, used under CC BY-SA 3.0 (https://creativecommons.org/licenses/by-sa/3.0/). The place names and positions
in `data/world_places.json` come from the wiki's interactive map (https://lumber-tycoon-2.fandom.com/wiki/Map:Lumberland),
under the same license. Both changed files are shared under CC BY-SA 3.0 too.
