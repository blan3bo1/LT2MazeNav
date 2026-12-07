# Third-party software in the LT2 Maze Nav builds

LT2 Maze Nav itself is under the MIT license (LICENSE). The packaged apps also contain these libraries, each under
its own license; the full license texts are at the links below.

| Component | License | Source |
|---|---|---|
| Python | PSF License | https://www.python.org/ |
| ONNX Runtime | MIT | https://github.com/microsoft/onnxruntime |
| NumPy | BSD-3-Clause | https://numpy.org/ |
| SciPy | BSD-3-Clause | https://scipy.org/ |
| certifi | MPL-2.0 | https://github.com/certifi/python-certifi |
| mss | MIT | https://github.com/BoboTiG/python-mss |
| windows-capture (Windows) | MIT | https://github.com/NiiightmareXD/windows-capture |
| Qt 6 / PySide6 (Windows, Linux) | LGPL-3.0 | https://www.qt.io/ , https://code.qt.io/ |
| python-xlib (Linux) | LGPL-2.1 | https://github.com/python-xlib/python-xlib |
| PyObjC (macOS) | MIT | https://github.com/ronaldoussoren/pyobjc |

Qt and python-xlib are LGPL: they are shipped as separate, unmodified shared libraries / modules inside the app
folder, so you can replace them with your own builds; their source code is available at the links above.
