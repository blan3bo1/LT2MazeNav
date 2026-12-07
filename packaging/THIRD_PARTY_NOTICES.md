# Third-party software in the LT2 Maze Nav builds

LT2 Maze Nav itself is under the MIT license (LICENSE). The packaged apps also contain these libraries, each under
its own license; the full license texts are at the links below.

| Component | License | Source |
|---|---|---|
| Python | PSF License | https://www.python.org/ |
| PyTorch, torchvision | BSD-3-Clause | https://github.com/pytorch/pytorch |
| NumPy | BSD-3-Clause | https://numpy.org/ |
| SciPy | BSD-3-Clause | https://scipy.org/ |
| OpenCV (opencv-python-headless) | Apache-2.0 | https://github.com/opencv/opencv-python |
| Pillow | MIT-CMU | https://python-pillow.org/ |
| safetensors | Apache-2.0 | https://github.com/huggingface/safetensors |
| certifi | MPL-2.0 | https://github.com/certifi/python-certifi |
| mss | MIT | https://github.com/BoboTiG/python-mss |
| Qt 6 / PySide6 (Windows, Linux) | LGPL-3.0 | https://www.qt.io/ , https://code.qt.io/ |
| python-xlib (Linux) | LGPL-2.1 | https://github.com/python-xlib/python-xlib |
| PyObjC (macOS) | MIT | https://github.com/ronaldoussoren/pyobjc |

Qt and python-xlib are LGPL: they are shipped as separate, unmodified shared libraries / modules inside the app
folder, so you can replace them with your own builds; their source code is available at the links above.
