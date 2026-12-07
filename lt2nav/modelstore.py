"""The pose networks the overlay can use: registry, safe loading, verified download.

Release format: ONNX with float16 weights (tools/export_onnx.py), run with ONNX Runtime. Like safetensors, ONNX is
plain data (protobuf): loading it can't run code. Every file is checked against the SHA-256 pinned below before it
is used, whether it was downloaded or shipped; a file that doesn't match is refused (and a bad download deleted).

In a source checkout the PyTorch formats still work too: float16 safetensors (tools/export_model.py, also pinned)
and training checkpoints (.pt pickles, loaded with weights_only=True). Packaged builds only load the ONNX files.
"""
import hashlib
import os
import ssl
import tempfile
import urllib.request
from pathlib import Path

from .paths import FROZEN, USER_MODELS, model_search_dirs

FORMAT = "lt2nav-posenet-1"            # safetensors header

# Public download location for the model files (release assets on GitHub). The URL is fixed at build time and
# the files are verified by hash, so a changed or tampered file can't be loaded even if the host were compromised.
DOWNLOAD_BASE = os.environ.get("LT2_MODEL_URL",
                               "https://github.com/lt2wiki/LT2MazeNav/releases/download/models-2/")

# key: (menu label, release file (.onnx), sha256, PyTorch file used in a source checkout without the release file)
MODELS = {
    "v2": ("Standard (recommended)", "bev_v2.f16.onnx",
           "60bb928efee5f5f49e0e942e8bce542c9a4058cb2f74448cb8d224b487c1c6d5", "bev_v2.pt"),
    "v3": ("Entrance-tuned (experimental)", "bev_entr.f16.onnx",
           "ad6a9d038b3c240dafe5cc046c057e2be641f5f2c583d0c49fd55ff733af5f2f", "bev_entr.pt"),
}
# float16 safetensors (models-1 release, used by v0.1.x and by the ONNX export)
SAFETENSORS = {
    "bev_v2.f16.safetensors": "21ce7e5adf619dc9fcb4cdf20b7f7c40a317977c5559cd0d56082fc99f7d9daa",
    "bev_entr.f16.safetensors": "ba3b425b406f1253689755f376367d2e2876a7795e786f4b729950ffb7f1eb88",
}
DEFAULT_MODEL = "v2"
_ACTIVE = USER_MODELS / "active.txt"


class ModelError(RuntimeError):
    pass


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def verify(path):
    """Raise ModelError unless the file's SHA-256 matches its pin."""
    path = Path(path)
    digest = next((m[2] for m in MODELS.values() if m[1] == path.name), None) or SAFETENSORS.get(path.name)
    if digest is None:
        raise ModelError(f"{path.name} is not a known model file")
    if sha256(path) != digest:
        raise ModelError(f"{path.name} failed its checksum; delete it and restart to download it again")


def find(k):
    """Path of a usable file for model k (verified release file, or a dev checkpoint), or None."""
    _, fname, digest, dev = MODELS[k]
    for d in model_search_dirs():
        p = d / fname
        if p.exists():
            return p
    if not FROZEN:
        st = dev.replace(".pt", ".f16.safetensors")
        for name in (st, dev):
            for d in model_search_dirs():
                if (d / name).exists():
                    return d / name
    return None


def active_model():
    try:
        k = _ACTIVE.read_text().strip()
    except OSError:
        k = DEFAULT_MODEL
    return k if k in MODELS else DEFAULT_MODEL


def set_active_model(k):
    _ACTIVE.parent.mkdir(parents=True, exist_ok=True)
    _ACTIVE.write_text(k + "\n")


def _ssl_context():
    try:
        import certifi                      # packaged builds ship certifi's CA list (no system Python certs)
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:  # noqa: BLE001
        return ssl.create_default_context()


def download(k, progress=None, timeout=30):
    """Fetch model k into the user folder, verifying its SHA-256. progress(fraction) is called as it goes."""
    _, fname, digest, _ = MODELS[k]
    url = DOWNLOAD_BASE.rstrip("/") + "/" + fname
    if not url.startswith("https://"):
        raise ModelError("refusing a non-HTTPS model URL")
    USER_MODELS.mkdir(parents=True, exist_ok=True)
    dst = USER_MODELS / fname
    fd, tmp = tempfile.mkstemp(dir=USER_MODELS, suffix=".part")
    h = hashlib.sha256()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "lt2nav"})
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as r, os.fdopen(fd, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            got = 0
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b); h.update(b); got += len(b)
                if total > 400_000_000 or got > 400_000_000:
                    raise ModelError("model download is unexpectedly large")
                if progress and total:
                    progress(got / total)
        if h.hexdigest() != digest:
            raise ModelError("downloaded model failed its checksum (not using it)")
        os.replace(tmp, dst)
        return dst
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def ensure(k, progress=None):
    """Path of model k, downloading it first if needed."""
    p = find(k)
    return p if p is not None else download(k, progress)


def load_checkpoint(path):
    """(state_dict as float32 tensors, n_cells, arch) from a release file or a dev checkpoint."""
    import torch
    path = Path(path)
    if path.suffix == ".safetensors":
        verify(path)
        from safetensors import safe_open
        sd = {}
        with safe_open(str(path), framework="pt") as f:
            meta = f.metadata() or {}
            if meta.get("format") != FORMAT:
                raise ModelError(f"{path.name}: unknown model format")
            for name in f.keys():
                t = f.get_tensor(name)
                sd[name] = t.float() if t.is_floating_point() else t
        return sd, int(meta["n_cells"]), meta.get("arch", "resnet34")
    if FROZEN:
        raise ModelError("packaged builds only load the verified .onnx models")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    return ck["model"], int(ck["n_cells"]), ck.get("arch", "resnet34")
