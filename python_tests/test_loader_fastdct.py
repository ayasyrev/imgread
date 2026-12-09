"""The optional native IDCT is local to one Loader and its process-owned handle."""

import io
import multiprocessing
import pickle
import warnings

import numpy as np
import pytest
from PIL import Image

import imgread
from imgread._loader_pickle import rebuild
from loader_process_probe import process_probe
from test_beta_contract import encode
from test_resource_limits import oversized

HAS_TURBOJPEG = "turbojpeg" in imgread.supported_backends()
requires_turbojpeg = pytest.mark.skipif(not HAS_TURBOJPEG, reason="requires TurboJPEG")


def textured_jpeg(mode="RGB", **options):
    shape = (43, 37, 3) if mode == "RGB" else (43, 37)
    pixels = np.random.default_rng(9).integers(0, 256, shape, np.uint8)
    stream = io.BytesIO()
    Image.fromarray(pixels).save(stream, format="JPEG", quality=98, **options)
    return stream.getvalue()


def test_fastdct_configuration():
    for invalid in (1, "true", None):
        with pytest.raises(TypeError):
            imgread.Loader(fastdct=invalid)
    for backend in ("auto", "turbojpeg", "image"):
        imgread.Loader(backend=backend, fastdct=False)
        if not HAS_TURBOJPEG or backend == "image":
            with pytest.raises(ValueError, match="TurboJPEG-enabled"):
                imgread.Loader(backend=backend, fastdct=True)
        else:
            imgread.Loader(backend=backend, fastdct=True)


def test_legacy_pickle():
    arguments = (None, "rgb", "uint8", "auto", "safe", 1048576)
    for loader in (rebuild(*arguments), imgread.Loader(), imgread.Loader(fastdct=False)):
        assert loader.__reduce_ex__(5)[1] == arguments
    if HAS_TURBOJPEG:
        assert imgread.Loader(fastdct=True).__reduce_ex__(5)[1] == arguments + (True,)


@requires_turbojpeg
@pytest.mark.parametrize("options", [
    {"subsampling": 2}, {"subsampling": 0}, {"progressive": True}, {"mode": "L"},
])
def test_pixel_modes_and_entry_points(tmp_path, options):
    data = textured_jpeg(**options)
    path = tmp_path / "texture.jpg"
    path.write_bytes(data)
    precise = imgread.Loader([path], fastdct=False)
    fast = imgread.Loader([path], fastdct=True)
    ordinary = imgread.load_numpy_from_bytes(data)
    accelerated = imgread.Loader(backend="turbojpeg", fastdct=True).decode(data)
    assert np.any(ordinary != accelerated)
    for loader, reference in ((precise, ordinary), (fast, accelerated), (precise, ordinary)):
        for pixels in (loader(path), loader[0], loader.decode(bytearray(data)),
                       pickle.loads(pickle.dumps(loader)).decode(data)):
            np.testing.assert_array_equal(pixels, reference)
            assert pixels.dtype == np.uint8
            assert pixels.flags.owndata and pixels.flags.writeable and pixels.flags.c_contiguous
            assert not np.shares_memory(pixels, reference)
    for flag, reference in ((False, ordinary), (True, accelerated)):
        np.testing.assert_array_equal(imgread.Loader(color="bgr", fastdct=flag).decode(data),
                                      reference[..., ::-1])


@requires_turbojpeg
@pytest.mark.parametrize("backend", ["auto", "turbojpeg"])
def test_fallback_and_recovery(backend):
    data = textured_jpeg()
    expected = imgread.Loader(backend="turbojpeg", fastdct=True).decode(data)
    assert np.any(expected != imgread.load_numpy_from_bytes(data))
    loader = imgread.Loader(backend=backend, fastdct=True)
    cmyk = encode("CMYK", "JPEG")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        np.testing.assert_array_equal(loader.decode(data), expected)
        with pytest.warns(RuntimeWarning, match="fell back"):
            result = loader.decode(cmyk)
        np.testing.assert_array_equal(result, imgread.Loader(backend="image").decode(cmyk))
        np.testing.assert_array_equal(loader.decode(data), expected)
        with pytest.raises(ValueError):
            loader.decode(oversized("JPEG"))
        with pytest.raises((ValueError, RuntimeError)):
            loader.decode(data[:12])
        np.testing.assert_array_equal(loader.decode(data), expected)


@requires_turbojpeg
@pytest.mark.parametrize("fmt", ["PNG", "TIFF"])
def test_non_jpeg_fallback(fmt):
    data = encode(fmt=fmt)
    expected = imgread.Loader(backend="image").decode(data)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        np.testing.assert_array_equal(imgread.Loader(fastdct=True).decode(data), expected)
        with pytest.warns(RuntimeWarning, match="only supports JPEG"):
            actual = imgread.Loader(backend="turbojpeg", fastdct=True).decode(data)
        np.testing.assert_array_equal(actual, expected)


@requires_turbojpeg
@pytest.mark.parametrize("method", [m for m in ("spawn", "fork") if m in multiprocessing.get_all_start_methods()])
@pytest.mark.parametrize("fastdct", [False, True])
def test_worker_inherits_setting(tmp_path, method, fastdct):
    path = tmp_path / "texture.jpg"
    path.write_bytes(textured_jpeg())
    process_probe(path, method, warm=True, buffer=True, fastdct=fastdct)
