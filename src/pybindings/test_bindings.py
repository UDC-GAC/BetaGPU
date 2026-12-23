"""Tests of the Python module. Run with ctest, or: PYTHONPATH=build python src/pybindings/test_bindings.py"""
import ctypes
import math
import threading
import unittest

import numpy as np

import BetaDistCuda as bc

CUDA_DLPACK_DEVICE = 2


def pdf(x, a, b):
    ln_norm = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    return np.exp(ln_norm + (a - 1) * np.log(x) + (b - 1) * np.log1p(-x))


class GpuArray:
    """Minimal GPU array, as other packages would provide (CuPy and PyTorch may not be installed)."""

    _cuda = None

    def __init__(self, data, read_only=False, strides=None):
        bc.beta_pdf_cuda([0.5], 1, 1)  # makes the module create its CUDA context
        if GpuArray._cuda is None:
            cuda = ctypes.CDLL("libcuda.so.1")
            context = ctypes.c_void_p()
            assert cuda.cuInit(0) == 0
            assert cuda.cuDevicePrimaryCtxRetain(ctypes.byref(context), 0) == 0
            assert cuda.cuCtxSetCurrent(context) == 0
            GpuArray._cuda = cuda
        data = np.ascontiguousarray(data)
        self.shape, self.typestr, self.size, self.host_type = data.shape, data.dtype.str, data.nbytes, data.dtype
        self.read_only, self.strides = read_only, strides
        self.pointer = ctypes.c_uint64()
        assert self._cuda.cuMemAlloc_v2(ctypes.byref(self.pointer), ctypes.c_size_t(self.size)) == 0
        assert self._cuda.cuMemcpyHtoD_v2(self.pointer, ctypes.c_void_p(data.ctypes.data), ctypes.c_size_t(self.size)) == 0

    def numpy(self):
        out = np.empty(self.shape, self.host_type)
        assert self._cuda.cuMemcpyDtoH_v2(ctypes.c_void_p(out.ctypes.data), self.pointer, ctypes.c_size_t(self.size)) == 0
        return out

    def __del__(self):
        self._cuda.cuMemFree_v2(self.pointer)

    @property
    def __cuda_array_interface__(self):
        return {"shape": self.shape, "typestr": self.typestr, "version": 3, "strides": self.strides,
                "data": (self.pointer.value, self.read_only), "stream": 1}


class DlpackOnly:
    """Hides everything but DLPack, like a PyTorch tensor."""

    def __init__(self, array):
        self._array = array

    def __dlpack_device__(self):
        return self._array.__dlpack_device__()

    def __dlpack__(self, stream=None):
        return self._array.__dlpack__(stream=stream)


class CpuArrays(unittest.TestCase):
    x = np.random.default_rng(1).random(10007)

    def test_values(self):
        np.testing.assert_allclose(bc.beta_pdf_cuda(self.x, 9.34, 11.34), pdf(self.x, 9.34, 11.34), rtol=1e-12)
        cdf = self.x**2 * (6 - 8 * self.x + 3 * self.x**2)  # Beta(2, 3)
        np.testing.assert_allclose(bc.beta_cdf_cuda(self.x, 2, 3), cdf, rtol=1e-12)
        np.testing.assert_allclose(bc.beta_cdf_cuda_GPU_CPU(self.x, 2, 3), cdf, rtol=1e-12)
        single = self.x.astype(np.float32)
        np.testing.assert_allclose(bc.beta_pdf_cuda_f(single, 2.5, 3), pdf(single.astype(float), 2.5, 3), rtol=2e-5)

    def test_types_and_shapes(self):
        y = bc.beta_pdf_cuda(self.x, 2, 3)
        self.assertIsInstance(y, np.ndarray)
        self.assertEqual(y.dtype, np.float64)
        self.assertEqual(bc.beta_pdf_cuda_f(self.x, 2, 3).dtype, np.float32)
        self.assertEqual(bc.beta_pdf_cuda([0.1, 0.2], 2, 3).shape, (2,))
        self.assertEqual(bc.beta_pdf_cuda(0.1, 2, 3).shape, ())
        self.assertEqual(bc.beta_pdf_cuda([], 2, 3).shape, (0,))
        cube = self.x[:60].reshape(3, 4, 5)
        np.testing.assert_array_equal(bc.beta_cdf_cuda(cube, 2, 3), bc.beta_cdf_cuda(self.x[:60], 2, 3).reshape(3, 4, 5))
        np.testing.assert_array_equal(bc.beta_pdf_cuda(cube.T, 2, 3), bc.beta_pdf_cuda(cube, 2, 3).T)
        np.testing.assert_array_equal(bc.beta_pdf_cuda(self.x[::3], 2, 3), bc.beta_pdf_cuda(self.x, 2, 3)[::3])

    def test_several_distributions(self):
        alpha, beta = np.array([0.5, 2, 30]), np.array([0.7, 3, 11])
        for f in (bc.beta_pdf_cuda, bc.beta_pdf_cuda_f, bc.beta_cdf_cuda, bc.beta_cdf_cuda_GPU_CPU):
            y = f(self.x, alpha, beta)
            self.assertEqual(y.shape, (3, self.x.size))
            for i in range(3):
                np.testing.assert_array_equal(y[i], f(self.x, alpha[i], beta[i]))
        np.testing.assert_array_equal(bc.beta_pdf_cuda(self.x, alpha, 3), bc.beta_pdf_cuda(self.x, alpha, [3, 3, 3]))
        self.assertEqual(bc.beta_pdf_cuda(self.x, [2], [3]).shape, (1, self.x.size))
        self.assertEqual(bc.beta_pdf_cuda(self.x, [], []).shape, (0, self.x.size))

    def test_out(self):
        y = np.empty_like(self.x)
        self.assertIs(bc.beta_pdf_cuda(self.x, 2, 3, out=y), y)
        np.testing.assert_array_equal(y, bc.beta_pdf_cuda(self.x, 2, 3))
        with self.assertRaises(ValueError):
            bc.beta_pdf_cuda(self.x, 2, 3, out=np.empty(5))
        with self.assertRaises(TypeError):
            bc.beta_pdf_cuda(self.x, 2, 3, out=np.empty(self.x.size, np.float32))
        y.flags.writeable = False
        with self.assertRaises(ValueError):
            bc.beta_pdf_cuda(self.x, 2, 3, out=y)

    def test_invalid_input_does_not_abort(self):
        for a, b in ((-1, 2), (0, 2), (2, float("nan")), (float("inf"), 2)):
            for f in (bc.beta_pdf_cuda, bc.beta_pdf_cuda_f, bc.beta_cdf_cuda, bc.beta_cdf_cuda_GPU_CPU):
                self.assertTrue(np.isnan(f([-1.0, 0.0, 0.3, 1.0, 2.0], a, b)).all())
        with self.assertRaises(ValueError):
            bc.beta_pdf_cuda(self.x, [1, 2], [1, 2, 3])
        with self.assertRaises(ValueError):
            bc.beta_pdf_cuda(self.x, [[1, 2]], 1)

    def test_threads(self):
        results = [None] * 6
        def work(i):
            for _ in range(10):
                results[i] = bc.beta_cdf_cuda(self.x, i + 1, 2)
        threads = [threading.Thread(target=work, args=(i,)) for i in range(6)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        for i in range(6):
            np.testing.assert_array_equal(results[i], bc.beta_cdf_cuda(self.x, i + 1, 2))

    def test_release_memory(self):
        before = bc.beta_pdf_cuda(self.x, 2, 3)
        bc.release_memory()
        np.testing.assert_array_equal(bc.beta_pdf_cuda(self.x, 2, 3), before)


class GpuArrays(unittest.TestCase):
    x = np.random.default_rng(2).random((7, 1001))

    def test_result_stays_on_gpu(self):
        gpu_x = GpuArray(self.x)
        for f in (bc.beta_pdf_cuda, bc.beta_cdf_cuda):
            y = f(gpu_x, 2.5, 3)
            self.assertIsInstance(y, bc.DeviceArray)
            self.assertEqual((y.shape, y.dtype), (self.x.shape, "float64"))
            np.testing.assert_array_equal(y.numpy(), f(self.x, 2.5, 3))
        single = self.x.astype(np.float32)
        np.testing.assert_array_equal(bc.beta_pdf_cuda_f(GpuArray(single), 2.5, 3).numpy(), bc.beta_pdf_cuda_f(single, 2.5, 3))

    def test_several_distributions(self):
        for f in (bc.beta_pdf_cuda, bc.beta_cdf_cuda):
            y = f(GpuArray(self.x), [0.5, 30], [2, 3])
            self.assertEqual(y.shape, (2, 7, 1001))
            np.testing.assert_allclose(y.numpy(), f(self.x, [0.5, 30], [2, 3]), rtol=1e-12)

    def test_protocols(self):
        # The result can be used as input through both protocols
        y = bc.beta_cdf_cuda(GpuArray(self.x), 2, 3)
        expected = bc.beta_cdf_cuda(bc.beta_cdf_cuda(self.x, 2, 3), 4, 5)
        self.assertEqual(y.__dlpack_device__()[0], CUDA_DLPACK_DEVICE)
        np.testing.assert_array_equal(bc.beta_cdf_cuda(y, 4, 5).numpy(), expected)
        for _ in range(50):  # also exercises the capsule destructors
            y.__dlpack__()
            np.testing.assert_array_equal(bc.beta_cdf_cuda(DlpackOnly(y), 4, 5).numpy(), expected)

    def test_out(self):
        out = GpuArray(np.zeros_like(self.x))
        self.assertIs(bc.beta_pdf_cuda(GpuArray(self.x), 2, 3, out=out), out)
        np.testing.assert_array_equal(out.numpy(), bc.beta_pdf_cuda(self.x, 2, 3))
        with self.assertRaises(TypeError):
            bc.beta_pdf_cuda(GpuArray(self.x), 2, 3, out=np.empty_like(self.x))
        with self.assertRaises(ValueError):
            bc.beta_pdf_cuda(GpuArray(self.x), 2, 3, out=GpuArray(np.zeros(3)))
        with self.assertRaises(ValueError):
            bc.beta_pdf_cuda(GpuArray(self.x), 2, 3, out=GpuArray(self.x, read_only=True))

    def test_unsupported(self):
        with self.assertRaises(TypeError):
            bc.beta_pdf_cuda(GpuArray(self.x.astype(np.float32)), 2, 3)
        with self.assertRaises(TypeError):
            bc.beta_cdf_cuda_GPU_CPU(GpuArray(self.x), 2, 3)
        with self.assertRaises(ValueError):
            bc.beta_pdf_cuda(GpuArray(self.x, strides=(8, 56)), 2, 3)


if __name__ == "__main__":
    unittest.main()
