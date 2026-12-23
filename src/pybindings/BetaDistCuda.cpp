// Python module BetaDistCuda.
//
// CPU arrays (NumPy, lists...) use the HOST functions of the library, directly on the NumPy buffers.
// GPU arrays (CuPy, PyTorch...) use the DEVICE functions, and the result stays on the GPU. They are
// recognised by the __cuda_array_interface__ and DLPack protocols, so none of those packages is needed.

#include "beta_cuda/BetaDistCuda.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

using Shape = std::vector<py::ssize_t>;

/* --------------- DLPack structures (https://github.com/dmlc/dlpack, ABI before 1.0) --------------- */

namespace dlpack {

constexpr std::int32_t CUDA_DEVICE = 2;
constexpr std::uint8_t FLOAT_CODE = 2;

struct Device { std::int32_t type; std::int32_t id; };
struct DataType { std::uint8_t code; std::uint8_t bits; std::uint16_t lanes; };
struct Tensor {
    void *data;
    Device device;
    std::int32_t ndim;
    DataType dtype;
    std::int64_t *shape;
    std::int64_t *strides; // in elements, null if contiguous
    std::uint64_t byte_offset;
};
struct ManagedTensor {
    Tensor tensor;
    void *context;
    void (*deleter)(ManagedTensor *);
};

} // namespace dlpack

/* --------------- Helpers --------------- */

static void check(cudaError_t code, const char *action) {
    if (code != cudaSuccess)
        throw std::runtime_error(std::string("BetaDistCuda: ") + action + " failed: " + cudaGetErrorString(code));
}

static size_t count(const Shape &shape) {
    size_t total = 1;
    for (py::ssize_t n : shape) total *= static_cast<size_t>(n);
    return total;
}

template <typename T> constexpr const char *type_name() { return sizeof(T) == 8 ? "float64" : "float32"; }

// Switches to a GPU and back
class UseDevice {
public:
    explicit UseDevice(int device) {
        check(cudaGetDevice(&previous), "selecting the GPU");
        if (device != previous) check(cudaSetDevice(device), "selecting the GPU");
    }
    ~UseDevice() { cudaSetDevice(previous); }
    UseDevice(const UseDevice &) = delete;
    UseDevice &operator=(const UseDevice &) = delete;
private:
    int previous = 0;
};

static std::shared_ptr<void> gpu_alloc(size_t bytes) {
    void *data = nullptr;
    if (bytes > 0) check(cudaMalloc(&data, bytes), "allocating GPU memory");
    return std::shared_ptr<void>(data, [](void *p) { if (p) cudaFree(p); });
}

/* --------------- Result on the GPU --------------- */

struct DeviceArray {
    std::shared_ptr<void> memory;
    Shape shape;
    size_t item_bytes;
    int device;

    std::string dtype() const { return item_bytes == 8 ? "float64" : "float32"; }

    py::dict cuda_array_interface() const {
        py::dict d;
        d["shape"] = py::tuple(py::cast(shape));
        d["typestr"] = item_bytes == 8 ? "<f8" : "<f4";
        d["data"] = py::make_tuple(reinterpret_cast<std::uintptr_t>(memory.get()), false);
        d["strides"] = py::none();
        d["version"] = 3; // no "stream": the work is already finished
        return d;
    }

    py::capsule to_dlpack() const {
        struct Context {
            dlpack::ManagedTensor managed;
            std::shared_ptr<void> memory;
            std::vector<std::int64_t> shape;
        };
        auto *context = new Context{{}, memory, {shape.begin(), shape.end()}};
        dlpack::Tensor &t = context->managed.tensor;
        t.data = memory.get();
        t.device = {dlpack::CUDA_DEVICE, device};
        t.ndim = static_cast<std::int32_t>(shape.size());
        t.dtype = {dlpack::FLOAT_CODE, static_cast<std::uint8_t>(item_bytes * 8), 1};
        t.shape = context->shape.data();
        context->managed.context = context;
        context->managed.deleter = [](dlpack::ManagedTensor *m) { delete static_cast<Context *>(m->context); };

        // Whoever takes the tensor renames the capsule and becomes responsible for the deleter
        return py::capsule(&context->managed, "dltensor", [](PyObject *capsule) {
            if (PyCapsule_IsValid(capsule, "dltensor")) {
                auto *m = static_cast<dlpack::ManagedTensor *>(PyCapsule_GetPointer(capsule, "dltensor"));
                m->deleter(m);
            }
        });
    }

    py::array to_numpy() const {
        py::array result(item_bytes == 8 ? py::dtype::of<double>() : py::dtype::of<float>(), shape);
        void *to = result.mutable_data();
        const size_t bytes = count(shape) * item_bytes;
        if (bytes > 0) {
            py::gil_scoped_release release;
            check(cudaMemcpy(to, memory.get(), bytes, cudaMemcpyDeviceToHost), "copying from the GPU");
        }
        return result;
    }
};

/* --------------- GPU arrays of other packages --------------- */

struct GpuView {
    void *data = nullptr;
    Shape shape;
    int device = 0;
    bool read_only = false;
    std::shared_ptr<dlpack::ManagedTensor> tensor; // keeps DLPack memory alive
};

static bool is_gpu_array(const py::object &x) {
    if (py::hasattr(x, "__cuda_array_interface__")) return true;
    if (!py::hasattr(x, "__dlpack_device__")) return false;
    return x.attr("__dlpack_device__")().cast<py::tuple>()[0].cast<int>() == dlpack::CUDA_DEVICE;
}

// strides are in units of 'item'
static void require_contiguous(const Shape &shape, const std::vector<std::int64_t> &strides, std::int64_t item) {
    std::int64_t expected = item;
    for (size_t i = shape.size(); i-- > 0;) {
        if (shape[i] > 1 && strides[i] != expected)
            throw py::value_error("GPU arrays must be C-contiguous");
        expected *= shape[i];
    }
}

template <typename T> GpuView view_gpu_array(const py::object &x) {
    GpuView view;
    bool right_type;

    if (py::hasattr(x, "__cuda_array_interface__")) {
        const py::dict d = x.attr("__cuda_array_interface__").cast<py::dict>();
        view.shape = d["shape"].cast<Shape>();
        right_type = d["typestr"].cast<std::string>() == (sizeof(T) == 8 ? "<f8" : "<f4");
        if (right_type && d.contains("strides") && !d["strides"].is_none())
            require_contiguous(view.shape, d["strides"].cast<std::vector<std::int64_t>>(), sizeof(T));
        const py::tuple data = d["data"].cast<py::tuple>();
        view.data = reinterpret_cast<void *>(data[0].cast<std::uintptr_t>());
        view.read_only = data[1].cast<bool>();
        // Work still queued on the stream of the array's owner
        if (d.contains("stream") && !d["stream"].is_none()) {
            const auto stream = reinterpret_cast<cudaStream_t>(d["stream"].cast<std::uintptr_t>());
            py::gil_scoped_release release;
            check(cudaStreamSynchronize(stream), "waiting for the input");
        }
    } else {
        const py::object capsule = x.attr("__dlpack__")();
        auto *m = static_cast<dlpack::ManagedTensor *>(PyCapsule_GetPointer(capsule.ptr(), "dltensor"));
        if (m == nullptr) throw py::error_already_set();
        PyCapsule_SetName(capsule.ptr(), "used_dltensor");
        view.tensor = std::shared_ptr<dlpack::ManagedTensor>(m, [](dlpack::ManagedTensor *t) { if (t->deleter) t->deleter(t); });

        const dlpack::Tensor &t = m->tensor;
        view.shape.assign(t.shape, t.shape + t.ndim);
        right_type = t.dtype.code == dlpack::FLOAT_CODE && t.dtype.bits == sizeof(T) * 8 && t.dtype.lanes == 1;
        if (t.strides != nullptr)
            require_contiguous(view.shape, {t.strides, t.strides + t.ndim}, 1);
        view.data = static_cast<char *>(t.data) + t.byte_offset;
    }

    if (!right_type)
        throw py::type_error(std::string("this function needs GPU arrays of type ") + type_name<T>());

    if (count(view.shape) > 0) {
        cudaPointerAttributes attributes;
        check(cudaPointerGetAttributes(&attributes, view.data), "checking a GPU array");
        if (attributes.type != cudaMemoryTypeDevice && attributes.type != cudaMemoryTypeManaged)
            throw py::value_error("the array is not in GPU memory");
        view.device = attributes.device;
    } else {
        check(cudaGetDevice(&view.device), "selecting the GPU");
    }
    return view;
}

/* --------------- Evaluation --------------- */

template <typename T> using ScalarFunction = void (*)(const T *, T *, T, T, unsigned long, Memory_Type);
template <typename T> using ArrayFunction = void (*)(const T *, T *, const T *, const T *, unsigned long, unsigned long, Memory_Type);
template <typename T> using NumpyArray = py::array_t<T, py::array::c_style | py::array::forcecast>;

template <typename T> struct Distributions {
    std::vector<T> alpha, beta;
    bool several; // false: two plain numbers, the result has the shape of x

    Distributions(const py::object &alpha_in, const py::object &beta_in) {
        const NumpyArray<T> a(alpha_in), b(beta_in);
        if (a.ndim() > 1 || b.ndim() > 1)
            throw py::value_error("alpha and beta must be numbers or 1-D arrays");
        several = a.ndim() == 1 || b.ndim() == 1;
        const size_t n = a.ndim() == 1 ? a.size() : b.size();
        if (a.ndim() == 1 && b.ndim() == 1 && a.size() != b.size())
            throw py::value_error("alpha and beta must have the same length");
        for (size_t i = 0; i < n; i++) {
            alpha.push_back(a.data()[a.ndim() == 1 ? i : 0]);
            beta.push_back(b.data()[b.ndim() == 1 ? i : 0]);
        }
    }

    Shape result_shape(const Shape &x) const {
        Shape shape;
        if (several) shape.push_back(static_cast<py::ssize_t>(alpha.size()));
        shape.insert(shape.end(), x.begin(), x.end());
        return shape;
    }
};

// Without an array version, the distributions are computed one by one
template <typename T>
void run(const T *x, T *y, size_t n, const Distributions<T> &dist, ScalarFunction<T> scalar, ArrayFunction<T> array, Memory_Type where) {
    const size_t m = dist.alpha.size();
    if (n == 0 || m == 0) return;

    if (array == nullptr || !dist.several) {
        for (size_t i = 0; i < m; i++)
            scalar(x, y + i * n, dist.alpha[i], dist.beta[i], n, where);
    } else if (where == Memory_Type::HOST) {
        array(x, y, dist.alpha.data(), dist.beta.data(), n, m, where);
    } else {
        const std::shared_ptr<void> gpu = gpu_alloc(2 * m * sizeof(T));
        T *alpha = static_cast<T *>(gpu.get()), *beta = alpha + m;
        check(cudaMemcpy(alpha, dist.alpha.data(), m * sizeof(T), cudaMemcpyHostToDevice), "copying alpha to the GPU");
        check(cudaMemcpy(beta, dist.beta.data(), m * sizeof(T), cudaMemcpyHostToDevice), "copying beta to the GPU");
        array(x, y, alpha, beta, n, m, where);
        check(cudaStreamSynchronize(nullptr), "running on the GPU"); // before freeing alpha and beta
    }
    if (where == Memory_Type::DEVICE)
        check(cudaStreamSynchronize(nullptr), "running on the GPU");
}

static void check_out_shape(const Shape &out, const Shape &expected) {
    if (out != expected)
        throw py::value_error("out has the wrong shape, it should be " + py::str(py::tuple(py::cast(expected))).cast<std::string>());
}

template <typename T>
py::object evaluate_cpu(const py::object &x_in, const Distributions<T> &dist, const py::object &out, ScalarFunction<T> scalar, ArrayFunction<T> array) {
    const NumpyArray<T> x(x_in); // no copy if it already is a contiguous array of the right type
    const Shape shape = dist.result_shape(Shape(x.shape(), x.shape() + x.ndim()));

    py::array_t<T> y;
    if (out.is_none()) {
        y = py::array_t<T>(shape);
    } else {
        if (!py::isinstance<py::array_t<T, py::array::c_style>>(out))
            throw py::type_error(std::string("out must be a C-contiguous NumPy array of type ") + type_name<T>());
        y = py::reinterpret_borrow<py::array_t<T>>(out);
        check_out_shape(Shape(y.shape(), y.shape() + y.ndim()), shape);
    }

    const T *from = x.data();
    T *to = y.mutable_data(); // raises an exception if it is read-only
    const size_t n = x.size();
    {
        py::gil_scoped_release release;
        run(from, to, n, dist, scalar, array, Memory_Type::HOST);
    }
    return std::move(y);
}

template <typename T>
py::object evaluate_gpu(const py::object &x_in, const Distributions<T> &dist, const py::object &out, ScalarFunction<T> scalar, ArrayFunction<T> array) {
    const GpuView x = view_gpu_array<T>(x_in);
    const Shape shape = dist.result_shape(x.shape);
    const UseDevice use(x.device);

    DeviceArray result{nullptr, shape, sizeof(T), x.device};
    GpuView out_view;
    T *to;
    if (out.is_none()) {
        result.memory = gpu_alloc(count(shape) * sizeof(T));
        to = static_cast<T *>(result.memory.get());
    } else {
        if (!is_gpu_array(out)) throw py::type_error("x is on the GPU, so out must be too");
        out_view = view_gpu_array<T>(out);
        check_out_shape(out_view.shape, shape);
        if (out_view.read_only) throw py::value_error("out is read-only");
        if (out_view.device != x.device) throw py::value_error("x and out are on different GPUs");
        to = static_cast<T *>(out_view.data);
    }
    {
        py::gil_scoped_release release;
        run(static_cast<const T *>(x.data), to, count(x.shape), dist, scalar, array, Memory_Type::DEVICE);
    }
    return out.is_none() ? py::cast(std::move(result)) : out;
}

template <typename T>
py::object evaluate(const py::object &x, const py::object &alpha, const py::object &beta, const py::object &out, ScalarFunction<T> scalar, ArrayFunction<T> array) {
    const Distributions<T> dist(alpha, beta);
    return is_gpu_array(x) ? evaluate_gpu<T>(x, dist, out, scalar, array) : evaluate_cpu<T>(x, dist, out, scalar, array);
}

/* --------------- Module --------------- */

PYBIND11_MODULE(BetaDistCuda, m) {
    m.doc() = R"(PDF and CDF of the beta distribution on NVIDIA GPUs.

x can be a CPU array (NumPy, list...) or a GPU array (CuPy, PyTorch or anything else with
__cuda_array_interface__ or DLPack). The result is a NumPy array or, if x is on the GPU, a DeviceArray:
use cupy.asarray(result), torch.from_dlpack(result) or result.numpy().

alpha and beta can be numbers, and the result has the shape of x, or 1-D arrays with one value per
distribution, and the result has shape (number of distributions, *x.shape).

out: optional array for the result, in the same memory (CPU or GPU) as x.)";

    // Pick one of the C++ overloads
    const ScalarFunction<double> pdf = betapdf_cuda, cdf = betacdf_cuda;
    const ArrayFunction<double> pdf_array = betapdf_cuda, cdf_array = betacdf_cuda;
    const ScalarFunction<float> pdf_float = betapdf_cuda;

    m.def("beta_pdf_cuda", [=](py::object x, py::object alpha, py::object beta, py::object out) {
        return evaluate<double>(x, alpha, beta, out, pdf, pdf_array);
    }, py::arg("x"), py::arg("alpha"), py::arg("beta"), py::kw_only(), py::arg("out") = py::none(), "Beta PDF, float64");

    m.def("beta_pdf_cuda_f", [=](py::object x, py::object alpha, py::object beta, py::object out) {
        return evaluate<float>(x, alpha, beta, out, pdf_float, nullptr);
    }, py::arg("x"), py::arg("alpha"), py::arg("beta"), py::kw_only(), py::arg("out") = py::none(), "Beta PDF, float32");

    m.def("beta_cdf_cuda", [=](py::object x, py::object alpha, py::object beta, py::object out) {
        return evaluate<double>(x, alpha, beta, out, cdf, cdf_array);
    }, py::arg("x"), py::arg("alpha"), py::arg("beta"), py::kw_only(), py::arg("out") = py::none(), "Beta CDF, float64");

    m.def("beta_cdf_cuda_GPU_CPU", [](py::object x, py::object alpha, py::object beta) {
        if (is_gpu_array(x)) throw py::type_error("beta_cdf_cuda_GPU_CPU only takes CPU arrays");
        return evaluate_cpu<double>(x, Distributions<double>(alpha, beta), py::none(), betacdf_cuda_GPU_CPU, nullptr);
    }, py::arg("x"), py::arg("alpha"), py::arg("beta"), "Beta CDF, float64, sharing the work between GPU and CPU");

    m.def("release_memory", &beta_cuda_release_memory, py::call_guard<py::gil_scoped_release>(),
          "Free the GPU and pinned memory kept between calls");

    py::class_<DeviceArray>(m, "DeviceArray", "Result in GPU memory")
        .def_property_readonly("shape", [](const DeviceArray &a) { return py::tuple(py::cast(a.shape)); })
        .def_property_readonly("dtype", &DeviceArray::dtype)
        .def_readonly("device", &DeviceArray::device)
        .def("numpy", &DeviceArray::to_numpy, "Copy to a NumPy array")
        .def_property_readonly("__cuda_array_interface__", &DeviceArray::cuda_array_interface)
        .def("__dlpack_device__", [](const DeviceArray &a) { return py::make_tuple(dlpack::CUDA_DEVICE, a.device); })
        .def("__dlpack__", [](const DeviceArray &a, py::args, py::kwargs) { return a.to_dlpack(); })
        .def("__repr__", [](const DeviceArray &a) {
            return "DeviceArray(shape=" + py::str(py::tuple(py::cast(a.shape))).cast<std::string>()
                   + ", dtype=" + a.dtype() + ", device=" + std::to_string(a.device) + ")";
        });
}
