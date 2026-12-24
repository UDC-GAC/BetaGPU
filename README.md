# Beta Distribution Library

A C++/CUDA library that computes the probability density function (PDF) and the cumulative distribution function (CDF, the regularized incomplete beta function) of the beta distribution on NVIDIA GPUs. It has optional Python and R bindings.

It works on any GPU supported by the installed CUDA Toolkit. It is tested on an RTX 3070, a T4 and an A100, and also compiles for the RTX 40 and H100 generations.

## Building

The library needs a C++17 compiler, the CUDA Toolkit (11 or newer), OpenMP and CMake 3.20 or newer.

```sh
git clone https://github.com/UDC-GAC/BetaGPU.git
cd BetaGPU
cmake -S . -B build
cmake --build build -j
```

The library goes to `lib/` and the programs to `bin/`. These options choose what else is built:

| Option | Default | Builds | Also needs |
|---|---|---|---|
| `BETA_BUILD_TESTS` | `ON` | Tests | GSL, GoogleTest |
| `BETA_BUILD_BENCHMARKS` | `ON` | Benchmarks | GSL |
| `BETA_BUILD_PYTHON` | `OFF` | Python module | Python, pybind11 |
| `BETA_BUILD_R` | `OFF` | R package | R |

For example, only the library:

```sh
cmake -S . -B build -DBETA_BUILD_TESTS=OFF -DBETA_BUILD_BENCHMARKS=OFF
```

To install only the Python module, `pip install .` is simpler: see [Python](#python).

Run the tests with `ctest --test-dir build -j4` (CMake 3.20 or newer).

### First run

By default the GPU code is generic, and the driver compiles it for the installed GPU the first time it is used. That takes about 0.3 s, and the driver keeps the result for the next runs. To avoid it, list the GPUs when configuring:

```sh
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES="75;80;86"   # T4, A100, RTX 30
```

## C++

```cpp
#include <beta_cuda/BetaDistCuda.hpp>
#include <iostream>
#include <vector>

int main() {
    std::vector<double> x = {0.1, 0.5, 0.9}, y(x.size());

    betapdf_cuda(x.data(), y.data(), 2.0, 5.0, x.size());
    betacdf_cuda(x.data(), y.data(), 2.0, 5.0, x.size());

    // Two distributions on the same points: y2 has the 3 results of the first, then the 3 of the second
    std::vector<double> alpha = {2.0, 0.5}, beta = {5.0, 0.5}, y2(x.size() * alpha.size());
    betacdf_cuda(x.data(), y2.data(), alpha.data(), beta.data(), x.size(), alpha.size());

    for (double v : y2) std::cout << v << std::endl;
}
```

To use it from another CMake project, install it with `cmake --install build --prefix <folder>`, configure that project with `-DCMAKE_PREFIX_PATH=<folder>` and add:

```cmake
find_package(BetaCuda REQUIRED)
target_link_libraries(my_program PRIVATE BetaCuda::beta_cuda)
```

| Function | Computes |
|---|---|
| `betapdf_cuda` | PDF, in `double` or `float`, or of several distributions (`double`) |
| `betacdf_cuda` | CDF, or CDF of several distributions (`double`) |
| `betacdf_cuda_GPU_CPU` | CDF, sharing the work between the GPU and the CPU cores |
| `beta_cuda_release_memory` | Frees the buffers kept between calls |

- **Memory.** By default the pointers are CPU memory of any size. Pinned memory (`cudaMallocHost`) is faster. With `Memory_Type::DEVICE` they are GPU memory, and **the call returns before the result is ready**: see `BetaDistCuda.hpp`. `GPU_Array` helps to manage arrays that are used on both sides.
- **Special values.** `alpha` or `beta` that are not positive and finite give NaN. Outside [0, 1] the PDF is 0 and the CDF is 0 or 1.
- **Errors.** CUDA errors are thrown as `std::runtime_error`.
- **Precision.** With parameters up to about 1000, relative errors are around 1e-12 or lower. They grow with the parameters, to around 1e-9 at 1e6 and 1e-8 at 1e7.

## Python

From a clone of the repository:

```sh
pip install .
```

pip compiles the module, so it needs the CUDA Toolkit (`nvcc` in the `PATH`) and a C++17 compiler. It downloads the rest, and does not build the tests or the benchmarks. To avoid the compilation of the first run (see [First run](#first-run)), list the GPUs:

```sh
CUDAARCHS="75;80;86" pip install .
```

The module can also be built with CMake, which is handier for development. It is left in the build folder:

```sh
pip install pybind11 numpy
cmake -S . -B build -DBETA_BUILD_PYTHON=ON -DPython_EXECUTABLE=$(which python)
cmake --build build -j
PYTHONPATH=build python src/pybindings/test_bindings.py
```

Usage:

```python
import numpy as np
from BetaDistCuda import beta_pdf_cuda, beta_cdf_cuda

x = np.random.rand(4_000_000)
y = beta_pdf_cuda(x, 9.34, 11.34)                # NumPy array with the shape of x
m = beta_cdf_cuda(x, [0.5, 2, 30], [0.5, 3, 11]) # shape (3, 4000000)
beta_pdf_cuda(x, 9.34, 11.34, out=y)             # reuses y, a bit faster
```

GPU arrays work without going through the CPU, and the result stays on the GPU:

```python
y = beta_cdf_cuda(cupy_array, 2, 3);  cupy.asarray(y)
y = beta_cdf_cuda(torch_tensor, 2, 3); torch.from_dlpack(y)
```

They must be contiguous and `float64`. `beta_pdf_cuda_f` is the `float32` version of the PDF, and `beta_cdf_cuda_GPU_CPU` the version of the CDF that also uses the CPU.

## R

Build with `-DBETA_BUILD_R=ON`. The package is installed in `build/R-lib`.

```r
library(BetaGPU, lib.loc = "build/R-lib")

x <- runif(4e6)
y <- beta_cdf_cuda(x, 2, 3)                        # like pbeta(x, 2, 3)
m <- beta_pdf_cuda(x, c(0.5, 2, 30), c(0.5, 3, 11)) # one column per distribution
```

To install it in the usual R library instead, install the C++ library first:

```sh
cmake --install build --prefix ~/beta_cuda
BETA_CUDA_HOME=~/beta_cuda R CMD INSTALL src/BetaGPU
```

## Benchmarks

`bin/bench_base <elements> <iterations> <seq|omp|cuda|cuda_f|cuda_omp> <betapdf|betacdf> [-p] [-s] [-a alpha] [-b beta]`, where `-p` uses pinned memory and `-s` sorted data. `scripts/ft3/` has the scripts used on the FinisTerrae III supercomputer. `compare-gpus.sh` compares this version with the previous formulas.

The tag `pre-log-form` has the version before the formulas of the PDF and the CDF were changed.

## License

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.