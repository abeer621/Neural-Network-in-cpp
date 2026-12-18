# Tensor

A small C++17 tensor library for 1D and 2D numeric data, written from scratch as the foundation for a neural network. It provides the operations a multilayer perceptron needs: matrix multiplication, transpose, broadcasting, element-wise maps, reductions and random weight initialisation.

I wrote it to understand how numerical libraries like NumPy and PyTorch work underneath: memory layout, indexing, and the cost of a matrix multiply.

## Features

- 1D (vector) and 2D (matrix) tensors of `float` or `double`
- Contiguous row-major storage with bounds-checked indexing
- `matmul` for vector·vector, matrix·vector, vector·matrix and matrix·matrix
- `transpose`, `reshape` and `flatten`
- Element-wise `+ - * /` with tensors or scalars (scalar on either side), plus `+= -= *= /=`
- Row broadcasting: add or multiply a length-`n` vector into every row of an `m × n` matrix
- `apply(f)` to map any function over the elements (ReLU, sigmoid, derivatives)
- Reductions: `sum`, `mean` and `argmax`, over everything or along an axis
- `zeros`, `ones`, `full`, uniform random, Xavier and He initialisation
- Exact comparison (`==`) and tolerance-based comparison (`allclose`)
- Errors reported with exceptions (`std::invalid_argument`, `std::out_of_range`)

### Limitations

- Only 1D and 2D. There is no N-dimensional support.
- Only `float` and `double`. The templates are explicitly instantiated in `tensor.cpp`.
- `transpose` copies the data instead of returning a view.
- Single-threaded, with no SIMD or BLAS. `matmul` is a cache-aware triple loop, not an optimised kernel.
- Broadcasting covers only the `{m, n}` with `{n}` case.

## Build and test

Requires a C++17 compiler and CMake 3.16 or newer.

```bash
cmake -B build
cmake --build build
./build/tensor_tests        # or: ctest --test-dir build
```

The build uses `-Wall -Wextra -Wpedantic` and enables AddressSanitizer and UBSan by default. Pass `-DTENSOR_SANITIZE=OFF` to turn the sanitizers off.

To use the library in your own code, compile `tensor.cpp` and include `tensor.hpp`:

```bash
g++ -std=c++17 -O2 main.cpp tensor.cpp -o main
```

## Usage

```cpp
#include <iostream>
#include "tensor.hpp"

int main() {
    using Tf = Tensor<float>;

    Tf::seed(42);
    Tf X{{1, 2}, {3, 4}};              // batch of 2 samples, 2 features
    Tf W = Tf::xavier(2, 3);           // weights: 2 -> 3
    Tf b = Tf::zeros({3});             // bias

    Tf z = X.matmul(W) + b;            // (2x2)(2x3) + broadcast bias -> 2x3
    Tf a = z.apply([](float v) { return v > 0 ? v : 0.0f; });  // ReLU

    std::cout << a << "\n";
    for (size_t k : a.argmax(1)) std::cout << "predicted class: " << k << "\n";
}
```

This is the forward pass of one dense layer, `relu(XW + b)`, which is the building block of the network.

## API overview

| Area | Functions |
|---|---|
| Construction | `Tensor<T>{1, 2, 3}`, `Tensor<T>{{1, 2}, {3, 4}}`, `zeros`, `ones`, `full` |
| Random init | `seed`, `random_uniform`, `xavier`, `he` |
| Shape | `ndim`, `shape`, `dim(axis)`, `size`, `reshape`, `flatten`, `transpose` |
| Access | `t(i)`, `t(i, j)`, `item()`, `data()` |
| Linear algebra | `matmul` |
| Arithmetic | `+ - * /` (tensor or scalar), `-t`, `+= -= *= /=` |
| Functional | `apply(f)` |
| Reductions | `sum`, `mean`, `argmax` (all with an optional axis) |
| Comparison | `==`, `!=`, `allclose(other, rtol, atol)` |

Axis convention for 2D: axis 0 runs down the rows and collapses them into one value per column. Axis 1 runs across the columns and collapses them into one value per row.

## Design notes

**Memory layout.** Data is stored in a single `std::vector<T>` in row-major order, so element `(i, j)` of a matrix with `cols` columns is at `data[i * cols + j]`. Strides are computed from the shape in one helper and used for all indexing. For a contiguous tensor they are `{cols, 1}`, and keeping them explicit makes it straightforward to add non-copying views later.

**One matmul routine.** A left-hand vector is treated as a `1 × k` row and a right-hand vector as a `k × 1` column. A single `(m × k)(k × n)` loop runs, and the result is reshaped to its natural rank (vec·vec gives a one-element tensor, mat·vec a vector, and so on). The loops are ordered `i, k, j` so the innermost loop reads the right-hand matrix and writes the output along contiguous rows, which is friendlier to the CPU cache than the textbook `i, j, k` order.

**Broadcasting through the modulo operator.** With row-major storage, the element of a length-`n` vector that lines up with flat index `i` of an `m × n` matrix is simply `v[i % n]`. Bias addition therefore needs no copies and no nested loops over rows. Operand order is preserved, so `bias - matrix` subtracts in the right direction. In-place operators refuse any broadcast that would change the left tensor's shape.

**Templates split across header and source.** Class template members are defined in `tensor.cpp` and instantiated explicitly for `float` and `double`, which keeps compile times low and the header readable. Member templates that take callables (`apply` and the internal element-wise helpers) must stay in the header because the compiler cannot know which lambdas callers will pass.

**Errors over undefined behaviour.** Shape mismatches, out-of-range indices and invalid shapes throw exceptions instead of reading out of bounds. The test suite runs under AddressSanitizer and UBSan, which caught an uninitialised-stride bug during development.

## Tests

`tests.cpp` is a small dependency-free suite (`CHECK` and `CHECK_THROWS` macros, non-zero exit code on failure). It covers construction, indexing, factories, reshape, matmul against hand-computed results, transpose identities such as `(AB)ᵀ = BᵀAᵀ`, arithmetic and broadcasting, reductions, seeded randomness, error cases, and the forward pass of a dense layer.

## Roadmap

- [ ] `Dense` layer with forward and backward passes
- [ ] Activation functions and their derivatives (ReLU, sigmoid, tanh, softmax)
- [ ] Loss functions (MSE, cross-entropy)
- [ ] Train XOR, then MNIST
- [ ] Non-copying transpose views
- [ ] Benchmarks for `matmul`
