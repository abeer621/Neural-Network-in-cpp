#pragma once

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <iosfwd>
#include <stdexcept>
#include <utility>
#include <vector>

/// A small dense tensor supporting 1D (vector) and 2D (matrix) data.
///
/// Storage is contiguous and row-major: element (i, j) of a matrix with
/// `cols` columns lives at data[i * cols + j]. Instantiated for float and double
/// (see the bottom of tensor.cpp).
template <class T>
class Tensor {
public:
    using value_type = T;
    using Shape = std::vector<std::size_t>;

    // ---- Construction -----------------------------------------------------
    Tensor() = default;                                       // empty, ndim() == 0
    explicit Tensor(T value);                                 // shape {1}
    explicit Tensor(std::vector<T> values);                   // shape {n}
    explicit Tensor(const std::vector<std::vector<T>>& rows); // shape {r, c}
    Tensor(std::initializer_list<T> values);                  // Tensor<float>{1, 2, 3}
    Tensor(std::initializer_list<std::initializer_list<T>> rows); // {{1, 2}, {3, 4}}

    static Tensor full(const Shape& shape, T value);
    static Tensor zeros(const Shape& shape);
    static Tensor ones(const Shape& shape);

    // Random initialisation (shared global engine; call seed() for reproducibility)
    static void seed(unsigned value);
    static Tensor random_uniform(const Shape& shape, T lo, T hi);
    /// Glorot/Xavier uniform, shape {fan_in, fan_out}: U(-a, a), a = sqrt(6 / (fan_in + fan_out)).
    static Tensor xavier(std::size_t fan_in, std::size_t fan_out);
    /// He/Kaiming normal, shape {fan_in, fan_out}: N(0, 2 / fan_in). Pair with ReLU.
    static Tensor he(std::size_t fan_in, std::size_t fan_out);

    // ---- Shape queries ----------------------------------------------------
    std::size_t ndim() const { return shape_.size(); }
    const Shape& shape() const { return shape_; }
    std::size_t dim(std::size_t axis) const;      // bounds-checked
    std::size_t size() const { return data_.size(); }
    const std::vector<T>& data() const { return data_; }
    T item() const;                               // the single element of a size-1 tensor

    // ---- Element access ---------------------------------------------------
    T& operator()(std::size_t i);
    const T& operator()(std::size_t i) const;
    T& operator()(std::size_t i, std::size_t j);
    const T& operator()(std::size_t i, std::size_t j) const;

    // ---- Shape manipulation -----------------------------------------------
    void reshape(const Shape& new_shape);         // in place, element count must match
    void flatten();                               // reshape to {size()}
    Tensor transpose() const;                     // returns a copy; 1D is returned unchanged

    // ---- Linear algebra ---------------------------------------------------
    /// vec.vec -> {1}, mat.vec -> {m}, vec.mat -> {n}, mat.mat -> {m, n}
    Tensor matmul(const Tensor& rhs) const;

    // ---- Element-wise arithmetic (with row broadcasting, see zip) -----------
    Tensor operator+(const Tensor& o) const;
    Tensor operator-(const Tensor& o) const;
    Tensor operator*(const Tensor& o) const;      // Hadamard (element-wise) product
    Tensor operator/(const Tensor& o) const;
    Tensor operator+(T s) const;
    Tensor operator-(T s) const;
    Tensor operator*(T s) const;
    Tensor operator/(T s) const;
    Tensor operator-() const;

    Tensor& operator+=(const Tensor& o);
    Tensor& operator-=(const Tensor& o);
    Tensor& operator*=(const Tensor& o);
    Tensor& operator/=(const Tensor& o);
    Tensor& operator+=(T s);
    Tensor& operator-=(T s);
    Tensor& operator*=(T s);
    Tensor& operator/=(T s);

    // scalar on the left: 2 * t, 1 - t, 1 / t
    friend Tensor operator+(T s, const Tensor& t) { return t + s; }
    friend Tensor operator*(T s, const Tensor& t) { return t * s; }
    friend Tensor operator-(T s, const Tensor& t) {
        return t.apply([s](T x) { return s - x; });
    }
    friend Tensor operator/(T s, const Tensor& t) {
        return t.apply([s](T x) { return s / x; });
    }

    /// Returns a new tensor with f applied to every element (ReLU, sigmoid, ...).
    template <class F>
    Tensor apply(F f) const {
        Tensor r;
        r.shape_ = shape_;
        r.strides_ = strides_;
        r.data_.resize(data_.size());
        std::transform(data_.begin(), data_.end(), r.data_.begin(), f);
        return r;
    }

    // ---- Reductions -------------------------------------------------------
    T sum() const;
    Tensor sum(std::size_t axis) const;           // axis 0: down columns, axis 1: across rows
    T mean() const;
    Tensor mean(std::size_t axis) const;
    std::size_t argmax() const;                   // index into the flat data
    std::vector<std::size_t> argmax(std::size_t axis) const;

    // ---- Comparison -------------------------------------------------------
    bool operator==(const Tensor& o) const;       // exact
    bool operator!=(const Tensor& o) const { return !(*this == o); }
    /// |a - b| <= atol + rtol * |b| for every element, and shapes are equal.
    bool allclose(const Tensor& o, T rtol = T(1e-5), T atol = T(1e-8)) const;

private:
    std::vector<T> data_;
    Shape shape_;
    Shape strides_;

    Tensor(Shape shape, std::vector<T> data);     // trusted internal constructor

    static void validate_shape(const Shape& shape);
    static std::size_t count(const Shape& shape);
    static Shape compute_strides(const Shape& shape);

    /// Combine two tensors element-wise. Allowed shape pairs:
    ///   same shape; {m, n} with {n}; {n} with {m, n}  (the vector is repeated per row).
    template <class F>
    Tensor zip(const Tensor& o, F f) const {
        if (shape_ == o.shape_) {
            Tensor r;
            r.shape_ = shape_;
            r.strides_ = strides_;
            r.data_.resize(data_.size());
            for (std::size_t i = 0; i < data_.size(); ++i)
                r.data_[i] = f(data_[i], o.data_[i]);
            return r;
        }
        if (ndim() == 2 && o.ndim() == 1 && o.shape_[0] == shape_[1]) {
            Tensor r = *this;
            const std::size_t cols = shape_[1];
            for (std::size_t i = 0; i < data_.size(); ++i)
                r.data_[i] = f(data_[i], o.data_[i % cols]);
            return r;
        }
        if (ndim() == 1 && o.ndim() == 2 && shape_[0] == o.shape_[1]) {
            Tensor r = o;
            const std::size_t cols = o.shape_[1];
            for (std::size_t i = 0; i < o.data_.size(); ++i)
                r.data_[i] = f(data_[i % cols], o.data_[i]);
            return r;
        }
        throw std::invalid_argument("incompatible shapes for element-wise operation");
    }

    /// In-place variant: f(T& a, const T& b). The result must keep this tensor's shape.
    template <class F>
    void zip_inplace(const Tensor& o, F f) {
        if (shape_ == o.shape_) {
            for (std::size_t i = 0; i < data_.size(); ++i) f(data_[i], o.data_[i]);
        } else if (ndim() == 2 && o.ndim() == 1 && o.shape_[0] == shape_[1]) {
            const std::size_t cols = shape_[1];
            for (std::size_t i = 0; i < data_.size(); ++i) f(data_[i], o.data_[i % cols]);
        } else {
            throw std::invalid_argument("incompatible shapes for in-place operation");
        }
    }
};

template <class T>
std::ostream& operator<<(std::ostream& os, const Tensor<T>& t);
