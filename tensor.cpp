#include "tensor.hpp"

#include <cmath>
#include <functional>
#include <numeric>
#include <ostream>
#include <random>

namespace {
std::mt19937& rng() {
    static std::mt19937 gen{std::random_device{}()};
    return gen;
}
}  // namespace

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

template <class T>
void Tensor<T>::validate_shape(const Shape& shape) {
    if (shape.empty() || shape.size() > 2)
        throw std::invalid_argument("Tensor supports only 1D and 2D shapes");
    for (std::size_t d : shape)
        if (d == 0) throw std::invalid_argument("Tensor dimensions must be non-zero");
}

template <class T>
std::size_t Tensor<T>::count(const Shape& shape) {
    return std::accumulate(shape.begin(), shape.end(), std::size_t{1},
                           std::multiplies<std::size_t>());
}

// Row-major strides: the last axis has stride 1, each earlier axis skips a full
// "row" of everything after it. {2, 3} -> {3, 1}.
template <class T>
typename Tensor<T>::Shape Tensor<T>::compute_strides(const Shape& shape) {
    Shape s(shape.size(), 1);
    for (std::size_t i = shape.size(); i-- > 1;) s[i - 1] = s[i] * shape[i];
    return s;
}

template <class T>
Tensor<T>::Tensor(Shape shape, std::vector<T> data)
    : data_(std::move(data)), shape_(std::move(shape)), strides_(compute_strides(shape_)) {}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

template <class T>
Tensor<T>::Tensor(T value) : data_{value}, shape_{1}, strides_{1} {}

template <class T>
Tensor<T>::Tensor(std::vector<T> values) {
    if (values.empty()) throw std::invalid_argument("Tensor dimensions must be non-zero");
    shape_ = {values.size()};
    strides_ = {1};
    data_ = std::move(values);
}

template <class T>
Tensor<T>::Tensor(const std::vector<std::vector<T>>& rows) {
    if (rows.empty() || rows[0].empty())
        throw std::invalid_argument("Tensor dimensions must be non-zero");

    const std::size_t cols = rows[0].size();
    for (const auto& row : rows)
        if (row.size() != cols)
            throw std::invalid_argument("All rows must have the same number of columns");

    data_.reserve(rows.size() * cols);
    for (const auto& row : rows) data_.insert(data_.end(), row.begin(), row.end());

    shape_ = {rows.size(), cols};
    strides_ = compute_strides(shape_);
}

template <class T>
Tensor<T>::Tensor(std::initializer_list<T> values) : Tensor(std::vector<T>(values)) {}

template <class T>
Tensor<T>::Tensor(std::initializer_list<std::initializer_list<T>> rows)
    : Tensor(std::vector<std::vector<T>>(rows.begin(), rows.end())) {}

template <class T>
Tensor<T> Tensor<T>::full(const Shape& shape, T value) {
    validate_shape(shape);
    return Tensor(shape, std::vector<T>(count(shape), value));
}

template <class T>
Tensor<T> Tensor<T>::zeros(const Shape& shape) {
    return full(shape, T(0));
}

template <class T>
Tensor<T> Tensor<T>::ones(const Shape& shape) {
    return full(shape, T(1));
}

template <class T>
void Tensor<T>::seed(unsigned value) {
    rng().seed(value);
}

template <class T>
Tensor<T> Tensor<T>::random_uniform(const Shape& shape, T lo, T hi) {
    validate_shape(shape);
    if (!(lo < hi)) throw std::invalid_argument("random_uniform requires lo < hi");
    std::uniform_real_distribution<T> dist(lo, hi);
    std::vector<T> values(count(shape));
    for (T& x : values) x = dist(rng());
    return Tensor(shape, std::move(values));
}

template <class T>
Tensor<T> Tensor<T>::xavier(std::size_t fan_in, std::size_t fan_out) {
    validate_shape({fan_in, fan_out});
    const T limit = std::sqrt(T(6) / T(fan_in + fan_out));
    return random_uniform({fan_in, fan_out}, -limit, limit);
}

template <class T>
Tensor<T> Tensor<T>::he(std::size_t fan_in, std::size_t fan_out) {
    validate_shape({fan_in, fan_out});
    std::normal_distribution<T> dist(T(0), std::sqrt(T(2) / T(fan_in)));
    std::vector<T> values(fan_in * fan_out);
    for (T& x : values) x = dist(rng());
    return Tensor({fan_in, fan_out}, std::move(values));
}

// ---------------------------------------------------------------------------
// Shape queries and element access
// ---------------------------------------------------------------------------

template <class T>
std::size_t Tensor<T>::dim(std::size_t axis) const {
    if (axis >= shape_.size()) throw std::out_of_range("axis out of range");
    return shape_[axis];
}

template <class T>
T Tensor<T>::item() const {
    if (data_.size() != 1) throw std::invalid_argument("item() requires a tensor with one element");
    return data_[0];
}

template <class T>
const T& Tensor<T>::operator()(std::size_t i) const {
    if (ndim() != 1) throw std::invalid_argument("single index requires a 1D tensor");
    if (i >= shape_[0]) throw std::out_of_range("index out of bounds");
    return data_[i * strides_[0]];
}

template <class T>
T& Tensor<T>::operator()(std::size_t i) {
    return const_cast<T&>(static_cast<const Tensor&>(*this)(i));
}

template <class T>
const T& Tensor<T>::operator()(std::size_t i, std::size_t j) const {
    if (ndim() != 2) throw std::invalid_argument("two indices require a 2D tensor");
    if (i >= shape_[0] || j >= shape_[1]) throw std::out_of_range("index out of bounds");
    return data_[i * strides_[0] + j * strides_[1]];
}

template <class T>
T& Tensor<T>::operator()(std::size_t i, std::size_t j) {
    return const_cast<T&>(static_cast<const Tensor&>(*this)(i, j));
}

// ---------------------------------------------------------------------------
// Shape manipulation
// ---------------------------------------------------------------------------

template <class T>
void Tensor<T>::reshape(const Shape& new_shape) {
    validate_shape(new_shape);
    if (count(new_shape) != data_.size())
        throw std::invalid_argument("New shape incompatible with data size");
    shape_ = new_shape;
    strides_ = compute_strides(shape_);
}

template <class T>
void Tensor<T>::flatten() {
    reshape({data_.size()});
}

template <class T>
Tensor<T> Tensor<T>::transpose() const {
    if (ndim() == 0) throw std::invalid_argument("cannot transpose an empty tensor");
    if (ndim() == 1) return *this;

    const std::size_t rows = shape_[0], cols = shape_[1];
    std::vector<T> out(data_.size());
    for (std::size_t i = 0; i < rows; ++i)
        for (std::size_t j = 0; j < cols; ++j) out[j * rows + i] = data_[i * cols + j];
    return Tensor({cols, rows}, std::move(out));
}

// ---------------------------------------------------------------------------
// Linear algebra
// ---------------------------------------------------------------------------

template <class T>
Tensor<T> Tensor<T>::matmul(const Tensor& rhs) const {
    if (ndim() == 0 || rhs.ndim() == 0)
        throw std::invalid_argument("matmul on an empty tensor");

    // Treat a left vector as a 1 x k row and a right vector as a k x 1 column,
    // run one general (m x k)(k x n) routine, then give the result its natural rank.
    const std::size_t m = (ndim() == 1) ? 1 : shape_[0];
    const std::size_t k = (ndim() == 1) ? shape_[0] : shape_[1];
    const std::size_t k2 = rhs.shape_[0];
    const std::size_t n = (rhs.ndim() == 1) ? 1 : rhs.shape_[1];

    if (k != k2) throw std::invalid_argument("Inner dimensions must match for matmul");

    std::vector<T> out(m * n, T(0));
    // i-k-j loop order: the inner loop walks rhs and out row-contiguously.
    for (std::size_t i = 0; i < m; ++i) {
        T* out_row = &out[i * n];
        for (std::size_t p = 0; p < k; ++p) {
            const T a = data_[i * k + p];
            const T* rhs_row = &rhs.data_[p * n];
            for (std::size_t j = 0; j < n; ++j) out_row[j] += a * rhs_row[j];
        }
    }

    Shape out_shape;
    if (ndim() == 2 && rhs.ndim() == 2) out_shape = {m, n};
    else if (ndim() == 2)               out_shape = {m};  // matrix . vector
    else if (rhs.ndim() == 2)           out_shape = {n};  // vector . matrix
    else                                out_shape = {1};  // dot product
    return Tensor(std::move(out_shape), std::move(out));
}

// ---------------------------------------------------------------------------
// Element-wise arithmetic
// ---------------------------------------------------------------------------

template <class T>
Tensor<T> Tensor<T>::operator+(const Tensor& o) const {
    return zip(o, [](T a, T b) { return a + b; });
}
template <class T>
Tensor<T> Tensor<T>::operator-(const Tensor& o) const {
    return zip(o, [](T a, T b) { return a - b; });
}
template <class T>
Tensor<T> Tensor<T>::operator*(const Tensor& o) const {
    return zip(o, [](T a, T b) { return a * b; });
}
template <class T>
Tensor<T> Tensor<T>::operator/(const Tensor& o) const {
    return zip(o, [](T a, T b) { return a / b; });
}

template <class T>
Tensor<T> Tensor<T>::operator+(T s) const {
    return apply([s](T x) { return x + s; });
}
template <class T>
Tensor<T> Tensor<T>::operator-(T s) const {
    return apply([s](T x) { return x - s; });
}
template <class T>
Tensor<T> Tensor<T>::operator*(T s) const {
    return apply([s](T x) { return x * s; });
}
template <class T>
Tensor<T> Tensor<T>::operator/(T s) const {
    return apply([s](T x) { return x / s; });
}
template <class T>
Tensor<T> Tensor<T>::operator-() const {
    return apply([](T x) { return -x; });
}

template <class T>
Tensor<T>& Tensor<T>::operator+=(const Tensor& o) {
    zip_inplace(o, [](T& a, const T& b) { a += b; });
    return *this;
}
template <class T>
Tensor<T>& Tensor<T>::operator-=(const Tensor& o) {
    zip_inplace(o, [](T& a, const T& b) { a -= b; });
    return *this;
}
template <class T>
Tensor<T>& Tensor<T>::operator*=(const Tensor& o) {
    zip_inplace(o, [](T& a, const T& b) { a *= b; });
    return *this;
}
template <class T>
Tensor<T>& Tensor<T>::operator/=(const Tensor& o) {
    zip_inplace(o, [](T& a, const T& b) { a /= b; });
    return *this;
}

template <class T>
Tensor<T>& Tensor<T>::operator+=(T s) {
    for (T& x : data_) x += s;
    return *this;
}
template <class T>
Tensor<T>& Tensor<T>::operator-=(T s) {
    for (T& x : data_) x -= s;
    return *this;
}
template <class T>
Tensor<T>& Tensor<T>::operator*=(T s) {
    for (T& x : data_) x *= s;
    return *this;
}
template <class T>
Tensor<T>& Tensor<T>::operator/=(T s) {
    for (T& x : data_) x /= s;
    return *this;
}

// ---------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------

template <class T>
T Tensor<T>::sum() const {
    return std::accumulate(data_.begin(), data_.end(), T(0));
}

template <class T>
Tensor<T> Tensor<T>::sum(std::size_t axis) const {
    if (ndim() == 0) throw std::invalid_argument("cannot reduce an empty tensor");
    if (axis >= ndim()) throw std::out_of_range("axis out of range");
    if (ndim() == 1) return Tensor(sum());

    const std::size_t rows = shape_[0], cols = shape_[1];
    if (axis == 0) {
        std::vector<T> out(cols, T(0));
        for (std::size_t i = 0; i < rows; ++i)
            for (std::size_t j = 0; j < cols; ++j) out[j] += data_[i * cols + j];
        return Tensor(std::move(out));
    }
    std::vector<T> out(rows, T(0));
    for (std::size_t i = 0; i < rows; ++i)
        for (std::size_t j = 0; j < cols; ++j) out[i] += data_[i * cols + j];
    return Tensor(std::move(out));
}

template <class T>
T Tensor<T>::mean() const {
    if (data_.empty()) throw std::invalid_argument("cannot reduce an empty tensor");
    return sum() / static_cast<T>(data_.size());
}

template <class T>
Tensor<T> Tensor<T>::mean(std::size_t axis) const {
    Tensor total = sum(axis);  // validates axis
    return total / static_cast<T>(shape_[axis]);
}

template <class T>
std::size_t Tensor<T>::argmax() const {
    if (data_.empty()) throw std::invalid_argument("argmax of an empty tensor");
    return static_cast<std::size_t>(
        std::distance(data_.begin(), std::max_element(data_.begin(), data_.end())));
}

template <class T>
std::vector<std::size_t> Tensor<T>::argmax(std::size_t axis) const {
    if (ndim() == 0) throw std::invalid_argument("argmax of an empty tensor");
    if (axis >= ndim()) throw std::out_of_range("axis out of range");
    if (ndim() == 1) return {argmax()};

    const std::size_t rows = shape_[0], cols = shape_[1];
    if (axis == 1) {  // best column in each row
        std::vector<std::size_t> out(rows, 0);
        for (std::size_t i = 0; i < rows; ++i)
            for (std::size_t j = 1; j < cols; ++j)
                if (data_[i * cols + j] > data_[i * cols + out[i]]) out[i] = j;
        return out;
    }
    std::vector<std::size_t> out(cols, 0);  // best row in each column
    for (std::size_t j = 0; j < cols; ++j)
        for (std::size_t i = 1; i < rows; ++i)
            if (data_[i * cols + j] > data_[out[j] * cols + j]) out[j] = i;
    return out;
}

// ---------------------------------------------------------------------------
// Comparison and printing
// ---------------------------------------------------------------------------

template <class T>
bool Tensor<T>::operator==(const Tensor& o) const {
    return shape_ == o.shape_ && data_ == o.data_;
}

template <class T>
bool Tensor<T>::allclose(const Tensor& o, T rtol, T atol) const {
    if (shape_ != o.shape_) return false;
    for (std::size_t i = 0; i < data_.size(); ++i)
        if (std::abs(data_[i] - o.data_[i]) > atol + rtol * std::abs(o.data_[i])) return false;
    return true;
}

template <class T>
std::ostream& operator<<(std::ostream& os, const Tensor<T>& t) {
    const auto& d = t.data();
    if (t.ndim() == 0) {
        os << "[]";
    } else if (t.ndim() == 1) {
        os << "[";
        for (std::size_t i = 0; i < d.size(); ++i) os << d[i] << (i + 1 < d.size() ? ", " : "");
        os << "]";
    } else {
        const std::size_t rows = t.dim(0), cols = t.dim(1);
        for (std::size_t i = 0; i < rows; ++i) {
            os << "[";
            for (std::size_t j = 0; j < cols; ++j)
                os << d[i * cols + j] << (j + 1 < cols ? ", " : "");
            os << "]" << (i + 1 < rows ? "\n" : "");
        }
    }
    return os;
}

// ---------------------------------------------------------------------------
// Explicit instantiation: the templates above are compiled once, here.
// ---------------------------------------------------------------------------
template class Tensor<float>;
template class Tensor<double>;
template std::ostream& operator<<(std::ostream&, const Tensor<float>&);
template std::ostream& operator<<(std::ostream&, const Tensor<double>&);
