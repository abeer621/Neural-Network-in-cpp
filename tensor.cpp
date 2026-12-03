#include <iostream>
#include <string>
#include <vector>

using namespace std;

template <class T>
class Tensor {
    template<typename T>
    friend ostream& operator<<(ostream& os, const Tensor<T>& t);

private:
    vector<T> data;
    vector<unsigned int> shape;
    vector<unsigned int> stride;

    vector<unsigned int> original_shape;
    bool is_flattened = false;

public:
    Tensor<T>() = default;

    Tensor<T>(T data) {
        this->data.push_back(data);
        shape.push_back(1);
        stride.push_back(1);
    }

    Tensor<T>(vector<T> data) {
        this->data = data;
        shape.push_back(data.size());
        stride.push_back(1);
    }

    Tensor<T>(vector<vector<T>> data) {
        if (data.empty() || data[0].empty())
            throw invalid_argument("Tensor dimensions must be non-zero");

        size_t cols = data[0].size();
        for (size_t i = 1; i < data.size(); ++i) {
            if (data[i].size() != cols)
                throw invalid_argument("All rows must have the same number of columns");
        }

        for (int i = 0; i < data.size(); i++) {
            for (int j = 0; j < data[i].size(); j++) {
                this->data.push_back(data[i][j]);
            }
        }

        shape.push_back(data.size());
        shape.push_back(data[0].size());
        stride.push_back(data[0].size());
        stride.push_back(1);
    }

    Tensor<T> matmul(const Tensor& og) const {
        T result = 0;
        Tensor<T> product;

        if (og.dimension() == 1 && this->dimension() == 1) {
            if (this->data.size() != og.data.size())
                throw invalid_argument("Vectors must have the same length");

            for (int i = 0; i < this->data.size(); i++) {
                result += og(i) * (*this)(i);
            }

            product = Tensor<T>(result);
        }

        else if (og.dimension() == 1 && this->dimension() == 2) {
            vector<T> productdata(this->getshape()[0], 0);

            if (og.getshape()[0] != this->getshape()[1])
                throw invalid_argument("Inner dimensions must match for matmul");

            for (unsigned int j = 0; j < this->getshape()[0]; j++) {
                for (unsigned int k = 0; k < og.getshape()[0]; k++) {
                    productdata[j] += (*this)(j, k) * og(k);
                }
            }

            product = Tensor<T>(productdata);
        }

        else if (og.dimension() == 2 && this->dimension() == 1) {
            vector<T> productdata(og.getshape()[1], 0);

            if (og.getshape()[0] != this->getshape()[0])
                throw invalid_argument("Inner dimensions must match for matmul");

            for (unsigned int j = 0; j < og.getshape()[1]; j++) {
                for (unsigned int k = 0; k < og.getshape()[0]; k++) {
                    productdata[j] += (*og)(k, j) * (*this)(k);
                }
            }

            product = Tensor<T>(productdata);
        }

        else if (og.dimension() == 2 && this->dimension() == 2) {
            vector<vector<T>> productdata(
                this->getshape()[0],
                vector<T>(og.getshape()[1], 0)
            );

            if (this->getshape()[1] != og.getshape()[0])
                throw invalid_argument("Inner dimensions must match for matmul");

            for (unsigned int i = 0; i < og.getshape()[1]; i++) {
                for (unsigned int j = 0; j < this->getshape()[0]; j++) {
                    for (unsigned int k = 0; k < this->getshape()[1]; k++) {
                        productdata[j][i] += (*this)(j, k) * og(k, i);
                    }
                }
            }

            product = Tensor<T>(productdata);
        }

        else {
            throw invalid_argument("Unsupported tensor rank for matmul");
        }

        return product;
    }

    T operator()(unsigned int i) const {
        if (this->dimension() == 1) {
            unsigned int index = stride[0] * i;
            if (index < data.size())
                return data[index];
            else
                throw out_of_range("index out of bounds");
        }
        else {
            throw invalid_argument("missing argument for 2D tensor");
        }
    }

    T operator()(unsigned int i, unsigned int j) const {
        if (this->dimension() == 2) {
            unsigned int index = i * stride[0] + j * stride[1];
            if (i < shape[0] && j < shape[1])
                return data[index];
            else
                throw out_of_range("index out of bounds");
        }
        else {
            throw invalid_argument("too many arguments for 1D tensor");
        }
    }

    unsigned int dimension() const {
        return shape.size();
    }

    vector<unsigned int> getshape() const {
        return shape;
    }

    unsigned int sized(unsigned int t) const {
        return shape[t];
    }

    void flatten() {
        if (this->dimension() != 2)
            throw invalid_argument("Flatten can only implemented for 2D tensors");

        original_shape = shape;
        is_flattened = true;

        shape = { shape[0] * shape[1] };
        stride = { 1 };
    }

    void unflatten() {
        if (!is_flattened)
            throw invalid_argument("Tensor was not flattened");

        shape = original_shape;
        stride = { shape[1], 1 };

        is_flattened = false;
        original_shape.clear();
    }

    void reshape(vector<unsigned int> newShape) {
        if (this->dimension() == 2) {
            if (newShape.size() == 2) {
                if (newShape[0] * newShape[1] != this->data.size())
                    throw invalid_argument("New shape incompatible with data size");

                shape = newShape;
                stride = { newShape[1], 1 };
            }
            else if (newShape.size() == 1) {
                if (newShape[0] != this->data.size())
                    throw invalid_argument("New shape incompatible with data size");

                flatten();
            }
            else {
                throw invalid_argument("New shape must be 1D or 2D");
            }
        }

        else if (this->dimension() == 1) {
            if (newShape.size() == 2) {
                if (this->data.size() != newShape[0] * newShape[1])
                    throw invalid_argument("New shape incompatible with data size");

                shape = newShape;
                stride = { newShape[1], 1 };
            }
            else {
                throw invalid_argument("New Shape must be 2D");
            }
        }

        else {
            throw invalid_argument("cannot reshape an ND tensor");
        }
    }

    unsigned int num_elements() const {
        if (this->dimension() == 1)
            return shape[0];
        else if (this->dimension() == 2)
            return shape[0] * shape[1];
        else
            return data.size();
    }

    void fill(unsigned int rows, unsigned int cols, T filler = 0) {
        data.assign(rows * cols, filler);
        shape.clear();
        stride.clear();

        if (rows == 1 && cols == 1) {
            shape.push_back(1);
            stride.push_back(1);
        }
        else {
            shape.push_back(rows);
            shape.push_back(cols);
            stride.push_back(cols);
            stride.push_back(1);
        }
    }

    void fill(unsigned int elems, T filler = 0) {
        data.assign(elems, filler);
        shape = { elems };
        stride = { 1 };
    }

    Tensor<T> operator+(const Tensor<T>& a) const {
        if (a.shape != shape)
            throw invalid_argument("element-wise operations are only defined for tensors of the same shape");

        Tensor<T> result = *this;
        for (unsigned int i = 0; i < data.size(); i++)
            result.data[i] += a.data[i];

        return result;
    }

    Tensor<T> operator-(const Tensor<T>& a) const {
        if (a.shape != shape)
            throw invalid_argument("Shapes must match");

        Tensor<T> result = *this;
        for (unsigned int i = 0; i < data.size(); i++)
            result.data[i] -= a.data[i];

        return result;
    }

    Tensor<T> operator/(const Tensor<T>& a) const {
        if (a.shape != shape)
            throw invalid_argument("Shapes must match");

        Tensor<T> result = *this;
        for (unsigned int i = 0; i < data.size(); i++)
            result.data[i] /= a.data[i];

        return result;
    }

    Tensor<T> operator*(const Tensor<T>& a) const {
        if (a.shape != shape)
            throw invalid_argument("Shapes must match");

        Tensor<T> result = *this;
        for (unsigned int i = 0; i < data.size(); i++)
            result.data[i] *= a.data[i];

        return result;
    }

    Tensor<T> operator+(T a) const {
        Tensor<T> result = *this;
        for (unsigned int i = 0; i < data.size(); i++)
            result.data[i] += a;

        return result;
    }

    Tensor<T> operator-(T a) const {
        Tensor<T> result = *this;
        for (unsigned int i = 0; i < data.size(); i++)
            result.data[i] -= a;

        return result;
    }

    Tensor<T> operator/(T a) const {
        Tensor<T> result = *this;
        for (unsigned int i = 0; i < data.size(); i++)
            result.data[i] /= a;

        return result;
    }

    Tensor<T> operator*(T a) const {
        Tensor<T> result = *this;
        for (unsigned int i = 0; i < data.size(); i++)
            result.data[i] *= a;

        return result;
    }
};

template<typename T>
ostream& operator<<(ostream& os, const Tensor<T>& t) {
    if (t.dimension() == 1) {
        os << "[";
        for (unsigned int i = 0; i < t.sized(0); ++i) {
            os << t.data[i];
            if (i != t.sized(0) - 1) os << ", ";
        }
        os << "]";
    }

    else if (t.dimension() == 2) {
        unsigned int rows = t.sized(0);
        unsigned int cols = t.sized(1);

        for (unsigned int i = 0; i < rows; ++i) {
            os << "[";
            for (unsigned int j = 0; j < cols; ++j) {
                os << t.data[i * cols + j];
                if (j != cols - 1) os << ", ";
            }
            os << "]";
            if (i != rows - 1) os << "\n";
        }
    }

    else {
        os << "Tensor<" << typeid(T).name() << "> with shape {";
        auto s = t.getshape();
        for (unsigned int i = 0; i < s.size(); ++i) {
            os << s[i];
            if (i != s.size() - 1) os << ", ";
        }
        os << "} not supported for printing.";
    }

    return os;
}
