// Minimal dependency-free test suite. Exit code is non-zero if any check fails.
#include "tensor.hpp"

#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

using Tf = Tensor<float>;
using Td = Tensor<double>;

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(...)                                                              \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(__VA_ARGS__)) {                                                   \
            ++g_failed;                                                         \
            std::cerr << __FILE__ << ":" << __LINE__                            \
                      << "  CHECK failed: " #__VA_ARGS__ "\n";                  \
        }                                                                       \
    } while (0)

#define CHECK_THROWS(Ex, ...)                                                   \
    do {                                                                        \
        ++g_checks;                                                             \
        try {                                                                   \
            (void)(__VA_ARGS__);                                                \
            ++g_failed;                                                         \
            std::cerr << __FILE__ << ":" << __LINE__                            \
                      << "  expected " #Ex " from: " #__VA_ARGS__ "\n";         \
        } catch (const Ex&) {                                                   \
        } catch (...) {                                                         \
            ++g_failed;                                                         \
            std::cerr << __FILE__ << ":" << __LINE__                            \
                      << "  wrong exception type from: " #__VA_ARGS__ "\n";     \
        }                                                                       \
    } while (0)

#define RUN(fn)                      \
    do {                             \
        std::cout << "  " #fn "\n";  \
        fn();                        \
    } while (0)

// ---------------------------------------------------------------------------

static void test_construction() {
    Tf s(3.0f);
    CHECK(s.ndim() == 1 && s.size() == 1 && s.item() == 3.0f);

    Tf v{1, 2, 3};
    CHECK(v.ndim() == 1 && v.size() == 3);
    CHECK(v.shape() == Tf::Shape{3});

    Tf m{{1, 2, 3}, {4, 5, 6}};
    CHECK(m.ndim() == 2 && m.size() == 6);
    CHECK(m.shape() == (Tf::Shape{2, 3}));
    CHECK(m.dim(0) == 2 && m.dim(1) == 3);

    CHECK_THROWS(std::invalid_argument, Tf{{1, 2}, {3}});                 // ragged rows
    CHECK_THROWS(std::invalid_argument, Tf(std::vector<float>{}));        // empty vector
    CHECK_THROWS(std::invalid_argument, Tf(std::vector<std::vector<float>>{}));
    CHECK_THROWS(std::out_of_range, m.dim(2));
    CHECK_THROWS(std::invalid_argument, Tf{1, 2}.item());

    Tf empty;
    CHECK(empty.ndim() == 0 && empty.size() == 0);
}

static void test_indexing() {
    Tf v{10, 20, 30};
    CHECK(v(0) == 10 && v(2) == 30);
    v(1) = 25;
    CHECK(v(1) == 25);

    Tf m{{1, 2, 3}, {4, 5, 6}};
    CHECK(m(0, 0) == 1 && m(0, 2) == 3 && m(1, 0) == 4 && m(1, 2) == 6);
    m(0, 1) = 20;
    CHECK(m(0, 1) == 20);

    const Tf c{{1, 2}, {3, 4}};
    CHECK(c(1, 1) == 4);
    const Tf cv{7, 8};
    CHECK(cv(1) == 8);

    CHECK_THROWS(std::out_of_range, m(2, 0));
    CHECK_THROWS(std::out_of_range, m(0, 3));
    CHECK_THROWS(std::out_of_range, v(3));
    CHECK_THROWS(std::invalid_argument, m(0));      // 2D needs two indices
    CHECK_THROWS(std::invalid_argument, v(0, 0));   // 1D takes one index
}

static void test_factories() {
    Tf z = Tf::zeros({2, 3});
    CHECK(z.shape() == (Tf::Shape{2, 3}));
    // Regression: strides must be set so indexing works on factory-built tensors.
    CHECK(z(1, 2) == 0.0f);
    for (float x : z.data()) CHECK(x == 0.0f);

    Tf o = Tf::ones({3});
    CHECK(o(2) == 1.0f && o.size() == 3);

    Tf f = Tf::full({4}, 7.0f);
    CHECK(f(3) == 7.0f);

    CHECK_THROWS(std::invalid_argument, Tf::zeros({0}));
    CHECK_THROWS(std::invalid_argument, Tf::zeros({}));
    CHECK_THROWS(std::invalid_argument, Tf::zeros({2, 2, 2}));
    CHECK_THROWS(std::invalid_argument, Tf::zeros({2, 0}));
}

static void test_reshape_flatten() {
    Tf m{{1, 2, 3}, {4, 5, 6}};
    m.reshape({3, 2});
    CHECK(m.shape() == (Tf::Shape{3, 2}));
    CHECK(m(0, 1) == 2 && m(1, 0) == 3 && m(2, 1) == 6);

    m.flatten();
    CHECK(m.ndim() == 1 && m.size() == 6);
    CHECK(m(4) == 5);

    m.reshape({2, 3});  // no stale "flattened" state
    CHECK(m(1, 0) == 4 && m(0, 2) == 3);

    m.reshape({6});
    CHECK(m.ndim() == 1);

    CHECK_THROWS(std::invalid_argument, m.reshape({4, 2}));
    CHECK_THROWS(std::invalid_argument, m.reshape({2, 3, 1}));
    CHECK_THROWS(std::invalid_argument, m.reshape({0}));
}

static void test_matmul() {
    // vector . vector -> scalar tensor
    Tf a{1, 2, 3}, b{4, 5, 6};
    Tf dot = a.matmul(b);
    CHECK(dot.shape() == Tf::Shape{1} && dot.item() == 32.0f);

    // matrix . matrix (square)
    Tf A{{1, 2}, {3, 4}}, B{{5, 6}, {7, 8}};
    CHECK(A.matmul(B) == (Tf{{19, 22}, {43, 50}}));

    // matrix . matrix (rectangular)
    Tf R{{1, 2, 3}, {4, 5, 6}}, S{{7, 8}, {9, 10}, {11, 12}};
    CHECK(R.matmul(S) == (Tf{{58, 64}, {139, 154}}));

    // matrix . vector
    CHECK(R.matmul(Tf{1, 0, -1}) == (Tf{-2, -2}));

    // vector . matrix
    CHECK(Tf({1, 2}).matmul(R) == (Tf{9, 12, 15}));

    // identity
    Tf I{{1, 0}, {0, 1}};
    CHECK(A.matmul(I) == A && I.matmul(A) == A);
}

static void test_matmul_errors() {
    Tf A{{1, 2}, {3, 4}};
    Tf R{{1, 2, 3}, {4, 5, 6}};
    CHECK_THROWS(std::invalid_argument, R.matmul(A));            // 2x3 . 2x2
    CHECK_THROWS(std::invalid_argument, Tf{1, 2, 3}.matmul(Tf{1, 2}));
    CHECK_THROWS(std::invalid_argument, A.matmul(Tf{1, 2, 3}));
    CHECK_THROWS(std::invalid_argument, Tf().matmul(A));
}

static void test_transpose() {
    Tf m{{1, 2, 3}, {4, 5, 6}};
    Tf t = m.transpose();
    CHECK(t.shape() == (Tf::Shape{3, 2}));
    CHECK(t == (Tf{{1, 4}, {2, 5}, {3, 6}}));
    CHECK(t.transpose() == m);

    Tf v{1, 2, 3};
    CHECK(v.transpose() == v);

    // (AB)^T == B^T A^T
    Tf A{{1, 2}, {3, 4}}, B{{5, 6}, {7, 8}};
    CHECK(A.matmul(B).transpose() == B.transpose().matmul(A.transpose()));
}

static void test_elementwise() {
    Tf a{{1, 2}, {3, 4}}, b{{10, 20}, {30, 40}};
    CHECK(a + b == (Tf{{11, 22}, {33, 44}}));
    CHECK(b - a == (Tf{{9, 18}, {27, 36}}));
    CHECK(a * b == (Tf{{10, 40}, {90, 160}}));
    CHECK(b / a == (Tf{{10, 10}, {10, 10}}));

    CHECK(a + 1.0f == (Tf{{2, 3}, {4, 5}}));
    CHECK(a - 1.0f == (Tf{{0, 1}, {2, 3}}));
    CHECK(a * 2.0f == (Tf{{2, 4}, {6, 8}}));
    CHECK(a / 2.0f == (Tf{{0.5f, 1}, {1.5f, 2}}));

    CHECK(2.0f * a == (Tf{{2, 4}, {6, 8}}));
    CHECK(1.0f + a == (Tf{{2, 3}, {4, 5}}));
    CHECK(10.0f - a == (Tf{{9, 8}, {7, 6}}));
    CHECK(12.0f / a == (Tf{{12, 6}, {4, 3}}));
    CHECK(-a == (Tf{{-1, -2}, {-3, -4}}));

    CHECK_THROWS(std::invalid_argument, a + Tf{1, 2, 3});
    CHECK_THROWS(std::invalid_argument, a * Tf{{1, 2, 3}, {4, 5, 6}});
}

static void test_broadcasting() {
    Tf m{{1, 2, 3}, {4, 5, 6}};
    Tf bias{10, 20, 30};
    Tf expected{{11, 22, 33}, {14, 25, 36}};

    CHECK(m + bias == expected);
    CHECK(bias + m == expected);                       // vector on the left
    CHECK(m * bias == (Tf{{10, 40, 90}, {40, 100, 180}}));
    CHECK(bias - m == (Tf{{9, 18, 27}, {6, 15, 24}})); // order is preserved
    CHECK_THROWS(std::invalid_argument, m + Tf{1, 2});
}

static void test_compound_assignment() {
    Tf w{{1, 2}, {3, 4}};
    w -= Tf::ones({2, 2}) * 0.5f;                       // gradient-descent style update
    CHECK(w.allclose(Tf{{0.5f, 1.5f}, {2.5f, 3.5f}}));

    w += Tf{10, 20};                                    // broadcast bias into rows
    CHECK(w.allclose(Tf{{10.5f, 21.5f}, {12.5f, 23.5f}}));

    w *= 2.0f;
    CHECK(w.allclose(Tf{{21, 43}, {25, 47}}));
    w /= 2.0f;
    w -= 1.0f;
    w += 1.0f;
    CHECK(w.allclose(Tf{{10.5f, 21.5f}, {12.5f, 23.5f}}));

    Tf v{1, 2};
    CHECK_THROWS(std::invalid_argument, v += Tf{{1, 2}, {3, 4}});  // would change shape
    CHECK_THROWS(std::invalid_argument, w += Tf{1, 2, 3});
}

static void test_apply() {
    Tf x{{-1, 2}, {3, -4}};
    Tf relu = x.apply([](float v) { return v > 0 ? v : 0.0f; });
    CHECK(relu == (Tf{{0, 2}, {3, 0}}));
    CHECK(x(0, 0) == -1);  // original untouched

    Tf sig = Tf{0.0f}.apply([](float v) { return 1.0f / (1.0f + std::exp(-v)); });
    CHECK(sig.allclose(Tf{0.5f}));
}

static void test_reductions() {
    Tf m{{1, 2, 3}, {4, 5, 6}};
    CHECK(m.sum() == 21.0f);
    CHECK(m.sum(0) == (Tf{5, 7, 9}));
    CHECK(m.sum(1) == (Tf{6, 15}));
    CHECK(m.mean() == 3.5f);
    CHECK(m.mean(0) == (Tf{2.5f, 3.5f, 4.5f}));
    CHECK(m.mean(1) == (Tf{2, 5}));

    Tf v{3, 9, 2};
    CHECK(v.sum(0) == Tf{14});
    CHECK(v.argmax() == 1);
    CHECK(v.argmax(0) == std::vector<std::size_t>{1});

    Tf s{{1, 9, 3}, {4, 5, 6}};
    CHECK(s.argmax() == 1);
    CHECK((s.argmax(1) == std::vector<std::size_t>{1, 2}));
    CHECK((s.argmax(0) == std::vector<std::size_t>{1, 0, 1}));

    CHECK_THROWS(std::out_of_range, m.sum(2));
    CHECK_THROWS(std::out_of_range, m.argmax(2));
    CHECK_THROWS(std::invalid_argument, Tf().mean());
    CHECK_THROWS(std::invalid_argument, Tf().argmax());
}

static void test_comparison() {
    Tf a{{1, 2}, {3, 4}};
    CHECK(a == a);
    CHECK(a != (Tf{{1, 2}, {3, 5}}));
    CHECK(a != (Tf{1, 2, 3, 4}));  // same data, different shape

    CHECK(Tf{1.0f}.allclose(Tf{1.0f + 1e-7f}));
    CHECK(!Tf{1.0f}.allclose(Tf{1.1f}));
    CHECK(!Tf{1.0f}.allclose(Tf{1.0f, 1.0f}));
}

static void test_random() {
    Tf::seed(42);
    Tf a = Tf::random_uniform({3, 3}, -1.0f, 1.0f);
    Tf::seed(42);
    Tf b = Tf::random_uniform({3, 3}, -1.0f, 1.0f);
    CHECK(a == b);  // same seed, same numbers
    for (float x : a.data()) CHECK(x >= -1.0f && x <= 1.0f);

    Tf w = Tf::xavier(4, 6);
    CHECK(w.shape() == (Tf::Shape{4, 6}));
    const float limit = std::sqrt(6.0f / 10.0f);
    for (float x : w.data()) CHECK(std::fabs(x) <= limit);

    Tf h = Tf::he(100, 50);
    CHECK(h.shape() == (Tf::Shape{100, 50}));
    CHECK(h != Tf::zeros({100, 50}));
    // sample std should be near sqrt(2 / 100) ~= 0.141
    float m = h.mean();
    float var = (h - m).apply([](float x) { return x * x; }).mean();
    CHECK(std::fabs(std::sqrt(var) - std::sqrt(2.0f / 100.0f)) < 0.02f);

    CHECK_THROWS(std::invalid_argument, Tf::random_uniform({2}, 1.0f, 1.0f));
    CHECK_THROWS(std::invalid_argument, Tf::xavier(0, 3));
}

static void test_dense_layer_forward() {
    // y = relu(X W + b): the building block of the neural network.
    Tf X{{1, 2}, {3, 4}};
    Tf W{{1, 0, -1}, {0, 1, 1}};
    Tf b{0.5f, -10.0f, 0.0f};

    Tf z = X.matmul(W) + b;
    CHECK(z == (Tf{{1.5f, -8, 1}, {3.5f, -6, 1}}));

    Tf a = z.apply([](float v) { return v > 0 ? v : 0.0f; });
    CHECK(a == (Tf{{1.5f, 0, 1}, {3.5f, 0, 1}}));
    CHECK((a.argmax(1) == std::vector<std::size_t>{0, 0}));
}

static void test_double_instantiation() {
    Td A{{1, 2}, {3, 4}};
    CHECK(A.matmul(A) == (Td{{7, 10}, {15, 22}}));
    CHECK(A.mean() == 2.5);
}

static void test_printing() {
    std::ostringstream v;
    v << Tf{1, 2, 3};
    CHECK(v.str() == "[1, 2, 3]");

    std::ostringstream m;
    m << Tf{{1, 2}, {3, 4}};
    CHECK(m.str() == "[1, 2]\n[3, 4]");
}

int main() {
    std::cout << "Running tensor tests\n";
    RUN(test_construction);
    RUN(test_indexing);
    RUN(test_factories);
    RUN(test_reshape_flatten);
    RUN(test_matmul);
    RUN(test_matmul_errors);
    RUN(test_transpose);
    RUN(test_elementwise);
    RUN(test_broadcasting);
    RUN(test_compound_assignment);
    RUN(test_apply);
    RUN(test_reductions);
    RUN(test_comparison);
    RUN(test_random);
    RUN(test_dense_layer_forward);
    RUN(test_double_instantiation);
    RUN(test_printing);

    std::cout << g_checks - g_failed << "/" << g_checks << " checks passed\n";
    return g_failed == 0 ? 0 : 1;
}
