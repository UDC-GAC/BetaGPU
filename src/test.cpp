#include "src_ref/BetaDistGsl.hpp"
#include "beta_cuda/BetaDistCuda.hpp"
#include "beta_cuda/GPU_Array.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

constexpr size_t SMALL_SIZE = 10000000;

constexpr double PRECISION_TOLERANCE_DOUBLE = 1e-7;
constexpr double PRECISION_TOLERANCE_CLOSE_EQ = 1e-13;
constexpr double RELATIVE_TOLERANCE_DOUBLE = 1e-12;
constexpr double RELATIVE_TOLERANCE_FLOAT = 1e-5;

constexpr double INF = std::numeric_limits<double>::infinity();
constexpr double NOT_A_NUMBER = std::numeric_limits<double>::quiet_NaN();

using std::vector;

/* ----- Helpers ----- */

// Uniform values in the open interval (0, 1). The seed is fixed, so that a failure can be repeated.
template <typename T>
void fill_random(T *x, size_t size) {
  std::mt19937_64 generator(4135);
  std::uniform_real_distribution<double> uniform(1e-12, 1.0 - 1e-12);
  for (size_t i = 0; i < size; i++)
    x[i] = uniform(generator);
}

vector<double> random_points(size_t size) {
  vector<double> x(size);
  fill_random(x.data(), size);
  return x;
}

template <typename Function>
vector<double> reference(Function function, const vector<double> &x, double alpha, double beta) {
  vector<double> y(x.size());
#pragma omp parallel for schedule(static, 1024)
  for (size_t i = 0; i < x.size(); i++)
    y[i] = function(x[i], alpha, beta);
  return y;
}

// One failure with the worst element, instead of one per element. A NaN in only one side fails.
template <typename A, typename B, typename Error>
void expect_all(const A *expected, const B *actual, size_t size, double tolerance, Error error) {
  size_t failures = 0, worst = 0;
  double worst_error = -1.0;
  for (size_t i = 0; i < size; i++) {
    if (expected[i] == actual[i] || (std::isnan(expected[i]) && std::isnan(actual[i])))
      continue;
    double e = error(expected[i], actual[i]);
    if (std::isnan(e))
      e = INF;
    failures += !(e <= tolerance);
    if (e > worst_error) {
      worst_error = e;
      worst = i;
    }
  }
  EXPECT_EQ(failures, 0u) << "of " << size << " elements. Worst: element " << worst << ", expected "
                          << expected[worst] << ", got " << actual[worst] << ", error " << worst_error;
}

template <typename A, typename B>
void expect_all_near(const A *expected, const B *actual, size_t size, double tolerance) {
  expect_all(expected, actual, size, tolerance, [](double e, double a) { return std::fabs(e - a); });
}

// Below the smallest normal number there are no digits left to compare
template <typename A, typename B>
void expect_all_relative(const A *expected, const B *actual, size_t size, double tolerance) {
  expect_all(expected, actual, size, tolerance, [](double e, double a) {
    return std::fabs(e - a) / std::max(std::fabs(e), std::numeric_limits<double>::min());
  });
}

template <typename A, typename B>
void expect_all_equal(const A *expected, const B *actual, size_t size) {
  expect_all_near(expected, actual, size, 0.0);
}

class BETA_TEST : public ::testing::Test {
protected:
  const vector<double> x = random_points(SMALL_SIZE);
  const double alpha = .1;
  const double beta = .1;
};

class GPU_ARRAY_TEST : public ::testing::Test {
protected:
  void SetUp() override {
    fill_random(x.host_data(), SMALL_SIZE);
    x.get_device_data();
  }

  GPU_Array<double> x = GPU_Array<double>(SMALL_SIZE);
  const double alpha = .1;
  const double beta = .1;
};

// Leaves the default tile size after tests that change it
class TILE_TEST : public ::testing::TestWithParam<size_t> {
protected:
  void SetUp() override { beta_cuda_set_tile_size(GetParam()); }
  void TearDown() override { beta_cuda_set_tile_size(0); }
};

/* ----- Each function on its own: only that it runs, and its time ----- */

TEST_F(BETA_TEST, SmallGSLTestPDF) {
  reference(betapdf, x, alpha, beta);
}

TEST_F(BETA_TEST, SmallCUDATestPDF) {
  vector<double> y2(x.size());
  betapdf_cuda(x.data(), y2.data(), alpha, beta, x.size());
}

TEST_F(BETA_TEST, SmallCUDATestFloatPDF) {
  vector<float> x_f(x.begin(), x.end()), y_f(x.size());
  betapdf_cuda(x_f.data(), y_f.data(), static_cast<float>(alpha), static_cast<float>(beta), x.size());
}

TEST_F(BETA_TEST, SmallGSLTestCDF) {
  reference(betacdf, x, alpha, beta);
}

TEST_F(BETA_TEST, SmallCUDATestCDF) {
  vector<double> y2(x.size());
  betacdf_cuda(x.data(), y2.data(), alpha, beta, x.size());
}

/* ----- Comparison with GSL ----- */

TEST_F(BETA_TEST, SmallComaprisonPDF) {
  const vector<double> y1 = reference(betapdf, x, alpha, beta);
  vector<double> y2(x.size());
  betapdf_cuda(x.data(), y2.data(), alpha, beta, x.size());

  expect_all_near(y1.data(), y2.data(), x.size(), PRECISION_TOLERANCE_DOUBLE);
  expect_all_relative(y1.data(), y2.data(), x.size(), RELATIVE_TOLERANCE_DOUBLE);
}

// The PDF goes up to infinity at the ends, so the error has to be relative. The reference uses the
// points already rounded to float: rounding x moves the result more than the function's own error.
TEST_F(BETA_TEST, SmallComparisonFloatPDF) {
  vector<float> x_f(x.begin(), x.end()), y_f(x.size());
  const vector<double> x_rounded(x_f.begin(), x_f.end());
  const vector<double> y1 = reference(betapdf, x_rounded, alpha, beta);
  betapdf_cuda(x_f.data(), y_f.data(), static_cast<float>(alpha), static_cast<float>(beta), x.size());

  expect_all_relative(y1.data(), y_f.data(), x.size(), RELATIVE_TOLERANCE_FLOAT);
}

TEST_F(BETA_TEST, SmallComaprisonCDF) {
  const vector<double> y1 = reference(betacdf, x, alpha, beta);
  vector<double> y2(x.size());
  betacdf_cuda(x.data(), y2.data(), alpha, beta, x.size());

  expect_all_near(y1.data(), y2.data(), x.size(), PRECISION_TOLERANCE_CLOSE_EQ);
}

TEST_F(BETA_TEST, SmallComparisonCDF_GPU_CPU) {
  const vector<double> y1 = reference(betacdf, x, alpha, beta);
  vector<double> y2(x.size());
  betacdf_cuda_GPU_CPU(x.data(), y2.data(), alpha, beta, x.size());

  expect_all_near(y1.data(), y2.data(), x.size(), PRECISION_TOLERANCE_CLOSE_EQ);
}

TEST(PARAMETER_TEST, ComparisonOverParameters) {
  const vector<double> x = random_points(20000);
  vector<double> y(x.size());

  for (double alpha : {0.05, 1.0, 2.5, 9.9, 10.1, 75.0, 400.0}) {
    for (double beta : {0.05, 1.0, 3.0, 9.9, 10.1, 60.0, 500.0}) {
      SCOPED_TRACE(testing::Message() << "alpha = " << alpha << ", beta = " << beta);

      betapdf_cuda(x.data(), y.data(), alpha, beta, x.size());
      expect_all_relative(reference(betapdf, x, alpha, beta).data(), y.data(), x.size(), 1e-11);

      betacdf_cuda(x.data(), y.data(), alpha, beta, x.size());
      expect_all_near(reference(betacdf, x, alpha, beta).data(), y.data(), x.size(), 1e-12);
    }
  }
}

/* ----- Large parameters. Reference values computed with dbeta and pbeta of R 4.5 ----- */

struct ReferenceValue { double x, alpha, beta, value; };

TEST(PARAMETER_TEST, LargeParametersPDF) {
  // 1 / B(alpha, beta) overflows in all of them
  const ReferenceValue values[] = {
    {0.5, 1000, 1000, 35.678022291708636},
    {0.49, 600, 600, 21.745151195728496},
    {0.3, 2e4, 5e4, 2.7919379257366346e-13},
    {0.4999, 1e6, 1e6, 1084.1346940861067},
    {0.99998, 2e5, 5.3, 37329.504693323979},
    {1e-7, 0.02, 1e6, 174772.34463211638}};
  for (const ReferenceValue &v : values) {
    double y;
    betapdf_cuda(&v.x, &y, v.alpha, v.beta, 1);
    EXPECT_NEAR(y, v.value, 1e-8 * v.value) << "x = " << v.x << ", alpha = " << v.alpha << ", beta = " << v.beta;
  }
}

TEST(PARAMETER_TEST, LargeParametersCDF) {
  const ReferenceValue values[] = {
    {0.5, 1000, 1000, 0.5},
    {0.285, 2e4, 5e4, 0.33821386256324526},
    {0.4999, 1e6, 1e6, 0.38864871786231014},
    {0.50001, 1e7, 1e7, 0.53563496227690222},
    {0.99998, 2e5, 5.3, 0.68092402138239627},
    {0.99999, 3e4, 0.5, 0.43857878916600723},
    {1e-7, 0.02, 1e6, 0.96391957707561327},
    {1e-200, 0.5, 0.5, 6.3661977236758127e-101}};
  for (const ReferenceValue &v : values) {
    double y;
    betacdf_cuda(&v.x, &y, v.alpha, v.beta, 1);
    EXPECT_NEAR(y, v.value, 1e-7 * v.value) << "x = " << v.x << ", alpha = " << v.alpha << ", beta = " << v.beta;
  }
}

TEST(PARAMETER_TEST, LargeParametersAreFinite) {
  const vector<double> x = random_points(100000);
  vector<double> near_mode(x.size()), y(x.size());
  for (double alpha : {0.02, 5.3, 3e4, 1e7}) {
    for (double beta : {0.5, 1e3, 2e5, 1e7}) {
      SCOPED_TRACE(testing::Message() << "alpha = " << alpha << ", beta = " << beta);
      const double mean = alpha / (alpha + beta);
      const double deviation = std::sqrt(mean * (1 - mean) / (alpha + beta + 1));
      for (size_t i = 0; i < x.size(); i++)
        near_mode[i] = std::clamp(mean + 8 * deviation * (x[i] - 0.5), 1e-300, 1 - 1e-16);

      betacdf_cuda(near_mode.data(), y.data(), alpha, beta, x.size());
      EXPECT_TRUE(std::all_of(y.begin(), y.end(), [](double v) { return v >= 0 && v <= 1 + 1e-7; }));
      betapdf_cuda(near_mode.data(), y.data(), alpha, beta, x.size());
      EXPECT_TRUE(std::all_of(y.begin(), y.end(), [](double v) { return v >= 0 && std::isfinite(v); }));
    }
  }
}

/* ----- Limits and invalid input ----- */

const vector<double> EDGES = {NOT_A_NUMBER, -INF, -1.0, 0.0, 1.0, 2.0, INF};

TEST(EDGE_TEST, PDF) {
  struct Case { double alpha, beta, at_0, at_1; };
  for (const Case &c : {Case{.5, .5, INF, INF}, Case{1, 3, 3, 0}, Case{3, 1, 0, 3}, Case{2, 2, 0, 0}, Case{1, 1, 1, 1}}) {
    SCOPED_TRACE(testing::Message() << "alpha = " << c.alpha << ", beta = " << c.beta);
    const vector<double> expected = {NOT_A_NUMBER, 0, 0, c.at_0, c.at_1, 0, 0};
    vector<double> y(EDGES.size());
    betapdf_cuda(EDGES.data(), y.data(), c.alpha, c.beta, y.size());
    expect_all_equal(expected.data(), y.data(), y.size());

    const vector<float> edges_f(EDGES.begin(), EDGES.end());
    vector<float> y_f(EDGES.size());
    betapdf_cuda(edges_f.data(), y_f.data(), static_cast<float>(c.alpha), static_cast<float>(c.beta), y.size());
    expect_all_equal(expected.data(), y_f.data(), y.size());
  }
}

TEST(EDGE_TEST, CDF) {
  const vector<double> expected = {NOT_A_NUMBER, 0, 0, 0, 1, 1, 1};
  vector<double> y(EDGES.size());
  betacdf_cuda(EDGES.data(), y.data(), 2., 3., y.size());
  expect_all_equal(expected.data(), y.data(), y.size());
  betacdf_cuda_GPU_CPU(EDGES.data(), y.data(), 2., 3., y.size());
  expect_all_equal(expected.data(), y.data(), y.size());
}

TEST(EDGE_TEST, InvalidParametersGiveNaN) {
  vector<double> x = EDGES, y(EDGES.size() + 1);
  x.push_back(0.5);
  const auto all_nan = [&] { return std::all_of(y.begin(), y.end(), [](double v) { return std::isnan(v); }); };

  for (auto [alpha, beta] : {std::pair(-1., 2.), {0., 2.}, {2., 0.}, {NOT_A_NUMBER, 2.}, {2., NOT_A_NUMBER}, {INF, 2.}}) {
    SCOPED_TRACE(testing::Message() << "alpha = " << alpha << ", beta = " << beta);
    betapdf_cuda(x.data(), y.data(), alpha, beta, x.size());
    EXPECT_TRUE(all_nan());
    betacdf_cuda(x.data(), y.data(), alpha, beta, x.size());
    EXPECT_TRUE(all_nan());
    betacdf_cuda_GPU_CPU(x.data(), y.data(), alpha, beta, x.size());
    EXPECT_TRUE(all_nan());
    betacdf_cuda(x.data(), y.data(), &alpha, &beta, x.size(), 1);
    EXPECT_TRUE(all_nan());
  }
}

TEST(EDGE_TEST, Sizes) {
  const vector<double> x = random_points(1000);
  vector<double> all(x.size());
  betacdf_cuda(x.data(), all.data(), 2., 3., x.size());

  for (size_t size : {0, 1, 255, 256, 257, 999}) {
    vector<double> y(x.size(), -7.0);
    betacdf_cuda(x.data(), y.data(), 2., 3., size);
    expect_all_equal(all.data(), y.data(), size);
    EXPECT_TRUE(std::all_of(y.begin() + size, y.end(), [](double v) { return v == -7.0; })) << "wrote after the end";
  }
  EXPECT_NO_THROW(betacdf_cuda(nullptr, nullptr, 2., 3., 0));
  EXPECT_NO_THROW(betacdf_cuda(nullptr, nullptr, 2., 3., 0, Memory_Type::DEVICE));
  EXPECT_NO_THROW(betacdf_cuda(x.data(), nullptr, x.data(), x.data(), x.size(), 0));
}

TEST(EDGE_TEST, GpuPointerInHostCallThrows) {
  GPU_Array<double> x(10);
  vector<double> y(10);
  EXPECT_THROW(betapdf_cuda(x.get_device_data(), y.data(), 2., 3., 10), std::invalid_argument);
  x.host_data()[0] = 0.5;
  EXPECT_NO_THROW(betapdf_cuda(x.get_host_data(), y.data(), 2., 3., 1));
  EXPECT_NEAR(y[0], 1.5, 1e-14);
}

/* ----- Tiles: any tile size gives the same result as one distribution at a time ----- */

TEST_P(TILE_TEST, SameResult) {
  constexpr size_t N = 3001, M = 23;
  const vector<double> x = random_points(N);
  vector<double> alpha(M), beta(M), expected(N), y(N * M, -7.0);
  for (size_t i = 0; i < M; i++) {
    alpha[i] = 0.3 * (i + 1);
    beta[i] = 11 - 0.4 * i;
  }

  betacdf_cuda(x.data(), y.data(), alpha.data(), beta.data(), N, M);

  beta_cuda_set_tile_size(0);
  for (size_t i = 0; i < M; i++) {
    betacdf_cuda(x.data(), expected.data(), alpha[i], beta[i], N);
    expect_all_equal(expected.data(), y.data() + i * N, N);
  }
}

INSTANTIATE_TEST_SUITE_P(Sizes, TILE_TEST, ::testing::Values(100, 3000, 3001, 3002, 7000, 3001 * 23, 1 << 20));

// More distributions than the 65535 rows of a CUDA grid, from CPU and GPU memory
TEST(TILE_TEST_ARRAY, ManyDistributions) {
  constexpr size_t N = 3, M = 70001;
  const vector<double> x = {.2, .5, .9}, beta(M, 2.);
  vector<double> alpha(M), y(N * M), expected(N * M);
  for (size_t i = 0; i < M; i++) {
    alpha[i] = 1 + i * 1e-3;
    for (size_t j = 0; j < N; j++)
      expected[i * N + j] = alpha[i] * (alpha[i] + 1) * std::pow(x[j], alpha[i] - 1) * (1 - x[j]);
  }

  betapdf_cuda(x.data(), y.data(), alpha.data(), beta.data(), N, M);
  expect_all_relative(expected.data(), y.data(), N * M, 1e-11);

  GPU_Array<double> x_g(x.data(), N), alpha_g(alpha.data(), M), beta_g(beta.data(), M), y_g(N * M);
  betapdf_cuda(x_g.get_device_data(), y_g.device_data(false), alpha_g.get_device_data(), beta_g.get_device_data(), N, M, Memory_Type::DEVICE);
  expect_all_relative(expected.data(), y_g.get_host_data(), N * M, 1e-11);
}

TEST(THREAD_TEST, ConcurrentCalls) {
  constexpr int THREADS = 8;
  const vector<double> x = random_points(10007);
  vector<vector<double>> y(THREADS, vector<double>(x.size()));
  vector<std::thread> threads;
  for (int t = 0; t < THREADS; t++)
    threads.emplace_back([&, t] {
      for (int i = 0; i < 20; i++) {
        betacdf_cuda(x.data(), y[t].data(), t + 1., 2., x.size());
        if (i == 10) beta_cuda_release_memory();
      }
    });
  for (std::thread &thread : threads)
    thread.join();

  vector<double> expected(x.size());
  for (int t = 0; t < THREADS; t++) {
    betacdf_cuda(x.data(), expected.data(), t + 1., 2., x.size());
    expect_all_equal(expected.data(), y[t].data(), x.size());
  }
}

/* ----- Tests for zero-copy functions ----- */

TEST_F(GPU_ARRAY_TEST, SmallGPUArrayTestPDF) {
  vector<double> y1(SMALL_SIZE);
  GPU_Array<double> y2(SMALL_SIZE);

  betapdf_cuda(x.get_host_data(), y1.data(), alpha, beta, x.get_size());
  betapdf_cuda(x.get_device_data(), y2.device_data(false), alpha, beta, x.get_size(), Memory_Type::DEVICE);

  expect_all_equal(y1.data(), y2.get_host_data(), SMALL_SIZE);
}

TEST_F(GPU_ARRAY_TEST, SmallGPUArrayTestFloatPDF) {
  vector<float> y1(SMALL_SIZE);
  GPU_Array<float> y2(SMALL_SIZE);
  GPU_Array<float> x_f(SMALL_SIZE);

  std::transform(x.get_host_data(), x.get_host_data() + x.get_size(), x_f.host_data(), [](double d) { return (float)d; });

  betapdf_cuda(x_f.get_host_data(), y1.data(), alpha, beta, x.get_size());
  betapdf_cuda(x_f.get_device_data(), y2.device_data(false), alpha, beta, x.get_size(), Memory_Type::DEVICE);

  expect_all_equal(y1.data(), y2.get_host_data(), SMALL_SIZE);
}

TEST_F(GPU_ARRAY_TEST, SmallGPUArrayTestCDF) {
  vector<double> y1(SMALL_SIZE);
  GPU_Array<double> y2(SMALL_SIZE);

  betacdf_cuda(x.get_host_data(), y1.data(), alpha, beta, x.get_size());
  betacdf_cuda(x.get_device_data(), y2.device_data(false), alpha, beta, x.get_size(), Memory_Type::DEVICE);

  expect_all_equal(y1.data(), y2.get_host_data(), SMALL_SIZE);
}

TEST_F(GPU_ARRAY_TEST, SmallGPUArrayTestCDF_GPU_CPU) {
  GPU_Array<double> y2(SMALL_SIZE);

  EXPECT_THROW(betacdf_cuda_GPU_CPU(x.get_device_data(), y2.device_data(false), alpha, beta, x.get_size(), Memory_Type::DEVICE), std::runtime_error);
}

/* ----- Tests for array functions ----- */

TEST_F(GPU_ARRAY_TEST, SmallGPUArrayTestPDFArray) {
  vector<double> y1(SMALL_SIZE);
  vector<double> y2(SMALL_SIZE * 3);
  std::array<double, 3> alpha_arr = {alpha, alpha*2., alpha*3.};
  std::array<double, 3> beta_arr = {beta, beta*2., beta*3.};

  betapdf_cuda(x.get_host_data(), y2.data(), alpha_arr.data(), beta_arr.data(), x.get_size(), 3);

  for (int i = 0; i < 3; i++) {
    betapdf_cuda(x.get_host_data(), y1.data(), alpha_arr[i], beta_arr[i], x.get_size());
    expect_all_equal(y1.data(), y2.data() + i*SMALL_SIZE, SMALL_SIZE);
  }
}

TEST_F(GPU_ARRAY_TEST, SmallGPUArrayTestCDFArray) {
  vector<double> y1(SMALL_SIZE);
  vector<double> y2(SMALL_SIZE * 3);
  std::array<double, 3> alpha_arr = {alpha, alpha*2., alpha*3.};
  std::array<double, 3> beta_arr =  {beta, beta*2., beta*3.};

  betacdf_cuda(x.get_host_data(), y2.data(), alpha_arr.data(), beta_arr.data(), x.get_size(), 3);

  for (int i = 0; i < 3; i++) {
    betacdf_cuda(x.get_host_data(), y1.data(), alpha_arr[i], beta_arr[i], x.get_size());
    expect_all_equal(y1.data(), y2.data() + i*SMALL_SIZE, SMALL_SIZE);
  }
}

/* ----- GPU_Array ----- */

vector<int> to_vector(GPU_Array<int> &array) {
  return vector<int>(array.get_host_data(), array.get_host_data() + array.get_size());
}

TEST(GPU_ARRAY_CLASS_TEST, CopyAndMove) {
  const vector<int> small = {1, 2, 3}, big = {4, 5, 6, 7, 8};
  GPU_Array<int> a(small.data(), 3), b(big.data(), 5);

  GPU_Array<int> copy(a);
  copy.host_data()[0] = 100;
  EXPECT_EQ(to_vector(a), small);

  copy = b;
  EXPECT_EQ(to_vector(copy), big);
  EXPECT_EQ(to_vector(b), big);

  a = std::move(b);
  EXPECT_EQ(to_vector(a), big);
  EXPECT_EQ(b.get_size(), 0u);
  EXPECT_EQ(b.get_host_data(), nullptr);

  GPU_Array<int> moved(std::move(a));
  EXPECT_EQ(to_vector(moved), big);
  EXPECT_EQ(a.get_size(), 0u);

  a = copy; // a moved-from array can be used again
  EXPECT_EQ(to_vector(a), big);

  GPU_Array<int> empty, empty_copy(empty);
  empty_copy = empty;
  EXPECT_EQ(empty_copy.get_size(), 0u);
}

TEST(GPU_ARRAY_CLASS_TEST, CopyKeepsTheNewerSide) {
  const vector<int> data = {1, 2, 3};
  GPU_Array<int> source(data.data(), 3), a(3);
  a.set_device_data(source.get_device_data(), 3, false);
  EXPECT_EQ(a.get_memory_state(), MemoryState::DEVICE_ONLY);
  GPU_Array<int> copy(a);
  EXPECT_EQ(to_vector(copy), data);
  EXPECT_EQ(copy.get_memory_state(), MemoryState::IN_SYNC);
}

TEST(GPU_ARRAY_CLASS_TEST, PartialUpdates) {
  const vector<int> data = {1, 2, 3, 4}, two = {8, 9}, five(5);
  GPU_Array<int> a(data.data(), 4), b(4), source(two.data(), 2);

  // The newer data is only in the GPU when part of the CPU copy is replaced
  b.set_device_data(a.get_device_data(), 4, false);
  b.set_host_data(two.data(), 2);
  EXPECT_EQ(to_vector(b), (vector<int>{8, 9, 3, 4}));

  a.host_data()[3] = 7;
  a.set_device_data(source.get_device_data(), 2);
  EXPECT_EQ(to_vector(a), (vector<int>{8, 9, 3, 7}));

  EXPECT_THROW(a.set_host_data(five.data(), 5), std::out_of_range);
  EXPECT_THROW(a.set_device_data(b.get_device_data(), 5), std::out_of_range);
}

int
main (int argc, char *argv[]) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
