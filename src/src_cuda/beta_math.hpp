#pragma once

// Beta distribution maths shared by the GPU kernels and the host code (internal header).

#include <math.h>

#include <limits>

#ifdef __CUDACC__
#define BETA_HD __host__ __device__ __forceinline__
#else
#define BETA_HD inline
#endif

namespace beta_math {

constexpr double EPSILON = 2.2204460492503131e-16;
constexpr double LN_SQRT_2PI = 0.918938533204672741780329736406;
constexpr double MAX_DOUBLE = std::numeric_limits<double>::max();
constexpr double INFINITE = std::numeric_limits<double>::infinity();
constexpr double QUIET_NAN = std::numeric_limits<double>::quiet_NaN();

// The continued fraction needs about sqrt(max(a, b)) iterations close to the mode
constexpr int CF_MAX_ITER = 20000;

BETA_HD double fused(double a, double b, double c) {
#ifdef __CUDA_ARCH__
  return fma(a, b, c);
#else
  return a * b + c; // without -mfma, std::fma is a slow software routine
#endif
}

// Reciprocal used only to rescale, so it does not need to be exact. On the GPU it is a single
// instruction (about 20 correct bits) instead of a full division.
BETA_HD double rough_reciprocal(double v) {
#ifdef __CUDA_ARCH__
  double r;
  asm("rcp.approx.ftz.f64 %0, %1;" : "=d"(r) : "d"(v));
  return r;
#else
  return 1.0 / v;
#endif
}

// lgamma(x) - [(x - 0.5) ln(x) - x + ln(sqrt(2 pi))] for x >= 10 (Stirling series)
BETA_HD double lgamma_correction(double x) {
  const double t = 1.0 / (x * x);
  double s = 1.0 / 156.0;
  s = s * t - 691.0 / 360360.0;
  s = s * t + 1.0 / 1188.0;
  s = s * t - 1.0 / 1680.0;
  s = s * t + 1.0 / 1260.0;
  s = s * t - 1.0 / 360.0;
  s = s * t + 1.0 / 12.0;
  return s / x;
}

BETA_HD double log_gamma(double x) {
#if defined(__CUDA_ARCH__) || !defined(__GLIBC__)
  return lgamma(x);
#else
  int sign; // std::lgamma writes a global variable, which is a data race between threads
  return ::lgamma_r(x, &sign);
#endif
}

// ln(B(a, b)). For large arguments the plain lgamma(a) + lgamma(b) - lgamma(a + b) subtracts huge
// numbers and loses most digits, so the large terms are cancelled by hand (same split as R's lbeta).
// NaN if a or b is not a positive finite number.
BETA_HD double ln_beta(double a, double b) {
  const double p = a < b ? a : b;
  const double q = a < b ? b : a;

  if (!(p > 0.0 && q <= MAX_DOUBLE && a == a && b == b))
    return QUIET_NAN;

  if (q < 10.0)
    return log_gamma(p) + log_gamma(q) - log_gamma(p + q);

  const double corr_q = lgamma_correction(q) - lgamma_correction(p + q);
  const double q_term = log1p(-p / (p + q));

  if (p < 10.0)
    return log_gamma(p) + corr_q + p - p * log(p + q) + (q - 0.5) * q_term;

  return -0.5 * log(q) + LN_SQRT_2PI + lgamma_correction(p) + corr_q
         + (p - 0.5) * log(p / (p + q)) + q * q_term;
}

// PDF of one point. T is double or float.
//   ln_norm = -ln(B(a, b)), NaN for invalid parameters
// Working with logarithms avoids the overflow of 1 / B(a, b), and costs one log, one log1p and one
// exp instead of two pow.
template <typename T>
BETA_HD T beta_pdf_point(T x, T a, T b, T ln_norm) {
  constexpr T infinity = static_cast<T>(INFINITE);

  if (ln_norm != ln_norm) return ln_norm;
  if (!(x > T(0) && x < T(1))) {
    if (x == T(0)) return a < T(1) ? infinity : (a == T(1) ? b : T(0));
    if (x == T(1)) return b < T(1) ? infinity : (b == T(1) ? a : T(0));
    return x != x ? x : T(0);
  }
  return exp(ln_norm + (a - T(1)) * log(x) + (b - T(1)) * log1p(-x));
}

// Continued fraction of the incomplete beta function, with the coefficients of
// https://github.com/ampl/gsl/blob/master/cdf/beta_inc.c#L26
//
// It is evaluated with the forward recurrence of its numerators and denominators (as in Cephes'
// incbcf) instead of GSL's Lentz method, which needs six divisions per iteration. Here the
// denominators of the coefficients are multiplied through, and the only per-iteration division is
// the rough reciprocal that keeps the numbers in range: a factor common to all four is neutral.
//
// eps_abs: stop when the change is below it (0 = only the relative criterion).
// iterations: if not null, receives the number of iterations done.
BETA_HD double beta_cont_frac(const double a, const double b, const double x, const double eps_abs,
                              int *iterations = nullptr) {
  double num_prev = 1.0, den_prev = 1.0;
  double num = 1.0, den = 1.0 - (a + b) * x / (a + 1.0);
  double k = 0.0, a_2k = a;
  double last_change = MAX_DOUBLE, last_size = 1.0;

  for (int i = 1; i <= CF_MAX_ITER; ++i) {
    if (iterations) *iterations = i;

    k += 1.0;
    const double a_2km1 = a_2k + 1.0;
    a_2k += 2.0;

    /* first step: coefficient n1 / d1 */
    const double n1 = k * (b - k) * x;
    if (n1 == 0.0) // b is an integer: the fraction ends here, exactly
      return num / den;
    const double d1 = a_2km1 * a_2k;
    const double num_d1 = d1 * num;
    const double den_d1 = d1 * den;
    const double num_half = fused(n1, num_prev, num_d1);
    const double den_half = fused(n1, den_prev, den_d1);

    /* second step: coefficient n2 / d2 */
    const double n2 = -(a + k) * (a + b + k) * x;
    const double d2 = a_2k * (a_2k + 1.0);
    const double num_half_d2 = d2 * num_half;
    const double den_half_d2 = d2 * den_half;
    const double num_new = fused(n2, num_d1, num_half_d2);
    const double den_new = fused(n2, den_d1, den_half_d2);

    const double scale = rough_reciprocal(den_new);
    num = num_new * scale;
    den = den_new * scale; // about 1, so num is about the value of the fraction
    num_prev = num_half_d2 * scale;
    den_prev = den_half_d2 * scale;

    /* relative change between the two steps = change / size, without dividing */
    const double cross = num_prev * den;
    const double change = fabs(num * den_prev - cross);
    const double size = fabs(cross);

    /* written with '!' so that a NaN also ends the loop */
    if (!(change > 2.0 * EPSILON * size) || num * change < eps_abs * size)
      return num / den;

    /* close to converged but no longer improving: only rounding noise is left. Without this, large
       parameters can bounce around the threshold until the iteration limit. */
    if (change <= 1e-12 * size && change * last_size >= last_change * size)
      return num / den;

    last_change = change;
    last_size = size;
  }

  return QUIET_NAN;
}

// What multiplies the continued fraction in the CDF: x^a (1-x)^b / B(a, b)
BETA_HD double beta_cdf_prefactor(double x, double a, double b, double ln_norm) {
  return exp(ln_norm + a * log(x) + b * log1p(-x));
}

// Rest of the CDF of one point, once the prefactor is known (0 < x < 1)
//   limit = (a + 1) / (a + b + 2): below it the fraction is applied directly, above it to 1 - x
BETA_HD double beta_cdf_from_prefactor(double x, double a, double b, double prefactor, double limit,
                                       int *iterations = nullptr) {
  const bool direct = x < limit;
  if (prefactor == 0.0)
    return direct ? 0.0 : 1.0;

  const double cf_a = direct ? a : b;
  const double cf_b = direct ? b : a;
  const double cf_x = direct ? x : 1.0 - x;
  const double eps_abs = direct ? 0.0 : EPSILON * b / prefactor;

  const double term = prefactor * beta_cont_frac(cf_a, cf_b, cf_x, eps_abs, iterations) / cf_a;
  return direct ? term : 1.0 - term;
}

BETA_HD double beta_cdf_limit(double a, double b) { return (a + 1.0) / (a + b + 2.0); }

// Points where the CDF needs no computation. Returns true and sets 'result' for them.
BETA_HD bool beta_cdf_trivial(double x, double ln_norm, double &result) {
  if (x > 0.0 && x < 1.0 && ln_norm == ln_norm)
    return false;
  if (ln_norm != ln_norm)
    result = ln_norm;
  else
    result = x != x ? x : (x <= 0.0 ? 0.0 : 1.0);
  return true;
}

BETA_HD double beta_cdf_point(double x, double a, double b, double ln_norm, double limit) {
  double result;
  if (beta_cdf_trivial(x, ln_norm, result))
    return result;
  return beta_cdf_from_prefactor(x, a, b, beta_cdf_prefactor(x, a, b, ln_norm), limit);
}

} // namespace beta_math
