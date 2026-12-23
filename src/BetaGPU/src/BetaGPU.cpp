// R interface (.Call) of the beta_cuda library. The library reads and writes the R vectors directly.

#include "beta_cuda/BetaDistCuda.hpp"

#include <cstdio>
#include <exception>
#include <vector>

#define R_NO_REMAP
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>

typedef void (*ScalarFunction)(const double *, double *, double, double, unsigned long, Memory_Type);
typedef void (*ArrayFunction)(const double *, double *, const double *, const double *, unsigned long, unsigned long, Memory_Type);

// Rf_error jumps out without running C++ destructors, so it can only be called when no C++ object is
// alive. Exceptions are turned into a message here, and the caller raises the R error.
template <typename Body> static bool failed(const Body &body, char (&message)[512]) {
    try {
        body();
        return false;
    } catch (const std::exception &e) {
        std::snprintf(message, sizeof(message), "%s", e.what());
    } catch (...) {
        std::snprintf(message, sizeof(message), "unknown C++ error");
    }
    return true;
}

static SEXP as_double(SEXP value, const char *name) {
    if (!Rf_isNumeric(value) && !Rf_isLogical(value))
        Rf_error("'%s' must be numeric", name);
    return Rf_coerceVector(value, REALSXP); // the same object if it already is double
}

static SEXP evaluate(SEXP x_in, SEXP alpha_in, SEXP beta_in, ScalarFunction scalar, ArrayFunction array) {
    SEXP x = PROTECT(as_double(x_in, "x"));
    SEXP alpha = PROTECT(as_double(alpha_in, "alpha"));
    SEXP beta = PROTECT(as_double(beta_in, "beta"));

    const R_xlen_t n = XLENGTH(x), n_alpha = XLENGTH(alpha), n_beta = XLENGTH(beta);
    if (n_alpha != n_beta && n_alpha != 1 && n_beta != 1)
        Rf_error("'alpha' and 'beta' must have the same length, or length 1");
    const R_xlen_t m = n_alpha == 1 ? n_beta : n_alpha;

    // Not initialised: the library writes every element
    SEXP y = PROTECT(Rf_allocVector(REALSXP, n * m));
    const double *px = REAL(x), *pa = REAL(alpha), *pb = REAL(beta);
    double *py = REAL(y);

    char message[512];
    const bool error = failed([&] {
        if (m == 1) {
            scalar(px, py, pa[0], pb[0], n, Memory_Type::HOST);
        } else {
            std::vector<double> a(m), b(m);
            for (R_xlen_t i = 0; i < m; i++) {
                a[i] = pa[n_alpha == 1 ? 0 : i];
                b[i] = pb[n_beta == 1 ? 0 : i];
            }
            array(px, py, a.data(), b.data(), n, m, Memory_Type::HOST);
        }
    }, message);
    if (error)
        Rf_error("%s", message);

    if (m == 1) {
        // Same shape and names as x, like dbeta
        SHALLOW_DUPLICATE_ATTRIB(y, x);
    } else {
        // R matrices are stored by columns, so each distribution is already one column
        if (n > INT_MAX || m > INT_MAX)
            Rf_error("too many points or distributions for an R matrix");
        SEXP dim = PROTECT(Rf_allocVector(INTSXP, 2));
        INTEGER(dim)[0] = static_cast<int>(n);
        INTEGER(dim)[1] = static_cast<int>(m);
        Rf_setAttrib(y, R_DimSymbol, dim);
        UNPROTECT(1);
    }
    UNPROTECT(4);
    return y;
}

extern "C" {

static SEXP beta_pdf(SEXP x, SEXP alpha, SEXP beta) { return evaluate(x, alpha, beta, betapdf_cuda, betapdf_cuda); }

static SEXP beta_cdf(SEXP x, SEXP alpha, SEXP beta) { return evaluate(x, alpha, beta, betacdf_cuda, betacdf_cuda); }

static SEXP release_memory() {
    char message[512];
    if (failed([] { beta_cuda_release_memory(); }, message))
        Rf_error("%s", message);
    return R_NilValue;
}

static const R_CallMethodDef call_methods[] = {
    {"beta_pdf", (DL_FUNC) &beta_pdf, 3},
    {"beta_cdf", (DL_FUNC) &beta_cdf, 3},
    {"release_memory", (DL_FUNC) &release_memory, 0},
    {NULL, NULL, 0}
};

void R_init_BetaGPU(DllInfo *dll) {
    R_registerRoutines(dll, NULL, call_methods, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
    R_forceSymbols(dll, TRUE);
}

} // extern "C"
