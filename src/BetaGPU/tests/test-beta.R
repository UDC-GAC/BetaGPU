library(BetaGPU)

close_to <- function(y, reference, tolerance = 1e-11)
  stopifnot(all(is.finite(y) == is.finite(reference)),
            all(abs(y - reference) <= tolerance * abs(reference) | y == reference))
fails <- function(expr, pattern)
  stopifnot(grepl(pattern, tryCatch({ expr; "no error" }, error = conditionMessage)))

set.seed(1)
x <- runif(10007)

# Same results as R
for (p in list(c(0.1, 0.1), c(1, 1), c(9.34, 11.34), c(120, 45), c(1000, 1000), c(0.5, 300))) {
  close_to(beta_pdf_cuda(x, p[1], p[2]), dbeta(x, p[1], p[2]))
  close_to(beta_cdf_cuda(x, p[1], p[2]), pbeta(x, p[1], p[2]))
}
ends <- c(-1, 0, 1, 2)
for (p in list(c(0.5, 0.5), c(1, 3), c(3, 1), c(2, 2))) {
  stopifnot(all.equal(beta_pdf_cuda(ends, p[1], p[2]), dbeta(ends, p[1], p[2])),
            identical(beta_cdf_cuda(ends, p[1], p[2]), pbeta(ends, p[1], p[2])))
}

# Several distributions: one column each
a <- c(0.5, 2, 30)
b <- c(0.7, 3, 11)
for (f in list(beta_pdf_cuda, beta_cdf_cuda)) {
  m <- f(x, a, b)
  stopifnot(identical(dim(m), c(10007L, 3L)))
  for (i in 1:3) stopifnot(identical(m[, i], f(x, a[i], b[i])))
  stopifnot(identical(f(x, a, 3), f(x, a, c(3, 3, 3))))
}

# Shapes, names, types and missing values
stopifnot(identical(dim(beta_pdf_cuda(matrix(x[1:6], 2), 2, 3)), c(2L, 3L)),
          identical(names(beta_pdf_cuda(c(u = 0.1, v = 0.2), 2, 3)), c("u", "v")),
          identical(beta_pdf_cuda(0:1, 1, 1), c(1, 1)),
          identical(beta_pdf_cuda(numeric(0), 2, 3), numeric(0)),
          identical(is.na(beta_cdf_cuda(c(0.1, NA, 0.3), 2, 3)), c(FALSE, TRUE, FALSE)))

# The input is not modified
before <- x + 0
invisible(beta_cdf_cuda(x, 2, 3))
stopifnot(identical(x, before))

# Wrong input gives NaN or an R error, and the session goes on
stopifnot(all(is.nan(beta_cdf_cuda(x, -1, 2))), all(is.nan(beta_pdf_cuda(x, 2, 0))))
fails(beta_pdf_cuda("a", 2, 3), "must be numeric")
fails(beta_pdf_cuda(x, 1:2, 1:3), "same length")

beta_cuda_release_memory()
close_to(beta_cdf_cuda(x, 2, 3), pbeta(x, 2, 3))
