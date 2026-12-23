beta_pdf_cuda <- function(x, alpha, beta) .Call(C_beta_pdf, x, alpha, beta)

beta_cdf_cuda <- function(x, alpha, beta) .Call(C_beta_cdf, x, alpha, beta)

beta_cuda_release_memory <- function() invisible(.Call(C_release_memory))
