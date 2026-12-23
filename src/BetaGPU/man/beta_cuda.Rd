\name{beta_cuda}
\alias{beta_cuda}
\alias{beta_pdf_cuda}
\alias{beta_cdf_cuda}
\alias{beta_cuda_release_memory}
\title{Beta distribution on the GPU}
\description{
Probability density function and cumulative distribution function of the beta
distribution, computed on an NVIDIA GPU. They give the same results as
\code{\link[stats]{dbeta}(x, alpha, beta)} and
\code{\link[stats]{pbeta}(x, alpha, beta)}.
}
\usage{
beta_pdf_cuda(x, alpha, beta)
beta_cdf_cuda(x, alpha, beta)
beta_cuda_release_memory()
}
\arguments{
  \item{x}{numeric vector, matrix or array with the points.}
  \item{alpha, beta}{positive parameters of the distributions. Vectors of the
  same length, or one of them of length 1.}
}
\value{
With a single distribution, an object like \code{x}. With several, a matrix with
one row per element of \code{x} and one column per distribution. This is not the
recycling that \code{dbeta} does.

Invalid parameters give \code{NaN}, without a warning.
}
\details{
The first call in a session is slower, because it starts CUDA. The first one after
installing also compiles the code for the GPU.

GPU and CPU buffers are kept for the next call.
\code{beta_cuda_release_memory} frees them.
}
\examples{
\dontrun{
x <- runif(1e6)
y <- beta_cdf_cuda(x, 2, 3)
all.equal(y, pbeta(x, 2, 3))

# Three distributions, one per column
m <- beta_pdf_cuda(x, c(0.5, 2, 30), c(0.5, 3, 11))
dim(m)
}
}
\keyword{distribution}
