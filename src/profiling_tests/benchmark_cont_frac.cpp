// Prints the iterations that the continued fraction of the CDF needs at each x

#include "../src_cuda/beta_math.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

struct CommandLineOptions {

  double alpha = 0.2;
  double beta = 0.7;
  double num_elements = 1000;


};

void print_execution_parameters(const CommandLineOptions& options) {
  std::cerr << "+------------------------------------+" << std::endl;
  std::cerr << "|        Execution Parameters        |" << std::endl;
  std::cerr << "+------------------------------------+" << std::endl;
  std::cerr << "\tNumber of elements: " << options.num_elements << std::endl;
  std::cerr << "\tAlpha: " << options.alpha << std::endl;
  std::cerr << "\tBeta: " << options.beta << std::endl;
}

CommandLineOptions parse_command_line(int argc, char *argv[]) {
  CommandLineOptions options;
  for (int i = 1; i < argc; i++) {
    if (i + 1 == argc)
      throw std::invalid_argument(std::string("Missing value or unknown option: ") + argv[i]);
    if (std::string(argv[i]) == "--alpha" || std::string(argv[i]) == "-a"){
      options.alpha = std::stod(argv[++i]);
    } else if (std::string(argv[i]) == "--beta" || std::string(argv[i]) == "-b"){
      options.beta = std::stod(argv[++i]);
    } else if (std::string(argv[i]) == "--num_elements" || std::string(argv[i]) == "-n"){
      options.num_elements = std::stod(argv[++i]);
    } else {
      throw std::invalid_argument(std::string("Unknown option: ") + argv[i]);
    }
  }
  return options;
}


int
main (int argc, char *argv[])
{

  CommandLineOptions options = parse_command_line(argc, argv);
  print_execution_parameters(options);
  const double alpha = options.alpha;
  const double beta = options.beta;
  const size_t size = options.num_elements;
  const double step = 1.0 / (size + 1);

  const double ln_norm = -beta_math::ln_beta(alpha, beta);
  const double limit = beta_math::beta_cdf_limit(alpha, beta);

  std::cout << "X IterCount" << std::endl;
  std::cout << "0 0" << std::endl;
  for (size_t i = 0; i < size; ++i) {
    const double x = (i + 1) * step;
    const double prefactor = beta_math::beta_cdf_prefactor(x, alpha, beta, ln_norm);
    int iterations = 0;
    beta_math::beta_cdf_from_prefactor(x, alpha, beta, prefactor, limit, &iterations);
    std::cout << x << " " << iterations << "\n";
  }
  std::cout << "1 0" << std::endl;
  return 0;
}
