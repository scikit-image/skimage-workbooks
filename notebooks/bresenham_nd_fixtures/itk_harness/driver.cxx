// Read "ndim a_0 .. a_{n-1} b_0 .. b_{n-1}" per line; print the indices that
// itk::BresenhamLine<ndim>::BuildLine(a, b) returns, as "i,j,..;i,j,..".
#include "itkBresenhamLine.h"
#include <iostream>
#include <sstream>
#include <string>

template <unsigned int N>
void run(std::istringstream & in)
{
  itk::Index<N> a, b;
  for (unsigned int i = 0; i < N; ++i) in >> a[i];
  for (unsigned int i = 0; i < N; ++i) in >> b[i];
  itk::BresenhamLine<N> bl;
  auto pts = bl.BuildLine(a, b);
  for (std::size_t k = 0; k < pts.size(); ++k)
  {
    for (unsigned int i = 0; i < N; ++i) std::cout << pts[k][i] << (i + 1 < N ? "," : "");
    std::cout << (k + 1 < pts.size() ? ";" : "");
  }
  std::cout << "\n";
}

int main()
{
  std::string line;
  while (std::getline(std::cin, line))
  {
    std::istringstream in(line);
    int ndim;
    in >> ndim;
    switch (ndim)
    {
      case 2: run<2>(in); break;
      case 3: run<3>(in); break;
      case 4: run<4>(in); break;
      case 5: run<5>(in); break;
      case 6: run<6>(in); break;
      default: std::cout << "bad ndim\n";
    }
  }
}
