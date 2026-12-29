#include "quadrature.hpp"
namespace second {
constexpr int cells = 5 + extra;
using Grid = std::array<Result, cells>;
void conclude(const Input &data, const Grid &grid);
inline void run(int threads, int offset) {
  Input data;
  Model base(data.z[229], data.z[230]),
      minus(data.z[229] - dec("1e-12"), data.z[230]),
      plus(data.z[229] + dec("1e-12"), data.z[230]);
  base.build(data.z, threads);
  minus.build(data.z, threads, &base);
  plus.build(data.z, threads, &base);
  Rule a(nc + offset, threads), b(no + offset, threads);
  std::cout << "RULES " << a.n << " " << b.n << std::endl;
  Grid grid;
  std::mutex print;
  parallel(cells, threads, [&](int i) {
    Cell c(std::min(4, i), i < 5 ? -1 : i - 5);
    auto &v = grid[i];
    try {
      measure(c, c.outer() ? b : a, base, minus, plus, data, v);
    } catch (const std::exception &e) {
      throw std::runtime_error("cell " + std::to_string(i) + ": " + e.what());
    }
    std::lock_guard<std::mutex> l(print);
    std::cout << "CELL " << i << " " << v.defect.show(15) << " "
              << v.maxinv.show(10) << " " << v.maxerr.show(10) << std::endl;
  });
  conclude(data, grid);
}
} // namespace second
int main(int argc, char **argv) {
  try {
    second::need(argc == 3, "worker count and refinement");
    int nt = std::stoi(argv[1]);
    second::need(nt > 0 && nt <= 6, "worker range");
    int offset = std::stoi(argv[2]);
    second::need(offset == 0 || offset == 128, "refinement");
    second::run(nt, offset);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Rejected: " << e.what() << std::endl;
    return 1;
  }
}

namespace second {
// Reconstruct in physical angle first, then change signs to the stored
// coordinates.
inline V product(const V &a, const V &b) {
  V out(a.size() + b.size() - 1);
  for (size_t i = 0; i < a.size(); i++)
    for (size_t j = 0; j < b.size(); j++) {
      B c = (a[i] * b[j]) / 2;
      out[i + j] += c;
      out[i > j ? i - j : j - i] += c;
    }
  return out;
}
inline B panel_total(const Grid &grid, int i, int k, int j) {
  B r;
  for (int n = i; n < (i == 4 ? 5 + 18 : i + 1); n++)
    r += grid[n].integrals.get(k, j);
  return expand(r, dec(k == H + 2 ? "1e-16" : "1e-22"));
}
void conclude(const Input &data, const Grid &grid) {
  Precision working(288);
  const char *limits[] = {"9.96e-20", "3.54e-21", "1.308e-18", "3.119e-18",
                          "4.139e-18"};
  const char *integrals[] = {"3.16e-39", "3.99e-42", "5.45e-37", "3.10e-36",
                             "5.46e-36"};
  const char *price[] = {"43", "27", "9", "3.5", "1.14"};
  B sum, weighted;
  for (int i = 0; i < 5; i++) {
    B e;
    for (int n = i; n < (i == 4 ? cells : i + 1); n++)
      e += grid[n].defect;
    B r = rt(pi() * upper(e)) + dec("1e-24");
    sum += r;
    weighted.acc(r, dec(price[i]));
    std::cout << "RESIDUAL " << i << " " << ceiling(r * dec("1e24"), 1) << " "
              << r.show(15) << std::endl;
    need(r < dec(limits[i]) && sq(r) / pi() < dec(integrals[i]),
         "residual " + std::to_string(i));
  }
  need(weighted < dec("3.18e-17") && sum < dec("8.67e-18"), "joint residual");
  for (int j = 0; j < 231; j++) {
    B start, retained, leak, errors;
    for (int i = 0; i < 5; i++) {
      if (i == 4 && j == 229)
        start += logb(17) / 2;
      V v(H + 1);
      v[0] = start + panel_total(grid, i, 1, j);
      start += panel_total(grid, i, 0, j);
      B remaining = panel_total(grid, i, H + 2, j);
      for (int k = 1; k <= H; k++) {
        B moment = panel_total(grid, i, k + 1, j);
        v[k] = ((i != 4 && k % 2) ? 2 : -2) * moment / (pi() * k);
        remaining -= 2 * sq(moment) / pi();
      }
      B u = upper(remaining);
      need(0 < u, "negative Bessel remainder");
      B tail = rt(2 * u / (H * pi()));
      need(norm(v) + tail < 1000000, "primitive norm");
      auto coeff = product(data.trial[i], v);
      for (int k = 0; k <= deg[i]; k++) {
        int t = first[i] + k;
        retained += ab(B(t == j) - coeff[k] - data.target.get(t, j));
      }
      for (size_t k = deg[i] + 1; k < coeff.size(); k++)
        leak += ab(coeff[k]);
      errors += dec("1.1") * tail + dec("1e-7");
    }
    retained += errors;
    leak += errors;
    std::cout << "COLUMN " << j << " " << ceiling(retained, 1000000000000L)
              << " " << ceiling(leak, 1000000000000L) << " "
              << ceiling(errors, 1000000000000L) << std::endl;
    need(retained < dec(".000342") && leak < dec(".00652"),
         "column " + std::to_string(j));
  }
  valid_flags();
  std::cout << "VERIFIED 47 5 231" << std::endl;
}
} // namespace second
