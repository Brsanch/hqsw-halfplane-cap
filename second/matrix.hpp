#pragma once
#include "directed.hpp"
#include "nodes.hpp"
namespace second {
inline void gauss(B &t, B &w, int n, int i) {
  gauss_node(t.lo, t.hi, w.lo, w.hi, n, i);
}
struct Matrix {
  int rows, cols;
  V a;
  Matrix(int n, int k) : rows(n), cols(k) {
    need(n >= 0 && k >= 0, "negative dimensions");
    Precision p(64);
    a.resize(size_t(n) * k);
  }
  Matrix(const Matrix &) = delete;
  const B &get(int i, int j) const { return a[size_t(i) * cols + j]; }
  void set(int i, int j, const B &v, long bits = 0) {
    a[size_t(i) * cols + j] = bits ? v.round(bits) : v;
  }
  // The last derivative cell has powers smaller than 2^-37000.
  static constexpr long limit = 100000, inactive = -3 * limit;
  static long order(const B &x) {
    need(x.valid(), "finite matrix entry");
    long s = inactive;
    for (auto v : {x.lo, x.hi})
      if (!mpfr_zero_p(v)) {
        auto e = mpfr_get_exp(v);
        need(-limit < e && e < limit, "matrix exponent");
        s = std::max(s, e);
      }
    return s;
  }
  // Per inner index k, the two integer grids have exponents adding to
  // 2p-E. Use the floor of a scaled lower endpoint as the integer center.
  void mul(const Matrix &x, const Matrix &y) {
    int n = x.cols;
    need(rows == x.rows && cols == y.cols && n == y.rows && n > 0,
         "matrix product size");
    std::vector<long> scale(n);
    long E = inactive;
    for (int k = 0; k < n; k++) {
      long l = inactive, r = inactive;
      for (int i = 0; i < rows; i++)
        l = std::max(l, order(x.get(i, k)));
      for (int j = 0; j < cols; j++)
        r = std::max(r, order(y.get(k, j)));
      if (l == inactive || r == inactive)
        scale[k] = inactive;
      else {
        scale[k] = l;
        E = std::max(E, l + r);
      }
    }
    if (E == inactive) {
      for (auto &v : a)
        v = 0;
      return;
    }
    long p = std::min(prec, std::max(200L, E + 214));
    mpz_class unit = mpz_class(1) << p, err = 0, diff;
    std::vector<mpz_class> l(size_t(n) * rows), r(size_t(n) * cols);
    B tmp(B::Bits{p + 8});
    auto convert = [&](const B &v, long e, mpz_class &z, mpz_class &width,
                       mpz_class &norm) {
      mpfr_mul_2si(tmp.lo, v.lo, e, down);
      mpfr_mul_2si(tmp.hi, v.hi, e, up);
      mpfr_get_z(z.get_mpz_t(), tmp.lo, down);
      mpfr_get_z(diff.get_mpz_t(), tmp.hi, up);
      diff -= z;
      need(diff >= 0 && abs(z) <= unit, "scaling invariant");
      if (norm < abs(z))
        norm = abs(z);
      if (width < diff)
        width = diff;
    };
    for (int k = 0; k < n; k++) {
      if (scale[k] == inactive)
        continue;
      mpz_class ex = 0, ey = 0, ax = 0, ay = 0;
      for (int i = 0; i < rows; i++)
        convert(x.get(i, k), p - scale[k], l[i * n + k], ex, ax);
      for (int j = 0; j < cols; j++)
        convert(y.get(k, j), p + scale[k] - E, r[j * n + k], ey, ay);
      // Cancellation at the zero edge can leave the left interval
      // straddling zero while the right integer is tiny on its grid.
      err += ex * ay + ey * ax + ex * ey;
    }
    mpz_class dot;
    for (int i = 0; i < rows; i++)
      for (int j = 0; j < cols; j++) {
        dot = 0;
        const auto *u = &l[i * n], *v = &r[j * n];
        for (int k = 0; k < n; k++)
          mpz_addmul(dot.get_mpz_t(), u[k].get_mpz_t(), v[k].get_mpz_t());
        B h;
        dot -= err;
        mpfr_set_z_2exp(h.lo, dot.get_mpz_t(), E - 2 * p, down);
        dot += 2 * err;
        mpfr_set_z_2exp(h.hi, dot.get_mpz_t(), E - 2 * p, up);
        a[i * cols + j] = std::move(h);
      }
    valid_flags();
  }
};
} // namespace second
