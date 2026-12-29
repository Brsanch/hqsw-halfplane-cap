#pragma once
#include "matrix.hpp"

namespace second {
inline void directed_tests() {
  Precision fixed(256);
  auto inside = [](const B &x, const mpq_class &q) {
    need(x.valid() && mpfr_cmp_q(x.lo, q.get_mpq_t()) <= 0 &&
             mpfr_cmp_q(x.hi, q.get_mpq_t()) >= 0,
         "rational enclosure");
  };
  auto box = [](long a, long b) {
    B t(a);
    mpfr_set_si(t.hi, b, up);
    return t;
  };
  for (long a = -3; a <= 3; a++)
    for (long b = a; b <= 3; b++) {
      B x = box(a, b);
      if (a <= 0 && b >= 0) {
        inside(sq(x), 0);
        inside(pown(x, 4), 0);
      }
      for (long c = -3; c <= 3; c++)
        for (long d = c; d <= 3; d++) {
          B y = box(c, d);
          for (long l : {a, b})
            for (long r : {c, d}) {
              inside(x * y, l * r);
              inside(x - y, l - r);
              inside(x + y, l + r);
              if (d < 0 || c > 0)
                inside(x / y, mpq_class(l) / r);
            }
        }
    }
  B y = dec("-0.1");
  inside(y, mpq_class(-1, 10));
  inside(y.round(9), mpq_class(-1, 10));
  inside(trig(pi() / 2, false), 1);
  inside(trig(pi(), true), -1);
  inside(gamma(B(5)), 24);
  inside(gamma(B(-1) / 2) / rt(pi()), -2);
  inside(powb(rat("9/4"), B(1) / 2), mpq_class(3, 2));
  for (int i = 0; i < 4; i++) {
    bool rejected = false;
    try {
      B z = box(-1, 1);
      if (i == 0)
        (void)(B(1) / z);
      if (i == 1)
        (void)gamma(z - 3);
      if (i == 2)
        (void)rt(z);
      if (i == 3)
        (void)logb(z);
    } catch (const std::runtime_error &) {
      rejected = true;
    }
    need(rejected, "invalid domain accepted");
  }
  // Exact endpoint extrema of a signed product with independent entries.
  Matrix x(3, 5), v(5, 4), z(3, 4);
  const int exponents[] = {-700, 19, 0, 500, -16};
  auto factor = [](int e) {
    mpq_class a = 1;
    if (e >= 0)
      a <<= e;
    else
      a >>= -e;
    return a;
  };
  auto left = [&](int i, int k, int side) -> mpq_class {
    if (k == 2)
      return 0;
    return factor(exponents[k]) * (3 * i - k - 2 + side) / 7;
  };
  auto right = [&](int k, int j, int side) -> mpq_class {
    return factor(-exponents[k]) * (j - 2 * k + 1 + 2 * side) / 13;
  };
  auto entry = [](mpq_class a, mpq_class b) {
    B v;
    mpfr_set_q(v.lo, a.get_mpq_t(), down);
    mpfr_set_q(v.hi, b.get_mpq_t(), up);
    return v;
  };
  for (int k = 0; k < 5; k++) {
    for (int i = 0; i < 3; i++)
      x.set(i, k, entry(left(i, k, 0), left(i, k, 1)), 87);
    for (int j = 0; j < 4; j++)
      v.set(k, j, entry(right(k, j, 0), right(k, j, 1)), 93);
  }
  z.mul(x, v);
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 4; j++) {
      mpq_class lo = 0, hi = 0;
      for (int k = 0; k < 5; k++) {
        std::vector<mpq_class> corners;
        for (int a : {0, 1})
          for (int b : {0, 1})
            corners.push_back(left(i, k, a) * right(k, j, b));
        lo += *std::min_element(corners.begin(), corners.end());
        hi += *std::max_element(corners.begin(), corners.end());
      }
      inside(z.get(i, j), lo);
      inside(z.get(i, j), hi);
    }
  // At the zero edge a vanishing odd power can still have a nonzero
  // interval width. A global grid maximum would swamp the constant term.
  Matrix l(1, 2), r(2, 1), dot(1, 1);
  l.set(0, 0, 1);
  r.set(0, 0, 1);
  l.set(0, 1, expand(0, pown(B(1) / 2, 800)));
  r.set(1, 0, pown(2, 400));
  dot.mul(l, r);
  inside(dot.get(0, 0), 1 + factor(-400));
  inside(dot.get(0, 0), 1 - factor(-400));
  need(ab(dot.get(0, 0) - 1) < dec("1e-55"), "zero edge width");
  Matrix zero(1, 2);
  dot.mul(zero, r);
  need(exact_zero(dot.get(0, 0)), "zero dot");
  Matrix a(1, 1), b(1, 1);
  a.set(0, 0, box(0, 1));
  b.set(0, 0, box(0, 1));
  dot.mul(a, b);
  inside(dot.get(0, 0), 1); // Entire upper endpoint comes from ex*ey.
  for (int e : {-42000, -50001, -80000}) {
    a.set(0, 0, pown(B(1) / 2, -e));
    b.set(0, 0, pown(B(1) / 2, -e));
    dot.mul(a, b);
    inside(dot.get(0, 0), factor(2 * e));
    need(0 < dot.get(0, 0), "outer power treated as zero");
  }
  B t, w;
  t = t.round(1248);
  w = w.round(1248);
  gauss(t, w, 2, 0);
  inside(3 * sq(t), 1);
  inside(w, 1);
  valid_flags();
}
} // namespace second
