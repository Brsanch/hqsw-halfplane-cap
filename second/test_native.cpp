#include "quadrature.hpp"
#ifndef HQSW_LEGACY_ARB
#include "test_directed.hpp"
#endif
using namespace second;
namespace {
void equal(const B &a, const B &b, const char *msg) {
  auto diff = a - b;
  need(contains(diff, 0) && ab(diff) < dec("1e-60"), msg);
}
void primitives() {
  Model m(dec(".8775"), dec("3.13"));
  auto h = m.local(0, 0);
  B c = B(1) / 20;
  equal(h.origin(), 2 * rt(c), "constant at zero");
  for (B x : {c / 2, c * 2}) {
    B u = c - x;
    auto explicit_integral =
        2 * ((u < 0 ? -1 : 1) * rt(ab(u)) + rt(c + x)) +
        (2 / (3 * x)) * (ab(u) * rt(ab(u)) - (c + x) * rt(c + x));
    equal(h.value(x), explicit_integral, "constant integral");
  }
  for (int k : {0, 1, 17, 139})
    equal(h.out[k], m.D[k] * pown(c / 4, 3 + 2 * k) / (3 + 2 * k), "moment");
  auto power = patch(B(2), 7);
  for (int k = 2; k < 100; k++)
    equal(50 * power[k] + 14 * power[k - 1] + power[k - 2], 0, "ODE");
}
void ratios() {
  Rule rule(512, 1);
  Matrix d(512, 1);
  Result o;
  for (int i = 0; i < 512; i++)
    d.set(i, 0, 1 / (1 + rule.t[i] / 3));
  inverse_check(rule, d, 1, o);
  need(o.maxinv < 2, "linear reciprocal");
  d.set(271, 0, dec("0.5"));
  bool rejected = false;
  try {
    inverse_check(rule, d, 1, o);
  } catch (const std::runtime_error &e) {
    rejected =
        std::string(e.what()).find("squared defect") != std::string::npos;
  }
  need(rejected, "accepted perturbed reciprocal");
}
void orientation() {
  V a = {1, 2, 3};
  B z = B(1) / 3;
  for (int panel : {1, 4}) {
    Cell c(panel, -1);
    Point p(c, z, a);
    B v, w;
    sincos_pair(w, v, p.s);
    int sign = panel == 4 ? 1 : -1;
    equal(p.tr, 1 + 2 * sign * v + 3 * (2 * sq(v) - 1), "value");
    equal(p.dt, -2 * sign * w - 12 * v * w, "direction");
  }
}
void far_response() {
  Model m(dec(".8775"), dec("3.13"));
  const B origin = B(15) / 4, integral = 1;
  const B unit_origin = B(2) / 3, unit_integral = B(1) / 4;
  const B lc = m.lambda * m.C;
  m.alpha = 1 + lc * origin;
  m.alpha_columns[7] = lc * unit_origin;

  // Both cells end at s = 1 in their own integration coordinates.
  // Differentiate the original quotient after multiplying through by y.
  const B y = 1 - sq(Point::sine(B(1) / 2)), yp = -Point::sine(1) / 2;
  const B r = powb(y, m.q) / 17, scale = m.d * y * (1 - r);
  const B a = m.alpha, v = a - lc * integral;
  const B num = yp * (v - a + (a - 1) * v * r), den = scale * a * v;
  auto derivative = [&](B da, B dv) {
    B dn = yp * (dv - da + (da * v + (a - 1) * dv) * r);
    B dd = scale * (da * v + a * dv);
    return (dn * den - num * dd) / sq(den);
  };
  B unit = derivative(lc * unit_origin, lc * (unit_origin - unit_integral));
  B lambda = derivative(m.C * origin, m.C * (origin - integral));
  need(dec("1e-6") < ab(unit) && dec("1e-6") < ab(lambda), "far test data");
  for (int j : {-1, 0}) {
    Cell c(4, j);
    Point p(c, 1, V{1});
    equal(p.s, 1, "far split angle");
    Matrix basis(1, 229), g(1, 231);
    basis.set(0, 7, j == 0 ? unit_integral / y : unit_integral);
    Slope slope(m, c, p, j == 0 ? integral / y : integral);
    equal(slope.ang, num / den, "far quotient");
    slope.response(m, c, p, basis, 0, g, 0);
    equal(g.get(0, 7), unit, "far unit derivative");
    equal(g.get(0, 230), lambda, "far lambda derivative");
  }
}
} // namespace
int main() {
  try {
#ifndef HQSW_LEGACY_ARB
    directed_tests();
#endif
    primitives();
    ratios();
    orientation();
    far_response();
    valid_flags();
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
