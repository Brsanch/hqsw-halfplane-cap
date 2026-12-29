#pragma once
#include "sample.hpp"
namespace second {
constexpr int extra = 42;
struct Result {
  B defect;
  Matrix integrals{H + 3, 231};
  B maxinv, maxerr;
};
inline void inverse_check(const Rule &r, const Matrix &den, int count,
                          Result &out) {
  Precision p(272);
  Matrix coeff(W + 1, count), approx(r.n, count);
  V v(r.n);
  for (int j = 0; j < count; j++) {
    for (int i = 0; i < r.n; i++)
      v[i] = r.w[i] / den.get(i, j);
    B mass = 0;
    for (int k = 0; k <= W; k++) {
      B b;
      for (int i = 0; i < r.n; i++)
        b.acc(v[i], r.leg.get(i, k));
      b = b * (2 * k + 1) / 2;
      mass += ab(b);
      coeff.set(k, j, b);
    }
    need(mass < 10000, "Legendre coefficient norm " + mass.show());
    out.maxinv = maximum(out.maxinv, mass);
  }
  approx.mul(r.leg, coeff);
  for (int j = 0; j < count; j++) {
    B e = 0;
    for (int i = 0; i < r.n; i++)
      e.acc(r.w[i], sq(1 - den.get(i, j) * approx.get(i, j)));
    need(e < dec("1e-66"),
         "inverse " + std::to_string(j) + " squared defect " + e.show());
    out.maxerr = maximum(out.maxerr, e);
  }
}

inline void measure(const Cell &c, const Rule &rule, const Model &base,
                    const Model &minus, const Model &plus, const Input &data,
                    Result &out) {
  bool full = c.j < 18;
  int n = rule.n;
  Matrix den(n, full ? 3 : 1), g(n, full ? 231 : 0);
  V res(n);
  B h = dec("1e-12");
  for (int start = 0; start < n; start += 256) {
    int len = std::min(256, n - start);
    Precision high(c.outer() ? 448 : 1104);
    std::vector<Point> pts;
    V target;
    Matrix basis(len, 229);
    for (int i = 0; i < len; i++) {
      pts.emplace_back(c, rule.t[start + i], data.trial[c.panel]);
      auto &a = pts.back();
      target.push_back(c.outer() ? a.y : (c.panel == 4 ? a.target(base) : a.x));
    }
    if (full) {
      if (c.outer())
        outer_table(base, target, basis);
      else
        compact_table(base, target, basis);
    }
    for (int i = 0; i < len; i++) {
      int k = start + i;
      auto &a = pts[i];
      B v;
      if (full) {
        for (int j = 0; j < 229; j++)
          v.acc(basis.get(i, j), data.z[j]);
      } else
        v = base.outer(a.y);
      Slope b(base, c, a, v);
      den.set(k, 0, b.den * a.tr, 288);
      res[k] = (b.ang - a.dt / a.tr).round(288);
      if (!full)
        continue;
      auto changed = [&](const Model &alt) {
        B u = c.outer() ? alt.outer(a.y)
                        : alt.sum.value(c.panel == 4 ? a.target(alt) : a.x);
        return Slope(alt, c, a, u);
      };
      auto l = changed(minus), r = changed(plus);
      den.set(k, 1, sq(b.den), 288);
      den.set(k, 2, l.den * r.den, 288);
      g.set(k, 229, (r.ang - l.ang) / (2 * h), 224);
      Precision small(304);
      b.response(base, c, a, basis, i, g, k);
    }
  }
  inverse_check(rule, den, full ? 3 : 1, out);
  Precision low(240);
  B e;
  for (int i = 0; i < n; i++)
    e.acc(rule.w[i], sq(res[i]));
  out.defect = c.half() * sq(rt(ab(e)) + dec("1e-26"));
  if (!full)
    return;
  Matrix moments(H + 2, n), proj(H + 2, 231);
  for (int i = 0; i < n; i++) {
    B ang = c.lo + c.half() * (1 + rule.t[i]);
    if (c.outer())
      ang = pi() - ang;
    B mass = c.half() * rule.w[i];
    moments.set(0, i, mass);
    moments.set(1, i, mass * (1 - ang / pi()));
    B co, si;
    sincos_pair(si, co, ang);
    B a = 1, b = 0;
    for (int k = 1; k <= H; k++) {
      B u = a * co - b * si;
      b = b * co + a * si;
      a = std::move(u);
      moments.set(k + 1, i, mass * b);
    }
  }
  proj.mul(moments, g);
  for (int j = 0; j < 231; j++) {
    B en;
    for (int i = 0; i < n; i++)
      en.acc(moments.get(0, i), sq(g.get(i, j)));
    for (int k = 0; k < H + 2; k++)
      out.integrals.set(k, j, proj.get(k, j));
    out.integrals.set(H + 2, j, en);
  }
}
} // namespace second
