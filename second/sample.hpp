#pragma once
#include "kernel.hpp"
namespace second {
// Columns here are the unit-source integrals (-u/C), divided by y on
// the far target only when that target uses the outer representation.
inline void compact_table(const Model &m, const V &x, Matrix &dest) {
  int n = x.size();
  for (int b = 0; b < 7; b++) {
    int l = 0;
    while (l < 229 && m.units[l].e[b].empty())
      ++l;
    int r = l, order = 0;
    while (r < 229 && !m.units[r].e[b].empty()) {
      order = std::max(order, int(m.units[r].e[b].size()));
      ++r;
    }
    need(r > l, "endpoint coverage");
    B point = edge(b);
    Matrix eval(n, order), coef(order, r - l), answer(n, r - l);
    for (int j = l; j < r; j++)
      for (size_t k = 0; k < m.units[j].e[b].size(); k++)
        coef.set(k, j - l, m.units[j].e[b][k], prec);
    for (int i = 0; i < n; i++) {
      B t = x[i] - point, v = -x[i] - point;
      need(t < 0 || 0 < t, "split inside compact cell");
      B left = (t < 0 ? 1 : -1) * rt(ab(t)), right = -rt(-v);
      for (int k = 0; k < order; k++) {
        eval.set(i, k, left + right);
        left *= t;
        right *= v;
      }
    }
    answer.mul(eval, coef);
    for (int j = l; j < r; j++)
      for (int i = 0; i < n; i++)
        dest.set(i, j, dest.get(i, j) + answer.get(i, j - l));
  }
  Matrix powers(n, N), coef(N, K), add(n, K);
  for (int j = 0; j < K; j++)
    for (int k = 0; k < N; k++)
      coef.set(k, j, m.units[180 + j].rem[k], prec);
  for (int i = 0; i < n; i++) {
    B t = sq(x[i] / 16), v = 1, inv = 1 / x[i];
    for (int k = 0; k < N; k++) {
      powers.set(i, k, v);
      v *= t;
    }
    for (int j = 0; j < 229; j++)
      dest.set(i, j, dest.get(i, j) * inv);
  }
  add.mul(powers, coef);
  for (int i = 0; i < n; i++)
    for (int j = 0; j < K; j++)
      dest.set(i, 180 + j, dest.get(i, 180 + j) + add.get(i, j));
}

inline void outer_table(const Model &m, const V &y, Matrix &dest) {
  int n = y.size();
  Matrix powers(n, N + K), coef(N + K, 229);
  for (int j = 0; j < 229; j++) {
    for (int k = 0; k < N; k++)
      coef.set(k, j, m.units[j].out[k], prec);
    if (j >= 180)
      for (int k = 0; k < K; k++)
        coef.set(N + k, j, m.units[j].g[k], prec);
  }
  for (int i = 0; i < n; i++) {
    B r, z;
    auto v = m.basis(y[i], r, z);
    for (int k = 0; k < N; k++) {
      powers.set(i, k, z);
      z *= r;
    }
    for (int k = 0; k < K; k++)
      powers.set(i, N + k, v[k]);
  }
  dest.mul(powers, coef);
}

struct Cell {
  int panel, j;
  B lo, hi;
  Cell(int i, int sub) : panel(i), j(sub) {
    if (!outer()) {
      lo = 0;
      hi = panel == 4 ? B(1) : pi();
    } else {
      hi = (pi() - 1) / pown(3, j);
      lo = hi / 3;
    }
  }
  bool outer() const { return j >= 0; }
  B half() const { return (hi - lo) / 2; }
};
constexpr int H = 160, W = 448, nc = 4096, no = 1216;
struct Rule {
  int n;
  V t, w;
  Matrix leg;
  Rule(int k, int threads) : n(k), t(n), w(n), leg(n, W + 1) {
    parallel(n / 2, threads, [&](int i) {
      Precision bits(1248);
      gauss(t[i], w[i], n, i);
      need(0 < t[i] && t[i] < 1 && 0 < w[i], "Gauss abscissa");
      t[n - 1 - i] = -t[i];
      w[n - 1 - i] = w[i];
      B p = 1, q = t[i];
      for (int j = 0; j <= W; j++) {
        leg.set(i, j, p, 288);
        leg.set(n - 1 - i, j, j % 2 ? -p : p, 288);
        B r = ((2 * j + 3) * t[i] * q - (j + 1) * p) / (j + 2);
        p = std::move(q);
        q = std::move(r);
      }
    });
    B s;
    for (int i = 0; i < n; i++) {
      s += w[i];
      if (i)
        need(t[i] < t[i - 1], "repeated node");
    }
    need(contains(s, 2) && ab(s - 2) < dec("1e-160"), "Gauss mass");
    // Check the positive half at five further even degrees, including
    // the largest even degree integrated exactly by this rule.
    for (int d : {2, 4, 8, n, 2 * n - 2}) {
      B moment;
      for (int i = 0; i < n / 2; i++)
        moment.acc(w[i], pown(t[i], d));
      B scaled = moment * (d + 1);
      need(contains(scaled, 1) && ab(scaled - 1) < dec("1e-160"),
           "Gauss moment " + std::to_string(d));
    }
  }
};
struct Input {
  V z;
  std::array<V, 5> trial;
  Matrix target{229, 231};
  static B read() {
    std::string s;
    need(bool(std::cin >> s), "missing value");
    return rat(s);
  }
  Input() : z(231) {
    for (B &a : z)
      a = read();
    for (int i = 0; i < 5; i++) {
      V &row = trial[i];
      int len = i == 4 ? 112 : deg[i] + 3;
      for (int k = 0; k < len; k++)
        row.push_back(read());
      if (i == 4) {
        B y;
        for (auto &b : trial[3])
          y += b;
        y *= powb(17, z[229] / 2);
        for (auto &b : row)
          y -= b;
        B budget = read();
        need(ab(y) < budget, "last coefficient enclosure");
        row.push_back(y);
      }
      need(norm(row) < dec("1.1"), "trial norm");
    }
    for (int j = 0; j < 231; j++)
      for (int i = 0; i < 229; i++)
        target.set(i, j, read(), 256);
    std::string extra;
    need(!(std::cin >> extra), "extra value");
  }
};

struct Point {
  B s, x, xp, y, yp, tr, dt;
  Point(const Cell &c, const B &t, const V &row) {
    B u = c.lo + (1 + t) * c.half(), co, si;
    sincos_pair(si, co, u);
    s = c.outer() ? pi() - u : u;
    if (c.panel == 4) {
      y = c.outer() ? sq(sine(u / 2)) : (1 + co) / 2;
      yp = -si / 2;
    } else {
      B l = edge(c.panel), width = edge(c.panel + 1) - l;
      x = l + width * (1 - co) / 2;
      xp = width * si / 2;
    }
    // Direct Fourier synthesis in physical order, including the angular
    // derivative.
    B a = 1, b = 0;
    if (c.outer())
      co = -co;
    for (size_t k = 0; k < row.size(); k++) {
      B v = (c.panel != 4 && k % 2) ? -row[k] : row[k];
      tr.acc(a, v);
      dt -= k * v * b;
      B next = co * a - si * b;
      b = co * b + si * a;
      a = std::move(next);
    }
    need(dec(c.panel == 4 ? "0.65" : "0.11") < tr, "trial point");
  }
  static B sine(const B &u) {
    B t;
    t = trig(u, false);
    return t;
  }
  B target(const Model &m) const { return rt(17 * powb(y, -m.q) - 1); }
};
struct Slope {
  B V, L, Z, den, num, ang;
  Slope(const Model &m, const Cell &c, const Point &a, const B &integral) {
    if (c.panel < 4) {
      V = m.alpha - m.lc * integral;
      den = V;
      num = (a.xp / a.x) * (1 - V);
    } else {
      L = -m.lc * integral;
      if (!c.outer())
        L = L / a.y;
      V = m.alpha + a.y * L;
      Z = powb(a.y, m.q - 1) / 17;
      den = m.d * (1 - a.y * Z) * m.alpha * V;
      num = a.yp * (L + (m.alpha - 1) * V * Z);
      need(2 < den, "far denominator");
    }
    need(dec(".999") < V && V < 11, "V bounds");
    ang = num / den;
  }
  // Differentiate the regularized reciprocal slope in its separated form.
  void response(const Model &m, const Cell &c, const Point &a,
                const Matrix &basis, int i, Matrix &g, int k) const {
    B fa, fu;
    if (c.panel < 4) {
      fa = -(a.xp / a.x) / sq(V);
      fu = -m.lc * fa;
    } else {
      B t = a.yp / (m.d * (1 - a.y * Z));
      fa = t * (Z / sq(m.alpha) - L * (m.alpha + V) / (sq(V) * sq(m.alpha)));
      fu = -m.lc * t / sq(V);
      if (!c.outer())
        fu = fu / a.y;
    }
    for (int j = 0; j < 229; j++) {
      B z = fa * m.alpha_columns[j];
      z.acc(fu, basis.get(i, j));
      g.set(k, j, z, 224);
    }
    B dl = (m.alpha - 1) * fa;
    if (c.panel < 4)
      dl += fa * (V - m.alpha);
    else
      dl -= fu * L * (c.outer() ? B(1) : a.y) / m.lc;
    g.set(k, 230, dl / m.lambda, 224);
  }
};
} // namespace second
