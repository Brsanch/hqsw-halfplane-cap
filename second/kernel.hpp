#pragma once
#include "ball.hpp"
namespace second {
constexpr int N = 140, J = 80, K = 49, T = 360;
struct Power {
  B mu;
  V h, m;
};
struct Kernel {
  // For each edge the polynomial argument is (target - edge).
  std::array<V, 7> e;
  V rem, out, g;
  void add(const Kernel &other, const B &d) {
    for (int i = 0; i < 7; i++)
      axpy(e[i], other.e[i], d);
    axpy(rem, other.rem, d);
    axpy(out, other.out, d);
    axpy(g, other.g, d);
  }
  void piece(V h, int index, const B &midpoint) {
    // h is the source f expanded about the midpoint, first multiply by xi.
    h.push_back(0);
    for (int i = int(h.size()) - 1; i > 0; i--)
      h[i] = midpoint * h[i] + h[i - 1];
    h[0] *= midpoint;
    for (int end = index; end <= index + 1; end++) {
      V coeff = shift(h, edge(end) - midpoint);
      B v = end == index ? -2 : 2;
      for (size_t j = 0; j < coeff.size(); j++) {
        coeff[j] *= v;
        v = v * (2 * j + 2) / (2 * j + 3);
      }
      axpy(e[end], coeff, 1);
    }
  }
  B origin() const {
    B s = rem.empty() ? 0 : rem[0];
    for (int j = 1; j < 7; j++)
      if (!e[j].empty()) {
        B b = edge(j);
        s += 2 * rt(b) * dp(e[j], -b) - poly(e[j], -b) / rt(b);
      }
    return s;
  }
  B value(const B &x) const {
    B s = poly(rem, sq(x / 16));
    for (int j = 0; j < 7; j++)
      if (!e[j].empty()) {
        B b = edge(j);
        auto term = [&](B t) {
          if (exact_zero(t))
            return B(0);
          need(t < 0 || 0 < t, "primitive sign");
          return (t < 0 ? 1 : -1) * rt(ab(t)) * poly(e[j], t);
        };
        s += (term(x - b) - term(-x - b)) / x;
      }
    return s;
  }
};
inline B mellin(B mu) {
  B s = 2 - mu, t = B(1) / 2 - s;
  B a = gamma(s), b = gamma(t), c = rt(pi());
  return a * c / gamma(s + B(1) / 2) + b * c / gamma(t + B(1) / 2) - a * b / c;
}
inline V patch(B mu, int middle) {
  // (1+xi^2) f' + mu xi f = 0 for a single far monomial.
  V a(T);
  B c = 1 + middle * middle;
  a[0] = powb(c, -mu / 2);
  for (int n = 1; n < T; n++) {
    a[n] = -(middle * (mu + 2 * (n - 1)) * a[n - 1] +
             (n > 1 ? (mu + n - 2) * a[n - 2] : B(0))) /
           (c * n);
  }
  return a;
}
struct Model {
  B p, d, q, lambda, C, lc, alpha;
  V D;
  std::array<Power, K> powers;
  std::vector<Kernel> units;
  Kernel sum;
  V alpha_columns;
  explicit Model(B exponent, B l)
      : p(exponent), d(p - B(1) / 2), q(2 / d), lambda(l), C(hp()), lc(l * C),
        D(N), units(229), alpha_columns(229) {
    need(dec(".877") < p && p < dec(".878") && C < dec(".666") && 0 < C,
         "kernel parameters");
    D[0] = 1;
    for (int n = 1; n < N; n++)
      D[n] = D[n - 1] * (4 * n - 1) * (4 * n + 1) / (4 * n * (4 * n + 2));
  }
  Kernel local(int i, int k) const {
    Kernel h;
    B m = (edge(i + 1) + edge(i)) / 2, w = (edge(i + 1) - edge(i)) / 2;
    auto f = cheb(k, 0, 1 / w);
    h.piece(f, i, m);
    // Integrate on t=xi/4 by a monomial primitive.
    auto t = shift(f, -m);
    B factor = 1;
    for (auto &c : t) {
      c *= factor;
      factor *= 4;
    }
    h.out.resize(N);
    B l = edge(i) / 4, r = edge(i + 1) / 4;
    for (int n = 0; n < N; n++) {
      B a = pown(l, 3 + 2 * n), b = pown(r, 3 + 2 * n), s;
      for (int j = 0; j <= k; j++) {
        s.acc(t[j], (b - a) / (j + 3 + 2 * n));
        a *= l;
        b *= r;
      }
      need(ab(s) < 2, "finite moment");
      h.out[n] = s * D[n];
    }
    return h;
  }
  Kernel remote(int k) {
    Power &pow = powers[k];
    pow.mu = p + d * k;
    auto mu = pow.mu;
    pow.h.resize(J);
    pow.m.resize(J);
    B lift = powb(17, d * k / 2);
    B a = lift * powb(4, -mu), b = mellin(mu);
    Kernel h;
    h.g.resize(K);
    h.g[k] = 1;
    for (int i = 4; i < 6; i++) {
      int c = i == 4 ? 7 : 13;
      auto f = patch(mu, c);
      for (auto &v : f)
        v *= lift;
      h.piece(f, i, c);
    }
    h.rem.resize(N);
    h.out.resize(N);
    B tail = powb(4, B(1) / 2 - mu);
    for (int j = 0; j < J; j++) {
      B nu = mu + 2 * j, s = 2 - nu;
      need(ab(b) < 1000000, "Mellin pole");
      pow.h[j] = a;
      pow.m[j] = a * b;
      for (int n = 0; n < N; n++) {
        B delta = 3 + 2 * n - nu;
        need(dec(".001") < ab(delta), "power resonance");
        h.rem[n] += 2 * D[n] * a * tail / (nu + 2 * n - B(1) / 2);
        h.out[n] -= D[n] * a / delta;
      }
      tail = tail / 16;
      a = -a * nu / (32 * (j + 1));
      b = b * (s - B(1) / 2) * (s - B(3) / 2) / ((s - 1) * (s - 2));
    }
    return h;
  }
  void mass(const Kernel &h, bool unit) const {
    B s, z;
    for (int k = 0; k < K; k++) {
      s += ab(h.g[k] * powers[k].h[0]);
      z += ab(h.g[k]) * norm(powers[k].h);
    }
    need(s < dec(unit ? "1e39" : "1e21") && z < dec(unit ? "1e43" : "1e25"),
         "power mass");
  }
  void build(const V &center, int threads, const Model *fixed = nullptr) {
    std::vector<Kernel> mono(K);
    parallel(K + (fixed ? 0 : 180), threads, [&](int k) {
      if (k < K)
        mono[k] = remote(k);
      else {
        int j = k - K, i = 0;
        while (j >= first[i + 1])
          i++;
        units[j] = local(i, j - first[i]);
      }
    });
    if (fixed)
      std::copy_n(fixed->units.begin(), 180, units.begin());
    parallel(K, threads, [&](int k) {
      auto z = cheb(k, -1, 2);
      for (int j = 0; j <= k; j++)
        units[k + 180].add(mono[j], z[j]);
      mass(units[k + 180], true);
    });
    for (int k = 0; k < 229; k++) {
      sum.add(units[k], center[k]);
      alpha_columns[k] = lc * units[k].origin();
    }
    mass(sum, false);
    alpha = 1 + lc * sum.origin();
    need(8 < alpha && alpha < 9, "origin coefficient");
    B v = alpha - lc * sum.value(3);
    need(dec("3.81") < v, "V(3)");
    B cut = dec("0.5"), y;
    y = trig(cut, true);
    y = sq(y);
    B x = rt(17 * powb(y, -q) - 1);
    need(8 < x && x < dec("8.4"), "outer split");
    std::cout << "MODEL " << p.show(20) << " " << alpha.show(25) << " "
              << v.show(18) << std::endl;
  }
  V basis(const B &y, B &r2, B &scale) const {
    // r^d/y = (16/(17-y^q))^(d/2). All powers on the positive real branch.
    B z = powb(y, q);
    r2 = 16 * z / (17 - z);
    B factor = powb(16 / (17 - z), d / 2), rd = y * factor;
    scale = 2 * powb(r2, B(5) / 4) / y;
    V row(K);
    for (int k = 0; k < K; k++) {
      row[k] = 2 * factor * poly(powers[k].m, r2);
      factor *= rd;
    }
    return row;
  }
  B outer(const B &y) const {
    B r2, scale;
    auto m = basis(y, r2, scale);
    B r = scale * poly(sum.out, r2);
    for (int k = 0; k < K; k++)
      r.acc(m[k], sum.g[k]);
    return r;
  }
};
} // namespace second
