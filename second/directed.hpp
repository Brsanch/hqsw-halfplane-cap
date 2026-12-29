#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <exception>
#include <gmpxx.h>
#include <iostream>
#include <mpfr.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
namespace second {
using slong = long;
inline thread_local long prec = 2112;
inline constexpr auto down = MPFR_RNDD, up = MPFR_RNDU;
struct Precision {
  long old;
  explicit Precision(long p) : old(prec) { prec = p; }
  ~Precision() { prec = old; }
};
inline void need(bool b, const std::string &reason) {
  if (!b)
    throw std::runtime_error(reason);
}
inline void valid_flags() {
  need(mpfr_buildopt_tls_p() != 0, "thread-local MPFR required");
  need(!mpfr_overflow_p() && !mpfr_underflow_p() && !mpfr_nanflag_p() &&
           !mpfr_divby0_p(),
       "MPFR arithmetic exception");
}
struct B {
  mpfr_t lo, hi;
  struct Bits {
    long n;
  };
  explicit B(Bits p) {
    mpfr_init2(lo, p.n);
    mpfr_init2(hi, p.n);
    mpfr_set_zero(lo, 1);
    mpfr_set_zero(hi, 1);
  }
  B() : B(Bits{prec}) {}
  B(long x) : B() {
    mpfr_set_si(lo, x, down);
    mpfr_set_si(hi, x, up);
  }
  B(const B &v) : B(Bits{mpfr_get_prec(v.lo)}) {
    mpfr_set(lo, v.lo, down);
    mpfr_set(hi, v.hi, up);
  }
  B(B &&v) noexcept : B(Bits{MPFR_PREC_MIN}) { swap(v); }
  B &operator=(B v) {
    swap(v);
    return *this;
  }
  void swap(B &v) noexcept {
    mpfr_swap(lo, v.lo);
    mpfr_swap(hi, v.hi);
  }
  ~B() {
    mpfr_clear(lo);
    mpfr_clear(hi);
  }
  bool valid() const {
    return mpfr_number_p(lo) && mpfr_number_p(hi) && mpfr_lessequal_p(lo, hi);
  }
  std::string show(int n = 12) const {
    need(valid() && n > 0 && n < 100, "display interval");
    char buf[300];
    int len = mpfr_snprintf(buf, sizeof(buf), "[%.*RDg,%.*RUg]", n, lo, n, hi);
    need(len > 0 && size_t(len) < sizeof(buf), "display length");
    return buf;
  }
  B round(long bits) const {
    B b(Bits{bits});
    mpfr_set(b.lo, lo, down);
    mpfr_set(b.hi, hi, up);
    return b;
  }
  B &operator+=(const B &v) {
    mpfr_add(lo, lo, v.lo, down);
    mpfr_add(hi, hi, v.hi, up);
    return *this;
  }
  B &operator-=(const B &v) {
    if (this == &v) {
      B c(v);
      return *this -= c;
    }
    mpfr_sub(lo, lo, v.hi, down);
    mpfr_sub(hi, hi, v.lo, up);
    return *this;
  }
  B &operator*=(const B &v);
  void acc(const B &a, const B &b);
};
inline B rat(const std::string &s) {
  mpq_class q;
  need(q.set_str(s, 10) == 0 && q.get_den() > 0, "rational");
  q.canonicalize();
  B y;
  mpfr_set_q(y.lo, q.get_mpq_t(), down);
  mpfr_set_q(y.hi, q.get_mpq_t(), up);
  need(y.valid(), "finite rational");
  return y;
}
inline B dec(const char *s) {
  B a;
  need(!mpfr_set_str(a.lo, s, 10, down) && !mpfr_set_str(a.hi, s, 10, up) &&
           a.valid(),
       "decimal");
  return a;
}
inline B operator+(const B &a, const B &b) {
  B c;
  mpfr_add(c.lo, a.lo, b.lo, down);
  mpfr_add(c.hi, a.hi, b.hi, up);
  return c;
}
inline B operator-(const B &a, const B &b) {
  B c;
  mpfr_sub(c.lo, a.lo, b.hi, down);
  mpfr_sub(c.hi, a.hi, b.lo, up);
  return c;
}
inline B operator-(const B &a) {
  B c;
  mpfr_neg(c.lo, a.hi, down);
  mpfr_neg(c.hi, a.lo, up);
  return c;
}
inline bool operator<(const B &a, const B &b) {
  return a.valid() && b.valid() && mpfr_less_p(a.hi, b.lo);
}
inline bool exact_zero(const B &b) {
  return mpfr_zero_p(b.lo) && mpfr_zero_p(b.hi);
}
inline bool contains(const B &b, long v) {
  return b.valid() && mpfr_cmp_si(b.lo, v) <= 0 && mpfr_cmp_si(b.hi, v) >= 0;
}
inline B maximum(const B &a, const B &b) {
  B c;
  mpfr_max(c.lo, a.lo, b.lo, down);
  mpfr_max(c.hi, a.hi, b.hi, up);
  return c;
}
// The extrema of a bilinear form on a rectangle occur at its corners.
// With fixed sign on at least one operand, only two products are needed.
inline B operator*(const B &a, const B &b) {
  B z;
  auto ends = [&](mpfr_srcptr x, mpfr_srcptr y, mpfr_srcptr u, mpfr_srcptr v) {
    mpfr_mul(z.lo, x, y, down);
    mpfr_mul(z.hi, u, v, up);
  };
  if (mpfr_sgn(a.lo) >= 0) {
    ends(mpfr_sgn(b.lo) < 0 ? a.hi : a.lo, b.lo,
         mpfr_sgn(b.hi) < 0 ? a.lo : a.hi, b.hi);
  } else if (mpfr_sgn(a.hi) <= 0) {
    ends(mpfr_sgn(b.hi) > 0 ? a.lo : a.hi, b.hi,
         mpfr_sgn(b.lo) > 0 ? a.hi : a.lo, b.lo);
  } else if (mpfr_sgn(b.lo) >= 0)
    ends(a.lo, b.hi, a.hi, b.hi);
  else if (mpfr_sgn(b.hi) <= 0)
    ends(a.hi, b.lo, a.lo, b.lo);
  else {
    ends(a.lo, b.hi, a.lo, b.lo);
    B t;
    mpfr_mul(t.lo, a.hi, b.lo, down);
    mpfr_mul(t.hi, a.hi, b.hi, up);
    mpfr_min(z.lo, z.lo, t.lo, down);
    mpfr_max(z.hi, z.hi, t.hi, up);
  }
  return z;
}
inline B &B::operator*=(const B &v) { return *this = *this * v; }
inline void B::acc(const B &a, const B &b) { *this += a * b; }
inline B operator/(const B &a, const B &b) {
  need(b.valid() && (mpfr_sgn(b.hi) < 0 || mpfr_sgn(b.lo) > 0),
       "division by interval containing zero");
  B c;
  mpfr_ui_div(c.lo, 1, b.hi, down);
  mpfr_ui_div(c.hi, 1, b.lo, up);
  return a * c;
}
inline B ab(const B &a) {
  if (mpfr_sgn(a.lo) >= 0)
    return a;
  if (mpfr_sgn(a.hi) <= 0)
    return -a;
  B c;
  mpfr_neg(c.hi, a.lo, up);
  mpfr_max(c.hi, c.hi, a.hi, up);
  return c;
}
inline B sq(const B &a) {
  B t = ab(a), z;
  mpfr_sqr(z.lo, t.lo, down);
  mpfr_sqr(z.hi, t.hi, up);
  return z;
}
inline B rt(const B &a) {
  need(a.valid() && mpfr_sgn(a.lo) >= 0, "square root domain");
  B z;
  mpfr_sqrt(z.lo, a.lo, down);
  mpfr_sqrt(z.hi, a.hi, up);
  return z;
}
inline B logb(const B &a) {
  need(0 < a, "log domain");
  B z;
  mpfr_log(z.lo, a.lo, down);
  mpfr_log(z.hi, a.hi, up);
  return z;
}
inline B powb(const B &a, const B &b) {
  B s = b * logb(a), z;
  mpfr_exp(z.lo, s.lo, down);
  mpfr_exp(z.hi, s.hi, up);
  return z;
}
inline B pown(const B &a, unsigned n) {
  if (!n)
    return 1;
  B t = n % 2 ? a : ab(a), z;
  mpfr_pow_ui(z.lo, t.lo, n, down);
  mpfr_pow_ui(z.hi, t.hi, n, up);
  return z;
}
inline B gamma(const B &a) {
  // By log convexity and Gamma(1)=Gamma(2), Gamma increases on [2,inf).
  B t = a, v = 1;
  for (int k = 0; mpfr_cmp_si(t.lo, 2) < 0; ++k) {
    need(k < 128 && !contains(t, 0), "gamma pole or unsupported argument");
    v *= t;
    t += 1;
  }
  B g;
  mpfr_gamma(g.lo, t.lo, down);
  mpfr_gamma(g.hi, t.hi, up);
  return g / v;
}
inline B pi() {
  B z;
  mpfr_const_pi(z.lo, down);
  mpfr_const_pi(z.hi, up);
  return z;
}
inline B hp() { return 2 * rt(2) * gamma(B(5) / 4) / (pi() * gamma(B(3) / 4)); }
inline B expand(const B &v, const B &r) {
  B z;
  need(r.valid() && mpfr_sgn(r.lo) >= 0, "negative padding");
  mpfr_sub(z.lo, v.lo, r.hi, down);
  mpfr_add(z.hi, v.hi, r.hi, up);
  return z;
}
inline B trig(const B &t, bool cosine) {
  // Both functions are 1-Lipschitz, even on intervals containing extrema.
  B v, rad;
  mpfr_sub(rad.hi, t.hi, t.lo, up);
  if (cosine) {
    mpfr_cos(v.lo, t.lo, down);
    mpfr_cos(v.hi, t.lo, up);
  } else {
    mpfr_sin(v.lo, t.lo, down);
    mpfr_sin(v.hi, t.lo, up);
  }
  return expand(v, rad);
}
inline void sincos_pair(B &s, B &c, const B &t) {
  s = trig(t, false);
  c = trig(t, true);
}
inline B upper(const B &v) {
  need(v.valid(), "upper endpoint");
  B z(v);
  mpfr_set(z.lo, v.hi, down);
  return z;
}
inline long ceiling(const B &a, long scale) {
  B y = a * scale;
  need(ab(y) < B(1L << 60), "export range");
  long k = mpfr_get_si(y.hi, up) + 1;
  need(y < B(k), "export bound");
  return k;
}
using V = std::vector<B>;
inline V shift(const V &a, const B &d) {
  // Translate by nested multiplication in the polynomial ring.
  V out(a);
  for (size_t n = 1; n < a.size(); n++)
    for (size_t j = a.size() - n - 1; j + 1 < a.size(); j++)
      out[j].acc(d, out[j + 1]);
  return out;
}
inline void cleanup_thread() { mpfr_free_cache2(MPFR_FREE_LOCAL_CACHE); }
} // namespace second
