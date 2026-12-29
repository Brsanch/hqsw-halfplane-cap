#pragma once

#include <initializer_list>
#include <mpfr.h>
#include <stdexcept>

namespace second {
namespace gauss_detail {

constexpr mpfr_prec_t bits = 1248;
constexpr auto near = MPFR_RNDN;
constexpr auto down = MPFR_RNDD;
constexpr auto up = MPFR_RNDU;

struct Workspace {
  mpfr_t x, p, q, t, v, a, b;
  Workspace() { mpfr_inits2(64, x, p, q, t, v, a, b, (mpfr_ptr) nullptr); }
  Workspace(const Workspace &) = delete;
  Workspace &operator=(const Workspace &) = delete;
  ~Workspace() { mpfr_clears(x, p, q, t, v, a, b, (mpfr_ptr) nullptr); }

  // At full precision and |z| <= 1, both absolute errors are < 2^-1216.
  // The order and rounding modes of the five operations matter.
  void legendre(mpfr_srcptr z, int n) {
    mpfr_set_ui(q, 1, near);
    mpfr_set(p, z, near);
    for (int j = 2; j <= n; ++j) {
      mpfr_mul(t, z, p, near);
      mpfr_mul_ui(t, t, 2 * j - 1, near);
      mpfr_mul_ui(q, q, j - 1, near);
      mpfr_sub(q, t, q, near);
      mpfr_div_ui(q, q, j, near);
      mpfr_swap(p, q);
    }
  }

  // This only guesses the center. No Newton or seed error enters the proof.
  void guess(int n, int i) {
    mpfr_const_pi(x, near);
    mpfr_mul_ui(x, x, 4 * i + 3, near);
    mpfr_div_ui(x, x, 4 * n + 2, near);
    mpfr_cos(x, x, near);
    for (int prec : {64, 64, 64, 96, 160, 264, 456, 768, 1248}) {
      mpfr_prec_round(x, prec, near);
      mpfr_set_prec(p, prec);
      mpfr_set_prec(q, prec);
      mpfr_set_prec(t, prec);
      mpfr_set_prec(v, prec);
      legendre(x, n);
      mpfr_mul(t, x, p, near);
      mpfr_sub(q, q, t, near);
      mpfr_mul_ui(q, q, n, near);
      mpfr_sqr(v, x, near);
      mpfr_ui_sub(v, 1, v, near);
      mpfr_mul(v, v, p, near);
      mpfr_div(v, v, q, near);
      mpfr_sub(x, x, v, near);
    }
  }

  void endpoint(mpfr_srcptr z, int n, bool positive) {
    legendre(z, n);
    if (!mpfr_number_p(p) || !mpfr_number_p(q) ||
        (positive ? mpfr_cmp_ui_2exp(p, 1, -1216) <= 0
                  : mpfr_cmp_si_2exp(p, -1, -1216) >= 0))
      throw std::runtime_error("uncertified Legendre endpoint sign");
  }

  // Evaluate 2 (1 - z^2) / (n^2 r^2) outward for z,r > 0.
  void weight(mpfr_ptr result, mpfr_srcptr z, mpfr_srcptr r, int n,
              mpfr_rnd_t direction) {
    const auto opposite = direction == down ? up : down;
    mpfr_sqr(t, z, opposite);
    mpfr_ui_sub(t, 1, t, direction);
    mpfr_mul_2ui(t, t, 1, direction);
    mpfr_sqr(v, r, opposite);
    mpfr_mul_ui(v, v, n * n, opposite);
    mpfr_div(result, t, v, direction);
  }

  void check(mpfr_srcptr lo, mpfr_srcptr hi, long width_exponent) {
    mpfr_sub(t, hi, lo, up);
    if (!mpfr_number_p(t) || mpfr_sgn(lo) <= 0 || mpfr_sgn(t) < 0 ||
        mpfr_cmp_ui_2exp(t, 1, width_exponent) >= 0)
      throw std::runtime_error("invalid Gauss-Legendre enclosure");
  }
};

} // namespace gauss_detail

// Supply four distinct MPFR outputs. The caller checks strict ordering of
// the n/2 positive brackets (i=0 largest), completing the root count.
inline void gauss_node(mpfr_ptr lo, mpfr_ptr hi, mpfr_ptr wl, mpfr_ptr wh,
                       int n, int i) {
  using gauss_detail::bits;
  using gauss_detail::down;
  using gauss_detail::near;
  using gauss_detail::up;
  if (n < 2 || n > 4224 || n % 2 || i < 0 || i >= n / 2 || lo == hi ||
      lo == wl || lo == wh || hi == wl || hi == wh || wl == wh ||
      mpfr_get_emin() > -4096 || mpfr_get_emax() < 64 ||
      mpfr_get_prec(lo) < bits || mpfr_get_prec(hi) < bits ||
      mpfr_get_prec(wl) < bits || mpfr_get_prec(wh) < bits)
    throw std::invalid_argument("unsupported Gauss-Legendre inputs");

  gauss_detail::Workspace w;
  w.guess(n, i);
  mpfr_set_prec(w.a, bits);
  mpfr_set_prec(w.b, bits);
  mpfr_set_ui_2exp(w.t, 1, -1200, near);
  mpfr_sub(w.a, w.x, w.t, down);
  mpfr_add(w.b, w.x, w.t, up);
  w.check(w.a, w.b, -1198);
  if (mpfr_cmp_ui(w.b, 1) >= 0)
    throw std::runtime_error("Gauss-Legendre bracket out of range");
  mpfr_set(lo, w.a, down);
  mpfr_set(hi, w.b, up);

  w.endpoint(lo, n, i % 2 != 0);
  w.endpoint(hi, n, i % 2 == 0);
  // q approximates P_{n-1}(hi). Inflate for recurrence error and for
  // moving to any root in [lo,hi] by the derivative bound in the quadrature proof.
  mpfr_abs(w.q, w.q, near);
  mpfr_set_ui_2exp(w.t, 1, -1170, near);
  mpfr_sub(w.a, w.q, w.t, down);
  mpfr_add(w.b, w.q, w.t, up);
  if (mpfr_sgn(w.a) <= 0)
    throw std::runtime_error("uncertified Gauss-Legendre denominator");
  w.weight(wl, hi, w.b, n, down);
  w.weight(wh, lo, w.a, n, up);
  w.check(wl, wh, -1140);
}

} // namespace second
