#pragma once
#include "matrix.hpp"
namespace second {
inline B norm(const V &a) {
  B s;
  for (auto &b : a)
    s += ab(b);
  return s;
}
inline void axpy(V &a, const V &b, const B &d) {
  if (a.size() < b.size())
    a.resize(b.size());
  for (size_t i = 0; i < b.size(); ++i)
    a[i].acc(b[i], d);
}
inline B poly(const V &a, const B &t) {
  B y;
  for (auto i = a.rbegin(); i != a.rend(); ++i) {
    y *= t;
    y += *i;
  }
  return y;
}
inline B dp(const V &a, const B &t) {
  B y;
  for (int j = int(a.size()) - 1; j > 0; --j) {
    y *= t;
    y += j * a[j];
  }
  return y;
}
template <class Fn> void parallel(int jobs, int threads, Fn fn) {
  valid_flags();
  std::atomic<int> next{0};
  std::vector<std::thread> w;
  std::exception_ptr error;
  std::mutex m;
  auto run = [&]() {
    try {
      for (;;) {
        int i = next++;
        if (i >= jobs)
          break;
        fn(i);
        valid_flags();
      }
    } catch (...) {
      std::lock_guard<std::mutex> l(m);
      if (!error)
        error = std::current_exception();
      next = jobs;
    }
    cleanup_thread();
  };
  for (int k = 0; k < threads; k++)
    w.emplace_back(run);
  for (auto &t : w)
    t.join();
  if (error)
    std::rethrow_exception(error);
}
inline const int first[] = {0, 65, 98, 131, 180, 229};
inline const int deg[] = {64, 32, 32, 48, 48};
inline B edge(int i) {
  static constexpr long twentieths[] = {0, 1, 5, 20, 80, 200, 320};
  return B(twentieths[i]) / 20;
}
inline V cheb(int k, const B &c, const B &d) {
  // Taylor series of T_k(c+d*t) using a recurrence in k.
  V f = {1};
  if (!k)
    return f;
  V g = {c, d};
  for (int j = 2; j <= k; j++) {
    V r(j + 1);
    for (int i = 0; i < j; i++) {
      r[i].acc(2 * c, g[i]);
      r[i + 1].acc(2 * d, g[i]);
    }
    axpy(r, f, -1);
    f = std::move(g);
    g = std::move(r);
  }
  return g;
}
} // namespace second
