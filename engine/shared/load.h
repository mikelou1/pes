// How much of the model is loaded, for the bar in the terminal. With PES_LOADING=1 the program writes lines "l <MB loaded> <MB to load> <of these the core> <what it does besides>", at most ten a second, and "l" when it is over. Otherwise nothing happens here.
#pragma once
#include <sys/stat.h>
#include <time.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>
struct Loading {
    bool on = getenv("PES_LOADING"); std::atomic<size_t> done{0}; size_t all = 0, core = 0; std::atomic<double> last{0};
    static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
    static size_t size(const std::string &f) { struct stat t; return stat(f.c_str(), &t) ? 0 : t.st_size; }
    void say(const char *what = "") { if (on) printf("l %.1f %.1f %.1f %s\n", done * 1e-6, all * 1e-6, core * 1e-6, what), fflush(stdout); }
    void add(size_t n) { done += n; if (!on) return; const double t = now(); double l = last; if (t - l > .1 && last.compare_exchange_strong(l, t)) say(); }      // from any thread, for bytes that are in memory now
    bool read(void *p, size_t n, FILE *f) { for (size_t i = 0; i < n;) { const size_t k = std::min(n - i, (size_t)32 << 20); if (fread((char *)p + i, 1, k, f) != k) return false; i += k; add(k); } return true; }
    void end() { if (on) puts("l"), fflush(stdout); on = false; }
};
static Loading loading;
