// Everything around the loops that multiply matrices: threads, small vector math, the formats of core and experts, lists of work. The loops themselves are in matrix_arm.h and matrix_x86.h.
// Inputs are rounded to 8 bits. Weights stay packed in memory.
#pragma once
#ifdef __aarch64__
#include "neon.h"
#else
#include "avx512.h"
#endif
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include <map>
#include <fcntl.h>
#include <sys/mman.h>
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#include "../../shared/load.h"
static inline double now_ms() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
static uint8_t *huge(size_t n) { n = (n + (2 << 20) - 1) & ~(size_t)((2 << 20) - 1); uint8_t *p = (uint8_t *)mmap(nullptr, n + (2 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); p = (uint8_t *)(((uintptr_t)p + (2 << 20) - 1) & ~(uintptr_t)((2 << 20) - 1)); 
#ifdef __linux__
    madvise(p, n, MADV_HUGEPAGE);
#endif
    return p; }
// ---------------------------------------------------------------- threads: a parallel step ends when its work is done
// run(): all threads take part, and all are waited for. open(): the work is a list of small pieces, and whoever comes takes the next one. A thread that has not come by the time
// the list is empty is left out: when other programs keep the cores busy, macOS may take a core away for many milliseconds, and nobody should stand still for that.
// d[t].v is 2e when thread t is through with step e (or was left out of it), and 2e - 1 while it works on it.
struct Seg { const uint8_t *p; size_t n; };
struct alignas(64) Ahead {                                                                       // what one thread will read next: experts of this step first, then the fixed matrices in their order
    std::vector<Seg> d; size_t di = 0, dat = 0; std::vector<Seg> s; std::vector<int> step; std::vector<size_t> sum; size_t si = 0, sat = 0, lim = 0;      // step[k]: first segment of fixed step k; sum: bytes before a segment; lim: how far ahead (bytes) it may go
    inline bool tick() {                                                                         // 8 cache lines
        if (di < d.size()) { const uint8_t *p = d[di].p + dat; for (int i = 0; i < 8; i++) _mm_prefetch((const char *)p + i * 64, _MM_HINT_T1); dat += 512; if (dat >= d[di].n) { di++; dat = 0; } return true; }
        if (si < s.size() && sum[si] + sat < lim) { const uint8_t *p = s[si].p + sat; for (int i = 0; i < 8; i++) _mm_prefetch((const char *)p + i * 64, _MM_HINT_T1); sat += 512; if (sat >= s[si].n) { si++; sat = 0; } return true; }
        return false;
    }
    void at(int k, size_t far) { if (step.empty()) return; const size_t q = k < (int)step.size() ? step[k] : s.size(); if (si < q) { si = q; sat = 0; } lim = (q < s.size() ? sum[q] : lim) + far; }      // step k is the next one to be calculated
};
struct Pool {
    int T = 1; std::vector<std::thread> th; alignas(64) std::atomic<uint32_t> ep{0}; struct alignas(64) D { std::atomic<uint32_t> v{0}; }; D d[64]; void (*fn)(void *, int) = nullptr; void *arg = nullptr; std::atomic<bool> stop{false}; long steps = 0; Ahead ah[64]; bool ahead_on = true;
#ifdef __APPLE__
    bool even = false;                                                                          // fast and slow cores: whoever is free takes the next small piece
#else
    bool even = true;                                                                           // equal cores: fixed shares, so that the numbers stay in the same core
#endif
#ifdef __linux__
    static cpu_set_t &all() { static cpu_set_t s = [] { cpu_set_t x; pthread_getaffinity_np(pthread_self(), sizeof x, &x); return x; }(); return s; }
    static void loose() { pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &all()); }                // for threads that mostly wait for the SSD
    static void pin(int c) { cpu_set_t s; all(); CPU_ZERO(&s); for (int i = 0, k = 0; i < CPU_SETSIZE; i++) if (CPU_ISSET(i, &all()) && k++ == c) CPU_SET(i, &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s); }
#else
    static void loose() { pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0); }
    static void pin(int) { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0); }      // macOS chooses the core; this asks for a fast one
#endif
    void start(int n) { T = n; pin(0); for (int t = 1; t < n; t++) th.emplace_back([this, t] { pin(t); uint32_t e = 0; for (;;) { int spin = 0; uint32_t now; while ((now = ep.load(std::memory_order_acquire)) == e) { if (!(ahead_on && ah[t].tick())) { _mm_pause(); if (++spin > 2000000) usleep_(spin > 2020000 ? 10000 : 50); } } e = now; if (stop) return; uint32_t was = 2 * e - 2; if (!d[t].v.compare_exchange_strong(was, 2 * e - 1, std::memory_order_acq_rel)) continue; fn(arg, t); d[t].v.store(2 * e, std::memory_order_release); } }); }
    static void usleep_(int us) { timespec t{0, us * 1000}; nanosleep(&t, nullptr); }
    template <class G> void run(G &&g) { fn = [](void *a, int t) { (*(typename std::remove_reference<G>::type *)a)(t); }; arg = (void *)&g; const uint32_t e = ep.fetch_add(1, std::memory_order_release) + 1; g(0); for (int t = 1; t < T; t++) wait(t, e); steps++; }
    void wait(int t, uint32_t e) { while (d[t].v.load(std::memory_order_acquire) != 2 * e) if (!(ahead_on && ah[0].tick())) _mm_pause(); }
    template <class G> void open(G &&g) { fn = [](void *a, int t) { (*(typename std::remove_reference<G>::type *)a)(t); }; arg = (void *)&g; const uint32_t e = ep.fetch_add(1, std::memory_order_release) + 1; g(0); for (int t = 1; t < T; t++) { uint32_t was = 2 * e - 2; if (!d[t].v.compare_exchange_strong(was, 2 * e, std::memory_order_acq_rel)) wait(t, e); } steps++; }
    void end() { stop = true; ep++; for (auto &x : th) x.join(); }
};
static Pool TP;
// ---------------------------------------------------------------- small math
static inline F silu512(F x) { return _mm512_mul_ps(x, sig512(x)); }
static inline float dotf(const float *a, const float *b, int n) { F s = _mm512_setzero_ps(), t = s; for (int k = 0; k < n; k += 32) { s = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(b + k), s); t = _mm512_fmadd_ps(_mm512_loadu_ps(a + k + 16), _mm512_loadu_ps(b + k + 16), t); } return _mm512_reduce_add_ps(_mm512_add_ps(s, t)); }
static inline float doth(const float *a, const uint16_t *b, int n) { F s = _mm512_setzero_ps(), t = s; for (int k = 0; k < n; k += 32) { s = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + k))), s); t = _mm512_fmadd_ps(_mm512_loadu_ps(a + k + 16), _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + k + 16))), t); } return _mm512_reduce_add_ps(_mm512_add_ps(s, t)); }
// an input vector at 8 bits: one scale (rotated inputs) or one per 128 numbers; sum of every group of 128, needed because the weights are stored without sign
struct Vec8 { int8_t *q; float s[64]; int32_t sum[64]; };
static void round8(const float *x, int n, Vec8 &v, bool grouped = false) {
    F m = _mm512_setzero_ps(); if (!grouped) { for (int k = 0; k < n; k += 16) m = _mm512_max_ps(m, _mm512_abs_ps(_mm512_loadu_ps(x + k))); }
    float mx = _mm512_reduce_max_ps(m); const I one = _mm512_set1_epi32(1); (void)one;
    for (int g = 0; g < n / 128; g++) {
        const float *a = x + g * 128; if (grouped) { m = _mm512_setzero_ps(); for (int k = 0; k < 128; k += 16) m = _mm512_max_ps(m, _mm512_abs_ps(_mm512_loadu_ps(a + k))); mx = _mm512_reduce_max_ps(m); }
        const float s = std::max(mx, 1e-20f) / 127; v.s[g] = s; const F r = _mm512_set1_ps(1 / s); I t = _mm512_setzero_si512(); for (int k = 0; k < 128; k += 16) { I q = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(a + k), r)); t = _mm512_add_epi32(t, q); _mm_storeu_si128((__m128i *)(v.q + g * 128 + k), _mm512_cvtsepi32_epi8(q)); } v.sum[g] = _mm512_reduce_add_epi32(t);
    }
}
// ---------------------------------------------------------------- matrices of the core
struct Mat { int R = 0, C = 0, b = 0, S = 1; const uint8_t *c = nullptr; const float *sc = nullptr, *z = nullptr; alignas(64) uint8_t lut[64]; float unit = 1; int nb() const { return R / 16 * S; } size_t blk() const { return (size_t)C / S / 4 * 8 * b; } };      // blocks: 16 rows (x one of S column segments)
// ---------------------------------------------------------------- experts: bit planes; the first part has two (sign side, inner or outer level) and the scales, every further part one more
static const size_t PL = 393216, SCB = 49152; static const int GUV = 32768;                 // bytes of a plane, of the scales; vectors of the gate/up matrix (the down matrix follows)
struct Lut { alignas(64) uint8_t t[4][64]; float unit[4]; uint8_t c0, ch, cl; };                                                                               // level table of every precision
struct Exp { const uint8_t *p[5][8]; const uint16_t *sc; const Lut *lg, *ld; int L, part = 8; };      // every plane lies in 8 pieces of 49,152 bytes; part: how many pieces of the last plane are there
static void mk_lut(const float *lv /*[4][32]*/, Lut &T) { for (int L = 0; L < 4; L++) { const int n = 4 << L; float m = 0; for (int i = 0; i < n; i++) m = std::max(m, std::fabs(lv[L * 32 + i])); T.unit[L] = m > 0 ? m / 127 : 1; for (int i = 0; i < 64; i++) T.t[L][i] = 128 + (int)std::lround(lv[L * 32 + i % n] / T.unit[L]); } T.c0 = T.t[0][0]; T.ch = T.t[0][1] - T.t[0][0]; T.cl = T.t[0][2] - T.t[0][0]; }
#if defined(__aarch64__) && defined(PLAIN)
#include "matrix_plain.h"
#elif defined(__aarch64__)
#include "matrix_arm.h"
#include "matrix_sme.h"
#else
#include "matrix_x86.h"
#endif
// block r of the gate/up matrix (64 blocks of 16 rows) or of the down matrix (128 blocks) for N tokens
static void exp_block(const Exp &e, bool down, int r, int N, const Vec8 *const *v, float *const *y) {
    const Lut &T = down ? *e.ld : *e.lg; const size_t v0 = down ? GUV + r * 128 : r * 512; const uint16_t *sc = e.sc + (down ? 16384 + r * 64 : r * 256); const int ng = down ? 4 : 16;
    const int L = (int)(v0 / 6144) < e.part ? e.L : e.L - 1; for (int m = 0, st = fit(N); m < N; m += st) { float *yy[6]; const int M = std::min(st, N - m); for (int q = 0; q < M; q++) yy[q] = y[m + q] + r * 16; switch (L) { case 1: k_em<1>(e, T, v0, sc, ng, M, v + m, yy); break; case 2: k_em<2>(e, T, v0, sc, ng, M, v + m, yy); break; case 3: k_em<3>(e, T, v0, sc, ng, M, v + m, yy); break; default: k_em<4>(e, T, v0, sc, ng, M, v + m, yy); } }
}
// ---------------------------------------------------------------- a list of work, split evenly (by bytes read) over the threads
struct Job { const Mat *A; const Exp *E; bool down; int nb; float cost; int N; const Vec8 *const *v; float *const *y; };
struct Split { std::vector<int> at; int lo[65]; double bytes = 0; };                             // blocks of all jobs in one row; at: first block of every job; lo: first block of every thread
static void split(const std::vector<Job> &J, Split &P) { P.at.resize(J.size() + 1); int n = 0; double tot = 0; for (size_t i = 0; i < J.size(); i++) { P.at[i] = n; n += J[i].nb; tot += (double)J[i].nb * J[i].cost; } P.at[J.size()] = n; P.bytes = tot; const int T = TP.T; int t = 1; double a = 0; P.lo[0] = 0; for (size_t i = 0; i < J.size() && t < T; i++) { const double e = a + (double)J[i].nb * J[i].cost; while (t < T && tot * t / T < e) { P.lo[t] = P.at[i] + (int)((tot * t / T - a) / J[i].cost + .5); t++; } a = e; } while (t <= T) P.lo[t++] = n; }
static inline void block(const Job &j, int i) { if (j.A) mat_block(*j.A, i, j.N, j.v, j.y); else exp_block(*j.E, j.down, i, j.N, j.v, j.y); }
static void segs(const std::vector<Job> &J, const Split &P, int t, std::vector<Seg> &o) {         // the memory thread t will read for these jobs
    for (size_t q = 0; q < J.size(); q++) { const int a = std::max(0, P.lo[t] - P.at[q]), b = std::min(J[q].nb, P.lo[t + 1] - P.at[q]); if (a >= b) continue; const Job &j = J[q];
        if (j.A) { const size_t z = j.A->b == 8 ? (size_t)j.A->C * 16 : j.A->blk(); o.push_back({j.A->c + a * z, (b - a) * z}); }
        else { const int w = j.down ? 128 : 512, v0 = (j.down ? GUV : 0) + a * w, v1 = (j.down ? GUV : 0) + b * w; for (int v = v0; v < v1;) { const int e = std::min(v1, (v / 6144 + 1) * 6144); for (int p = 0; p <= j.E->L; p++) if (j.E->p[p][v / 6144]) o.push_back({j.E->p[p][v / 6144] + v % 6144 * 8, (size_t)(e - v) * 8}); v = e; } } }
}
struct alignas(64) Pos { std::atomic<int> i{0}; }; static Pos PO[64];
static void exec(const std::vector<Job> &J, const Split &P, int step = -1, size_t far = 0, const std::vector<Job> *nJ = nullptr, const Split *nP = nullptr) {      // step: number of this fixed step (then the fixed list goes on behind it); nJ: experts that follow
    const int T = TP.T; if (P.bytes <= 0) return; for (int t = 0; t < T; t++) PO[t].i.store(P.lo[t], std::memory_order_relaxed);
    const auto part = [&](int t) {
        Ahead &h = TP.ah[t]; h.di = h.d.size(); const auto go = [&](int v, int st) { const int hi = P.lo[v + 1]; size_t q = 0; for (;;) { int i = PO[v].i.fetch_add(st, std::memory_order_relaxed); if (i >= hi) return; const int e = std::min(hi, i + st); for (; i < e; i++) { while (i >= P.at[q + 1]) q++; block(J[q], i - P.at[q]); } } };
        const int st = J[0].A ? 1 : J[0].down ? 4 : 1; go(t, st); if (nJ) { h.d.clear(); h.di = h.dat = 0; segs(*nJ, *nP, t, h.d); } if (step >= 0) h.at(step + 1, far);
        if (!TP.even || P.bytes > 1e6) for (int i = 1; i < T; i++) { const int v = (t + i) % T; if (PO[v].i.load(std::memory_order_relaxed) < P.lo[v + 1]) go(v, st); }
    };
    if (TP.even) TP.run(part); else TP.open(part);
}
static void work(const std::vector<Job> &J) { if (J.empty()) return; static Split P; split(J, P); exec(J, P); }
static inline Job jm(const Mat &A, int N, const Vec8 *const *v, float *const *y) { return {&A, nullptr, false, A.nb(), (float)(A.b == 8 ? (size_t)A.C * 16 : A.blk()) + 24.f * N * (A.C / A.S / 64), N, v, y}; }
static inline Job je(const Exp &e, bool down, int N, const Vec8 *const *v, float *const *y) { return {nullptr, &e, down, down ? 128 : 64, (down ? 1024.f : 4096.f) * (e.L + 1.25f) + (down ? 48.f : 190.f) * N, N, v, y}; }
static int TICK = 0;
template <class G> static void spread(int n, G &&g) { if (TP.even) { TP.run([&](int t) { for (int i = (long)n * t / TP.T; i < (long)n * (t + 1) / TP.T; i++) g(i, t); }); return; } std::atomic<int> nx{0}; TP.open([&](int t) { for (int i; (i = nx.fetch_add(1, std::memory_order_relaxed)) < n;) g(i, t); }); }      // g(task, thread)
template <class G> static void each(int n, G &&g) { if (n <= 0) return; if (n == 1) { g(0); return; } if (!TP.even) { spread(n, [&](int i, int) { g(i); }); return; } TP.run([&](int t) { for (int i = t; i < n; i += TP.T) { g(i); if (TP.ahead_on) for (int k = 0; k < TICK; k++) TP.ah[t].tick(); } }); }      // n small tasks
// ---------------------------------------------------------------- files
struct Store { std::map<std::string, Mat> m; std::map<std::string, std::pair<const uint8_t *, int>> v; size_t bytes = 0; struct Part { uint8_t *b; size_t n; }; std::vector<Part> parts;
    void load(const std::string &p) {
        FILE *f = fopen((p + ".bin").c_str(), "rb"); if (!f) { perror(p.c_str()); exit(1); }
#ifdef __APPLE__
        fcntl(fileno(f), F_NOCACHE, 1);         // it stays in memory from here on, so the system need not keep a second copy
#endif
        fseek(f, 0, SEEK_END); const size_t n = ftell(f); rewind(f); uint8_t *b = huge(n + 4096); if (!loading.read(b, n, f)) { fprintf(stderr, "%s.bin cannot be read\n", p.c_str()); _exit(1); } fclose(f); bytes += n; parts.push_back({b, n}); f = fopen((p + ".idx").c_str(), "r"); char k[4], nm[64]; long R, C, bt, S, o1, o2, o3;
        while (fscanf(f, "%3s %63s %ld %ld %ld %ld %ld %ld %ld", k, nm, &R, &C, &bt, &S, &o1, &o2, &o3) == 9) { if (*k == 'V' || *k == 'H' || *k == 'I') { v[nm] = {b + o1, (int)R}; continue; } Mat &A = m[nm]; A.R = R; A.C = C; A.b = bt; A.S = S; A.c = b + o3; A.sc = (const float *)(b + o1);
            if (*k == 'G') A.z = (const float *)(b + o2); else { const float *lv = (const float *)(b + o2); const int nl = 1 << bt; float mx = 0; for (int i = 0; i < nl; i++) mx = std::max(mx, std::fabs(lv[i])); A.unit = mx / 127; for (int i = 0; i < 64; i++) A.lut[i] = 128 + (int)std::lround(lv[i % nl] / A.unit); } }
#ifdef __aarch64__
        std::vector<const Mat *> Q; for (auto &i : m) if (i.second.c >= b && i.second.c < b + n && i.second.b != 8) Q.push_back(&i.second); std::atomic<size_t> nx{0}; std::vector<std::thread> th;          // into the order that is quick to take apart
        for (int t = 0; t < 8; t++) th.emplace_back([&] { for (size_t i; (i = nx.fetch_add(1)) < Q.size();) repack(const_cast<uint8_t *>(Q[i]->c), (size_t)Q[i]->R * Q[i]->C / 128, Q[i]->b); }); for (auto &t : th) t.join();
#endif
        fclose(f);
    }
    const Mat &M(const std::string &s) const { auto i = m.find(s); if (i == m.end()) { fprintf(stderr, "no matrix %s\n", s.c_str()); exit(1); } return i->second; }
    const float *V(const std::string &s) const { auto i = v.find(s); if (i == v.end()) { fprintf(stderr, "no vector %s\n", s.c_str()); exit(1); } return (const float *)i->second.first; }
};
