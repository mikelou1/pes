// Matrix kernels of the speed test (AVX-512 VNNI + VBMI). Inputs are rounded to 8 bits, weights are unpacked from their bit-packed form inside the registers, never in memory.
#pragma once
#ifdef __aarch64__
#include "arm.h"
#else
#include <immintrin.h>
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
#include <sys/mman.h>
#include <pthread.h>
#include <time.h>
#ifndef __aarch64__
typedef __m512 F; typedef __m512i I;
#endif
static inline double now_ms() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
static uint8_t *huge(size_t n) { n = (n + (2 << 20) - 1) & ~(size_t)((2 << 20) - 1); uint8_t *p = (uint8_t *)mmap(nullptr, n + (2 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); p = (uint8_t *)(((uintptr_t)p + (2 << 20) - 1) & ~(uintptr_t)((2 << 20) - 1)); 
#ifdef __linux__
    madvise(p, n, MADV_HUGEPAGE);
#endif
    return p; }
// ---------------------------------------------------------------- threads: every parallel step ends with all threads waiting for each other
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
    void start(int n) { T = n; pin(0); for (int t = 1; t < n; t++) th.emplace_back([this, t] { pin(t); uint32_t e = 0; for (;;) { int spin = 0; while (ep.load(std::memory_order_acquire) == e) { if (!(ahead_on && ah[t].tick())) { _mm_pause(); if (++spin > 2000000) usleep_(spin > 2020000 ? 10000 : 50); } } e++; if (stop) return; fn(arg, t); d[t].v.store(e, std::memory_order_release); } }); }
    static void usleep_(int us) { timespec t{0, us * 1000}; nanosleep(&t, nullptr); }
    template <class G> void run(G &&g) { fn = [](void *a, int t) { (*(typename std::remove_reference<G>::type *)a)(t); }; arg = (void *)&g; const uint32_t e = ep.fetch_add(1, std::memory_order_release) + 1; g(0); for (int t = 1; t < T; t++) while (d[t].v.load(std::memory_order_acquire) != e) if (!(ahead_on && ah[0].tick())) _mm_pause(); steps++; }
    void end() { stop = true; ep++; for (auto &x : th) x.join(); }
};
static Pool TP;
// ---------------------------------------------------------------- small math
#ifdef __aarch64__
FN float32x4_t exp4(float32x4_t x) {                                                            // four numbers in one register from start to end; through the layer of 512-bit registers the compiler goes through memory
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.f)), vdupq_n_f32(88.f)); const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f)); float32x4_t r = vfmaq_n_f32(x, n, -0.693359375f); r = vfmaq_n_f32(r, n, 2.12194440e-4f); const float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p = vfmaq_f32(vdupq_n_f32(1.3981999507E-3f), vdupq_n_f32(1.9875691500E-4f), r); p = vfmaq_f32(vdupq_n_f32(8.3334519073E-3f), p, r); p = vfmaq_f32(vdupq_n_f32(4.1665795894E-2f), p, r); p = vfmaq_f32(vdupq_n_f32(1.6666665459E-1f), p, r); p = vfmaq_f32(vdupq_n_f32(5.0000001201E-1f), p, r);
    p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.f)), p, r2); return vmulq_f32(p, vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23)));
}
FN float32x4_t sig4(float32x4_t x) { const float32x4_t o = vdupq_n_f32(1.f); return vdivq_f32(o, vaddq_f32(exp4(vnegq_f32(x)), o)); }
FN F exp512(F x) { return {{exp4(x.v[0]), exp4(x.v[1]), exp4(x.v[2]), exp4(x.v[3])}}; }
FN F sig512(F x) { return {{sig4(x.v[0]), sig4(x.v[1]), sig4(x.v[2]), sig4(x.v[3])}}; }
#else
static inline F exp512(F x) {
    const F l2e = _mm512_set1_ps(1.44269504088896341f), c1 = _mm512_set1_ps(-0.693359375f), c2 = _mm512_set1_ps(2.12194440e-4f); x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.f)), _mm512_set1_ps(88.f));
    F n = _mm512_roundscale_ps(_mm512_mul_ps(x, l2e), 0), r = _mm512_fmadd_ps(n, c1, x); r = _mm512_fmadd_ps(n, c2, r); F p = _mm512_set1_ps(1.9875691500E-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507E-3f)); p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073E-3f)); p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894E-2f)); p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459E-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201E-1f)); p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.f))); return _mm512_scalef_ps(p, n);
}
static inline F sig512(F x) { F e = exp512(_mm512_sub_ps(_mm512_setzero_ps(), x)); return _mm512_div_ps(_mm512_set1_ps(1.f), _mm512_add_ps(e, _mm512_set1_ps(1.f))); }
#endif
static inline F silu512(F x) { return _mm512_mul_ps(x, sig512(x)); }
static inline float dotf(const float *a, const float *b, int n) { F s = _mm512_setzero_ps(), t = s; for (int k = 0; k < n; k += 32) { s = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(b + k), s); t = _mm512_fmadd_ps(_mm512_loadu_ps(a + k + 16), _mm512_loadu_ps(b + k + 16), t); } return _mm512_reduce_add_ps(_mm512_add_ps(s, t)); }
static inline float doth(const float *a, const uint16_t *b, int n) { F s = _mm512_setzero_ps(), t = s; for (int k = 0; k < n; k += 32) { s = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + k))), s); t = _mm512_fmadd_ps(_mm512_loadu_ps(a + k + 16), _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + k + 16))), t); } return _mm512_reduce_add_ps(_mm512_add_ps(s, t)); }
#ifndef __aarch64__
// y = Hadamard matrix times (x * sign), n a power of two; sign holds +-1/sqrt(n)
static void rotate(const float *x, const float *sg, float *y, int n) {
    const F m1 = _mm512_castsi512_ps(_mm512_set1_epi64(0x8000000000000000ull)), m2 = _mm512_castsi512_ps(_mm512_broadcast_i32x4(_mm_set_epi32(0x80000000, 0x80000000, 0, 0))), m4 = _mm512_castsi512_ps(_mm512_set_epi32(0x80000000, 0x80000000, 0x80000000, 0x80000000, 0, 0, 0, 0, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0, 0, 0, 0)), m8 = _mm512_castsi512_ps(_mm512_set_epi32(0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0, 0, 0, 0, 0, 0, 0, 0));
    for (int k = 0; k < n; k += 16) {
        F v = _mm512_mul_ps(_mm512_loadu_ps(x + k), _mm512_loadu_ps(sg + k)); v = _mm512_add_ps(_mm512_permute_ps(v, 0xB1), _mm512_xor_ps(v, m1)); v = _mm512_add_ps(_mm512_permute_ps(v, 0x4E), _mm512_xor_ps(v, m2));
        v = _mm512_add_ps(_mm512_shuffle_f32x4(v, v, 0xB1), _mm512_xor_ps(v, m4)); v = _mm512_add_ps(_mm512_shuffle_f32x4(v, v, 0x4E), _mm512_xor_ps(v, m8)); _mm512_storeu_ps(y + k, v);
    }
    int h = 16; for (; h * 4 <= n; h *= 4) for (int i = 0; i < n; i += 4 * h) for (int j = i; j < i + h; j += 16) {
        F a = _mm512_loadu_ps(y + j), b = _mm512_loadu_ps(y + j + h), c = _mm512_loadu_ps(y + j + 2 * h), d = _mm512_loadu_ps(y + j + 3 * h), p = _mm512_add_ps(a, b), q = _mm512_sub_ps(a, b), r = _mm512_add_ps(c, d), s = _mm512_sub_ps(c, d);
        _mm512_storeu_ps(y + j, _mm512_add_ps(p, r)); _mm512_storeu_ps(y + j + h, _mm512_add_ps(q, s)); _mm512_storeu_ps(y + j + 2 * h, _mm512_sub_ps(p, r)); _mm512_storeu_ps(y + j + 3 * h, _mm512_sub_ps(q, s)); }
    for (; h < n; h *= 2) for (int i = 0; i < n; i += 2 * h) for (int j = i; j < i + h; j += 16) { F a = _mm512_loadu_ps(y + j), b = _mm512_loadu_ps(y + j + h); _mm512_storeu_ps(y + j, _mm512_add_ps(a, b)); _mm512_storeu_ps(y + j + h, _mm512_sub_ps(a, b)); }
}
#endif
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
#ifdef __aarch64__
#include "kern_arm.h"
#else
struct Spread { alignas(64) uint8_t p[9][64], m[9][64]; Spread() { for (int b = 2; b <= 6; b++) for (int q = 0; q < 8; q++) for (int i = 0; i < 8; i++) { p[b][q * 8 + i] = q * b + (i < b ? i : b - 1); m[b][q * 8 + i] = i * b; } } }; static const Spread SP;
template <int M> static inline void k_q(const Mat &A, const uint8_t *c, int nv, const int8_t *const *x, const int32_t *corr, int32_t (*o)[16]) {      // 16 rows, nv vectors of 4 columns, M tokens
    const int B = A.b; const I pi = _mm512_load_si512(SP.p[B]), ms = _mm512_load_si512(SP.m[B]), lut = _mm512_load_si512(A.lut); I a[M], b[M]; for (int m = 0; m < M; m++) { a[m] = _mm512_set1_epi32(corr[m]); b[m] = _mm512_setzero_si512(); } const int st = 8 * B;
    for (int v = 0; v < nv; v += 2) {
        if (B > 2 || !(v & 2)) _mm_prefetch((const char *)c + 1536, _MM_HINT_T0); if (B > 2) _mm_prefetch((const char *)c + 1600, _MM_HINT_T0);
        const I w0 = _mm512_permutexvar_epi8(_mm512_multishift_epi64_epi8(ms, _mm512_permutexvar_epi8(pi, _mm512_loadu_si512(c))), lut), w1 = _mm512_permutexvar_epi8(_mm512_multishift_epi64_epi8(ms, _mm512_permutexvar_epi8(pi, _mm512_loadu_si512(c + st))), lut); c += 2 * st;
        #pragma GCC unroll 8
        for (int m = 0; m < M; m++) { a[m] = _mm512_dpbusd_epi32(a[m], w0, _mm512_set1_epi32(*(const int32_t *)(x[m] + 4 * v))); b[m] = _mm512_dpbusd_epi32(b[m], w1, _mm512_set1_epi32(*(const int32_t *)(x[m] + 4 * v + 4))); }
    }
    for (int m = 0; m < M; m++) _mm512_storeu_si512(o[m], _mm512_add_epi32(a[m], b[m]));
}
template <int M> static inline void k_g(const Mat &A, const uint8_t *c, const float *sc, const float *z, int ng, const Vec8 *const *v, float *const *y) {      // 8.3 bpw: scale and zero for every 128 weights
    F t[M]; for (int m = 0; m < M; m++) t[m] = _mm512_setzero_ps();
    for (int g = 0; g < ng; g++, c += 2048) {
        I a[M], b[M]; for (int m = 0; m < M; m++) a[m] = b[m] = _mm512_setzero_si512(); const int8_t *x[M]; for (int m = 0; m < M; m++) x[m] = v[m]->q + g * 128;
        for (int k = 0; k < 32; k += 2) { _mm_prefetch((const char *)c + k * 64 + 1536, _MM_HINT_T0); _mm_prefetch((const char *)c + k * 64 + 1600, _MM_HINT_T0); const I w0 = _mm512_loadu_si512(c + k * 64), w1 = _mm512_loadu_si512(c + k * 64 + 64);
            #pragma GCC unroll 8
            for (int m = 0; m < M; m++) { a[m] = _mm512_dpbusd_epi32(a[m], w0, _mm512_set1_epi32(*(const int32_t *)(x[m] + 4 * k))); b[m] = _mm512_dpbusd_epi32(b[m], w1, _mm512_set1_epi32(*(const int32_t *)(x[m] + 4 * k + 4))); } }
        const F s = _mm512_loadu_ps(sc + g * 16), zz = _mm512_loadu_ps(z + g * 16); for (int m = 0; m < M; m++) t[m] = _mm512_fmadd_ps(_mm512_mul_ps(s, _mm512_set1_ps(v[m]->s[g])), _mm512_fnmadd_ps(zz, _mm512_set1_ps(v[m]->sum[g]), _mm512_cvtepi32_ps(_mm512_add_epi32(a[m], b[m]))), t[m]);
    }
    for (int m = 0; m < M; m++) _mm512_storeu_ps(y[m], t[m]);
}
// one block of A for N tokens. y[m]: the token's output (segments: S outputs behind each other, to be added up)
static void mat_block(const Mat &A, int i, int N, const Vec8 *const *v, float *const *y) {
    const int s = i / (A.R / 16), r = i % (A.R / 16);
    if (A.b == 8) { const uint8_t *c = A.c + (size_t)r * A.C * 16; const float *sc = A.sc + (size_t)r * A.C / 8, *z = A.z + (size_t)r * A.C / 8; for (int m = 0; m < N; m += 6) { float *yy[6]; for (int q = 0; q < 6 && m + q < N; q++) yy[q] = y[m + q] + r * 16; switch (N - m) { case 1: k_g<1>(A, c, sc, z, A.C / 128, v + m, yy); break; case 2: k_g<2>(A, c, sc, z, A.C / 128, v + m, yy); break; case 3: k_g<3>(A, c, sc, z, A.C / 128, v + m, yy); break; case 4: k_g<4>(A, c, sc, z, A.C / 128, v + m, yy); break; case 5: k_g<5>(A, c, sc, z, A.C / 128, v + m, yy); break; default: k_g<6>(A, c, sc, z, A.C / 128, v + m, yy); } } return; }
    const int cs = A.C / A.S, nv = cs / 4, g0 = s * cs / 128, ng = std::max(1, cs / 128); const uint8_t *c = A.c + (size_t)i * A.blk(); const F sc = _mm512_mul_ps(_mm512_loadu_ps(A.sc + r * 16), _mm512_set1_ps(A.unit));
    for (int m = 0; m < N; m += 6) {
        const int M = std::min(6, N - m); const int8_t *x[6]; int32_t cr[6], o[6][16]; for (int q = 0; q < M; q++) { x[q] = v[m + q]->q + s * cs; int32_t t = 0; for (int g = 0; g < ng; g++) t += v[m + q]->sum[g0 + g]; cr[q] = -128 * t; }
        switch (M) { case 1: k_q<1>(A, c, nv, x, cr, o); break; case 2: k_q<2>(A, c, nv, x, cr, o); break; case 3: k_q<3>(A, c, nv, x, cr, o); break; case 4: k_q<4>(A, c, nv, x, cr, o); break; case 5: k_q<5>(A, c, nv, x, cr, o); break; default: k_q<6>(A, c, nv, x, cr, o); }
        for (int q = 0; q < M; q++) _mm512_storeu_ps(y[m + q] + s * A.R + r * 16, _mm512_mul_ps(_mm512_mul_ps(sc, _mm512_set1_ps(v[m + q]->s[0])), _mm512_cvtepi32_ps(_mm512_loadu_si512(o[q]))));
    }
}
#define MK(q, o) _load_mask64((__mmask64 *)((q) + (o)))
template <int L> static inline I unpack(const uint8_t *const *p, size_t o, I c0, I ch, I cl, I c2, I c3, I c4, I lut) {
    I v = _mm512_mask_add_epi8(c0, MK(p[0], o), c0, ch); v = _mm512_mask_add_epi8(v, MK(p[1], o), v, cl); if (L == 1) return v;
    v = _mm512_mask_add_epi8(v, MK(p[2], o), v, c2); if (L >= 3) v = _mm512_mask_add_epi8(v, MK(p[3], o), v, c3); if (L >= 4) v = _mm512_mask_add_epi8(v, MK(p[4], o), v, c4); return _mm512_permutexvar_epi8(v, lut);
}
template <int L, int M> static void k_e(const Exp &e, const Lut &T, size_t v0, const uint16_t *sc, int ng, const Vec8 *const *v, float *const *y) {      // 16 rows, ng groups of 128 columns, M tokens
    const uint8_t *p[5]; for (int i = 0; i <= L; i++) p[i] = e.p[i][v0 / 6144] + v0 % 6144 * 8; const bool u = L == 1; const I c0 = u ? _mm512_set1_epi8(T.c0) : _mm512_setzero_si512(), ch = _mm512_set1_epi8(u ? T.ch : 1), cl = _mm512_set1_epi8(u ? T.cl : 2), c2 = _mm512_set1_epi8(4), c3 = _mm512_set1_epi8(8), c4 = _mm512_set1_epi8(16), lut = _mm512_load_si512(T.t[L - 1]);
    F t[M]; for (int m = 0; m < M; m++) t[m] = _mm512_setzero_ps();
    for (int g = 0; g < ng; g++) {
        for (int i = 0; i <= L; i++) for (int z = 0; z < 256; z += 64) _mm_prefetch((const char *)p[i] + g * 256 + z + 768, _MM_HINT_T0);
        I a[M], b[M]; const int8_t *x[M]; for (int m = 0; m < M; m++) { a[m] = _mm512_set1_epi32(-128 * v[m]->sum[g]); b[m] = _mm512_setzero_si512(); x[m] = v[m]->q + g * 128; }
        for (int k = 0; k < 32; k += 2) { const size_t o = g * 256 + k * 8; const I w0 = unpack<L>(p, o, c0, ch, cl, c2, c3, c4, lut), w1 = unpack<L>(p, o + 8, c0, ch, cl, c2, c3, c4, lut);
            #pragma GCC unroll 8
            for (int m = 0; m < M; m++) { a[m] = _mm512_dpbusd_epi32(a[m], w0, _mm512_set1_epi32(*(const int32_t *)(x[m] + 4 * k))); b[m] = _mm512_dpbusd_epi32(b[m], w1, _mm512_set1_epi32(*(const int32_t *)(x[m] + 4 * k + 4))); } }
        const F s = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(sc + g * 16))); for (int m = 0; m < M; m++) t[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(a[m], b[m])), s, t[m]);
    }
    for (int m = 0; m < M; m++) _mm512_storeu_ps(y[m], _mm512_mul_ps(t[m], _mm512_set1_ps(v[m]->s[0] * T.unit[L - 1])));
}
#endif
#ifdef __aarch64__
template <int L> static void k_em(const Exp &e, const Lut &T, size_t v0, const uint16_t *sc, int ng, int M, const Vec8 *const *v, float *const *y) { many(M, [&](auto n) { k_e<L, n.value>(e, T, v0, sc, ng, v, y); }); }
#else
static inline int fit(int N) { return 4; }
template <int L> static void k_em(const Exp &e, const Lut &T, size_t v0, const uint16_t *sc, int ng, int M, const Vec8 *const *v, float *const *y) { switch (M) { case 1: k_e<L, 1>(e, T, v0, sc, ng, v, y); break; case 2: k_e<L, 2>(e, T, v0, sc, ng, v, y); break; case 3: k_e<L, 3>(e, T, v0, sc, ng, v, y); break; default: k_e<L, 4>(e, T, v0, sc, ng, v, y); } }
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
    TP.run([&](int t) {
        Ahead &h = TP.ah[t]; h.di = h.d.size(); const auto go = [&](int v, int st) { const int hi = P.lo[v + 1]; size_t q = 0; for (;;) { int i = PO[v].i.fetch_add(st, std::memory_order_relaxed); if (i >= hi) return; const int e = std::min(hi, i + st); for (; i < e; i++) { while (i >= P.at[q + 1]) q++; block(J[q], i - P.at[q]); } } };
        const int st = J[0].A ? 1 : J[0].down ? 4 : 1; go(t, st); if (nJ) { h.d.clear(); h.di = h.dat = 0; segs(*nJ, *nP, t, h.d); } if (step >= 0) h.at(step + 1, far);
        if (P.bytes > (TP.even ? 1e6 : 2e4)) for (int i = 1; i < T; i++) { const int v = (t + i) % T; if (PO[v].i.load(std::memory_order_relaxed) < P.lo[v + 1]) go(v, st); }
    });
}
static void work(const std::vector<Job> &J) { if (J.empty()) return; static Split P; split(J, P); exec(J, P); }
static inline Job jm(const Mat &A, int N, const Vec8 *const *v, float *const *y) { return {&A, nullptr, false, A.nb(), (float)(A.b == 8 ? (size_t)A.C * 16 : A.blk()) + 24.f * N * (A.C / A.S / 64), N, v, y}; }
static inline Job je(const Exp &e, bool down, int N, const Vec8 *const *v, float *const *y) { return {nullptr, &e, down, down ? 128 : 64, (down ? 1024.f : 4096.f) * (e.L + 1.25f) + (down ? 48.f : 190.f) * N, N, v, y}; }
static int TICK = 0;
template <class G> static void spread(int n, G &&g) { if (TP.even) { TP.run([&](int t) { for (int i = (long)n * t / TP.T; i < (long)n * (t + 1) / TP.T; i++) g(i, t); }); return; } std::atomic<int> nx{0}; TP.run([&](int t) { for (int i; (i = nx.fetch_add(1, std::memory_order_relaxed)) < n;) g(i, t); }); }      // g(task, thread)
template <class G> static void each(int n, G &&g) { if (n <= 0) return; if (n == 1) { g(0); return; } if (!TP.even) { spread(n, [&](int i, int) { g(i); }); return; } TP.run([&](int t) { for (int i = t; i < n; i += TP.T) { g(i); if (TP.ahead_on) for (int k = 0; k < TICK; k++) TP.ah[t].tick(); } }); }      // n small tasks
// ---------------------------------------------------------------- files
struct Store { std::map<std::string, Mat> m; std::map<std::string, std::pair<const uint8_t *, int>> v; size_t bytes = 0; struct Part { uint8_t *b; size_t n; }; std::vector<Part> parts;
    void load(const std::string &p) {
        FILE *f = fopen((p + ".bin").c_str(), "rb"); if (!f) { perror(p.c_str()); exit(1); } fseek(f, 0, SEEK_END); const size_t n = ftell(f); rewind(f); uint8_t *b = huge(n + 4096); if (fread(b, 1, n, f) != n) exit(1); fclose(f); bytes += n; parts.push_back({b, n}); f = fopen((p + ".idx").c_str(), "r"); char k[4], nm[64]; long R, C, bt, S, o1, o2, o3;
        while (fscanf(f, "%3s %63s %ld %ld %ld %ld %ld %ld %ld", k, nm, &R, &C, &bt, &S, &o1, &o2, &o3) == 9) { if (*k == 'V' || *k == 'H' || *k == 'I') { v[nm] = {b + o1, (int)R}; continue; } Mat &A = m[nm]; A.R = R; A.C = C; A.b = bt; A.S = S; A.c = b + o3; A.sc = (const float *)(b + o1);
            if (*k == 'G') A.z = (const float *)(b + o2); else { const float *lv = (const float *)(b + o2); const int nl = 1 << bt; float mx = 0; for (int i = 0; i < nl; i++) mx = std::max(mx, std::fabs(lv[i])); A.unit = mx / 127; for (int i = 0; i < 64; i++) A.lut[i] = 128 + (int)std::lround(lv[i % nl] / A.unit); } }
        fclose(f);
    }
    const Mat &M(const std::string &s) const { auto i = m.find(s); if (i == m.end()) { fprintf(stderr, "no matrix %s\n", s.c_str()); exit(1); } return i->second; }
    const float *V(const std::string &s) const { auto i = v.find(s); if (i == v.end()) { fprintf(stderr, "no vector %s\n", s.c_str()); exit(1); } return (const float *)i->second.first; }
};
