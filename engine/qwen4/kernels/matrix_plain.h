// The plain matrix loops for ARM with USDOT (i8mm), those that the paper measured (tag `paper`). --no-tuned-kernels compiles the program with them instead of matrix_arm.h and matrix_sme.h.
// Same files, same results. The core stays in the order of the file, 5 and more tokens are not calculated in halves, and the matrix unit is not used.
#pragma once
#define IN inline __attribute__((always_inline))
static void rotate(const float *x, const float *sg, float *y, int n) {      // y = Hadamard matrix times (x * sign), n a power of two; sign holds +-1/sqrt(n)
    const uint32_t s1[4] = {0, 0x80000000u, 0, 0x80000000u}, s2[4] = {0, 0, 0x80000000u, 0x80000000u}; const uint32x4_t m1 = vld1q_u32(s1), m2 = vld1q_u32(s2); const auto neg = [](float32x4_t a, uint32x4_t m) { return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(a), m)); };
    for (int k = 0; k < n; k += 16) { float32x4_t v[4]; for (int i = 0; i < 4; i++) { v[i] = vmulq_f32(vld1q_f32(x + k + 4 * i), vld1q_f32(sg + k + 4 * i)); v[i] = vaddq_f32(vrev64q_f32(v[i]), neg(v[i], m1)); v[i] = vaddq_f32(vextq_f32(v[i], v[i], 2), neg(v[i], m2)); }
        const float32x4_t a = vaddq_f32(v[0], v[1]), b = vsubq_f32(v[0], v[1]), c = vaddq_f32(v[2], v[3]), d = vsubq_f32(v[2], v[3]); vst1q_f32(y + k, vaddq_f32(a, c)); vst1q_f32(y + k + 4, vaddq_f32(b, d)); vst1q_f32(y + k + 8, vsubq_f32(a, c)); vst1q_f32(y + k + 12, vsubq_f32(b, d)); }
    int h = 16; for (; h * 4 <= n; h *= 4) for (int i = 0; i < n; i += 4 * h) for (int j = i; j < i + h; j += 4) {
        const float32x4_t a = vld1q_f32(y + j), b = vld1q_f32(y + j + h), c = vld1q_f32(y + j + 2 * h), d = vld1q_f32(y + j + 3 * h), p = vaddq_f32(a, b), q = vsubq_f32(a, b), r = vaddq_f32(c, d), s = vsubq_f32(c, d);
        vst1q_f32(y + j, vaddq_f32(p, r)); vst1q_f32(y + j + h, vaddq_f32(q, s)); vst1q_f32(y + j + 2 * h, vsubq_f32(p, r)); vst1q_f32(y + j + 3 * h, vsubq_f32(q, s)); }
    for (; h < n; h *= 2) for (int i = 0; i < n; i += 2 * h) for (int j = i; j < i + h; j += 4) { const float32x4_t a = vld1q_f32(y + j), b = vld1q_f32(y + j + h); vst1q_f32(y + j, vaddq_f32(a, b)); vst1q_f32(y + j + h, vsubq_f32(a, b)); }
}
static inline int fit(int N) { return N <= 6 ? N : N <= 8 ? 4 : 6; }                          // tokens per call: unpacking costs more than multiplying, so the weights are unpacked only once for up to 6 (more do not fit into the 32 registers)
template <class G> static IN void many(int M, G &&g) { switch (M) { case 1: g(std::integral_constant<int, 1>()); break; case 2: g(std::integral_constant<int, 2>()); break; case 3: g(std::integral_constant<int, 3>()); break; case 4: g(std::integral_constant<int, 4>()); break; case 5: g(std::integral_constant<int, 5>()); break; default: g(std::integral_constant<int, 6>()); } }
template <int M> struct Acc {                                                                    // running sums: 16 rows for each of M tokens
    int32x4_t a[M][4]; IN void start(int m, int32_t c) { for (int i = 0; i < 4; i++) a[m][i] = vdupq_n_s32(c); }
    template <int K> IN void add(const uint8x16_t *w, const int8x16_t *x) {
        #pragma clang loop unroll(full)
        for (int m = 0; m < M; m++) { a[m][0] = vusdotq_laneq_s32(a[m][0], w[0], x[m], K); a[m][1] = vusdotq_laneq_s32(a[m][1], w[1], x[m], K); a[m][2] = vusdotq_laneq_s32(a[m][2], w[2], x[m], K); a[m][3] = vusdotq_laneq_s32(a[m][3], w[3], x[m], K); } }
};
struct Spread { uint8_t lo[9][16], hi[9][16]; int8_t r[9][16], l[9][16]; Spread() { for (int b = 1; b <= 8; b++) for (int q = 0; q < 16; q++) { const int o = q * b; lo[b][q] = o / 8; hi[b][q] = o / 8 + 1; r[b][q] = -(o % 8); l[b][q] = 8 - o % 8; } } }; static const Spread SP;
template <int B, int M> static void k_q(const uint8_t *c, const uint8_t *lut, int nv, const int8_t *const *x, const int32_t *corr, int32_t (*o)[16]) {      // 16 rows, nv groups of 4 columns, M tokens; codes of B bits
    const uint8x16_t lo = vld1q_u8(SP.lo[B]), hi = vld1q_u8(SP.hi[B]), ms = vdupq_n_u8((1 << B) - 1); const int8x16_t sr = vld1q_s8(SP.r[B]), sl = vld1q_s8(SP.l[B]); const uint8x16x4_t T = vld1q_u8_x4(lut); const uint8x16x2_t T2 = {{T.val[0], T.val[1]}};
    const auto get = [&](const uint8_t *p, uint8x16_t *w) { for (int i = 0; i < 4; i++) { const uint8x16_t r = vld1q_u8(p + i * 2 * B), q = vandq_u8(vorrq_u8(vshlq_u8(vqtbl1q_u8(r, lo), sr), vshlq_u8(vqtbl1q_u8(r, hi), sl)), ms); w[i] = B <= 4 ? vqtbl1q_u8(T.val[0], q) : B == 5 ? vqtbl2q_u8(T2, q) : vqtbl4q_u8(T, q); } };
    Acc<M> A; for (int m = 0; m < M; m++) A.start(m, corr[m]); const int st = 8 * B;
    for (int v = 0; v < nv; v += 4, c += 4 * st) { for (int i = 0; i < 4 * st; i += 128) __builtin_prefetch(c + 1536 + i); int8x16_t X[M]; for (int m = 0; m < M; m++) X[m] = vld1q_s8(x[m] + 4 * v); uint8x16_t w[4]; get(c, w); A.template add<0>(w, X); get(c + st, w); A.template add<1>(w, X); get(c + 2 * st, w); A.template add<2>(w, X); get(c + 3 * st, w); A.template add<3>(w, X); }
    for (int m = 0; m < M; m++) for (int i = 0; i < 4; i++) vst1q_s32(o[m] + 4 * i, A.a[m][i]);
}
template <int M> static void k_g(const uint8_t *c, const float *sc, const float *z, int ng, const Vec8 *const *v, float *const *y) {                          // 8.3 bpw: scale and zero for every 128 weights
    float32x4_t t[M][4]; for (int m = 0; m < M; m++) for (int i = 0; i < 4; i++) t[m][i] = vdupq_n_f32(0);
    for (int g = 0; g < ng; g++, c += 2048) {
        Acc<M> A; for (int m = 0; m < M; m++) A.start(m, 0); for (int k = 0; k < 8; k++) { const uint8_t *p = c + k * 256; __builtin_prefetch(p + 1536); __builtin_prefetch(p + 1664); int8x16_t X[M]; for (int m = 0; m < M; m++) X[m] = vld1q_s8(v[m]->q + g * 128 + 16 * k); uint8x16x4_t w = vld1q_u8_x4(p); A.template add<0>(w.val, X); w = vld1q_u8_x4(p + 64); A.template add<1>(w.val, X); w = vld1q_u8_x4(p + 128); A.template add<2>(w.val, X); w = vld1q_u8_x4(p + 192); A.template add<3>(w.val, X); }
        for (int m = 0; m < M; m++) for (int i = 0; i < 4; i++) t[m][i] = vfmaq_f32(t[m][i], vmulq_n_f32(vld1q_f32(sc + g * 16 + 4 * i), v[m]->s[g]), vfmsq_n_f32(vcvtq_f32_s32(A.a[m][i]), vld1q_f32(z + g * 16 + 4 * i), (float)v[m]->sum[g]));
    }
    for (int m = 0; m < M; m++) for (int i = 0; i < 4; i++) vst1q_f32(y[m] + 4 * i, t[m][i]);
}
template <int B> static void k_qm(int M, const uint8_t *c, const uint8_t *lut, int nv, const int8_t *const *x, const int32_t *corr, int32_t (*o)[16]) { many(M, [&](auto n) { k_q<B, n.value>(c, lut, nv, x, corr, o); }); }
static void mat_block(const Mat &A, int i, int N, const Vec8 *const *v, float *const *y) {       // one block of A for N tokens
    const int s = i / (A.R / 16), r = i % (A.R / 16);
    if (A.b == 8) { const uint8_t *c = A.c + (size_t)r * A.C * 16; const float *sc = A.sc + (size_t)r * A.C / 8, *z = A.z + (size_t)r * A.C / 8; const int ng = A.C / 128; for (int m = 0, st = fit(N); m < N; m += st) { float *yy[6]; const int M = std::min(st, N - m); for (int q = 0; q < M; q++) yy[q] = y[m + q] + r * 16; many(M, [&](auto n) { k_g<n.value>(c, sc, z, ng, v + m, yy); }); } return; }
    const int cs = A.C / A.S, nv = cs / 4, g0 = s * cs / 128, ng = std::max(1, cs / 128); const uint8_t *c = A.c + (size_t)i * A.blk();
    for (int m = 0, st = fit(N); m < N; m += st) {
        const int M = std::min(st, N - m); const int8_t *x[6]; int32_t cr[6], o[6][16]; for (int q = 0; q < M; q++) { x[q] = v[m + q]->q + s * cs; int32_t t = 0; for (int g = 0; g < ng; g++) t += v[m + q]->sum[g0 + g]; cr[q] = -128 * t; }
        switch (A.b) { case 2: k_qm<2>(M, c, A.lut, nv, x, cr, o); break; case 3: k_qm<3>(M, c, A.lut, nv, x, cr, o); break; case 4: k_qm<4>(M, c, A.lut, nv, x, cr, o); break; case 5: k_qm<5>(M, c, A.lut, nv, x, cr, o); break; default: k_qm<6>(M, c, A.lut, nv, x, cr, o); }
        for (int q = 0; q < M; q++) for (int j = 0; j < 16; j += 4) vst1q_f32(y[m + q] + s * A.R + r * 16 + j, vmulq_f32(vmulq_n_f32(vld1q_f32(A.sc + r * 16 + j), A.unit * v[m + q]->s[0]), vcvtq_f32_s32(vld1q_s32(o[q] + j))));
    }
}
struct Bits { uint8_t ix[8][16], bit[16]; Bits() { for (int j = 0; j < 8; j++) for (int q = 0; q < 16; q++) ix[j][q] = 2 * j + q / 8; for (int q = 0; q < 16; q++) bit[q] = 1 << q % 8; } }; static const Bits BT;
template <int L, int M> static void k_e(const Exp &e, const Lut &T, size_t v0, const uint16_t *sc, int ng, const Vec8 *const *v, float *const *y) {                // 16 rows, ng groups of 128 columns, M tokens; L + 1 bit planes
    const uint8_t *p[5]; for (int i = 0; i <= L; i++) p[i] = e.p[i][v0 / 6144] + v0 % 6144 * 8; const uint8x16x2_t lut = vld1q_u8_x2(T.t[L - 1]); const uint8x16_t bit = vld1q_u8(BT.bit), ms = vdupq_n_u8((2 << L) - 1);
    float32x4_t t[M][4]; for (int m = 0; m < M; m++) for (int i = 0; i < 4; i++) t[m][i] = vdupq_n_f32(0);
    const auto get = [&](const uint8x16_t *P, int j, uint8x16_t *w) { for (int i = 0; i < 4; i++) { const uint8x16_t ix = vld1q_u8(BT.ix[j + i]); uint8x16_t q = vtstq_u8(vqtbl1q_u8(P[L], ix), bit); for (int k = L - 1; k >= 0; k--) q = vsliq_n_u8(vtstq_u8(vqtbl1q_u8(P[k], ix), bit), q, 1); q = vandq_u8(q, ms); w[i] = L <= 3 ? vqtbl1q_u8(lut.val[0], q) : vqtbl2q_u8(lut, q); } };
    for (int g = 0; g < ng; g++) {
        for (int i = 0; i <= L; i++) { __builtin_prefetch(p[i] + g * 256 + 768); __builtin_prefetch(p[i] + g * 256 + 896); }
        Acc<M> A; for (int m = 0; m < M; m++) A.start(m, -128 * v[m]->sum[g]);
        for (int k = 0; k < 8; k++) { const size_t o = g * 256 + k * 32; int8x16_t X[M]; for (int m = 0; m < M; m++) X[m] = vld1q_s8(v[m]->q + g * 128 + 16 * k); uint8x16_t P[5], w[4];
            for (int i = 0; i <= L; i++) P[i] = vld1q_u8(p[i] + o); get(P, 0, w); A.template add<0>(w, X); get(P, 4, w); A.template add<1>(w, X);
            for (int i = 0; i <= L; i++) P[i] = vld1q_u8(p[i] + o + 16); get(P, 0, w); A.template add<2>(w, X); get(P, 4, w); A.template add<3>(w, X); }
        for (int j = 0; j < 2; j++) { const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(sc + g * 16 + 8 * j)); const float32x4_t a = vcvt_f32_f16(vget_low_f16(h)), b = vcvt_high_f32_f16(h); for (int m = 0; m < M; m++) { t[m][2 * j] = vfmaq_f32(t[m][2 * j], vcvtq_f32_s32(A.a[m][2 * j]), a); t[m][2 * j + 1] = vfmaq_f32(t[m][2 * j + 1], vcvtq_f32_s32(A.a[m][2 * j + 1]), b); } }
    }
    for (int m = 0; m < M; m++) for (int i = 0; i < 4; i++) vst1q_f32(y[m] + 4 * i, vmulq_n_f32(t[m][i], v[m]->s[0] * T.unit[L - 1]));
}
template <int L> static void k_em(const Exp &e, const Lut &T, size_t v0, const uint16_t *sc, int ng, int M, const Vec8 *const *v, float *const *y) { many(M, [&](auto n) { k_e<L, n.value>(e, T, v0, sc, ng, v, y); }); }
static void repack(uint8_t *, size_t, int) {}                                                     // the core stays as it is in the file
// ---------------------------------------------------------------- the same for prompts: weights are unpacked once and then used for many tokens
static constexpr int PK = 4;                                                                     // tokens per loop of the matrices
static inline void spack(const int8_t *const *q, int n, int C, int32_t *o) { for (int m = 0; m < n; m++) memcpy(o + (size_t)m * (C / 4), q[m], C); }
static inline const int32_t *sat(const int32_t *p, int v) { return p + v; }
template <int M> static void dense_(const uint8_t *w, int nv, const int32_t *x, int C4, int32_t (*o)[16]) {
    Acc<M> A; for (int m = 0; m < M; m++) for (int i = 0; i < 4; i++) A.a[m][i] = vld1q_s32(o[m] + 4 * i); for (int v = 0; v < nv; v += 4, w += 256) { int8x16_t X[M]; for (int m = 0; m < M; m++) X[m] = vld1q_s8((const int8_t *)(x + (size_t)m * C4 + v)); uint8x16x4_t t = vld1q_u8_x4(w); A.template add<0>(t.val, X); t = vld1q_u8_x4(w + 64); A.template add<1>(t.val, X); t = vld1q_u8_x4(w + 128); A.template add<2>(t.val, X); t = vld1q_u8_x4(w + 192); A.template add<3>(t.val, X); }
    for (int m = 0; m < M; m++) for (int i = 0; i < 4; i++) vst1q_s32(o[m] + 4 * i, A.a[m][i]); }
static void dense(int M, const uint8_t *w, int nv, const int32_t *x, int C4, int32_t (*o)[16]) { switch (M) { case 1: dense_<1>(w, nv, x, C4, o); break; case 2: dense_<2>(w, nv, x, C4, o); break; case 3: dense_<3>(w, nv, x, C4, o); break; default: dense_<4>(w, nv, x, C4, o); } }
template <int B> static void unq(const uint8_t *c, const uint8_t *lut, int nv, uint8_t *o) {
    const uint8x16_t lo = vld1q_u8(SP.lo[B]), hi = vld1q_u8(SP.hi[B]), ms = vdupq_n_u8((1 << B) - 1); const int8x16_t sr = vld1q_s8(SP.r[B]), sl = vld1q_s8(SP.l[B]); const uint8x16x4_t T = vld1q_u8_x4(lut); const uint8x16x2_t T2 = {{T.val[0], T.val[1]}};
    for (int i = 0; i < nv * 4; i++) { const uint8x16_t r = vld1q_u8(c + i * 2 * B), q = vandq_u8(vorrq_u8(vshlq_u8(vqtbl1q_u8(r, lo), sr), vshlq_u8(vqtbl1q_u8(r, hi), sl)), ms); vst1q_u8(o + 16 * i, B <= 4 ? vqtbl1q_u8(T.val[0], q) : B == 5 ? vqtbl2q_u8(T2, q) : vqtbl4q_u8(T, q)); } }
static void unpack_q(const Mat &A, const uint8_t *c, int nv, uint8_t *o) { switch (A.b) { case 2: unq<2>(c, A.lut, nv, o); break; case 3: unq<3>(c, A.lut, nv, o); break; case 4: unq<4>(c, A.lut, nv, o); break; case 5: unq<5>(c, A.lut, nv, o); break; default: unq<6>(c, A.lut, nv, o); } }
template <int L> static void une(const uint8_t *const *p, const Lut &T, int nv, uint8_t *o) {
    const uint8x16x2_t lut = vld1q_u8_x2(T.t[L - 1]); const uint8x16_t bit = vld1q_u8(BT.bit), ms = vdupq_n_u8((2 << L) - 1); uint8x16_t ix[8]; for (int j = 0; j < 8; j++) ix[j] = vld1q_u8(BT.ix[j]);
    for (int v = 0; v < nv; v += 2) { uint8x16_t P[5]; for (int i = 0; i <= L; i++) P[i] = vld1q_u8(p[i] + v * 8); for (int j = 0; j < 8; j++) { uint8x16_t q = vtstq_u8(vqtbl1q_u8(P[L], ix[j]), bit); for (int k = L - 1; k >= 0; k--) q = vsliq_n_u8(vtstq_u8(vqtbl1q_u8(P[k], ix[j]), bit), q, 1); q = vandq_u8(q, ms); vst1q_u8(o + v * 64 + j * 16, L <= 3 ? vqtbl1q_u8(lut.val[0], q) : vqtbl2q_u8(lut, q)); } } }
