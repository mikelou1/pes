// The loops that multiply matrices, for ARM with USDOT (i8mm). Same files and same results as the loops in matrix_x86.h, but the weights are taken apart in another way.
// 64 weights = 16 rows x 4 columns lie in one 512-bit register, here in four registers of 4 rows each. USDOT takes the 4 inputs of a column group from one lane of x.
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
// The core in RAM. In the file, codes of B bits lie one behind the other; taking them apart needs two lookups and two shifts. So repack() changes the order once, when the program starts (same size). 128 weights = 2 column groups u of 64:
//   B = 4, 5, 6: weight 64 u + 32 h + j in the low half of byte 32 u + 16 h + j, weight 64 u + 32 h + 16 + j in the high half (j < 16); then the bits above the fourth:
//   B = 5: bit k of byte 64 + j belongs to weight 16 k + j;   B = 6: bits 2 f, 2 f + 1 of byte 64 + 16 u + j belong to weight 64 u + 16 f + j
//   B = 2, 3: bits 2 f, 2 f + 1 of byte 16 u + j belong to weight 64 u + 16 f + j;   B = 3: bit k of byte 32 + j is the third bit of weight 16 k + j
template <int N> static IN uint8x16_t mv(uint8x16_t x) { if constexpr (N > 0) return vshlq_n_u8(x, N); else if constexpr (N < 0) return vshrq_n_u8(x, -N); else return x; }
template <int B, int f0 = 0, int NF = 4> static IN void codes(const uint8_t *c, const uint8x16x4_t &T, uint8x16_t (*w)[4]) {                                                    // -> w[column group][4 rows each], 4 columns, already looked up in the table of levels
    const uint8x16_t mf = vdupq_n_u8(15); const uint8x16x2_t T2 = {{T.val[0], T.val[1]}};
    const auto one = [&](auto U, auto F) { constexpr int u = decltype(U)::value, f = decltype(F)::value, k = 4 * u + f; uint8x16_t q;
        if constexpr (B <= 3) { q = mv<-2 * f>(vld1q_u8(c + 16 * u)); if constexpr (f < 2) q = vandq_u8(q, mf); if constexpr (B == 3) q = vbslq_u8(vdupq_n_u8(4), mv<2 - k>(vld1q_u8(c + 32)), q); w[u][f] = vqtbl1q_u8(T.val[0], q); }      // the table repeats itself, bits that do not belong here do no harm
        else { const uint8x16_t z = vld1q_u8(c + 32 * u + 16 * (f / 2)); if constexpr (f % 2) q = vshrq_n_u8(z, 4); else q = vandq_u8(z, mf);
            if constexpr (B == 4) w[u][f] = vqtbl1q_u8(T.val[0], q); else if constexpr (B == 5) w[u][f] = vqtbl2q_u8(T2, vbslq_u8(vdupq_n_u8(16), mv<4 - k>(vld1q_u8(c + 64)), q)); else w[u][f] = vqtbl4q_u8(T, vbslq_u8(vdupq_n_u8(48), mv<4 - 2 * f>(vld1q_u8(c + 64 + 16 * u)), q)); } };
    const auto two = [&](auto U) { one(U, std::integral_constant<int, f0>()); one(U, std::integral_constant<int, f0 + 1>()); if constexpr (NF == 4) { one(U, std::integral_constant<int, 2>()); one(U, std::integral_constant<int, 3>()); } }; two(std::integral_constant<int, 0>()); two(std::integral_constant<int, 1>());
}
static void repack(uint8_t *c, size_t n, int B) {                                                // n groups of 128 weights, in place
    uint8_t q[128], o[96]; for (size_t g = 0; g < n; g++, c += 16 * B) { for (int i = 0; i < 128; i += 8) { uint64_t x = 0; memcpy(&x, c + i / 8 * B, B); for (int k = 0; k < 8; k++) q[i + k] = x >> (k * B) & ((1 << B) - 1); } memset(o, 0, sizeof o);
        for (int i = 0; i < 128; i++) { const int u = i / 64, f = i % 64 / 16, j = i % 16, v = q[i]; if (B <= 3) { o[16 * u + j] |= (v & 3) << 2 * f; if (B == 3) o[32 + j] |= (v >> 2) << (4 * u + f); } else { o[32 * u + 16 * (f / 2) + j] |= (v & 15) << 4 * (f % 2); if (B == 5) o[64 + j] |= (v >> 4) << (4 * u + f); if (B == 6) o[64 + 16 * u + j] |= (v >> 4) << 2 * f; } } memcpy(c, o, 16 * B); }
}
template <int B, int M> static void k_q(const uint8_t *c, const uint8_t *lut, int nv, const int8_t *const *x, const int32_t *corr, int32_t (*o)[16]) {      // 16 rows, nv groups of 4 columns, M tokens; codes of B bits
    const uint8x16x4_t T = vld1q_u8_x4(lut); Acc<M> A; for (int m = 0; m < M; m++) A.start(m, corr[m]); const int st = 16 * B;
    for (int v = 0; v < nv; v += 4, c += 2 * st) { for (int i = 0; i < 2 * st; i += 128) __builtin_prefetch(c + 1536 + i); int8x16_t X[M]; for (int m = 0; m < M; m++) X[m] = vld1q_s8(x[m] + 4 * v); uint8x16_t w[2][4]; codes<B>(c, T, w); A.template add<0>(w[0], X); A.template add<1>(w[1], X); codes<B>(c + st, T, w); A.template add<2>(w[0], X); A.template add<3>(w[1], X); }
    for (int m = 0; m < M; m++) for (int i = 0; i < 4; i++) vst1q_s32(o[m] + 4 * i, A.a[m][i]);
}
// 5 to 8 tokens: the sums of 16 rows do not fit into the 32 registers, so 8 rows at a time, first half h = 0, then h = 1. 1,024 columns at a time, so that the second half finds everything in the first cache
template <int B, int M, int h> static void k_h(const uint8_t *c, const uint8x16x4_t &T, int nv, const int8_t *const *x, int32_t (*o)[16]) {
    int32x4_t a[M][2]; for (int m = 0; m < M; m++) for (int i = 0; i < 2; i++) a[m][i] = vld1q_s32(o[m] + 8 * h + 4 * i); constexpr int st = 16 * B;
    for (int v = 0; v < nv; v += 4, c += 2 * st) { if constexpr (h == 0) for (int i = 0; i < 2 * st; i += 128) __builtin_prefetch(c + 1536 + i); int8x16_t X[M]; uint8x16_t w[2][4]; for (int m = 0; m < M; m++) X[m] = vld1q_s8(x[m] + 4 * v);
        const auto add = [&](auto K) { constexpr int k = decltype(K)::value; const uint8x16_t *q = w[k % 2] + 2 * h;
            #pragma clang loop unroll(full)
            for (int m = 0; m < M; m++) { a[m][0] = vusdotq_laneq_s32(a[m][0], q[0], X[m], k); a[m][1] = vusdotq_laneq_s32(a[m][1], q[1], X[m], k); } };
        codes<B, 2 * h, 2>(c, T, w); add(std::integral_constant<int, 0>()); add(std::integral_constant<int, 1>()); codes<B, 2 * h, 2>(c + st, T, w); add(std::integral_constant<int, 2>()); add(std::integral_constant<int, 3>()); }
    for (int m = 0; m < M; m++) for (int i = 0; i < 2; i++) vst1q_s32(o[m] + 8 * h + 4 * i, a[m][i]);
}
template <int B, int M> static void k_2(const uint8_t *c, const uint8_t *lut, int nv, const int8_t *const *x, const int32_t *corr, int32_t (*o)[16]) {
    const uint8x16x4_t T = vld1q_u8_x4(lut); for (int m = 0; m < M; m++) for (int i = 0; i < 16; i++) o[m][i] = corr[m];
    for (int v = 0; v < nv; v += 256) { const int n = std::min(256, nv - v); const int8_t *q[M]; for (int m = 0; m < M; m++) q[m] = x[m] + 4 * v; const uint8_t *w = c + (size_t)v * 8 * B; k_h<B, M, 0>(w, T, n, q, o); k_h<B, M, 1>(w, T, n, q, o); }
}
template <int M> static void k_g(const uint8_t *c, const float *sc, const float *z, int ng, const Vec8 *const *v, float *const *y) {                          // 8.3 bpw: scale and zero for every 128 weights
    float32x4_t t[M][4]; for (int m = 0; m < M; m++) for (int i = 0; i < 4; i++) t[m][i] = vdupq_n_f32(0);
    for (int g = 0; g < ng; g++, c += 2048) {
        Acc<M> A; for (int m = 0; m < M; m++) A.start(m, 0); for (int k = 0; k < 8; k++) { const uint8_t *p = c + k * 256; __builtin_prefetch(p + 1536); __builtin_prefetch(p + 1664); int8x16_t X[M]; for (int m = 0; m < M; m++) X[m] = vld1q_s8(v[m]->q + g * 128 + 16 * k); uint8x16x4_t w = vld1q_u8_x4(p); A.template add<0>(w.val, X); w = vld1q_u8_x4(p + 64); A.template add<1>(w.val, X); w = vld1q_u8_x4(p + 128); A.template add<2>(w.val, X); w = vld1q_u8_x4(p + 192); A.template add<3>(w.val, X); }
        for (int m = 0; m < M; m++) for (int i = 0; i < 4; i++) t[m][i] = vfmaq_f32(t[m][i], vmulq_n_f32(vld1q_f32(sc + g * 16 + 4 * i), v[m]->s[g]), vfmsq_n_f32(vcvtq_f32_s32(A.a[m][i]), vld1q_f32(z + g * 16 + 4 * i), (float)v[m]->sum[g]));
    }
    for (int m = 0; m < M; m++) for (int i = 0; i < 4; i++) vst1q_f32(y[m] + 4 * i, t[m][i]);
}
static constexpr int PM = 8;                                                                     // tokens per call: the weights are unpacked only once for up to 8
template <int B> static void k_qm(int M, const uint8_t *c, const uint8_t *lut, int nv, const int8_t *const *x, const int32_t *corr, int32_t (*o)[16]) { switch (M) { case 1: k_q<B, 1>(c, lut, nv, x, corr, o); break; case 2: k_q<B, 2>(c, lut, nv, x, corr, o); break; case 3: k_q<B, 3>(c, lut, nv, x, corr, o); break; case 4: k_q<B, 4>(c, lut, nv, x, corr, o); break; case 5: k_2<B, 5>(c, lut, nv, x, corr, o); break; case 6: k_2<B, 6>(c, lut, nv, x, corr, o); break; case 7: k_2<B, 7>(c, lut, nv, x, corr, o); break; default: k_2<B, 8>(c, lut, nv, x, corr, o); } }
static void mat_block(const Mat &A, int i, int N, const Vec8 *const *v, float *const *y) {       // one block of A for N tokens
    const int s = i / (A.R / 16), r = i % (A.R / 16);
    if (A.b == 8) { const uint8_t *c = A.c + (size_t)r * A.C * 16; const float *sc = A.sc + (size_t)r * A.C / 8, *z = A.z + (size_t)r * A.C / 8; const int ng = A.C / 128; for (int m = 0, st = fit(N); m < N; m += st) { float *yy[6]; const int M = std::min(st, N - m); for (int q = 0; q < M; q++) yy[q] = y[m + q] + r * 16; many(M, [&](auto n) { k_g<n.value>(c, sc, z, ng, v + m, yy); }); } return; }
    const int cs = A.C / A.S, nv = cs / 4, g0 = s * cs / 128, ng = std::max(1, cs / 128); const uint8_t *c = A.c + (size_t)i * A.blk();
    for (int m = 0, st = N <= PM ? N : N <= 2 * PM ? (N + 1) / 2 : PM; m < N; m += st) {
        const int M = std::min(st, N - m); const int8_t *x[PM]; int32_t cr[PM], o[PM][16]; for (int q = 0; q < M; q++) { x[q] = v[m + q]->q + s * cs; int32_t t = 0; for (int g = 0; g < ng; g++) t += v[m + q]->sum[g0 + g]; cr[q] = -128 * t; }
        switch (A.b) { case 2: k_qm<2>(M, c, A.lut, nv, x, cr, o); break; case 3: k_qm<3>(M, c, A.lut, nv, x, cr, o); break; case 4: k_qm<4>(M, c, A.lut, nv, x, cr, o); break; case 5: k_qm<5>(M, c, A.lut, nv, x, cr, o); break; default: k_qm<6>(M, c, A.lut, nv, x, cr, o); }
        for (int q = 0; q < M; q++) for (int j = 0; j < 16; j += 4) vst1q_f32(y[m + q] + s * A.R + r * 16 + j, vmulq_f32(vmulq_n_f32(vld1q_f32(A.sc + r * 16 + j), A.unit * v[m + q]->s[0]), vcvtq_f32_s32(vld1q_s32(o[q] + j))));
    }
}
static const uint8_t FOUR[4][16] = {{0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3}, {4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7}, {8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11}, {12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15}};
// Experts lie in bit planes. 128 weights = 16 bytes of every plane; bit k of byte j belongs to row 2 (j % 8) + k / 4 and column k % 4 of column group j / 8.
// The planes are merged step by step (1 bit -> 2 -> 4 bits per weight), so that every step works on 128 weights at once; testing single bits would take about three times as many instructions.
template <int L> static IN void planes(const uint8x16_t *P, const uint8x16x2_t &lut, uint8x16_t (*w)[4]) {      // -> w[column group][rows 0 2 4 6 | 1 3 5 7 | 8 10 12 14 | 9 11 13 15], 4 columns each
    const uint8x16_t m5 = vdupq_n_u8(0x55), m3 = vdupq_n_u8(0x33), mf = vdupq_n_u8(15);
    const uint8x16_t e = vbslq_u8(m5, P[0], vshlq_n_u8(P[1], 1)), o = vbslq_u8(m5, vshrq_n_u8(P[0], 1), P[1]); uint8x16_t n0, n1, n2, n3;      // two bits of the even and of the odd columns
    if constexpr (L == 1) { n0 = e; n2 = vshrq_n_u8(e, 2); n1 = o; n3 = vshrq_n_u8(o, 2); }                    // the table repeats itself, so bits that do not belong here do no harm
    else {
        uint8x16_t e2, o2; if constexpr (L == 2) { e2 = P[2]; o2 = vshrq_n_u8(P[2], 1); } else { e2 = vbslq_u8(m5, P[2], vshlq_n_u8(P[3], 1)); o2 = vbslq_u8(m5, vshrq_n_u8(P[2], 1), P[3]); }
        n0 = vbslq_u8(m3, e, vshlq_n_u8(e2, 2)); n2 = vbslq_u8(m3, vshrq_n_u8(e, 2), e2); n1 = vbslq_u8(m3, o, vshlq_n_u8(o2, 2)); n3 = vbslq_u8(m3, vshrq_n_u8(o, 2), o2);
    }
    const uint16x8_t a = vreinterpretq_u16_u8(vzip1q_u8(n0, n1)), b = vreinterpretq_u16_u8(vzip1q_u8(n2, n3)), c = vreinterpretq_u16_u8(vzip2q_u8(n0, n1)), d = vreinterpretq_u16_u8(vzip2q_u8(n2, n3));
    const uint8x16_t z[4] = {vreinterpretq_u8_u16(vzip1q_u16(a, b)), vreinterpretq_u8_u16(vzip2q_u16(a, b)), vreinterpretq_u8_u16(vzip1q_u16(c, d)), vreinterpretq_u8_u16(vzip2q_u16(c, d))};      // low half of a byte: even row, high half: odd row
    if constexpr (L <= 3) for (int i = 0; i < 4; i++) { w[i / 2][i % 2 * 2] = vqtbl1q_u8(lut.val[0], vandq_u8(z[i], mf)); w[i / 2][i % 2 * 2 + 1] = vqtbl1q_u8(lut.val[0], vshrq_n_u8(z[i], 4)); }
    else { const int8x16_t s0 = vreinterpretq_s8_u32(vdupq_n_u32(0x01020304)), s1 = vreinterpretq_s8_u32(vdupq_n_u32(0xfdfeff00)); const uint8x16_t m1 = vdupq_n_u8(16);
        for (int i = 0; i < 4; i++) { const uint8x16_t t = vqtbl1q_u8(P[4], vld1q_u8(FOUR[i])); w[i / 2][i % 2 * 2] = vqtbl2q_u8(lut, vbslq_u8(m1, vshlq_u8(t, s0), vandq_u8(z[i], mf))); w[i / 2][i % 2 * 2 + 1] = vqtbl2q_u8(lut, vbslq_u8(m1, vshlq_u8(t, s1), vshrq_n_u8(z[i], 4))); } }
}
template <int L, int M> static void k_e(const Exp &e, const Lut &T, size_t v0, const uint16_t *sc, int ng, const Vec8 *const *v, float *const *y) {                // 16 rows, ng groups of 128 columns, M tokens; L + 1 bit planes
    const uint8_t *p[5]; for (int i = 0; i <= L; i++) p[i] = e.p[i][v0 / 6144] + v0 % 6144 * 8; const uint8x16x2_t lut = vld1q_u8_x2(T.t[L - 1]);
    float32x4_t t[M][4]; for (int m = 0; m < M; m++) for (int i = 0; i < 4; i++) t[m][i] = vdupq_n_f32(0);
    for (int g = 0; g < ng; g++) {
        for (int i = 0; i <= L; i++) { __builtin_prefetch(p[i] + g * 256 + 768); __builtin_prefetch(p[i] + g * 256 + 896); }
        Acc<M> A; for (int m = 0; m < M; m++) A.start(m, -128 * v[m]->sum[g]);
        #pragma clang loop unroll(full)
        for (int k = 0; k < 8; k++) { const size_t o = g * 256 + k * 32; int8x16_t X[M]; for (int m = 0; m < M; m++) X[m] = vld1q_s8(v[m]->q + g * 128 + 16 * k); uint8x16_t P[5], w[2][4];
            for (int i = 0; i <= L; i++) P[i] = vld1q_u8(p[i] + o); planes<L>(P, lut, w); A.template add<0>(w[0], X); A.template add<1>(w[1], X);
            for (int i = 0; i <= L; i++) P[i] = vld1q_u8(p[i] + o + 16); planes<L>(P, lut, w); A.template add<2>(w[0], X); A.template add<3>(w[1], X); }
        for (int j = 0; j < 2; j++) { const uint16x4x2_t h = vld2_u16(sc + g * 16 + 8 * j); const float16x8_t f = vreinterpretq_f16_u16(vcombine_u16(h.val[0], h.val[1])); const float32x4_t a = vcvt_f32_f16(vget_low_f16(f)), b = vcvt_high_f32_f16(f); for (int m = 0; m < M; m++) { t[m][2 * j] = vfmaq_f32(t[m][2 * j], vcvtq_f32_s32(A.a[m][2 * j]), a); t[m][2 * j + 1] = vfmaq_f32(t[m][2 * j + 1], vcvtq_f32_s32(A.a[m][2 * j + 1]), b); } }
    }
    for (int m = 0; m < M; m++) for (int i = 0; i < 2; i++) { const float q = v[m]->s[0] * T.unit[L - 1]; vst1q_f32(y[m] + 8 * i, vmulq_n_f32(vzip1q_f32(t[m][2 * i], t[m][2 * i + 1]), q)); vst1q_f32(y[m] + 8 * i + 4, vmulq_n_f32(vzip2q_f32(t[m][2 * i], t[m][2 * i + 1]), q)); }
}
template <int L> static void k_em(const Exp &e, const Lut &T, size_t v0, const uint16_t *sc, int ng, int M, const Vec8 *const *v, float *const *y) { many(M, [&](auto n) { k_e<L, n.value>(e, T, v0, sc, ng, v, y); }); }
// ---------------------------------------------------------------- the same for prompts: weights are unpacked once and then used for many tokens
static constexpr int PK = 4;                                                                     // tokens per loop of the matrices
static inline void spack(const int8_t *const *q, int n, int C, int32_t *o) { for (int m = 0; m < n; m++) memcpy(o + (size_t)m * (C / 4), q[m], C); }
static inline const int32_t *sat(const int32_t *p, int v) { return p + v; }
template <int M> static void dense_(const uint8_t *w, int nv, const int32_t *x, int C4, int32_t (*o)[16]) {
    Acc<M> A; for (int m = 0; m < M; m++) for (int i = 0; i < 4; i++) A.a[m][i] = vld1q_s32(o[m] + 4 * i); for (int v = 0; v < nv; v += 4, w += 256) { int8x16_t X[M]; for (int m = 0; m < M; m++) X[m] = vld1q_s8((const int8_t *)(x + (size_t)m * C4 + v)); uint8x16x4_t t = vld1q_u8_x4(w); A.template add<0>(t.val, X); t = vld1q_u8_x4(w + 64); A.template add<1>(t.val, X); t = vld1q_u8_x4(w + 128); A.template add<2>(t.val, X); t = vld1q_u8_x4(w + 192); A.template add<3>(t.val, X); }
    for (int m = 0; m < M; m++) for (int i = 0; i < 4; i++) vst1q_s32(o[m] + 4 * i, A.a[m][i]); }
static void dense(int M, const uint8_t *w, int nv, const int32_t *x, int C4, int32_t (*o)[16]) { switch (M) { case 1: dense_<1>(w, nv, x, C4, o); break; case 2: dense_<2>(w, nv, x, C4, o); break; case 3: dense_<3>(w, nv, x, C4, o); break; default: dense_<4>(w, nv, x, C4, o); } }
template <int B> static void unq(const uint8_t *c, const uint8_t *lut, int nv, uint8_t *o) { const uint8x16x4_t T = vld1q_u8_x4(lut); for (int v = 0; v < nv; v += 2, c += 16 * B, o += 128) { uint8x16_t w[2][4]; codes<B>(c, T, w); for (int i = 0; i < 8; i++) vst1q_u8(o + 16 * i, w[i / 4][i % 4]); } }
static void unpack_q(const Mat &A, const uint8_t *c, int nv, uint8_t *o) { switch (A.b) { case 2: unq<2>(c, A.lut, nv, o); break; case 3: unq<3>(c, A.lut, nv, o); break; case 4: unq<4>(c, A.lut, nv, o); break; case 5: unq<5>(c, A.lut, nv, o); break; default: unq<6>(c, A.lut, nv, o); } }
template <int L> static void une(const uint8_t *const *p, const Lut &T, int nv, uint8_t *o) {
    const uint8x16x2_t lut = vld1q_u8_x2(T.t[L - 1]); const auto put = [](uint8_t *o, uint8x16_t a, uint8x16_t b) { const uint32x4_t x = vreinterpretq_u32_u8(a), y = vreinterpretq_u32_u8(b); vst1q_u8(o, vreinterpretq_u8_u32(vzip1q_u32(x, y))); vst1q_u8(o + 16, vreinterpretq_u8_u32(vzip2q_u32(x, y))); };
    for (int v = 0; v < nv; v += 2, o += 128) { uint8x16_t P[5], w[2][4]; for (int i = 0; i <= L; i++) P[i] = vld1q_u8(p[i] + v * 8); planes<L>(P, lut, w); for (int i = 0; i < 4; i++) put(o + 32 * i, w[i / 2][i % 2 * 2], w[i / 2][i % 2 * 2 + 1]); } }
