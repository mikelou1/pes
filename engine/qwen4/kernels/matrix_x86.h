// The loops that multiply matrices, for processors with AVX-512 (VNNI and VBMI). Weights are unpacked inside the registers, never in memory.
#pragma once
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
static inline int fit(int N) { return 4; }
template <int L> static void k_em(const Exp &e, const Lut &T, size_t v0, const uint16_t *sc, int ng, int M, const Vec8 *const *v, float *const *y) { switch (M) { case 1: k_e<L, 1>(e, T, v0, sc, ng, v, y); break; case 2: k_e<L, 2>(e, T, v0, sc, ng, v, y); break; case 3: k_e<L, 3>(e, T, v0, sc, ng, v, y); break; default: k_e<L, 4>(e, T, v0, sc, ng, v, y); } }
// ---------------------------------------------------------------- the same for prompts: weights are unpacked once and then used for many tokens
static constexpr int PK = 12;
static inline void spack(const int8_t *const *q, int n, int C, int32_t *o) { for (int m = 0; m < n; m++) { const int32_t *s = (const int32_t *)q[m]; for (int v = 0; v < C / 4; v++) o[(size_t)v * PK + m] = s[v]; } }
static inline const int32_t *sat(const int32_t *p, int v) { return p + (size_t)v * PK; }
template <int M> static void dense_(const uint8_t *w, int nv, const int32_t *x, int32_t (*o)[16]) {
    I a[M]; for (int m = 0; m < M; m++) a[m] = _mm512_loadu_si512(o[m]);
    for (int v = 0; v < nv; v++, x += PK) { const I ww = _mm512_loadu_si512(w + (size_t)v * 64);
        #pragma GCC unroll 12
        for (int m = 0; m < M; m++) a[m] = _mm512_dpbusd_epi32(a[m], ww, _mm512_set1_epi32(x[m])); }
    for (int m = 0; m < M; m++) _mm512_storeu_si512(o[m], a[m]); }
static void dense(int M, const uint8_t *w, int nv, const int32_t *x, int, int32_t (*o)[16]) { switch (M) {
    #define Q(m) case m: dense_<m>(w, nv, x, o); break;
    Q(1) Q(2) Q(3) Q(4) Q(5) Q(6) Q(7) Q(8) Q(9) Q(10) Q(11) default: dense_<12>(w, nv, x, o);
    #undef Q
    } }
static void unpack_q(const Mat &A, const uint8_t *c, int nv, uint8_t *o) { const int B = A.b; const I pi = _mm512_load_si512(SP.p[B]), ms = _mm512_load_si512(SP.m[B]), lut = _mm512_load_si512(A.lut); for (int v = 0; v < nv; v++) _mm512_storeu_si512(o + (size_t)v * 64, _mm512_permutexvar_epi8(_mm512_multishift_epi64_epi8(ms, _mm512_permutexvar_epi8(pi, _mm512_loadu_si512(c + (size_t)v * 8 * B))), lut)); }
template <int L> static void une(const uint8_t *const *p, const Lut &T, int nv, uint8_t *o) { const bool u = L == 1; const I c0 = u ? _mm512_set1_epi8(T.c0) : _mm512_setzero_si512(), ch = _mm512_set1_epi8(u ? T.ch : 1), cl = _mm512_set1_epi8(u ? T.cl : 2), c2 = _mm512_set1_epi8(4), c3 = _mm512_set1_epi8(8), c4 = _mm512_set1_epi8(16), lut = _mm512_load_si512(T.t[L - 1]); for (int v = 0; v < nv; v++) _mm512_storeu_si512(o + (size_t)v * 64, unpack<L>(p, v * 8, c0, ch, cl, c2, c3, c4, lut)); }
