// The AVX-512 instructions that the program uses, for ARM processors (Apple M, NEON with half floats and i8mm). One 512-bit register = four 128-bit ones.
// Only plain vector math goes through this layer. The three loops that multiply matrices are in matrix_arm.h.
#pragma once
#include <arm_neon.h>
#include <cstdint>
#include <cstring>
struct F { float32x4_t v[4]; }; struct I { uint8x16_t v[4]; }; struct __m256i { uint8x16_t v[2]; }; struct __m128i { uint8x16_t v; }; typedef uint16_t __mmask16;
#define Q4 for (int i = 0; i < 4; i++)
#define FN static inline __attribute__((always_inline))
#define F2(name, e) FN F name(F a, F b) { F r; Q4 r.v[i] = e; return r; }
#define F3(name, e) FN F name(F a, F b, F c) { F r; Q4 r.v[i] = e; return r; }
#define S32(x) vreinterpretq_s32_u8(x)
#define U8(x) vreinterpretq_u8_s32(x)
F2(_mm512_add_ps, vaddq_f32(a.v[i], b.v[i])) F2(_mm512_sub_ps, vsubq_f32(a.v[i], b.v[i])) F2(_mm512_mul_ps, vmulq_f32(a.v[i], b.v[i])) F2(_mm512_div_ps, vdivq_f32(a.v[i], b.v[i])) F2(_mm512_max_ps, vmaxq_f32(a.v[i], b.v[i])) F2(_mm512_min_ps, vminq_f32(a.v[i], b.v[i]))
F3(_mm512_fmadd_ps, vfmaq_f32(c.v[i], a.v[i], b.v[i])) F3(_mm512_fnmadd_ps, vfmsq_f32(c.v[i], a.v[i], b.v[i]))
FN F _mm512_set1_ps(float x) { F r; Q4 r.v[i] = vdupq_n_f32(x); return r; }
FN F _mm512_setzero_ps() { return _mm512_set1_ps(0); }
FN F _mm512_loadu_ps(const void *p) { F r; Q4 r.v[i] = vld1q_f32((const float *)p + 4 * i); return r; }
FN void _mm512_storeu_ps(void *p, F a) { Q4 vst1q_f32((float *)p + 4 * i, a.v[i]); }
#define _mm512_load_ps _mm512_loadu_ps
#define _mm512_store_ps _mm512_storeu_ps
FN F _mm512_abs_ps(F a) { Q4 a.v[i] = vabsq_f32(a.v[i]); return a; }
FN float _mm512_reduce_add_ps(F a) { return vaddvq_f32(vaddq_f32(vaddq_f32(a.v[0], a.v[1]), vaddq_f32(a.v[2], a.v[3]))); }
FN float _mm512_reduce_max_ps(F a) { return vmaxvq_f32(vmaxq_f32(vmaxq_f32(a.v[0], a.v[1]), vmaxq_f32(a.v[2], a.v[3]))); }
enum { _CMP_EQ_OQ, _CMP_GT_OQ, _MM_HINT_T0, _MM_HINT_T1 };
FN __mmask16 _mm512_cmp_ps_mask(F a, F b, int how) { static const uint32_t w[4] = {1, 2, 4, 8}; const uint32x4_t W = vld1q_u32(w); uint32_t m = 0; Q4 m |= vaddvq_u32(vandq_u32(how == _CMP_EQ_OQ ? vceqq_f32(a.v[i], b.v[i]) : vcgtq_f32(a.v[i], b.v[i]), W)) << (4 * i); return m; }
FN F exp_n(F p, F n) { Q4 p.v[i] = vmulq_f32(p.v[i], vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(n.v[i]), vdupq_n_s32(127)), 23))); return p; }          // p * 2^n
FN F round_n(F a) { Q4 a.v[i] = vrndnq_f32(a.v[i]); return a; }
#define _mm512_scalef_ps exp_n
#define _mm512_roundscale_ps(a, how) round_n(a)
// whole numbers
FN I _mm512_loadu_si512(const void *p) { I r; Q4 r.v[i] = vld1q_u8((const uint8_t *)p + 16 * i); return r; }
FN void _mm512_storeu_si512(void *p, I a) { Q4 vst1q_u8((uint8_t *)p + 16 * i, a.v[i]); }
#define _mm512_load_si512 _mm512_loadu_si512
FN I _mm512_setzero_si512() { I r; Q4 r.v[i] = vdupq_n_u8(0); return r; }
FN I _mm512_set1_epi32(int32_t x) { I r; Q4 r.v[i] = U8(vdupq_n_s32(x)); return r; }
FN I _mm512_add_epi32(I a, I b) { Q4 a.v[i] = U8(vaddq_s32(S32(a.v[i]), S32(b.v[i]))); return a; }
FN I _mm512_add_epi64(I a, I b) { Q4 a.v[i] = vreinterpretq_u8_u64(vaddq_u64(vreinterpretq_u64_u8(a.v[i]), vreinterpretq_u64_u8(b.v[i]))); return a; }
FN int32_t _mm512_reduce_add_epi32(I a) { int32_t s = 0; Q4 s += vaddvq_s32(S32(a.v[i])); return s; }
FN long long _mm512_reduce_add_epi64(I a) { uint64_t s = 0; Q4 s += vaddvq_u64(vreinterpretq_u64_u8(a.v[i])); return s; }
FN F _mm512_cvtepi32_ps(I a) { F r; Q4 r.v[i] = vcvtq_f32_s32(S32(a.v[i])); return r; }
FN I _mm512_cvtps_epi32(F a) { I r; Q4 r.v[i] = U8(vcvtnq_s32_f32(a.v[i])); return r; }
FN F _mm512_castsi512_ps(I a) { F r; Q4 r.v[i] = vreinterpretq_f32_u8(a.v[i]); return r; }
FN __m128i _mm512_cvtsepi32_epi8(I a) { return {vreinterpretq_u8_s8(vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(S32(a.v[0])), vqmovn_s32(S32(a.v[1])))), vqmovn_s16(vcombine_s16(vqmovn_s32(S32(a.v[2])), vqmovn_s32(S32(a.v[3]))))))}; }
FN void _mm_storeu_si128(__m128i *p, __m128i a) { memcpy(p, &a, 16); }
FN __m256i _mm256_loadu_si256(const __m256i *p) { __m256i r; memcpy(&r, p, 32); return r; }
FN void _mm256_storeu_si256(__m256i *p, __m256i a) { memcpy(p, &a, 32); }
FN F _mm512_cvtph_ps(__m256i a) { F r; for (int j = 0; j < 2; j++) { const float16x8_t h = vreinterpretq_f16_u8(a.v[j]); r.v[2 * j] = vcvt_f32_f16(vget_low_f16(h)); r.v[2 * j + 1] = vcvt_high_f32_f16(h); } return r; }
// 16 numbers in NVFP4 (4 bits: 0, .5, 1, 1.5, 2, 3, 4, 6 and a sign), without their scale. In half precision they differ only in the upper byte, so one table gives them
FN F nib16(const uint8_t *p) { static const uint8_t t[16] = {0, 0x38, 0x3c, 0x3e, 0x40, 0x42, 0x44, 0x46, 0x80, 0xb8, 0xbc, 0xbe, 0xc0, 0xc2, 0xc4, 0xc6}; const uint8x8_t b = vld1_u8(p), l = vand_u8(b, vdup_n_u8(15)), u = vshr_n_u8(b, 4); const uint8x16_t h = vqtbl1q_u8(vld1q_u8(t), vcombine_u8(vzip1_u8(l, u), vzip2_u8(l, u))), z = vdupq_n_u8(0); return _mm512_cvtph_ps(__m256i{{vzip1q_u8(z, h), vzip2q_u8(z, h)}}); }
FN __m256i to_half(F a) { __m256i r; for (int j = 0; j < 2; j++) r.v[j] = vreinterpretq_u8_f16(vcvt_high_f16_f32(vcvt_f16_f32(a.v[2 * j]), a.v[2 * j + 1])); return r; }
#define _mm512_cvtps_ph(a, how) to_half(a)
FN I _mm512_cvtepu16_epi32(__m256i a) { I r; for (int j = 0; j < 2; j++) { const uint16x8_t h = vreinterpretq_u16_u8(a.v[j]); r.v[2 * j] = vreinterpretq_u8_u32(vmovl_u16(vget_low_u16(h))); r.v[2 * j + 1] = vreinterpretq_u8_u32(vmovl_high_u16(h)); } return r; }
#define _mm512_slli_epi32(a, n) ([](I x) { Q4 x.v[i] = vreinterpretq_u8_u32(vshlq_n_u32(vreinterpretq_u32_u8(x.v[i]), n)); return x; })(a)
FN void _mm_pause() { __asm__ __volatile__("yield"); }
#define _mm_prefetch(p, how) __builtin_prefetch(p)
// e to the power of x, and 1 / (1 + e^-x)
FN float32x4_t exp4(float32x4_t x) {                                                            // four numbers in one register from start to end; through the layer of 512-bit registers the compiler goes through memory
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.f)), vdupq_n_f32(88.f)); const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f)); float32x4_t r = vfmaq_n_f32(x, n, -0.693359375f); r = vfmaq_n_f32(r, n, 2.12194440e-4f); const float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p = vfmaq_f32(vdupq_n_f32(1.3981999507E-3f), vdupq_n_f32(1.9875691500E-4f), r); p = vfmaq_f32(vdupq_n_f32(8.3334519073E-3f), p, r); p = vfmaq_f32(vdupq_n_f32(4.1665795894E-2f), p, r); p = vfmaq_f32(vdupq_n_f32(1.6666665459E-1f), p, r); p = vfmaq_f32(vdupq_n_f32(5.0000001201E-1f), p, r);
    p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.f)), p, r2); return vmulq_f32(p, vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23)));
}
FN float32x4_t sig4(float32x4_t x) { const float32x4_t o = vdupq_n_f32(1.f); return vdivq_f32(o, vaddq_f32(exp4(vnegq_f32(x)), o)); }
FN F exp512(F x) { return {{exp4(x.v[0]), exp4(x.v[1]), exp4(x.v[2]), exp4(x.v[3])}}; }
FN F sig512(F x) { return {{sig4(x.v[0]), sig4(x.v[1]), sig4(x.v[2]), sig4(x.v[3])}}; }
// ---- NVFP4 numbers (see nib16) in the loops of attention. A number times its scale has at most 6 digits, so half precision holds the product exactly
struct Nib { uint8x16_t t, z = vdupq_n_u8(0), l = vdupq_n_u8(15); Nib() { static const uint8_t v[16] = {0, 0x38, 0x3c, 0x3e, 0x40, 0x42, 0x44, 0x46, 0x80, 0xb8, 0xbc, 0xbe, 0xc0, 0xc2, 0xc4, 0xc6}; t = vld1q_u8(v); } };
FN void nib_open(const Nib &c, uint8x16_t h, float16x8_t s, float *x) { const float16x8_t a = vmulq_f16(vreinterpretq_f16_u8(vzip1q_u8(c.z, h)), s), b = vmulq_f16(vreinterpretq_f16_u8(vzip2q_u8(c.z, h)), s); vst1q_f32(x, vcvt_f32_f16(vget_low_f16(a))); vst1q_f32(x + 4, vcvt_high_f32_f16(a)); vst1q_f32(x + 8, vcvt_f32_f16(vget_low_f16(b))); vst1q_f32(x + 12, vcvt_high_f32_f16(b)); }
// numbers 0 to n of a row k (n / 2 bytes, then the scales from byte e on); s: scale of every code
FN void nib_row(const Nib &c, const uint8_t *k, int n, int e, const float16_t *s, float *x) { for (int i = 0; i < n / 32; i++) { const uint8x16_t b = vld1q_u8(k + i * 16), l = vqtbl1q_u8(c.t, vandq_u8(b, c.l)), u = vqtbl1q_u8(c.t, vshrq_n_u8(b, 4)); nib_open(c, vzip1q_u8(l, u), vld1q_dup_f16(s + k[e + i * 2]), x + i * 32); nib_open(c, vzip2q_u8(l, u), vld1q_dup_f16(s + k[e + i * 2 + 1]), x + i * 32 + 16); } }
// x (n numbers) times 4 vectors that lie D floats apart
template <int n, int D> FN float32x4_t dot4(const float *x, const float *q) {
    float32x4_t a[4][4]; for (auto &r : a) for (auto &y : r) y = vdupq_n_f32(0);
    for (int i = 0; i < n; i += 16) { const float32x4_t x0 = vld1q_f32(x + i), x1 = vld1q_f32(x + i + 4), x2 = vld1q_f32(x + i + 8), x3 = vld1q_f32(x + i + 12); for (int h = 0; h < 4; h++) { const float *p = q + h * D + i; a[h][0] = vfmaq_f32(a[h][0], x0, vld1q_f32(p)); a[h][1] = vfmaq_f32(a[h][1], x1, vld1q_f32(p + 4)); a[h][2] = vfmaq_f32(a[h][2], x2, vld1q_f32(p + 8)); a[h][3] = vfmaq_f32(a[h][3], x3, vld1q_f32(p + 12)); } }
    for (auto &r : a) r[0] = vaddq_f32(vaddq_f32(r[0], r[1]), vaddq_f32(r[2], r[3])); return vpaddq_f32(vpaddq_f32(a[0][0], a[1][0]), vpaddq_f32(a[2][0], a[3][0])); }
// a[h] += w[j][h] x row j of x (16 numbers, rows X floats apart) for n rows and 4 results that lie D floats apart
FN void sum4(const float *x, int X, int n, const float (*w)[4], float *a, int D) {
    float32x4_t r[4][4]; for (int h = 0; h < 4; h++) for (int v = 0; v < 4; v++) r[h][v] = vld1q_f32(a + h * D + v * 4);
    for (int j = 0; j < n; j++, x += X) { const float32x4_t g = vld1q_f32(w[j]); for (int v = 0; v < 4; v++) { const float32x4_t y = vld1q_f32(x + v * 4); r[0][v] = vfmaq_laneq_f32(r[0][v], y, g, 0); r[1][v] = vfmaq_laneq_f32(r[1][v], y, g, 1); r[2][v] = vfmaq_laneq_f32(r[2][v], y, g, 2); r[3][v] = vfmaq_laneq_f32(r[3][v], y, g, 3); } }
    for (int h = 0; h < 4; h++) for (int v = 0; v < 4; v++) vst1q_f32(a + h * D + v * 4, r[h][v]); }
// ---- NVFP4 rows times questions of whole numbers. A question: 4 vectors of n numbers, rounded to 8 bits; vectors 0 and 1, and 2 and 3, lie side by side, 8 numbers each. The NVFP4 numbers are taken times 2
struct Ask8 { alignas(64) int8_t q[2][32][16]; float s[4], err; };                                 // err x length of a row: the largest possible error of the sum of the 4 products
static void ask8(const float *q, int n, int D, Ask8 &o) { o.err = 0; for (int h = 0; h < 4; h++, q += D) { float top = 1e-20f, e = 0, l = 0; for (int i = 0; i < n; i++) { const float v = __builtin_fabsf(q[i]); if (v > top) top = v; } const float d = top / 127, r = 127 / top; for (int i = 0; i < n; i++) { const float k = __builtin_roundf(q[i] * r), w = q[i] - k * d; o.q[h / 2][i / 8][h % 2 * 8 + i % 8] = (int8_t)k; e += w * w; l += q[i] * q[i]; } o.s[h] = d / 2; o.err += __builtin_sqrtf(e) * 1.001f + __builtin_sqrtf(l) * 1e-5f; } }
// two rows at once. r[m][j]: the 4 products of question m with row j
template <int n, int M> FN void dot8(const Nib &c, const uint8_t *k0, const uint8_t *k1, const float *S, const Ask8 *const *Q, float32x4_t (*r)[2]) {
    static const int8_t V[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}; const int8x16_t t = vld1q_s8(V); float32x4_t a[M][2]; for (auto &x : a) x[0] = x[1] = vdupq_n_f32(0);
    for (int i = 0; i < n / 32; i++) { const uint8x16_t b0 = vld1q_u8(k0 + i * 16), b1 = vld1q_u8(k1 + i * 16); const int8x16_t l0 = vqtbl1q_s8(t, vandq_u8(b0, c.l)), h0 = vqtbl1q_s8(t, vshrq_n_u8(b0, 4)), l1 = vqtbl1q_s8(t, vandq_u8(b1, c.l)), h1 = vqtbl1q_s8(t, vshrq_n_u8(b1, 4)), x0[2] = {vzip1q_s8(l0, h0), vzip2q_s8(l0, h0)}, x1[2] = {vzip1q_s8(l1, h1), vzip2q_s8(l1, h1)};
        for (int u = 0; u < 2; u++) { const int j = i * 4 + u * 2; const int8x16_t A = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0[u]), vreinterpretq_s64_s8(x1[u]))), B = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0[u]), vreinterpretq_s64_s8(x1[u]))); const float32x4_t s = vcombine_f32(vld1_dup_f32(S + k0[n / 2 + i * 2 + u]), vld1_dup_f32(S + k1[n / 2 + i * 2 + u]));
            for (int m = 0; m < M; m++) for (int p = 0; p < 2; p++) a[m][p] = vfmaq_f32(a[m][p], vcvtq_f32_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), A, vld1q_s8(Q[m]->q[p][j])), B, vld1q_s8(Q[m]->q[p][j + 1]))), s); } }
    for (int m = 0; m < M; m++) { const float32x4_t s = vld1q_f32(Q[m]->s); r[m][0] = vmulq_f32(vcombine_f32(vget_low_f32(a[m][0]), vget_low_f32(a[m][1])), s); r[m][1] = vmulq_f32(vcombine_f32(vget_high_f32(a[m][0]), vget_high_f32(a[m][1])), s); } }
// 32 numbers of a row in half precision, and sum4 with them for at most 32 rows
FN void nib_half(const Nib &c, uint8x16_t b, const float16_t *s0, const float16_t *s1, float16_t *x) { const uint8x16_t l = vqtbl1q_u8(c.t, vandq_u8(b, c.l)), u = vqtbl1q_u8(c.t, vshrq_n_u8(b, 4)), w[2] = {vzip1q_u8(l, u), vzip2q_u8(l, u)}; for (int e = 0; e < 2; e++) { const float16x8_t s = vld1q_dup_f16(e ? s1 : s0); vst1q_f16(x + e * 16, vmulq_f16(vreinterpretq_f16_u8(vzip1q_u8(c.z, w[e])), s)); vst1q_f16(x + e * 16 + 8, vmulq_f16(vreinterpretq_f16_u8(vzip2q_u8(c.z, w[e])), s)); } }
FN void sum4h(const float16_t *x, int X, int n, const float16_t (*w)[4], float *a, int D) {
    float16x8_t r[4][2]; for (auto &z : r) z[0] = z[1] = vdupq_n_f16(0);
    for (int j = 0; j < n; j++, x += X) { const float16x4_t g = vld1_f16(w[j]); for (int v = 0; v < 2; v++) { const float16x8_t y = vld1q_f16(x + v * 8); r[0][v] = vfmaq_lane_f16(r[0][v], y, g, 0); r[1][v] = vfmaq_lane_f16(r[1][v], y, g, 1); r[2][v] = vfmaq_lane_f16(r[2][v], y, g, 2); r[3][v] = vfmaq_lane_f16(r[3][v], y, g, 3); } }
    for (int h = 0; h < 4; h++) for (int v = 0; v < 2; v++) { float *p = a + h * D + v * 8; vst1q_f32(p, vaddq_f32(vld1q_f32(p), vcvt_f32_f16(vget_low_f16(r[h][v])))); vst1q_f32(p + 4, vaddq_f32(vld1q_f32(p + 4), vcvt_high_f32_f16(r[h][v]))); } }
