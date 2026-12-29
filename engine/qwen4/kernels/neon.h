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
