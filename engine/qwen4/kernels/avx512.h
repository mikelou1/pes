// The vector math of processors with AVX-512: the instructions themselves, and e to the power of x, 1 / (1 + e^-x)
#pragma once
#include <immintrin.h>
#include <cstdint>
typedef __m512 F; typedef __m512i I;
static inline F exp512(F x) {
    const F l2e = _mm512_set1_ps(1.44269504088896341f), c1 = _mm512_set1_ps(-0.693359375f), c2 = _mm512_set1_ps(2.12194440e-4f); x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.f)), _mm512_set1_ps(88.f));
    F n = _mm512_roundscale_ps(_mm512_mul_ps(x, l2e), 0), r = _mm512_fmadd_ps(n, c1, x); r = _mm512_fmadd_ps(n, c2, r); F p = _mm512_set1_ps(1.9875691500E-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507E-3f)); p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073E-3f)); p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894E-2f)); p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459E-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201E-1f)); p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.f))); return _mm512_scalef_ps(p, n);
}
static inline F sig512(F x) { F e = exp512(_mm512_sub_ps(_mm512_setzero_ps(), x)); return _mm512_div_ps(_mm512_set1_ps(1.f), _mm512_add_ps(e, _mm512_set1_ps(1.f))); }
// 16 numbers in NVFP4 (4 bits: 0, .5, 1, 1.5, 2, 3, 4, 6 and a sign), without their scale
static inline F nib16(const uint8_t *p) { const __m128i b = _mm_loadl_epi64((const __m128i *)p), m = _mm_set1_epi8(15); return _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(_mm_and_si128(b, m), _mm_and_si128(_mm_srli_epi16(b, 4), m))), _mm512_setr_ps(0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6)); }
