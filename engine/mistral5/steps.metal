// The steps of Mistral 5 Nano on Apple graphics. Compiled when the program starts, so Xcode's Metal tools are not needed.
// Shapes: state 3 streams x 3,072; experts 768 -> 4,096 -> 768. A "group" is 32 weights of one row that share a scale.
#include <metal_stdlib>
using namespace metal;
constant int N_ [[function_constant(0)]];        // tokens calculated together
constant int B_ [[function_constant(1)]];        // bits per weight of the matrix
constant int O_ [[function_constant(2)]];        // output: 0 float, 1 half, 2 half after the activation relu(16 tanh(x / 16))^2
constant int L_ [[function_constant(3)]];        // parts of the expert: 1, 2 or 3
#define ALL _Pragma("clang loop unroll(full)")
#define POS uint3 G [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]], uint T [[thread_index_in_threadgroup]]
struct Par { int a[12]; float f[8]; };
static inline float act(float x) { const float y = max(16.f * tanh(x * (1.f / 16.f)), 0.f); return y * y; }
static inline float silu(float x) { return x / (1.f + exp(-x)); }
static inline float sig(float x) { return 1.f / (1.f + exp(-x)); }

// ---------------------------------------------------------------- matrix of the core x tokens
// codes: 4 bits of 8 weights per word (weights 0 2 4 6 in the low halves of the bytes), then the remaining 0, 1 or 2 low bits; 8 bits: one byte per weight. value = (code - (2^b - 1) / 2) * size
// a: groups, rows, tokens before, step of x, step of y
// G.x counts the tokens and G.y the rows: the weights of 32 rows stay in the cache until all tokens had them
kernel void mul(device const uint *C [[buffer(0)]], device const uchar *S [[buffer(1)]], constant float *Tb [[buffer(2)]], device const half *X [[buffer(3)]], device float *Y [[buffer(4)]], constant Par &p [[buffer(5)]], POS) {
    const uint K = p.a[0], r0 = G.y * 32 + sg * 8; const int R = min(8, p.a[1] - int(r0)); if (R <= 0) return; const uint t0 = p.a[2] + G.x * N_; const half mid = half((1 << B_) - 1) * .5h; const int ex = B_ == 8 ? 0 : B_ - 4;
    float A[8][8]; ALL for (int r = 0; r < 8; r++) ALL for (int t = 0; t < N_; t++) A[r][t] = 0;
    for (uint k = l; k < K; k += 32) {
        half4 x[8][8]; ALL for (int t = 0; t < N_; t++) { device const half4 *q = (device const half4 *)(X + (size_t)(t0 + t) * p.a[3] + k * 32); if (B_ == 8) { ALL for (int w = 0; w < 8; w++) x[t][w] = q[w]; } else { ALL for (int w = 0; w < 4; w++) { const half4 u = q[2 * w], v = q[2 * w + 1]; x[t][2 * w] = half4(u.xz, v.xz); x[t][2 * w + 1] = half4(u.yw, v.yw); } } }
        for (int r = 0; r < R; r++) {
            const uint i = (r0 + r) * K + k; device const uint *c = C + (size_t)i * B_; const float s = Tb[S[i]]; float d[8]; ALL for (int t = 0; t < N_; t++) d[t] = 0;
            ALL for (int g = 0; g < 8; g++) {
                uint v; if (B_ == 8) v = c[g]; else { v = (c[g >> 1] >> (g & 1 ? 4 : 0)) & 0x0f0f0f0fu; if (ex) v = (v << ex) | ((c[4 + g * ex / 8] >> (g * ex & 7)) & (ex == 1 ? 0x01010101u : 0x03030303u)); }
                const half4 w = half4(as_type<uchar4>(v)) - mid; if (B_ == 8) { ALL for (int t = 0; t < N_; t++) d[t] += dot(float4(w), float4(x[t][g])); } else { ALL for (int t = 0; t < N_; t++) d[t] += dot(w, x[t][g]); }      // with 8 bits the products can be too large for half
            }
            ALL for (int t = 0; t < N_; t++) A[r][t] += s * d[t];
        }
    }
    ALL for (int t = 0; t < N_; t++) { float4 a = simd_sum(float4(A[0][t], A[1][t], A[2][t], A[3][t])), b = simd_sum(float4(A[4][t], A[5][t], A[6][t], A[7][t])); if (l < uint(R)) { float v = l < 4 ? a[l] : b[l - 4]; const size_t o = (size_t)(t0 + t) * p.a[4] + r0 + l; if (O_ == 2) v = act(v); if (O_) ((device half *)Y)[o] = half(v); else Y[o] = v; } }
}

static inline float2 mm(float2 a, float2 b, float2 c) { simdgroup_float8x8 A, B, C, D; reinterpret_cast<thread float2 &>(A.thread_elements()) = a; reinterpret_cast<thread float2 &>(B.thread_elements()) = b; reinterpret_cast<thread float2 &>(C.thread_elements()) = c; simdgroup_multiply_accumulate(D, A, B, C); return reinterpret_cast<thread float2 &>(D.thread_elements()); }
// the same for 5 to 8 tokens (N_ = 8): a group of 32 threads multiplies 8 rows x 32 columns with 8 tokens in squares of 8 x 8, and every thread unpacks exactly the 8 weights that it needs itself.
// Square g holds the columns 2g and 2g + 1 of every 8, so these weights lie in one number
kernel void mulsome(device const uint *C [[buffer(0)]], device const uchar *S [[buffer(1)]], constant float *Tb [[buffer(2)]], device const half *X [[buffer(3)]], device float *Y [[buffer(4)]], constant Par &p [[buffer(5)]], POS) {
    const uint K = p.a[0], q4 = l >> 2, fm = (q4 & 4) + ((l >> 1) & 3), fn = (q4 & 2) * 2 + (l & 1) * 2, w = fn >> 1, t0 = p.a[2] + G.x * 8 + fn; const half mid = half((1 << B_) - 1) * .5h; const int ex = B_ == 8 ? 0 : B_ - 4, RB = N_ == 8 ? 1 : 2, r0 = G.y * 32 * RB + sg * 8 * RB + fm; if (r0 - int(fm) >= p.a[1]) return;
    float2 c[2] = {0, 0}; device const half4 *x0 = (device const half4 *)(X + (size_t)t0 * p.a[3] + (fm >> 1) * 8), *x1 = (device const half4 *)(X + (size_t)(t0 + 1) * p.a[3] + (fm >> 1) * 8); const bool odd = fm & 1;
    for (uint k = 0; k < K; k++) {
        const half4 a0 = x0[k * 8], a1 = x0[k * 8 + 1], b0 = x1[k * 8], b1 = x1[k * 8 + 1], e0 = odd ? half4(a0.yw, a1.yw) : half4(a0.xz, a1.xz), e1 = odd ? half4(b0.yw, b1.yw) : half4(b0.xz, b1.xz);
        ALL for (int r = 0; r < RB; r++) {
            const uint i = (r0 + r * 8) * K + k; device const uint *d = C + (size_t)i * B_; const float s = Tb[S[i]]; half4 u, v;
            if (B_ == 8) { const half4 m = half4(as_type<uchar4>(d[2 * w])), n = half4(as_type<uchar4>(d[2 * w + 1])); u = half4(m.xz, n.xz); v = half4(m.yw, n.yw); }
            else { const uint z = d[w]; uint e = z & 0x0f0f0f0fu, o = (z >> 4) & 0x0f0f0f0fu; if (ex) { const uint m = ex == 1 ? 0x01010101u : 0x03030303u, g = 2 * w; e = (e << ex) | ((d[4 + g * ex / 8] >> (g * ex & 7)) & m); o = (o << ex) | ((d[4 + (g + 1) * ex / 8] >> ((g + 1) * ex & 7)) & m); } u = half4(as_type<uchar4>(e)); v = half4(as_type<uchar4>(o)); }
            const float4 U = float4(u - mid) * s, V = float4(v - mid) * s; ALL for (int g = 0; g < 4; g++) c[r] = mm(float2(U[g], V[g]), float2(e0[g], e1[g]), c[r]);
        }
    }
    ALL for (int r = 0; r < RB; r++) if (r0 + r * 8 < p.a[1]) ALL for (int t = 0; t < 2; t++) if (int(t0) + t < p.a[2] + p.a[5]) { float v = c[r][t]; const size_t o = (size_t)(t0 + t) * p.a[4] + r0 + r * 8; if (O_ == 2) v = act(v); if (O_) ((device half *)Y)[o] = half(v); else Y[o] = v; }
}
// the same for long texts: 32 rows x N_ tokens (32 or 64) in one group of threads. 32 columns are unpacked once for all these tokens, then multiplied in squares of 8 x 8.
// f: 1 / largest size in the table (keeps the unpacked weights in the range of half), and its inverse
kernel void mulbig(device const uint *C [[buffer(0)]], device const uchar *S [[buffer(1)]], constant float *Tb [[buffer(2)]], device const half *X [[buffer(3)]], device float *Y [[buffer(4)]], constant Par &p [[buffer(5)]], POS) {
    threadgroup half W[32][32], Q[64][32]; const int TT = N_ / 16; const uint K = p.a[0], r0 = G.y * 32, t0 = p.a[2] + G.x * N_, row = T >> 2, w = T & 3; const half mid = half((1 << B_) - 1) * .5h; const int ex = B_ == 8 ? 0 : B_ - 4;
    const uint q4 = l >> 2, fm = (q4 & 4) + ((l >> 1) & 3), fn = (q4 & 2) * 2 + (l & 1) * 2, tt = (sg >> 1) * (N_ / 2), rr = (sg & 1) * 16;      // place of this thread in a square of 8 x 8: row fm, columns fn and fn + 1
    float2 c[4][2]; ALL for (int i = 0; i < TT; i++) c[i][0] = c[i][1] = 0;
    for (uint k = 0; k < K; k++) {
        const uint i = (r0 + row) * K + k; device const uint *d = C + (size_t)i * B_; const half s = half(Tb[S[i]] * p.f[0]); half4 u, v;
        if (B_ == 8) { u = half4(as_type<uchar4>(d[2 * w])); v = half4(as_type<uchar4>(d[2 * w + 1])); }
        else { uint e = d[w] & 0x0f0f0f0fu, o = (d[w] >> 4) & 0x0f0f0f0fu; if (ex) { const uint m = ex == 1 ? 0x01010101u : 0x03030303u, g = 2 * w; e = (e << ex) | ((d[4 + g * ex / 8] >> (g * ex & 7)) & m); o = (o << ex) | ((d[4 + (g + 1) * ex / 8] >> ((g + 1) * ex & 7)) & m); } const half4 a = half4(as_type<uchar4>(e)), b = half4(as_type<uchar4>(o)); u = half4(a.x, b.x, a.y, b.y); v = half4(a.z, b.z, a.w, b.w); }
        u = (u - mid) * s; v = (v - mid) * s; ALL for (int j = 0; j < 4; j++) { W[w * 8 + j][row] = u[j]; W[w * 8 + 4 + j][row] = v[j]; }
        ALL for (int t = 0; t < N_ / 32; t++) { device const half4 *x = (device const half4 *)(X + (size_t)(t0 + row + 32 * t) * p.a[3] + k * 32 + w * 8); threadgroup half4 *y = (threadgroup half4 *)&Q[row + 32 * t][w * 8]; y[0] = x[0]; y[1] = x[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ALL for (uint j = 0; j < 32; j += 8) {
            float2 a[4], b[2]; ALL for (int t = 0; t < TT; t++) a[t] = float2(Q[tt + t * 8 + fm][j + fn], Q[tt + t * 8 + fm][j + fn + 1]); ALL for (int r = 0; r < 2; r++) b[r] = float2(W[j + fm][rr + r * 8 + fn], W[j + fm][rr + r * 8 + fn + 1]);
            ALL for (int t = 0; t < TT; t++) ALL for (int r = 0; r < 2; r++) c[t][r] = mm(a[t], b[r], c[t][r]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    ALL for (int t = 0; t < TT; t++) ALL for (int r = 0; r < 2; r++) { float2 v = c[t][r] * p.f[1]; const size_t o = (size_t)(t0 + tt + t * 8 + fm) * p.a[4] + r0 + rr + r * 8 + fn; if (O_ == 2) v = float2(act(v.x), act(v.y)); if (O_) { ((device half *)Y)[o] = half(v.x); ((device half *)Y)[o + 1] = half(v.y); } else { Y[o] = v.x; Y[o + 1] = v.y; } }
}

// ---------------------------------------------------------------- the three streams of the state
// read: shares f0..f2, loudness, factor per place.   a: step of X  f: shares, eps
kernel void readmix(device const float *H [[buffer(0)]], device const float *W [[buffer(1)]], device half *X [[buffer(2)]], constant Par &p [[buffer(3)]], POS) {      // 768 threads, each has 4 places
    device const float4 *h = (device const float4 *)(H + (size_t)G.x * 9216) + T; const float4 v = p.f[0] * h[0] + p.f[1] * h[768] + p.f[2] * h[1536], w = float4(((device const packed_float4 *)W)[T]);
    threadgroup float A[24]; const float a = simd_sum(dot(v, v)); if (l == 0) A[sg] = a; threadgroup_barrier(mem_flags::mem_threadgroup); float q = 0; ALL for (int i = 0; i < 24; i++) q += A[i];
    *((device half4 *)(X + (size_t)G.x * p.a[0]) + T) = half4(v * rsqrt(q / 3072.f + p.f[3]) * w);
}
// write: every stream is damped (f0..f2) and gets its share (f3..f5) of u (+ v if a0)
kernel void addmix(device float *H [[buffer(0)]], device const float *U [[buffer(1)]], device const float *V [[buffer(2)]], constant Par &p [[buffer(3)]], POS) {      // 768 threads, each has 4 places
    device float4 *h = (device float4 *)(H + (size_t)G.x * 9216) + T; const size_t i = (size_t)G.x * 768 + T; float4 u = ((device const float4 *)U)[i]; if (p.a[0]) u += ((device const float4 *)V)[i];
    const float4 a = h[0], b = h[768], c = h[1536]; h[0] = a * p.f[0] + p.f[3] * u; h[768] = b * p.f[1] + p.f[4] * u; h[1536] = c * p.f[2] + p.f[5] * u;
}

// ---------------------------------------------------------------- Gated Delta Product
// rows of 16,896 numbers: q 24 x 128, k 24 x 3 x 128, v 24 x 3 x 64.  The last tokens of every layer lie in a ring of 16 rows (place = position & 15)
#define DQ 16896
// a: position of the first token.  convolution over 4 tokens, SiLU, q and k to length 1
kernel void conv(device const half *raw [[buffer(0)]], device const half *ring [[buffer(1)]], device const float *W [[buffer(2)]], device half *out [[buffer(3)]], constant Par &p [[buffer(4)]], POS) {
    const int g = G.x * 4 + sg, t = G.y, c = p.a[0]; if (g >= 132) return; const int d = g * 128 + l * 4; float4 v = 0;
    ALL for (int i = 0; i < 4; i++) { const int q = t - 3 + i; if (c + q < 0) continue; const float4 x = float4(*(q < 0 ? (device const half4 *)(ring + ((c + q) & 15) * DQ + d) : (device const half4 *)(raw + (size_t)q * DQ + d))); v += x * float4(W[d * 4 + i], W[d * 4 + 4 + i], W[d * 4 + 8 + i], W[d * 4 + 12 + i]); }
    v = v / (1.f + exp(-v)); if (g < 96) v *= rsqrt(max(simd_sum(dot(v, v)), 1e-12f)); *(device half4 *)(out + (size_t)t * DQ + d) = half4(v);
}
// write strengths (sigmoid) and forgetting per token: 72 + 24 numbers
kernel void rates(device const float *b [[buffer(0)]], device const float *d [[buffer(1)]], device const float *A [[buffer(2)]], device const float *dt [[buffer(3)]], device float *o [[buffer(4)]], uint2 i [[thread_position_in_grid]]) {
    const size_t t = i.y; if (i.x < 72) o[t * 96 + i.x] = sig(b[t * 72 + i.x]); else { const uint h = i.x - 72; const float x = d[t * 24 + h] + dt[h]; o[t * 96 + i.x] = exp(-exp(A[h]) * (x > 20 ? x : log(1.f + exp(x)))); }
}
// a: position the memory S stands at, position of the first new token, new tokens, position after which S is stored.  Tokens before the first new one are repeated from the ring.
kernel void recur(device float *S [[buffer(0)]], device const half *ring [[buffer(1)]], device const float *rr [[buffer(2)]], device const half *now [[buffer(3)]], device const float *rn [[buffer(4)]], device float *out [[buffer(5)]], constant Par &p [[buffer(6)]], POS) {
    const int h = G.x, r0 = sg * 8, P = p.a[0], c = p.a[1], n = p.a[2], save = p.a[3]; float4 s[8]; device float4 *m = (device float4 *)(S + (h * 64 + r0) * 128); ALL for (int i = 0; i < 8; i++) s[i] = m[i * 32 + l];
    for (int t = P; t < c + n; t++) {
        const bool old = t < c; device const half *x = old ? ring + (t & 15) * DQ : now + (size_t)(t - c) * DQ; device const float *b = old ? rr + (t & 15) * 96 : rn + (size_t)(t - c) * 96; const float g = b[72 + h]; ALL for (int i = 0; i < 8; i++) s[i] *= g;
        ALL for (int u = 0; u < 3; u++) {
            const float4 k = float4(((device const half4 *)(x + 3072 + (h * 3 + u) * 128))[l]); device const half4 *v = (device const half4 *)(x + 12288 + (h * 3 + u) * 64 + r0); const float w = b[h * 3 + u];
            const float4 e = (float4(v[0]) - simd_sum(float4(dot(s[0], k), dot(s[1], k), dot(s[2], k), dot(s[3], k)))) * w, f = (float4(v[1]) - simd_sum(float4(dot(s[4], k), dot(s[5], k), dot(s[6], k), dot(s[7], k)))) * w; ALL for (int i = 0; i < 4; i++) { s[i] += e[i] * k; s[4 + i] += f[i] * k; }
        }
        if (t + 1 == save) ALL for (int i = 0; i < 8; i++) m[i * 32 + l] = s[i];
        if (!old) { const float4 q = float4(((device const half4 *)(x + h * 128))[l]); const float4 e = simd_sum(float4(dot(s[0], q), dot(s[1], q), dot(s[2], q), dot(s[3], q))), f = simd_sum(float4(dot(s[4], q), dot(s[5], q), dot(s[6], q), dot(s[7], q))); if (l == 0) { device float4 *o = (device float4 *)(out + (size_t)(t - c) * 1536 + h * 64 + r0); o[0] = e; o[1] = f; } }
    }
}
// x gate, every head to the same loudness, factor per place
kernel void outgate(device const float *y [[buffer(0)]], device const float *g [[buffer(1)]], device const float *w [[buffer(2)]], device half *o [[buffer(3)]], POS) {
    const size_t i = (size_t)G.y * 1536 + (G.x * 4 + sg) * 64 + l * 2; const int k = (G.x * 4 + sg) * 64 + l * 2; float2 v = float2(y[i], y[i + 1]) * (1.f / 11.313708498984761f) * float2(silu(g[i]), silu(g[i + 1])); v *= rsqrt(simd_sum(dot(v, v)) / 64.f + 1e-5f) * float2(w[k], w[k + 1]); o[i] = half(v.x); o[i + 1] = half(v.y);
}
// rows into the ring.  a: position of the first token, tokens
kernel void keep(device const half *raw [[buffer(0)]], device const half *now [[buffer(1)]], device const float *rn [[buffer(2)]], device half *r0 [[buffer(3)]], device half *r1 [[buffer(4)]], device float *r2 [[buffer(5)]], constant Par &p [[buffer(6)]], POS) {      // 5 x 1,024 threads per token, each has 4 numbers
    const int n = p.a[1], t = n - 1 - int(G.x); if (t < 0) return; const int r = (p.a[0] + t) & 15, k = (G.y * 1024 + T) * 4; if (k < DQ) { const half4 a = *(device const half4 *)(raw + t * DQ + k), b = *(device const half4 *)(now + t * DQ + k); *(device half4 *)(r0 + r * DQ + k) = a; *(device half4 *)(r1 + r * DQ + k) = b; }
    if (G.y == 0 && T < 96) r2[r * 96 + T] = rn[t * 96 + T];
}

// ---------------------------------------------------------------- sparse attention: 16 query heads, one key and one value per position, no positions
kernel void norm(device const half *x [[buffer(0)]], device const float *w [[buffer(1)]], device const float *b [[buffer(2)]], device half *y [[buffer(3)]], constant Par &p [[buffer(4)]], POS) {      // LayerNorm of a0 numbers, steps a1 and a2
    const int D = p.a[0]; device const half *v = x + (size_t)G.x * p.a[1]; float a = 0, q = 0; for (int k = l; k < D; k += 32) a += v[k]; a = simd_sum(a) / D; for (int k = l; k < D; k += 32) { const float z = v[k] - a; q += z * z; } const float r = rsqrt(simd_sum(q) / D + p.f[0]); for (int k = l; k < D; k += 32) y[(size_t)G.x * p.a[2] + k] = half((v[k] - a) * r * w[k] + b[k]);
}
// Numbers in NVFP4: 4 bits each (0, .5, 1, 1.5, 2, 3, 4, 6 and a sign), 16 of them share one scale of 8 bits (5 for the power of two, 3 for the digits after the point).
static inline float4 fp4(uint c) { const uint4 n = uint4(c) >> uint4(0, 4, 8, 12); const float4 v = float4((uint4(0xc8643210u) >> ((n & 7u) << 2)) & 15u); return select(v, -v, (n & 8u) != 0u); }      // twice the number
static inline float scale8(uint b) { return as_type<float>((b << 20) + (106u << 23)); }      // half the scale
static inline uint code8(float s) { return uint(clamp(int((as_type<uint>(s) + (1u << 19)) >> 20) - (107 << 3), 0, 255)); }
static inline uint4 code4(float4 x) { const float4 a = fabs(x); const uint4 m = uint4(a >= .25f) + uint4(a >= .75f) + uint4(a >= 1.25f) + uint4(a >= 1.75f) + uint4(a >= 2.5f) + uint4(a >= 3.5f) + uint4(a >= 5.f); return m | (uint4(x < 0.f) << 3); }
// a0 numbers (128 or 256) per token -> a2 bytes: first the numbers, then the scales. One thread holds 4 numbers, and 4 more from the second half if there are 256
kernel void pack(device const half *X [[buffer(0)]], device uchar *Y [[buffer(1)]], constant Par &p [[buffer(2)]], POS, uint qd [[thread_index_in_quadgroup]]) {
    device const half *x = X + (size_t)G.x * p.a[1]; device uchar *y = Y + (size_t)G.x * p.a[2]; uint c = 0, s2 = 0;
    for (int two = 0; two < p.a[0] / 128; two++) {
        const float4 v = float4(((device const half4 *)x)[l + 32 * two]), a = fabs(v); const uint bs = code8(quad_max(max(max(a.x, a.y), max(a.z, a.w))) / 6); const uint4 bc = code4(v / (2 * scale8(bs)));
        c |= (bc.x | bc.y << 4 | bc.z << 8 | bc.w << 12) << (16 * two); s2 |= bs << (8 * two); }
    if (p.a[0] == 256) { ((device uint *)y)[l] = c; if (qd == 0) ((device ushort *)(y + 128))[l / 4] = s2; } else { ((device ushort *)y)[l] = c; if (qd == 0) y[64 + l / 4] = s2; }
}
// index: value of every earlier position for every new token, N_ tokens at once.  a: position of the first token, places per row, bytes per position, first token of this round, number of tokens
kernel void rank(device const half *q [[buffer(0)]], device const uchar *K [[buffer(1)]], device const float *w [[buffer(2)]], device float *s [[buffer(3)]], constant Par &p [[buffer(4)]], POS) {
    const int i = G.x * 4 + sg; if (i >= p.a[0] + p.a[3] + p.a[4]) return; device const uchar *b = K + (size_t)i * p.a[2]; const float4 k = O_ ? fp4(((device const ushort *)b)[l]) * scale8(b[64 + l / 4]) : float4(((device const half4 *)b)[l]);
    ALL for (int g = 0; g < N_; g++) { const int t = p.a[3] + G.y * N_ + g; device const half4 *Q = (device const half4 *)(q + t * 512) + l; float4 d = float4(dot(float4(Q[0]), k), dot(float4(Q[32]), k), dot(float4(Q[64]), k), dot(float4(Q[96]), k)); d = max(simd_sum(d), 0.f); if (l == 0 && (int)G.y * N_ + g < p.a[4]) s[(size_t)(G.y * N_ + g) * p.a[1] + i] = dot(d, ((device const packed_float4 *)w)[t]) * 0.04419417382415922f; }
}
static inline uint key(float x) { const uint u = as_type<uint>(x); return u & 0x80000000u ? ~u : u | 0x80000000u; }
#define MOST 2304
#define BINS 2048
// the positions with the 2,048 largest values, for every token. Their limit is found digit by digit (11, 11 and 10 bits of the number): count how many values have each digit, then go down from the largest digit until 2,048 values are counted.  o: number of positions, then the positions
kernel void limit(device const float *s [[buffer(0)]], device int *o [[buffer(1)]], constant Par &p [[buffer(2)]], POS) {      // 256 threads
    const uint n = 256; threadgroup atomic_uint c[BINS]; threadgroup uint A[8], r[2];
    const int t = G.x + p.a[3], P = p.a[0] + t + 1; device const float *v = s + (size_t)G.x * p.a[1]; uint lo = 0, need = min(P, 2048);
    for (int shift = 21; shift >= 0; shift -= shift == 21 ? 11 : 10) {
        for (uint i = T; i < BINS; i += n) atomic_store_explicit(c + i, 0, memory_order_relaxed); threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint most = shift ? 2048 : 1024; for (int k = T * 4; k < P; k += n * 4) { const float4 x = *(device const packed_float4 *)(v + k); for (int j = 0; j < 4; j++) if (k + j < P) { const uint u = key(x[j]), d = (u - lo) >> shift; if (u >= lo && d < most) atomic_fetch_add_explicit(c + d, 1, memory_order_relaxed); } }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint m = 0; for (uint i = 0; i < 8; i++) m += atomic_load_explicit(c + sg * 256 + l * 8 + i, memory_order_relaxed); const uint a = simd_sum(m); if (l == 0) A[sg] = a; threadgroup_barrier(mem_flags::mem_threadgroup);
        uint up = 0; for (uint i = sg + 1; i < 8; i++) up += A[i]; up += a - simd_prefix_inclusive_sum(m);      // values with a larger digit than those of this thread
        if (up < need && up + m >= need) for (int i = 7; i >= 0; i--) { const uint e = atomic_load_explicit(c + sg * 256 + l * 8 + i, memory_order_relaxed); if (up + e >= need) { r[0] = sg * 256 + l * 8 + i; r[1] = up; break; } up += e; }
        threadgroup_barrier(mem_flags::mem_threadgroup); lo += r[0] << shift; need -= r[1]; threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device int *L = o + (size_t)t * (MOST + 1); if (T == 0) atomic_store_explicit(c, 0, memory_order_relaxed); threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = T * 4; k < P; k += n * 4) { const float4 x = *(device const packed_float4 *)(v + k); for (int j = 0; j < 4; j++) if (k + j < P && key(x[j]) >= lo) { const uint a = atomic_fetch_add_explicit(c, 1, memory_order_relaxed); if (a < MOST) L[1 + a] = k + j; } }
    threadgroup_barrier(mem_flags::mem_threadgroup); if (T == 0) L[0] = min(atomic_load_explicit(c, memory_order_relaxed), (uint)MOST);
}
// a: position of the first token, bytes per position, 1: only the chosen positions
kernel void attend(device const half *Q [[buffer(0)]], device const uchar *K [[buffer(1)]], device const uchar *V [[buffer(2)]], device const int *chosen [[buffer(3)]], device half *O [[buffer(4)]], constant Par &p [[buffer(5)]], POS, uint ns [[simdgroups_per_threadgroup]]) {
    const int h = G.x, t = G.y; device const int *L = chosen + (size_t)t * (MOST + 1); const int P = p.a[2] ? L[0] : p.a[0] + t + 1; device const half4 *qq = (device const half4 *)(Q + (size_t)t * 4096 + h * 256) + l; const float4 q0 = float4(qq[0]) / 16.f, q1 = float4(qq[32]) / 16.f; float4 a = 0, b = 0; float m = -INFINITY, z = 0;
    for (int j = sg; j < P; j += ns) { const size_t i = (size_t)(p.a[2] ? L[1 + j] : j) * p.a[1]; float4 k0, k1, u0, u1;
        if (O_) { const uint c = ((device const uint *)(K + i))[l], s = ((device const ushort *)(K + i + 128))[l / 4]; k0 = fp4(c) * scale8(s & 255); k1 = fp4(c >> 16) * scale8(s >> 8); } else { device const half4 *k = (device const half4 *)(K + i) + l; k0 = float4(k[0]); k1 = float4(k[32]); }
        const float e = simd_sum(dot(q0, k0) + dot(q1, k1));
        if (O_) { const uint c = ((device const uint *)(V + i))[l], s = ((device const ushort *)(V + i + 128))[l / 4]; u0 = fp4(c) * scale8(s & 255); u1 = fp4(c >> 16) * scale8(s >> 8); } else { device const half4 *u = (device const half4 *)(V + i) + l; u0 = float4(u[0]); u1 = float4(u[32]); }
        const float w = max(m, e), f = exp(m - w), g = exp(e - w); a = a * f + g * u0; b = b * f + g * u1; z = z * f + g; m = w; }
    threadgroup float M[16], Z[16]; threadgroup float4 C[16][32]; if (l == 0) { M[sg] = m; Z[sg] = z; }
    threadgroup_barrier(mem_flags::mem_threadgroup); float w = -INFINITY; for (uint i = 0; i < ns; i++) w = max(w, M[i]); const float f = exp(m - w); a *= f; b *= f; float zz = 0; for (uint i = 0; i < ns; i++) zz += Z[i] * exp(M[i] - w);
    device half4 *out = (device half4 *)(O + (size_t)t * 4096 + h * 256);
    C[sg][l] = a; threadgroup_barrier(mem_flags::mem_threadgroup); if (sg == 0) { float4 r = 0; for (uint i = 0; i < ns; i++) r += C[i][l]; out[l] = half4(r / zz); }
    threadgroup_barrier(mem_flags::mem_threadgroup); C[sg][l] = b; threadgroup_barrier(mem_flags::mem_threadgroup); if (sg == 0) { float4 r = 0; for (uint i = 0; i < ns; i++) r += C[i][l]; out[32 + l] = half4(r / zz); }
}

// ---------------------------------------------------------------- experts
struct Job { device const uchar *p1; device const uint *p2, *p3; int use, n, pad0, pad1; };      // an expert, its parts, its first use and the number of uses (up to N_)
struct Use { int tok; float w; };
#define NG 196608
// O_: 0 first matrix (768 -> 4,096, inputs by token), 1 second matrix (4,096 -> 768, inputs by use);  a1: first job, a2: first use in the buffer between the two
// The bits of 32 weights lie in one word per part. They are turned into whole numbers of one byte, 4 weights at a time (g, g + 8, g + 16, g + 24).
// With all parts the sizes are 0 1 2 3 4 6 8 12 times half the scale, which is one whole number from -12 to 12. With 1 or 2 parts there are 2 or 4 free sizes and one outlier.
kernel void expert(device const Job *J [[buffer(0)]], device const Use *U [[buffer(1)]], device const half *X [[buffer(2)]], device half *Y [[buffer(3)]], constant Par &p [[buffer(4)]], POS) {
    const int two = O_, K = O_ ? 128 : 24, W = O_ ? 768 : 4096, LN = O_ ? 32 : 8;      // LN threads share 8 rows
    device const Job &j = J[p.a[1] + G.y]; const int r0 = (G.x * 4 + sg) * (256 / LN) + l / LN * 8, i0 = two ? 98304 : 0; int in[4]; ALL for (int t = 0; t < N_; t++) in[t] = (two ? j.use - p.a[2] + t : U[j.use + t].tok) * K * 32;
    device const uint2 *sb = (device const uint2 *)j.p1 + i0; device const uchar *st = j.p1 + 8 * NG + i0; device const float *tb = (device const float *)(j.p1 + 9 * NG) + two * 2048; float A[8][4]; ALL for (int r = 0; r < 8; r++) ALL for (int t = 0; t < N_; t++) A[r][t] = 0;
    for (int k = l % LN; k < K; k += LN) {
        half4 x[4][8]; ALL for (int t = 0; t < N_; t++) { device const half4x4 *q = (device const half4x4 *)(X + in[t] + k * 32); const half4x4 u = q[0], v = q[1]; ALL for (int g = 0; g < 4; g++) { x[t][g] = half4(u[0][g], u[2][g], v[0][g], v[2][g]); x[t][g + 4] = half4(u[1][g], u[3][g], v[1][g], v[3][g]); } }
        for (int r = 0; r < 8; r++) {
            const int i = (r0 + r) * K + k; const uint2 v = sb[i]; device const float *q = tb + st[i] * 8; const float z = q[0]; const uint n = v.x, B = v.y; float a[4]; ALL for (int t = 0; t < N_; t++) a[t] = 0;
            if (L_ == 3) {
                const uint C = j.p2[i0 + i], E = j.p3[i0 + i], m0 = ~B & E, m1 = (~B & C) | (B & ~C & E), m2 = B & (~C | E), m3 = B & C;
                const uint c1 = m0, c2 = c1 | m1, c3 = c2 | m2, v0 = m0, v1 = m1 ^ (n & c1), v2 = m2 ^ (n & c2), v3 = m3 ^ (n & c3), v4 = ~(n & (c3 | m3));      // two's complement plus 16
                const uint e = (v0 & 0x55555555u) | ((v1 & 0x55555555u) << 1), o = ((v0 >> 1) & 0x55555555u) | (v1 & 0xaaaaaaaau), f = (v2 & 0x55555555u) | ((v3 & 0x55555555u) << 1), h = ((v2 >> 1) & 0x55555555u) | (v3 & 0xaaaaaaaau);
                const uint y[4] = {(e & 0x33333333u) | ((f & 0x33333333u) << 2), (o & 0x33333333u) | ((h & 0x33333333u) << 2), ((e >> 2) & 0x33333333u) | (f & 0xccccccccu), ((o >> 2) & 0x33333333u) | (h & 0xccccccccu)};
                ALL for (int g = 0; g < 8; g++) { const uint c = ((g < 4 ? y[g] : y[g - 4] >> 4) & 0x0f0f0f0fu) | (((v4 >> g) & 0x01010101u) << 4); const half4 w = half4(as_type<uchar4>(c)) - 16.h; ALL for (int t = 0; t < N_; t++) a[t] += dot(w, x[t][g]); }
                ALL for (int t = 0; t < N_; t++) A[r][t] += a[t] * (.5f * z);
            } else {
                const uint C = L_ == 2 ? j.p2[i0 + i] : 0; const half u0 = half(q[L_ == 1 ? 1 : 3]), dc = L_ == 2 ? half(q[4]) - u0 : 0, db = half(q[L_ == 1 ? 2 : 5]) - u0, dd = L_ == 2 ? half(q[6]) - half(q[4]) - db : 0; const int o = int(q[7]);
                ALL for (int g = 0; g < 8; g++) { const half4 b = half4(as_type<uchar4>((B >> g) & 0x01010101u)); half4 w; if (L_ == 1) w = b * db + u0; else { const half4 c = half4(as_type<uchar4>((C >> g) & 0x01010101u)); w = (c * dd + db) * b + (c * dc + u0); } w = as_type<half4>(as_type<ushort4>(w) ^ (ushort4(as_type<uchar4>((n >> g) & 0x01010101u)) << 15)); ALL for (int t = 0; t < N_; t++) a[t] += dot(w, x[t][g]); }
                if (o >= 0) { const float big = (n >> o & 1 ? -1.f : 1.f) * (6.f - q[L_ == 1 ? 2 : 6]); ALL for (int t = 0; t < N_; t++) a[t] += big * float(X[in[t] + k * 32 + o]); }
                ALL for (int t = 0; t < N_; t++) A[r][t] += a[t] * z;
            }
        }
    }
    ALL for (int t = 0; t < N_; t++) { float4 a = float4(A[0][t], A[1][t], A[2][t], A[3][t]), c = float4(A[4][t], A[5][t], A[6][t], A[7][t]); ALL for (int i = 1; i < LN; i <<= 1) { a += simd_shuffle_xor(a, ushort(i)); c += simd_shuffle_xor(c, ushort(i)); } const int q = l & 7; const float v = q < 4 ? a[q] : c[q - 4]; if (int(l) % LN < 8) Y[(size_t)(j.use + t - (two ? 0 : p.a[2])) * W + r0 + q] = half(two ? v : act(v)); }
}
// the same for one or two parts and up to 3 tokens: sizes as whole numbers up to 127. Four weights lie in the four bytes of a number and are calculated together.
// V: size without bits, step for c, step for b, step for both;  Z: scale, outlier, its place
kernel void expertfew(device const Job *J [[buffer(0)]], device const Use *U [[buffer(1)]], device const half *X [[buffer(2)]], device half *Y [[buffer(3)]], constant Par &p [[buffer(4)]], threadgroup int4 *V [[threadgroup(0)]], threadgroup float4 *Z [[threadgroup(1)]], POS) {
    const int two = O_, K = O_ ? 128 : 24, W = O_ ? 768 : 4096, LN = O_ ? 32 : 8;
    device const Job &j = J[p.a[1] + G.y]; const int r0 = (G.x * 4 + sg) * (256 / LN) + l / LN * 8, i0 = two ? 98304 : 0; int in[4]; ALL for (int t = 0; t < N_; t++) in[t] = (two ? j.use - p.a[2] + t : U[j.use + t].tok) * K * 32;
    device const uint2 *sb = (device const uint2 *)j.p1 + i0; device const uchar *st = j.p1 + 8 * NG + i0; device const float *tb = (device const float *)(j.p1 + 9 * NG) + two * 2048; float A[8][4]; ALL for (int r = 0; r < 8; r++) ALL for (int t = 0; t < N_; t++) A[r][t] = 0;
    for (int s = T; s < 256; s += 128) { device const float *q = tb + s * 8; const float4 u = L_ == 1 ? float4(q[1], q[1], q[2], q[2]) : float4(q[3], q[4], q[5], q[6]); const float m = max(max(u.x, u.y), max(u.z, u.w)), f = m > 0 ? 127.f / m : 0; const int4 v = int4(rint(u * f)); V[s] = int4(v.x * 0x01010101, v.y - v.x, v.z - v.x, v.w - v.y - v.z + v.x); Z[s] = float4(q[0] * m / 127.f, (6.f - q[L_ == 1 ? 2 : 6]) * q[0], q[7], 0); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = l % LN; k < K; k += LN) {
        half4 x[4][8]; ALL for (int t = 0; t < N_; t++) { device const half4x4 *q = (device const half4x4 *)(X + in[t] + k * 32); const half4x4 u = q[0], v = q[1]; ALL for (int g = 0; g < 4; g++) { x[t][g] = half4(u[0][g], u[2][g], v[0][g], v[2][g]); x[t][g + 4] = half4(u[1][g], u[3][g], v[1][g], v[3][g]); } }
        for (int r = 0; r < 8; r++) {
            const int i = (r0 + r) * K + k; const uint2 v = sb[i]; const uint n = v.x, B = v.y, C = L_ == 2 ? j.p2[i0 + i] : 0; const int s = st[i]; const int4 q = V[s]; const float3 z = Z[s].xyz; float a[4]; ALL for (int t = 0; t < N_; t++) a[t] = 0;
            ALL for (int g = 0; g < 8; g++) {
                const uint n4 = (n >> g) & 0x01010101u, b4 = (B >> g) & 0x01010101u, c4 = (C >> g) & 0x01010101u; uint m = uint(q.x) + b4 * uint(q.z); if (L_ == 2) m += c4 * uint(q.y) + (b4 & c4) * uint(q.w);
                m = (m ^ (n4 * 127u)) + n4 * 129u;                   // +-size as one byte, 128 added. As the last bits of a half between 1,024 and 2,048 the byte is a number without any conversion
                const half2 e = as_type<half2>((m & 0x00ff00ffu) ^ 0x64806480u) - 1152.h, o = as_type<half2>(((m >> 8) & 0x00ff00ffu) ^ 0x64806480u) - 1152.h; const half4 w = half4(e.x, o.x, e.y, o.y);
                ALL for (int t = 0; t < N_; t++) a[t] += dot(w, x[t][g]); }
            if (z.z >= 0) { const float e = (n >> int(z.z) & 1 ? -1.f : 1.f) * z.y; ALL for (int t = 0; t < N_; t++) A[r][t] += e * float(X[in[t] + k * 32 + int(z.z)]); }
            ALL for (int t = 0; t < N_; t++) A[r][t] += a[t] * z.x;
        }
    }
    ALL for (int t = 0; t < N_; t++) { float4 a = float4(A[0][t], A[1][t], A[2][t], A[3][t]), c = float4(A[4][t], A[5][t], A[6][t], A[7][t]); ALL for (int i = 1; i < LN; i <<= 1) { a += simd_shuffle_xor(a, ushort(i)); c += simd_shuffle_xor(c, ushort(i)); } const int q = l & 7; const float v = q < 4 ? a[q] : c[q - 4]; if (int(l) % LN < 8) Y[(size_t)(j.use + t - (two ? 0 : p.a[2])) * W + r0 + q] = half(two ? v : act(v)); }
}
// the same for experts that many tokens want (N_ = 8 or 16): 32 rows in a group of threads. Every thread unpacks exactly the 8 weights that it needs itself, in the same way as in expertfew, and multiplies them as part of an 8 x 8 matrix for up to 8 or 16 tokens. 64: keeps small sizes in the range of half
kernel void expertsome(device const Job *J [[buffer(0)]], device const Use *U [[buffer(1)]], device const half *X [[buffer(2)]], device half *Y [[buffer(3)]], constant Par &p [[buffer(4)]], threadgroup uint4 *V [[threadgroup(0)]], POS) {
    const int two = O_, K = O_ ? 128 : 24, WD = O_ ? 768 : 4096, TT = N_ / 8; device const Job &j = J[p.a[1] + G.y]; const uint q4 = l >> 2, fm = (q4 & 4) + ((l >> 1) & 3), fn = (q4 & 2) * 2 + (l & 1) * 2, w = fn >> 1, H = 0x33333333u, F = 0x55555555u, M = 0x01010101u; const int row = G.x * 32 + sg * 8 + fm, i0 = two ? 98304 : 0, co = (fm >> 1) + 4 * (fm & 1);
    device const uint2 *sb = (device const uint2 *)j.p1 + i0; device const uchar *st = j.p1 + 8 * NG + i0; device const float *tb = (device const float *)(j.p1 + 9 * NG) + two * 2048; float2 c[2] = {0, 0}; int in[2][2]; bool on[2][2]; ALL for (int t = 0; t < TT; t++) ALL for (int q = 0; q < 2; q++) { const int n = t * 8 + fn + q; on[t][q] = n < j.n; in[t][q] = (on[t][q] ? (two ? j.use - p.a[2] + n : U[j.use + n].tok) : (two ? j.use - p.a[2] : U[j.use].tok)) * K * 32 + co; }
    if (L_ == 3) for (int s = T; s < 256; s += 128) V[s] = as_type<uint>(tb[s * 8] * .5f); else for (int s = T; s < 256; s += 128) { device const float *q = tb + s * 8; const float4 u = L_ == 1 ? float4(q[1], q[1], q[2], q[2]) : float4(q[3], q[4], q[5], q[6]); const float m = max(max(u.x, u.y), max(u.z, u.w)), f = m > 0 ? 127.f / m : 0; const int4 v = int4(rint(u * f)); V[s] = uint4(v.x * 0x01010101, as_type<uint>(char4(v.y - v.x, v.z - v.x, v.w - v.y - v.z + v.x, int(q[7]))), as_type<uint>(q[0] * m / 127.f), as_type<uint>((6.f - q[L_ == 1 ? 2 : 6]) * q[0])); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 0; k < K; k++) {
        const int i = row * K + k; const uint2 v = sb[i]; const uint4 q = V[st[i]]; const float f = as_type<float>(L_ == 3 ? q.x : q.z); float4 h[2]; const uint B = v.y >> w; const uint n = v.x;
        if (L_ == 3) {
            const uint b = v.y, C = j.p2[i0 + i], E = j.p3[i0 + i], m0 = ~b & E, m1 = (~b & C) | (b & ~C & E), m2 = b & (~C | E), m3 = b & C, c2 = m0 | m1, c3 = c2 | m2, v1 = m1 ^ (n & m0), v2 = m2 ^ (n & c2), v3 = m3 ^ (n & c3), v4 = ~(n & (c3 | m3)) >> w;
            const uint a = w & 1, e = ((m0 >> a) & F) | (((v1 >> a) & F) << 1), o = ((v2 >> a) & F) | (((v3 >> a) & F) << 1), y = w < 2 ? (e & H) | ((o & H) << 2) : ((e >> 2) & H) | (o & ~H);
            ALL for (int g = 0; g < 2; g++) { const uint u = ((g ? y >> 4 : y) & 0x0f0f0f0fu) | (((g ? v4 >> 4 : v4) & M) << 4); const half2 e = as_type<half2>((u & 0x00ff00ffu) | 0x64006400u) - 1040.h, o = as_type<half2>(((u >> 8) & 0x00ff00ffu) | 0x64006400u) - 1040.h; h[g] = float4(e.x, o.x, e.y, o.y) * f; }
        } else {
            const uint C = L_ == 2 ? j.p2[i0 + i] >> w : 0; const int4 d = int4(as_type<char4>(q.y)); const uint nw = n >> w;
            ALL for (int g = 0; g < 2; g++) { const uint n4 = (g ? nw >> 4 : nw) & M, b4 = (g ? B >> 4 : B) & M, c4 = (g ? C >> 4 : C) & M; uint m = q.x + b4 * uint(d.y); if (L_ == 2) m += c4 * uint(d.x) + (b4 & c4) * uint(d.z); m = (m ^ (n4 * 127u)) + n4 * 129u;
                const half2 e = as_type<half2>((m & 0x00ff00ffu) ^ 0x64806480u) - 1152.h, o = as_type<half2>(((m >> 8) & 0x00ff00ffu) ^ 0x64806480u) - 1152.h; h[g] = float4(e.x, o.x, e.y, o.y) * f; }
            const int o = d.w; if (o >= 0 && uint(o & 3) == w) h[(o >> 2) & 1][o >> 3] += (n >> o & 1 ? -1.f : 1.f) * as_type<float>(q.w);
        }
        ALL for (int t = 0; t < TT; t++) { device const half *x0 = X + in[t][0] + k * 32, *x1 = X + in[t][1] + k * 32; ALL for (int a = 0; a < 4; a++) c[t] = mm(float2(h[0][a], h[1][a]), float2(x0[8 * a], x1[8 * a]), c[t]); }
    }
    ALL for (int t = 0; t < TT; t++) ALL for (int q = 0; q < 2; q++) if (on[t][q]) { const float v = c[t][q]; Y[(size_t)(j.use + t * 8 + fn + q - (two ? 0 : p.a[2])) * WD + row] = half(two ? v : act(v)); }
}
// sum of the experts of a token (list of a0 = 10 uses, -1: left out), loudness, factor per place
kernel void gather(device const int *L [[buffer(0)]], device const Use *U [[buffer(1)]], device const half *Y [[buffer(2)]], device const float *w [[buffer(3)]], device half *o [[buffer(4)]], constant Par &p [[buffer(5)]], POS) {      // 192 threads, each has 4 places
    float4 v = 0; for (int e = 0; e < p.a[0]; e++) { const int u = L[G.x * p.a[0] + e]; if (u >= 0) v += U[u].w * float4(((device const half4 *)(Y + (size_t)u * 768))[T]); }
    threadgroup float A[6]; const float a = simd_sum(dot(v, v)); if (l == 0) A[sg] = a; threadgroup_barrier(mem_flags::mem_threadgroup); const float q = A[0] + A[1] + A[2] + A[3] + A[4] + A[5];
    ((device half4 *)(o + (size_t)G.x * 768))[T] = half4(v * rsqrt(q / 768.f + 1e-5f) * float4(((device const packed_float4 *)w)[T]));
}

// ---------------------------------------------------------------- the draft model (DFlash2): 5 layers over a block of n tokens (the last known word, then masks)
// loudness of a float row, factor per place -> half
kernel void drms(device const float *X [[buffer(0)]], device const float *W [[buffer(1)]], device half *Y [[buffer(2)]], constant Par &p [[buffer(3)]], POS) {      // 768 threads, each has 4 places
    const float4 v = ((device const float4 *)(X + (size_t)G.x * 3072))[T]; threadgroup float A[24]; const float a = simd_sum(dot(v, v)); if (l == 0) A[sg] = a; threadgroup_barrier(mem_flags::mem_threadgroup); float q = 0; ALL for (int i = 0; i < 24; i++) q += A[i];
    ((device half4 *)(Y + (size_t)G.x * 3072))[T] = half4(v * rsqrt(q / 3072.f + p.f[0]) * float4(((device const packed_float4 *)W)[T]));
}
// convolution over two tokens whose weights depend on the token: (base + C) x this token + (base + C) x the one before.   a: side (0 before, 1 after the layer), 1: add to Y
kernel void dconv(device const half *X [[buffer(0)]], device const half *C [[buffer(1)]], device const float *B [[buffer(2)]], device float *Y [[buffer(3)]], device half *Z [[buffer(4)]], constant Par &p [[buffer(5)]], uint2 i [[thread_position_in_grid]]) {
    const uint k = i.x, t = i.y; device const half *c = C + t * 768 + p.a[0] * 384; device const float *b = B + p.a[0] * 6144; float v = (b[k] + float(c[k >> 4])) * float(X[t * 3072 + k]); if (t) v += (b[3072 + k] + float(c[192 + (k >> 4)])) * float(X[(t - 1) * 3072 + k]); if (p.a[1]) Y[t * 3072 + k] += v; else Z[t * 3072 + k] = half(v);
}
// heads of 128 numbers: loudness, factor, turned by the position.   a: first position, heads, ring size of the output (0: none), step of X
kernel void drot(device const half *X [[buffer(0)]], device const float *W [[buffer(1)]], device half *Y [[buffer(2)]], constant Par &p [[buffer(3)]], POS) {
    const int t = G.y, h = G.x, P = p.a[0] + t; device const half *x = X + ((size_t)t * p.a[1] + h) * 128; const int k = l * 4; float4 a = float4(x[k], x[k + 1], x[k + 2], x[k + 3]); const float r = rsqrt(simd_sum(dot(a, a)) / 128.f + 1e-6f); a *= r * float4(W[k], W[k + 1], W[k + 2], W[k + 3]);
    const float4 b = simd_shuffle(a, ushort(l ^ 16)), w = float(P) * exp(-log(10000.f) * (float(k & 63) + float4(0, 1, 2, 3)) / 64.f), y = a * cos(w) + (k < 64 ? -b : b) * sin(w); *(device half4 *)(Y + (((size_t)(p.a[2] ? P % p.a[2] : t) * p.a[1]) + h) * 128 + k) = half4(y);
}
kernel void dput(device const half *X [[buffer(0)]], device half *Y [[buffer(1)]], constant Par &p [[buffer(2)]], uint2 i [[thread_position_in_grid]]) { Y[(size_t)((p.a[0] + i.y) % p.a[2]) * 256 + i.x] = X[(size_t)i.y * 256 + i.x]; }
// a: position of the block's first token, block tokens, ring size, window
kernel void dattend(device const half *Q [[buffer(0)]], device const half *K [[buffer(1)]], device const half *V [[buffer(2)]], device half *O [[buffer(3)]], constant Par &p [[buffer(4)]], POS, uint ns [[simdgroups_per_threadgroup]]) {
    const int h = G.x, t = G.y, g = h >> 3, P = p.a[0] + t + 1, F = max(0, P - p.a[3]); const float4 q = float4(((device const half4 *)(Q + (t * 16 + h) * 128))[l]) * 0.08838834764831845f; float4 a = 0; float m = -INFINITY, z = 0;
    for (int i = F + sg; i < P; i += ns) { const size_t s = ((size_t)(i % p.a[2]) * 2 + g) * 128; const float e = simd_sum(dot(q, float4(((device const half4 *)(K + s))[l]))); const float w = max(m, e), f = exp(m - w); a = a * f + exp(e - w) * float4(((device const half4 *)(V + s))[l]); z = z * f + exp(e - w); m = w; }
    threadgroup float M[16], Z[16]; threadgroup float4 C[16][32]; if (l == 0) { M[sg] = m; Z[sg] = z; } C[sg][l] = a; threadgroup_barrier(mem_flags::mem_threadgroup); if (sg) return; float w = -INFINITY; for (uint i = 0; i < ns; i++) w = max(w, M[i]); float4 r = 0; float zz = 0; for (uint i = 0; i < ns; i++) { const float f = exp(M[i] - w); r += f * C[i][l]; zz += f * Z[i]; } ((device half4 *)(O + (t * 16 + h) * 128))[l] = half4(r / zz);
}
kernel void dglu(device const half *A [[buffer(0)]], device const half *B [[buffer(1)]], device half *Y [[buffer(2)]], uint i [[thread_position_in_grid]]) { Y[i] = half(silu(A[i]) * float(B[i])); }
