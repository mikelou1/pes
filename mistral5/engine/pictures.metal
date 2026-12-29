// Kernels for pictures: 30 layers, 2,048 numbers per patch of 14 x 14 pixels, 16 heads, every patch sees every other one, places as rotations by row and column. Compiled together with steps.metal when the first picture arrives.
// a: patches, numbers per patch, half (0) or float (1) output
kernel void v_norm(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]], device half *y [[buffer(2)]], constant Par &p [[buffer(3)]], POS) {
    const int D = 2048; device const float *v = x + (size_t)G.x * D; float q = 0; for (int k = l; k < D; k += 32) q += v[k] * v[k]; const float r = rsqrt(simd_sum(q) / D + 1e-5f); for (int k = l; k < D; k += 32) y[(size_t)G.x * D + k] = half(v[k] * r * w[k]);
}
kernel void v_first(device float *x [[buffer(0)]], device const float *w [[buffer(1)]], constant Par &p [[buffer(2)]], POS) {      // the same in place
    const int D = 2048; device float *v = x + (size_t)G.x * D; float q = 0; for (int k = l; k < D; k += 32) q += v[k] * v[k]; const float r = rsqrt(simd_sum(q) / D + 1e-5f); for (int k = l; k < D; k += 32) v[k] *= r * w[k];
}
kernel void v_add(device float *x [[buffer(0)]], device const float *y [[buffer(1)]], constant Par &p [[buffer(2)]], uint i [[thread_position_in_grid]]) { x[i] += y[i] * p.f[0]; }
// a0: patches in a row. The first 32 pairs of a head turn with the row, the others with the column
kernel void v_turn(device half2 *q [[buffer(0)]], constant Par &p [[buffer(1)]], uint2 i [[thread_position_in_grid]]) {
    const int k = i.x & 63, at = k < 32 ? i.y / p.a[0] : i.y % p.a[0]; const float f = exp2(-13.287712379549449f * (k < 32 ? 2 * k : 2 * (k - 32) + 1) / 64.f), t = at * f; float c; const float s = sincos(t, c); device half2 &v = q[(size_t)i.y * 1024 + i.x]; const float2 u = float2(v); v = half2(u.x * c - u.y * s, u.x * s + u.y * c);
}
// scores of 32 patches (from a0 on) with 32 others, for one head: S [head, patch - a0, a1 others]
kernel void v_score(device const half *Q [[buffer(0)]], device const half *K [[buffer(1)]], device half *S [[buffer(2)]], constant Par &p [[buffer(3)]], POS) {
    const uint q4 = l >> 2, fm = (q4 & 4) + ((l >> 1) & 3), fn = (q4 & 2) * 2 + (l & 1) * 2; const int h = G.z, q0 = G.y * 32 + sg * 8 + fm, k0 = G.x * 32; float2 c[4] = {0, 0, 0, 0}; device const half *q = Q + (size_t)(p.a[0] + q0) * 2048 + h * 128 + fn;
    device const half *u[4], *v[4]; ALL for (int t = 0; t < 4; t++) { u[t] = K + (size_t)(k0 + t * 8 + fn) * 2048 + h * 128 + fm; v[t] = u[t] + 2048; }
    for (int d = 0; d < 128; d += 8) { const float2 a = float2(q[d], q[d + 1]) * .08838834764831845f; ALL for (int t = 0; t < 4; t++) c[t] = mm(a, float2(u[t][d], v[t][d]), c[t]); }
    if (q0 < p.a[2]) ALL for (int t = 0; t < 4; t++) ALL for (int e = 0; e < 2; e++) { const int k = k0 + t * 8 + fn + e; if (k < p.a[1]) S[((size_t)h * p.a[3] + q0) * p.a[4] + k] = half(c[t][e]); }
}
// every row of scores -> shares that add up to 1 (times 256, which keeps small ones exact enough as half)
kernel void v_soft(device half *S [[buffer(0)]], constant Par &p [[buffer(1)]], POS) {
    device half *s = S + (size_t)(G.y * p.a[3] + G.x) * p.a[4]; const int n = p.a[1]; float m = -INFINITY, z = 0; for (int k = l; k < n; k += 32) m = max(m, float(s[k])); m = simd_max(m); for (int k = l; k < n; k += 32) z += exp(float(s[k]) - m); z = 256 / simd_sum(z); for (int k = l; k < n; k += 32) s[k] = half(exp(float(s[k]) - m) * z); for (int k = max(n, 0) + l; k < p.a[4]; k += 32) s[k] = 0;
}
// 32 patches: the values of all others, added up with these shares
kernel void v_sum(device const half *S [[buffer(0)]], device const half *V [[buffer(1)]], device half *O [[buffer(2)]], constant Par &p [[buffer(3)]], POS) {
    const uint q4 = l >> 2, fm = (q4 & 4) + ((l >> 1) & 3), fn = (q4 & 2) * 2 + (l & 1) * 2; const int h = G.z, q0 = G.y * 32 + sg * 8 + fm; float2 c[8]; ALL for (int t = 0; t < 8; t++) c[t] = 0; device const half *s = S + ((size_t)h * p.a[3] + q0) * p.a[4] + fn, *v = V + (size_t)fm * 2048 + h * 128 + G.x * 64 + fn;
    for (int k = 0; k < p.a[4]; k += 8) { const float2 a = float2(s[k], s[k + 1]); device const half *u = v + (size_t)k * 2048; ALL for (int t = 0; t < 8; t++) c[t] = mm(a, float2(u[t * 8], u[t * 8 + 1]), c[t]); }
    if (q0 < p.a[2]) ALL for (int t = 0; t < 8; t++) { device half *o = O + (size_t)(p.a[0] + q0) * 2048 + h * 128 + G.x * 64 + t * 8 + fn; o[0] = half(c[t].x / 256); o[1] = half(c[t].y / 256); }
}
// divided by 32, because a few patches give products that are too large for half; v_add makes up for it
kernel void v_gate(device half4 *a [[buffer(0)]], device const half4 *b [[buffer(1)]], uint i [[thread_position_in_grid]]) { const float4 x = float4(a[i]); a[i] = half4(clamp(x / (1 + exp(-x)) * float4(b[i]) * (1 / 32.f), -65504.f, 65504.f)); }
// 2 x 2 patches -> one token: every number of the four patches side by side.  a0: patches in a row
kernel void v_merge(device const half *x [[buffer(0)]], device half4 *y [[buffer(1)]], constant Par &p [[buffer(2)]], uint2 i [[thread_position_in_grid]]) {
    const int w = p.a[0], r = i.y / (w / 2) * 2, c = i.y % (w / 2) * 2; const size_t a = (size_t)(r * w + c) * 2048 + i.x, b = a + (size_t)w * 2048; y[(size_t)i.y * 2048 + i.x] = half4(x[a], x[a + 2048], x[b], x[b + 2048]);
}
kernel void v_gelu(device half4 *a [[buffer(0)]], uint i [[thread_position_in_grid]]) { const float4 x = float4(a[i]); a[i] = half4(.5f * x * (1 + tanh(clamp(.7978845608028654f * (x + .044715f * x * x * x), -20.f, 20.f)))); }
