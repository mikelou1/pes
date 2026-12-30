// Part of Sweep: what the processor calculates of the core while the graphics part works on other tokens (Apple M4 and later, whose processor has a matrix unit).
// Only the attention needs its tokens in order. Everything before it (first gate, the matrices of the queries, keys and values) and behind it (output matrix, second gate, router, shared network) belongs to one token alone.
// So the graphics part gets the first half of a step of NT tokens ready made, or gives the second half away, whenever the processor has time for it. Each half is cut into phases and each phase into tasks that any thread can take. Phases with an odd number are for the matrix unit:
//   0 attention's output, rotated   1 output matrix   2 streams   3 down   4 half way   5 up and mix   6 inputs of the next matrices, router   7 those matrices   8 half way through the shared network   9 its second matrix   10 result
// A first half consists of phases 2 to 7, a second half of all of them
#pragma once
struct Front { GB q, b, c, ix; };                                                                 // results of a first half for the graphics part: qkv, z, ab or q, kv, -, index
struct Job {
    std::atomic<uint64_t> st{99ull << 32}; std::atomic<int> left{0}, ready{-1}; bool back = false, busy = false; int l = 0, tile = 0, slot = 0, c0 = 0, n = 0;
    int8_t *A = nullptr, *B = nullptr, *X = nullptr; float *d = nullptr, *x = nullptr, *go = nullptr; std::vector<std::array<float, 4>> f; std::vector<float> t[5], sg; std::vector<int32_t> a[8];
    struct { const Mat *A; float *y; size_t ys; } m[3]; int nm = 0; const Gate *g = nullptr;
};
static constexpr int FK = 4, BK = 4, FJ = 2, BJ = 2; Front fr[FK]; GB bg[BK]; Job jf[FJ], jb[BJ];      // FJ and BJ: so many halves at the same time, because the phases of one leave threads without work
static constexpr int AHEAD = 3; bool shares = false;
static bool few(const Mat *A) { return A && A->b < 8 && A->S == 1; } static bool gate_ok(const Gate &g) { return g.dn->b < 8 && few(g.up); }
bool front_(int l) const { const Lay &y = N.L[l]; return shares && l && !y.kp && gate_ok(y.a) && (y.lin ? few(y.qkv) && few(y.z) && y.ab->b == 8 : few(y.q) && few(y.kv) && (!N.IG || few(y.ix))); }
bool back_(int l) const { const Lay &y = N.L[l]; return shares && gate_ok(y.m) && few(y.out) && few(y.gu) && few(y.sd) && y.rt->b == 8; }
void smem() {
    const size_t n = NT; for (auto &m : fr) { m.q = dev((n + 3) * H4 * 4); m.b = dev(n * 4096 * 4); m.c = dev(n * 64 * 4); m.ix = dev((n + 3) * 640 * 4); } for (auto &m : bg) m = dev(n * 4096 * 4); if (dry) return; shares = true;
    for (Job *j : {jf, jf + 1, jb, jb + 1}) { j->A = big<int8_t>(n * H4); j->B = big<int8_t>(n * 256); j->X = big<int8_t>(n * HD); j->d = big<float>(n * 1024); j->x = big<float>(n * HD); j->f.resize(n); j->sg.resize(n); for (auto &x : j->t) x.assign(n + 16, 0); for (auto &x : j->a) x.assign(n + 16, 0); } for (Job &j : jb) j.back = true; }
static int tasks(const Mat &A) { return (A.R / 16 + 15) / 16; }
int count(const Job &j, int ph) const { const Lay &y = N.L[j.l]; if (!(ph & 1)) return (j.n + 15) / 16; if (ph == 1) return tasks(*y.out); if (ph == 3) return j.g->dn->S; if (ph == 5) return 8; if (ph == 9) return tasks(*y.sd); int k = 0; for (int i = 0; i < j.nm; i++) k += tasks(*j.m[i].A); return k; }
void begin(Job &j, int l, int tile, int slot, int c0, int n) {
    const Lay &y = N.L[l]; j.l = l; j.tile = tile; j.slot = slot; j.c0 = c0; j.n = n; j.g = j.back ? &y.m : &y.a; const auto p = [&](const GB &b, size_t o = 0) { return (float *)ga.at(b.at(o)); }; const size_t r3 = 3 * 640 * 4;
    if (j.back) { j.go = p(bg[slot]); j.m[0] = {y.gu, j.d, 1024}; j.nm = 1; } else if (y.lin) { j.m[0] = {y.qkv, p(fr[slot].q, (size_t)3 * H4 * 4), H4}; j.m[1] = {y.z, p(fr[slot].b), 4096}; j.nm = 2; } else { j.m[0] = {y.q, p(fr[slot].q), H4}; j.m[1] = {y.kv, p(fr[slot].b), 1024}; j.nm = 2; if (N.IG) j.m[j.nm++] = {y.ix, p(fr[slot].ix, r3), 640}; }
    const int ph = j.back ? 0 : 2; j.left = count(j, ph); j.st.store((uint64_t)ph << 32, std::memory_order_release); }
int step(Job &j, bool fast) {                                                                     // one task, if there is one: number of its phase + 1
    const uint64_t s0 = j.st.load(std::memory_order_acquire); const int q = s0 >> 32; if (q > 10 || (int)(uint32_t)s0 >= count(j, q) || (q & 1 && !fast)) return 0;
    const uint64_t s = j.st.fetch_add(1, std::memory_order_acq_rel); const int ph = s >> 32, i = (uint32_t)s; if (ph > 10 || i >= count(j, ph)) return 0; task(j, ph, i);
    if (j.left.fetch_sub(1, std::memory_order_acq_rel) == 1) { if (ph == (j.back ? 10 : 7)) { j.st.store(99ull << 32); if (j.back) route(j.l, j.c0, j.c0 + j.n); j.ready.store(j.tile, std::memory_order_release); } else { j.left = count(j, ph + 1); j.st.store((uint64_t)(ph + 1) << 32, std::memory_order_release); } } return ph + 1; }
// blocks [r0, r0 + nb) of 16 rows of a matrix (segment seg of its columns) for all tokens of a job
void mul_(const Mat &A, int seg, int r0, int nb, const int8_t *in, int n, const int32_t *add, const float *ts, float *y, size_t ys) const { uint8_t *w = scratch(); const int nv = A.C / A.S / 4; alignas(64) float S[32 * 16]; for (int r = 0; r < nb; r++) { unpack_q(A, A.c + (size_t)(seg * (A.R / 16) + r0 + r) * A.blk(), nv, w + (size_t)r * nv * 64); for (int k = 0; k < 16; k++) S[r * 16 + k] = A.sc[(r0 + r) * 16 + k] * A.unit; } sme_core(w, nb, nv, in + (size_t)seg * nv * 64, (size_t)A.C * 16, n, add, ts, S, y, ys); }
void mul_(const Mat &A, int i, const int8_t *in, const Job &j, int k, float *y, size_t ys) const { mul_(A, 0, i * 16, std::min(16, A.R / 16 - i * 16), in, j.n, j.a[k].data(), j.t[k].data(), y + i * 256, ys); }
void task(Job &j, int ph, int i) {
    const Lay &y = N.L[j.l]; const Gate &g = *j.g; const int a = i * 16, M = std::min(16, j.n - a); static thread_local Vec8 v[16], vg[16]; const Vec8 *pv[16]; const int8_t *q[16]; float *py[16]; int8_t *b = (int8_t *)scratch();
    const auto in = [&](int m, const float *r, int C, int k, Vec8 &o, bool own = true) { if (own) o.q = b + (size_t)m * C; q[m] = o.q; round8(r, C, o); j.t[k][a + m] = o.s[0]; int32_t t = 0; for (int e = 0; e < C / 128; e++) t += o.sum[e]; j.a[k][a + m] = -128 * t; };
    switch (ph) {
    case 0: for (int m = 0; m < M; m++) { alignas(64) float r[4096]; rotate(j.go + (size_t)(a + m) * 4096, N.s4096, r, 4096); in(m, r, 4096, 4, v[m]); } sgroup(q, M, 4096, j.A + (size_t)a * 4096); return;
    case 1: mul_(*y.out, i, j.A, j, 4, j.x, HD); return;
    case 2: { const float *w = (const float *)ga.at((j.back ? IA : INJ).at()); float *o = (float *)ga.at((j.back ? INJ : IA).at()), *n0 = (float *)scratch(256), *r = (float *)scratch(320); const int S = g.dn->S, sg = H4 / 128 / S;
        for (int m = 0; m < M; m++) { const int c = j.c0 + a + m; float *h = hy(c), part[4] = {}; const float *d = j.back ? j.x + (size_t)(a + m) * HD : mo(c); for (int s = 0; s < 4; s++) { float *x = h + s * HD; Net::add1(x, d, w[(size_t)c * 4 + s]); j.f[a + m][s] = 1 / std::sqrt(dotf(x, x, HD) / HD + 1e-6f); Net::rms(x, g.w1 + s * HD, n0 + s * HD, HD); for (int k = 0; k < 4; k++) part[k] += doth(n0 + s * HD, g.iw + k * H4 + s * HD, HD); }
            for (int k = 0; k < 4; k++) o[(size_t)c * 4 + k] = 2 / (1 + std::exp(-part[k] / 4)); rotate(n0, N.s8192, r, H4); v[m].q = b + (size_t)m * H4; q[m] = v[m].q; round8(r, H4, v[m]); j.t[0][a + m] = v[m].s[0]; for (int s = 0; s < S; s++) { int32_t t = 0; for (int k = 0; k < sg; k++) t += v[m].sum[s * sg + k]; j.a[s][a + m] = -128 * t; } }
        sgroup(q, M, H4, j.A + (size_t)a * H4); return; }
    case 3: mul_(*g.dn, i, 0, g.dn->R / 16, j.A, j.n, j.a[i].data(), j.t[0].data(), j.d + i * 256, 1024); return;
    case 4: for (int m = 0; m < M; m++) { float *x = j.d + (size_t)(a + m) * 1024; for (int k = 0; k < 256; k += 16) { F t = _mm512_loadu_ps(x + k); for (int s = 1; s < g.dn->S; s++) t = _mm512_add_ps(t, _mm512_loadu_ps(x + s * 256 + k)); _mm512_storeu_ps(x + k, silu512(_mm512_mul_ps(t, _mm512_set1_ps(.25f)))); } alignas(64) float r[256]; rotate(x, N.s256, r, 256); in(m, r, 256, 4, v[m]); } sgroup(q, M, 256, j.B + (size_t)a * 256); return;
    case 5: { float *u = (float *)scratch(512); for (int s = 0; s < 4; s++) mul_(*g.up, 0, (s * HD + i * 256) / 16, 16, j.B, j.n, j.a[4].data(), j.t[4].data(), u + s * 256, 1024);
        for (int m = 0; m < j.n; m++) { const float *h = hy(j.c0 + m) + i * 256, *w = g.w1 + i * 256, *z = u + (size_t)m * 1024; float *x = j.x + (size_t)m * HD + i * 256; for (int k = 0; k < 256; k += 16) { F t = _mm512_setzero_ps(); for (int s = 0; s < 4; s++) t = _mm512_fmadd_ps(sig512(_mm512_loadu_ps(z + s * 256 + k)), _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(h + s * HD + k), _mm512_set1_ps(j.f[m][s])), _mm512_loadu_ps(w + s * HD + k)), t); _mm512_storeu_ps(x + k, _mm512_mul_ps(t, _mm512_set1_ps(.25f))); } } return; }
    case 6: { const bool wide = j.back || y.lin; const Mat *G = j.back ? y.rt : y.ab; int8_t *bg_ = b + 16 * HD; float *yr = (float *)scratch(512); const F f = _mm512_set1_ps(1 / std::sqrt((float)HD));
        for (int m = 0; m < M; m++) { alignas(64) float r[HD]; const int c = j.c0 + a + m; const float *x = j.x + (size_t)(a + m) * HD; rotate(x, N.s2048, r, HD); in(m, r, HD, 4, j.back ? vm[c] : v[m], !j.back); if (wide) { vg[m].q = bg_ + m * HD; round8(x, HD, vg[m], true); pv[m] = &vg[m]; }
            if (j.back) { uint16_t *h = (uint16_t *)ga.at(VXg.at()) + (size_t)c * HD; for (int k = 0; k < HD; k += 16) _mm256_storeu_si256((__m256i *)(h + k), _mm512_cvtps_ph(_mm512_mul_ps(f, _mm512_load_ps(r + k)), _MM_FROUND_TO_NEAREST_INT)); j.sg[a + m] = 1 / (1 + std::exp(-dotf(x, y.sg, HD))); py[m] = yr + m * 512; } else if (wide) py[m] = (float *)ga.at(fr[j.slot].c.at()) + (size_t)(a + m) * 64; }
        sgroup(q, M, HD, j.X + (size_t)a * HD); if (wide) for (int k = 0; k < G->nb(); k++) mat_block(*G, k, M, pv, py); if (j.back) for (int m = 0; m < M; m++) picks(j.l, j.c0 + a + m, yr + m * 512); return; }
    case 7: { int k = 0; while (i >= tasks(*j.m[k].A)) i -= tasks(*j.m[k++].A); mul_(*j.m[k].A, i, j.X, j, 4, j.m[k].y, j.m[k].ys); return; }
    case 8: for (int m = 0; m < M; m++) { v[m].q = b + m * 512; q[m] = v[m].q; middle(j.d + (size_t)(a + m) * 1024, v[m]); j.t[4][a + m] = v[m].s[0]; int32_t t = 0; for (int e = 0; e < 4; e++) t += v[m].sum[e]; j.a[4][a + m] = -128 * t; } sgroup(q, M, 512, j.X + (size_t)a * 512); return;
    case 9: mul_(*y.sd, i, j.X, j, 4, j.x, HD); return;
    default: for (int m = 0; m < M; m++) { float *o = mo(j.c0 + a + m); const float *x = j.x + (size_t)(a + m) * HD; const F s = _mm512_set1_ps(j.sg[a + m]); for (int k = 0; k < HD; k += 16) _mm512_storeu_ps(o + k, _mm512_mul_ps(s, _mm512_loadu_ps(x + k))); } }
}
