// The model itself: Qwen4-35B-A3B and its guessing head, for up to NM neighbouring tokens per pass. The weights are read once per pass, for all tokens together.
#pragma once
#include "../kernels/matrix.h"
static const int HD = 2048, H4 = 8192, NM = 20, RG = 32, QL = 40, FOLD = 6;                                  // RG: positions remembered for the convolutions and the open updates of the linear attention
static double PH[40]; static double PT = 0; static inline void mk(int i) { const double t = now_ms(); PH[i] += t - PT; PT = t; }
static const char *PN[40] = {"other", "gate: norm+rotate", "gate: down", "gate: silu+rotate", "gate: up", "gate: mix+rotate", "qkv,z,ab", "decay", "delta heads", "attend", "rotate out", "out", "router", "experts gu", "experts mid", "experts down", "ngram / packing", "keys / picks", "q,kv,ix", "output layer", "sum of experts", "guess cells", "gate: rotate"};
struct Gate { int sd = 0, su = 0; const float *w1; const Mat *dn, *up; const uint16_t *iw; };
struct Lay { bool lin = false; int st[7]; Gate a, m; const Mat *qkv = 0, *z = 0, *out = 0, *ab = 0, *q = 0, *kv = 0, *ix = 0, *gu = 0, *sd = 0, *rt = 0, *kp = 0, *vp = 0; const float *cw = 0, *Al = 0, *dt = 0, *nw = 0, *qn = 0, *kn = 0, *sg = 0, *lb = 0, *nk = 0, *nq = 0, *nc = 0, *pw = 0; float rms = 1; int li = 0, fi = 0; };
struct Pair { const float *x; int m, l, slot; float *gu, *y; Vec8 h; float len = 0; };                             // one expert for one token
struct Use { int key = 0, fin = 0; bool wt = false; std::vector<std::pair<int, int>> who; Exp e; int p0 = 0; std::vector<const Vec8 *> vx; std::vector<const Vec8 *> vh; std::vector<float *> pg, py; int layer = 0; };
struct Tm { double core = 0, policy = 0, experts = 0, wait = 0, head = 0, guess = 0, rows = 0, small = 0; };
struct Net {
    bool live = false;       // the program's own router picks the experts (otherwise: the recorded picks of the original model)
    bool nomtp = false;      // methods that run faster without guesses do not keep the guessing head in RAM
    Store W; Lay L[QL + 1]; Gate mix, mmix; const Mat *head, *cells, *fe, *fh; const float *s8192, *s4096, *s2048, *s512, *s256, *ne, *nh, *crad; const int *cn, *cs, *hid; Lut lut[QL + 1][8][2];
    // working memory of a pass
    float *hy, *nm, *xx, *yd, *yu, *yz, *yab, *yq, *ykv, *yix, *go, *yo, *yr, *gg, *shg, *shy, *mo, *zz, *tmp; int8_t *qa, *qb, *qx, *qg, *qo, *qs, *qz, *qp; Vec8 va[NM], vb[NM], vx[QL + 1][NM], vg[NM], vo[NM], vs[NM], vz[NM]; float inj[NM][4], injm[QL + 1][NM][4], gw[QL + 1][NM][8], sgt[NM], de[NM][32], be[NM][32];
    float *ring, *pring, *uk, *ud, *udc; uint16_t *S16; int bp[QL] = {}; int nlin = 0, TM = 0; float *pg, *py; int8_t *ph; int np = 0, MP = 0; std::vector<Pair> P; size_t ctx = 0; float inv[32]; std::vector<float> ixn; float *ixr = nullptr; bool IG = false;      // ixn: the two norms of the index of every full-attention layer; ixr: raw index keys of the last positions; IG: there is an index (one key per 4 positions)
    Tm tm; std::vector<Split> SPL; std::vector<std::vector<const Mat *>> SM; size_t FAR = 400000; int mixst = 0;
    void fixed(int k, const std::vector<Job> &J) { exec(J, SPL[k], k, FAR); }
    int add_step(std::vector<const Mat *> A) { std::vector<Job> J; for (auto *a : A) J.push_back(jm(*a, 1, nullptr, nullptr)); SPL.emplace_back(); split(J, SPL.back()); SM.push_back(A); return SM.size() - 1; }
    template <class X> X *big(size_t n) { X *p = (X *)huge(n * sizeof(X)); ctx += n * sizeof(X); return p; }
    Gate gate(const std::string &s, bool iw) { Gate g; g.w1 = W.V(s + ".w1"); g.dn = &W.M(s + ".dn"); g.up = &W.M(s + ".up"); g.iw = iw ? (const uint16_t *)W.V(s + ".iw") : nullptr; return g; }
    // The KV cache lies in pieces of the memory of the experts (49,152 bytes each), so that it can grow with the text while experts give up room. One piece holds SP positions of one half of a layer's heads:
    // their keys, their values and, in the first half, the index. In NVFP4, 16 numbers of 4 bits share one scale of 8 bits (5 for the power of two, 3 for the digits after the point)
    static constexpr size_t PC = 49152; bool fp4 = true; int SP = 160, KB = 144, IB = 72, NF = 0; uint8_t *kbase = nullptr; std::vector<int> kt; float S8[256]; uint16_t S8h[256];      // KB, IB: bytes of a key and of an index key; kt: which piece, 2 x NF per SP positions
    void format(bool f) { fp4 = f; SP = f ? 160 : 44; KB = f ? 144 : 512; IB = f ? 72 : 256; }
    uint8_t *kat(int fi, int g, int p) const { return kbase + (size_t)kt[(size_t)(p / SP) * 2 * NF + fi * 2 + g] * PC + (size_t)(p % SP) * KB; }
    uint8_t *iat(int fi, int j) const { return kbase + (size_t)kt[(size_t)(j * 4 / SP) * 2 * NF + fi * 2] * PC + (size_t)2 * SP * KB + (size_t)(j * 4 % SP / 4) * IB; }
    void own(int n) { const int m = (n + SP - 1) / SP * 2 * NF; kbase = big<uint8_t>(m * PC); kt.resize(m); for (int i = 0; i < m; i++) kt[i] = i; }      // for tests without experts in RAM
    void scales() { for (int i = 0; i < 256; i++) { S8[i] = scale8(i); const int e = i / 8 - 5; S8h[i] = e > 0 ? (uint16_t)((i - 40) << 7) : (uint16_t)((8 + i % 8) << 7 >> (1 - e)); } }      // S8h: the same in half precision
    static float scale8(uint32_t b) { const uint32_t u = (b << 20) + (107u << 23); float x; memcpy(&x, &u, 4); return x; }
    void put(const float *x, int n, uint8_t *o) const {
        if (!fp4) { for (int i = 0; i < n; i += 16) _mm256_storeu_si256((__m256i *)(o + i * 2), _mm512_cvtps_ph(_mm512_loadu_ps(x + i), 0)); return; }
        for (int i = 0; i < n / 16; i++, x += 16) { float m = 0; for (int k = 0; k < 16; k++) m = std::max(m, std::fabs(x[k])); m /= 6; uint32_t u; memcpy(&u, &m, 4); const int b = std::min(255, std::max(0, (int)((u + (1u << 19)) >> 20) - (107 << 3))); const float r = 1 / S8[b]; int c[16]; for (int k = 0; k < 16; k++) { const float a = std::fabs(x[k]) * r; c[k] = (a >= .25f) + (a >= .75f) + (a >= 1.25f) + (a >= 1.75f) + (a >= 2.5f) + (a >= 3.5f) + (a >= 5.f) + (x[k] < 0 ? 8 : 0); }
            for (int k = 0; k < 8; k++) o[i * 8 + k] = c[2 * k] | c[2 * k + 1] << 4; o[n / 2 + i] = b; } }
    template <bool Q> F get(const uint8_t *b, int i, int n) const { return Q ? _mm512_mul_ps(nib16(b + i * 8), _mm512_set1_ps(S8[b[n / 2 + i]])) : _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(b + i * 32))); }      // numbers 16 i to 16 i + 15 of n
    static constexpr int PICK = 512;                                                            // texts beyond 2,048 tokens: every token reads the 512 groups of 4 positions that its index likes most, and the positions after the last full group
    void index(const std::string &f, int nf) { FILE *h = fopen(f.c_str(), "rb"); if (!h) { fprintf(stderr, "texts longer than 2,051 tokens need %s\n", f.c_str()); exit(1); } ixn.resize((size_t)nf * 256); if (fread(ixn.data(), 4, ixn.size(), h) != ixn.size()) exit(1); fclose(h); ixr = big<float>((size_t)nf * RG * 128); IG = true; }
    void igroup(const Lay &y, int m, int p) {                                                   // key of a group: mean of its 4 raw keys
        float *raw = &ixr[(size_t)y.fi * RG * 128]; memcpy(raw + (size_t)(p % RG) * 128, yix + m * 640 + 512, 512); if (p % 4 != 3) return; alignas(64) float a[128], k[128]; for (int i = 0; i < 128; i++) { a[i] = 0; for (int j = 0; j < 4; j++) a[i] += raw[(size_t)((p - j) % RG) * 128 + i] / 4; }
        rms(a, &ixn[(size_t)y.fi * 256 + 128], k, 128); rope(k, p - 3); put(k, 128, iat(y.fi, p / 4)); }
    template <bool Q> void likes(int fi, int G, const float (*q)[128], std::pair<float, int> *sc) const {
        for (int g = 0; g < G;) { const uint8_t *k = iat(fi, g); for (const int e = std::min(G, (g * 4 / SP + 1) * SP / 4); g < e; g++, k += IB) { F a[4]; for (auto &x : a) x = _mm512_setzero_ps(); for (int i = 0; i < 8; i++) { const F x = get<Q>(k, i, 128); for (int h = 0; h < 4; h++) a[h] = _mm512_fmadd_ps(x, _mm512_load_ps(q[h] + i * 16), a[h]); } float t = 0; for (auto &x : a) t += std::max(0.f, _mm512_reduce_add_ps(x)); sc[g] = {-t, g}; } } }
    int choose(const Lay &y, int m, int p, std::vector<int> &at) const {                         // positions that token m at place p reads
        const int G = (p + 1) / 4; at.clear(); if (G <= PICK) return 0; static thread_local std::vector<std::pair<float, int>> sc; sc.resize(G); alignas(64) float q[4][128]; for (int h = 0; h < 4; h++) { rms(yix + m * 640 + h * 128, &ixn[(size_t)y.fi * 256], q[h], 128); rope(q[h], p); }
        if (fp4) likes<true>(y.fi, G, q, sc.data()); else likes<false>(y.fi, G, q, sc.data());
        std::nth_element(sc.begin(), sc.begin() + PICK, sc.end()); std::sort(sc.begin(), sc.begin() + PICK, [](auto &a, auto &b) { return a.second < b.second; }); for (int i = 0; i < PICK; i++) for (int j = 0; j < 4; j++) at.push_back(sc[i].second * 4 + j); for (int j = G * 4; j <= p; j++) at.push_back(j); return at.size(); }
    // The positions that the N tokens from place p0 on read: the same as choose() for each of them, but every core takes short stretches of the index for all tokens.
    // It keeps the best PICK of a stretch; least: the worst of the best PICK of any stretch so far. Nothing below it can be chosen
    std::vector<std::pair<float, int>> kept[NM];
    template <bool Q> void rank(int fi, int a, int e, int N, const int *G, const float (*q)[4][128], std::pair<float, int> (*sc)[1024]) const {
        for (int g = a; g < e;) { const uint8_t *k = iat(fi, g); for (const int z = std::min(e, (g * 4 / SP + 1) * SP / 4); g < z; g++, k += IB) { alignas(64) float x[128];
#ifdef __aarch64__
            if (Q) { const Nib c; nib_row(c, k, 128, 64, (const float16_t *)S8h, x); } else
#endif
            for (int i = 0; i < 8; i++) _mm512_store_ps(x + i * 16, get<Q>(k, i, 128));
            for (int m = 0; m < N; m++) if (g < G[m]) {
#ifdef __aarch64__
                const float t = vaddvq_f32(vmaxq_f32(dot4<128, 128>(x, q[m][0]), vdupq_n_f32(0)));
#else
                float t = 0; for (int h = 0; h < 4; h++) { F s = _mm512_setzero_ps(); for (int i = 0; i < 8; i++) s = _mm512_fmadd_ps(_mm512_load_ps(x + i * 16), _mm512_load_ps(q[m][h] + i * 16), s); t += std::max(0.f, _mm512_reduce_add_ps(s)); }
#endif
                sc[m][g - a] = {-t, g}; } } } }
#ifdef __aarch64__
    // Long texts. First a rough score of every group with whole numbers; groups far below the last thresholds of this layer are dropped at once. A count of the scores shows between which two values the
    // PICKth best lies. What is clearly above is chosen. Only groups so close to it that the rounding of the question could change the choice get their exact score. The error of a rough score spreads
    // over 128 numbers and 4 heads: BAND x the largest possible one is more than four times what is usual
    static constexpr int ROUGH = 4096, WIDE = 512; static constexpr float BAND = .2f, FLOOR = .68f; struct Hit { float s; int g; }; struct Hits { Hit *p = nullptr; size_t n = 0; void room(size_t m) { if (m > n) { free(p); p = (Hit *)malloc((n = m * 5 / 4) * sizeof(Hit)); } } } rl[NM], near_[NM];
    std::vector<uint64_t> on[NM]; std::vector<int> some[NM]; std::vector<uint32_t> bins; std::vector<float> low, klen;      // some: how many groups of a stretch are still possible; low: last threshold of a layer; klen: length of its index keys
    template <int M> void roughs(int fi, int a, int e, const Ask8 *const *Q, float (*o)[WIDE + 8]) const {
        const Nib c; int i = 0; for (int g = a; g < e;) { const uint8_t *k = iat(fi, g); const int z = std::min(e, (g * 4 / SP + 1) * SP / 4); if (z < e) { const uint8_t *w = iat(fi, z); for (int b = 0; b < SP / 4 * IB; b += 128) _mm_prefetch((const char *)(w + b), _MM_HINT_T0); }      // the next stretch lies somewhere else
            for (; g < z; g += 2, i += 2, k += 2 * IB) { const bool two = g + 1 < z; float32x4_t r[M][2]; dot8<128, M>(c, k, two ? k + IB : k, S8, Q, r);
            for (int m = 0; m < M; m++) { const float32x4_t u = vpaddq_f32(vmaxq_f32(r[m][0], vdupq_n_f32(0)), vmaxq_f32(r[m][1], vdupq_n_f32(0))); vst1_f32(o[m] + i, vget_low_f32(vpaddq_f32(u, u))); } i -= !two; } } }
    void search8(int fi, int N, const int *G, int most, int p0, const float (*q)[4][128]) {
        static constexpr int BINS = 256; static Ask8 A[NM]; static std::atomic<int> cn[NM], sure[NM]; int at[NM], n = 0; float top[NM], end[NM], band[NM]; const int c = (most + WIDE - 1) / WIDE;
        if ((int)low.size() < NF) { low.assign(NF, 0); klen.resize(NF); for (int f = 0; f < (int)ixn.size() / 256; f++) { double t = 0; for (int i = 0; i < 128; i++) { const double w = ixn[(size_t)f * 256 + 128 + i]; t += w * w; } klen[f] = 1.1f * std::sqrt(t); } } bins.resize((size_t)TP.T * NM * BINS);
        for (int m = 0; m < N; m++) if (G[m]) { ask8(q[m][0], 128, 128, A[m]); band[m] = 2 * BAND * A[m].err * klen[fi]; rl[m].room((size_t)c * WIDE); near_[m].room((size_t)c * WIDE); some[m].resize(c); on[m].assign(c * WIDE / 64, 0); cn[m] = sure[m] = 0; at[n++] = m; }
        for (float fl = low[fi] > 0 ? low[fi] * FLOOR : -1; n; fl = -1) { const Ask8 *Q[NM]; for (int m = 0; m < n; m++) Q[m] = &A[at[m]]; const float per = BINS / (fl * 1.5f);      // a second time without a floor for tokens that found too little
            spread(c, [&](int i, int th) { const int a = i * WIDE, e = std::min(most, a + WIDE); alignas(64) float s[3][WIDE + 8]; Hit v[WIDE + 4];
                for (int m = 0; m < n; m += 3) { const int k = std::min(3, n - m); if (k == 1) roughs<1>(fi, a, e, Q + m, s); else if (k == 2) roughs<2>(fi, a, e, Q + m, s); else roughs<3>(fi, a, e, Q + m, s);
                    for (int j = 0; j < k; j++) { const int t = at[m + j], z = std::min(e, G[t]) - a; const float *x = s[j]; int u = 0; for (int g = 0; g < z; g += 4) { if (vmaxvq_f32(vld1q_f32(x + g)) < fl) continue; for (int b = g; b < g + 4; b++) { v[u] = {x[b], a + b}; u += x[b] >= fl; } } while (u && v[u - 1].g >= a + z) u--;
                        if (fl > 0) { uint32_t *h = &bins[((size_t)th * NM + t) * BINS]; for (int b = 0; b < u; b++) h[std::min(BINS - 1, (int)((v[b].s - fl) * per))]++; } std::copy(v, v + u, rl[t].p + a); some[t][i] = u; } } });
            int k = 0; for (int m = 0; m < n; m++) { const int t = at[m]; if (fl > 0) { uint32_t h[BINS] = {}; for (int x = 0; x < TP.T; x++) { uint32_t *b = &bins[((size_t)x * NM + t) * BINS]; for (int i = 0; i < BINS; i++) h[i] += b[i]; memset(b, 0, BINS * 4); }
                    int got = 0, i = BINS; while (i > 0 && got < PICK) got += h[--i]; end[t] = fl + i / per; top[t] = i == BINS - 1 ? 1e30f : fl + (i + 1) / per; if (got < PICK || end[t] - band[t] < fl) at[k++] = t; }
                else { std::vector<float> w; for (int i = 0; i < c; i++) for (int j = 0; j < some[t][i]; j++) w.push_back(rl[t].p[i * WIDE + j].s); std::nth_element(w.begin(), w.begin() + PICK - 1, w.end(), std::greater<float>()); end[t] = top[t] = w[PICK - 1]; } } n = k; }
        spread(c, [&](int i, int) { const Nib nb; for (int m = 0; m < N; m++) if (G[m]) { const Hit *C = rl[m].p + i * WIDE; const float hi = top[m] + band[m], lo = end[m] - band[m]; uint64_t *o = on[m].data(); Hit U[WIDE]; int u = 0, k = 0;
                for (int j = 0; j < some[m][i]; j++) if (C[j].s > hi) { o[C[j].g >> 6] |= 1ull << (C[j].g & 63); k++; } else if (C[j].s >= lo) U[u++] = C[j];
                for (int j = 0; j < u; j++) { if (j + 6 < u) { const char *w = (const char *)iat(fi, U[j + 6].g); _mm_prefetch(w, _MM_HINT_T0); _mm_prefetch(w + IB - 1, _MM_HINT_T0); } alignas(64) float x[128]; nib_row(nb, iat(fi, U[j].g), 128, 64, (const float16_t *)S8h, x); U[j].s = vaddvq_f32(vmaxq_f32(dot4<128, 128>(x, q[m][0]), vdupq_n_f32(0))); }
                if (k) sure[m].fetch_add(k, std::memory_order_relaxed); if (u) std::copy(U, U + u, near_[m].p + cn[m].fetch_add(u, std::memory_order_relaxed)); } });
        each(N, [&](int m) { if (!G[m]) return; Hit *U = near_[m].p; uint64_t *o = on[m].data(); const int need = PICK - sure[m]; if (need > 0) { std::nth_element(U, U + need - 1, U + cn[m], [](const Hit &a, const Hit &b) { return a.s > b.s || (a.s == b.s && a.g < b.g); }); for (int i = 0; i < need; i++) o[U[i].g >> 6] |= 1ull << (U[i].g & 63); }
            auto &at = sel[m]; const int p = p0 + m; at.resize(PICK * 4 + p + 1 - G[m] * 4); int *r = at.data(); for (size_t w = 0; w < on[m].size(); w++) for (uint64_t x = o[w]; x; x &= x - 1) { const int g = (w * 64 + __builtin_ctzll(x)) * 4; for (int j = 0; j < 4; j++) *r++ = g + j; } for (int j = G[m] * 4; j <= p; j++) *r++ = j; });
        float l = 1e30f; for (int m = 0; m < N; m++) if (G[m]) l = std::min(l, end[m]); low[fi] = l; }
#endif
    void search(const Lay &y, int N, int p0) {
        typedef std::pair<float, int> S; alignas(64) static float q[NM][4][128]; static std::atomic<float> least[NM]; static std::atomic<bool> busy[NM]; int G[NM], most = 0;
        for (int m = 0; m < N; m++) { G[m] = (p0 + m + 1) / 4; if (G[m] <= PICK) G[m] = 0; most = std::max(most, G[m]); sel[m].clear(); kept[m].clear(); least[m] = 1; if (G[m]) for (int h = 0; h < 4; h++) { rms(yix + m * 640 + h * 128, &ixn[(size_t)y.fi * 256], q[m][h], 128); rope(q[m][h], p0 + m); } }
#ifdef __aarch64__
        if (fp4 && most > ROUGH) { search8(y.fi, N, G, most, p0, q); return; }
#endif
        { const int W = most > 16384 ? 1024 : most > 4096 ? 512 : 128; spread((most + W - 1) / W, [&](int c, int) { static thread_local S sc[NM][1024]; const int a = c * W, e = std::min(most, a + W); if (fp4) rank<true>(y.fi, a, e, N, G, q, sc); else rank<false>(y.fi, a, e, N, G, q, sc);
            for (int m = 0; m < N; m++) { S *s = sc[m]; const float l = least[m].load(std::memory_order_relaxed); int n = 0; for (int i = 0; i < std::min(e, G[m]) - a; i++) { s[n] = s[i]; n += s[i].first <= l; }
                if (n > PICK) { std::nth_element(s, s + PICK - 1, s + n); n = PICK; for (float o = l; s[PICK - 1].first < o && !least[m].compare_exchange_weak(o, s[PICK - 1].first, std::memory_order_relaxed);); }
                if (!n) continue; while (busy[m].exchange(true, std::memory_order_acquire)) _mm_pause(); auto &k = kept[m]; k.insert(k.end(), s, s + n);
                if (k.size() >= 3 * PICK) { std::nth_element(k.begin(), k.begin() + PICK - 1, k.end()); k.resize(PICK); const float w = k[PICK - 1].first; for (float o = least[m]; w < o && !least[m].compare_exchange_weak(o, w, std::memory_order_relaxed);); } busy[m].store(false, std::memory_order_release); } }); }
        each(N, [&](int m) { if (!G[m]) return; auto &k = kept[m]; std::nth_element(k.begin(), k.begin() + PICK - 1, k.end()); int g[PICK]; for (int i = 0; i < PICK; i++) g[i] = k[i].second; std::sort(g, g + PICK);
            auto &at = sel[m]; at.resize(PICK * 4 + p0 + m + 1 - G[m] * 4); int *o = at.data(); for (const int x : g) for (int j = 0; j < 4; j++) *o++ = x * 4 + j; for (int j = G[m] * 4; j <= p0 + m; j++) *o++ = j; }); }
    std::vector<int> sel[NM];
    void init(const std::string &d, int TM_) {
        TM = TM_; W.load(d + "/core"); if (!nomtp) W.load(d + "/mtp"); int nf = 0;
        for (int l = 0; l <= QL - (int)nomtp; l++) { Lay &y = L[l]; const std::string n = "l" + std::to_string(l) + "."; y.lin = W.m.count(n + "qkv"); y.a = gate(n + "a", true); y.m = gate(n + "m", true); y.out = &W.M(n + "out"); y.gu = &W.M(n + "gu"); y.sd = &W.M(n + "sd"); y.rt = &W.M(n + "rt"); y.sg = W.V(n + "sg"); y.lb = W.V(n + "lb"); y.rms = W.V(n + "rms")[0];
            if (y.lin) { y.li = nlin++; y.qkv = &W.M(n + "qkv"); y.z = &W.M(n + "z"); y.ab = &W.M(n + "ab"); y.cw = W.V(n + "cw"); y.Al = W.V(n + "Al"); y.dt = W.V(n + "dt"); y.nw = W.V(n + "nw"); } else { y.fi = nf++; y.q = &W.M(n + "q"); y.kv = &W.M(n + "kv"); y.ix = &W.M(n + "ix"); y.qn = W.V(n + "qn"); y.kn = W.V(n + "kn"); }
            if (W.m.count(n + "kp")) { y.kp = &W.M(n + "kp"); y.vp = &W.M(n + "vp"); y.nk = W.V(n + "nk"); y.nq = W.V(n + "nq"); y.nc = W.V(n + "nc"); y.pw = W.V(n + "pw"); } }
        for (int l = 0; l < QL; l++) { Lay &y = L[l]; if (y.kp) y.st[0] = add_step({y.kp, y.vp}); y.a.sd = add_step({y.a.dn}); y.a.su = add_step({y.a.up}); y.st[1] = y.lin ? add_step({y.qkv, y.z, y.ab}) : add_step({y.q, y.kv, y.ix}); y.st[2] = add_step({y.out}); y.m.sd = add_step({y.m.dn}); y.m.su = add_step({y.m.up}); y.st[3] = add_step({y.rt, y.gu}); }
        mix = gate("mix", false); mix.sd = add_step({mix.dn}); mix.su = add_step({mix.up}); mixst = SM.size(); if (!nomtp) { mmix = gate("mmix", false); fe = &W.M("fe"); fh = &W.M("fh"); ne = W.V("ne"); nh = W.V("nh"); } head = &W.M("head"); cells = &W.M("cells"); crad = W.V("cell_rad"); cn = (const int *)W.V("cell_n"); cs = (const int *)W.V("cell_s"); hid = (const int *)W.V("head_id"); s8192 = W.V("sign8192"); s4096 = W.V("sign4096"); s2048 = W.V("sign2048"); s512 = W.V("sign512"); s256 = W.V("sign256");
        std::vector<float> t(QL * 8 * 2 * 4 * 32); FILE *f = fopen((d + "/luts.bin").c_str(), "rb"); if (!f || fread(t.data(), 4, t.size(), f) != t.size()) exit(1); fclose(f); for (int l = 0; l < QL; l++) for (int e = 0; e < 8; e++) for (int m = 0; m < 2; m++) mk_lut(&t[(((size_t)l * 8 + e) * 2 + m) * 128], lut[l][e][m]);
        float u[128] = {}; f = fopen((d + "/mtp_lut.bin").c_str(), "rb"); if (!f || fread(u, 4, 32, f) != 32) exit(1); fclose(f); for (int L_ = 1; L_ < 4; L_++) memcpy(u + L_ * 32, u, 128); for (int e = 0; e < 8; e++) for (int m = 0; m < 2; m++) mk_lut(u, lut[QL][e][m]);
        for (auto p : {&hy, &nm, &yu, &yq, &tmp}) *p = big<float>(NM * H4); for (auto p : {&xx, &yo, &shy, &mo, &zz}) *p = big<float>(NM * HD); yd = big<float>(NM * 1024); yz = big<float>(NM * 4096); go = big<float>(NM * 4096); gg = big<float>(NM * 4096); yab = big<float>(NM * 64); ykv = big<float>(NM * 1024); yix = big<float>(NM * 640); yr = big<float>(NM * 512); shg = big<float>(NM * 1024);
        qa = big<int8_t>(NM * H4); qb = big<int8_t>(NM * 256); qx = big<int8_t>((size_t)(QL + 1) * NM * HD); qg = big<int8_t>(NM * HD); qo = big<int8_t>(NM * 4096); qs = big<int8_t>(NM * 512); qz = big<int8_t>(NM * HD);
        for (int m = 0; m < NM; m++) { va[m].q = qa + m * H4; vb[m].q = qb + m * 256; vg[m].q = qg + m * HD; vo[m].q = qo + m * 4096; vs[m].q = qs + m * 512; vz[m].q = qz + m * HD; for (int l = 0; l <= QL; l++) vx[l][m].q = qx + ((size_t)l * NM + m) * HD; }
        ring = big<float>((size_t)nlin * RG * H4); pring = big<float>(RG * H4); uk = big<float>((size_t)nlin * RG * 2048); ud = big<float>((size_t)nlin * RG * 4096); udc = big<float>((size_t)nlin * RG * 32); S16 = big<uint16_t>((size_t)nlin * 32 * 128 * 128); NF = nf; scales(); if (TM > 2051) index(d + "/index.bin", nf - (int)!nomtp);
        MP = NM * 8 * 8; pg = big<float>((size_t)MP * 1024); py = big<float>((size_t)MP * HD); ph = big<int8_t>((size_t)MP * 512); P.resize(MP); for (int i = 0; i < MP; i++) { P[i].gu = pg + (size_t)i * 1024; P[i].y = py + (size_t)i * HD; P[i].h.q = ph + (size_t)i * 512; } for (int i = 0; i < 32; i++) inv[i] = 1.f / std::pow(1e7f, 2 * i / 64.f);
    }
    void lists() {                                                                              // for every thread: what it reads in one pass, in order (without the experts)
        TP.run([&](int t) { Ahead &h = TP.ah[t]; h.s.clear(); h.step.clear(); for (size_t k = 0; k < SM.size(); k++) { h.step.push_back(h.s.size()); std::vector<Job> J; for (auto *a : SM[k]) J.push_back(jm(*a, 1, nullptr, nullptr)); segs(J, SPL[k], t, h.s); for (int l = 0; l < QL; l++) if (L[l].lin && L[l].st[1] == (int)k) h.s.push_back({(const uint8_t *)(S16 + (size_t)L[l].li * 32 * 16384 + (size_t)(32 * t / TP.T) * 16384), (size_t)(32 * (t + 1) / TP.T - 32 * t / TP.T) * 32768}); } h.sum.clear(); size_t u = 0; for (auto &x : h.s) { h.sum.push_back(u); u += x.n; } h.si = h.s.size(); });
    }
    void begin() { TP.run([&](int t) { Ahead &h = TP.ah[t]; if (h.s.empty()) return; h.di = h.d.size(); h.si = h.sat = 0; h.lim = FAR; }); }      // called while the other threads wait: they start fetching the first matrices
    void reset() { memset(S16, 0, (size_t)nlin * 32 * 128 * 128 * 2); memset(bp, 0, sizeof bp); }
    static void rms(const float *x, const float *w, float *y, int n) { const float r = 1 / std::sqrt(dotf(x, x, n) / n + 1e-6f); const F q = _mm512_set1_ps(r); for (int k = 0; k < n; k += 16) _mm512_storeu_ps(y + k, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + k), q), _mm512_loadu_ps(w + k))); }
    // the four streams -> one input (gate), and how much of the layer's output each stream gets
    template <class A, class B> void gated(const Gate &g, int N, A &&pre, B &&post, float (*ij)[4], bool st = true, bool has_pre = true) {
        static float part[NM][4][4]; mk(0);
        // a token stays on one core for all its small steps: moving its numbers from core to core costs more than the arithmetic
        const bool split4 = !TP.even && N <= 8;                                                  // few tokens: the four streams of a token go to different cores
        if (split4) {
            each(N * 4, [&](int i) { const int m = i / 4, s = i % 4; if (has_pre) pre(m, s); float *h = hy + (size_t)m * H4 + s * HD, *n = nm + (size_t)m * H4 + s * HD; rms(h, g.w1 + s * HD, n, HD); if (g.iw) for (int q = 0; q < 4; q++) part[m][s][q] = doth(n, g.iw + q * H4 + s * HD, HD); rotate(n, s8192 + s * HD, tmp + (size_t)m * H4 + s * HD, HD); });
            each(N, [&](int m) { float *r = tmp + (size_t)m * H4; for (int k = 0; k < HD; k += 16) { const F a = _mm512_loadu_ps(r + k), b = _mm512_loadu_ps(r + HD + k), c = _mm512_loadu_ps(r + 2 * HD + k), d = _mm512_loadu_ps(r + 3 * HD + k), p = _mm512_add_ps(a, b), q = _mm512_sub_ps(a, b), u = _mm512_add_ps(c, d), v = _mm512_sub_ps(c, d); _mm512_storeu_ps(r + k, _mm512_add_ps(p, u)); _mm512_storeu_ps(r + HD + k, _mm512_add_ps(q, v)); _mm512_storeu_ps(r + 2 * HD + k, _mm512_sub_ps(p, u)); _mm512_storeu_ps(r + 3 * HD + k, _mm512_sub_ps(q, v)); }
                round8(r, H4, va[m]); if (g.iw) for (int q = 0; q < 4; q++) ij[m][q] = 2 / (1 + std::exp(-(part[m][0][q] + part[m][1][q] + part[m][2][q] + part[m][3][q]) / 4)); }); mk(1);
        } else {
        each(N, [&](int m) { float *h0 = hy + (size_t)m * H4, *n0 = nm + (size_t)m * H4, *r = tmp + (size_t)m * H4; for (int s = 0; s < 4; s++) { if (has_pre) pre(m, s); float *h = h0 + s * HD, *n = n0 + s * HD; rms(h, g.w1 + s * HD, n, HD); if (g.iw) for (int q = 0; q < 4; q++) part[m][s][q] = doth(n, g.iw + q * H4 + s * HD, HD); }
            rotate(n0, s8192, r, H4); round8(r, H4, va[m]); if (g.iw) for (int q = 0; q < 4; q++) ij[m][q] = 2 / (1 + std::exp(-(part[m][0][q] + part[m][1][q] + part[m][2][q] + part[m][3][q]) / 4)); }); mk(1); }
        const Vec8 *v[NM]; float *y[NM]; for (int m = 0; m < N; m++) { v[m] = &va[m]; y[m] = yd + m * 1024; } if (st) fixed(g.sd, {jm(*g.dn, N, v, y)}); else work({jm(*g.dn, N, v, y)}); mk(2);
        for (int m = 0; m < N; m++) { float *a = yd + m * 1024; for (int k = 0; k < 256; k += 16) { F t = _mm512_loadu_ps(a + k); for (int s = 1; s < g.dn->S; s++) t = _mm512_add_ps(t, _mm512_loadu_ps(a + s * 256 + k)); _mm512_storeu_ps(a + k, silu512(_mm512_mul_ps(t, _mm512_set1_ps(.25f)))); } alignas(64) float r[256]; rotate(a, s256, r, 256); round8(r, 256, vb[m]); v[m] = &vb[m]; y[m] = yu + (size_t)m * H4; }
        mk(3); if (st) fixed(g.su, {jm(*g.up, N, v, y)}); else work({jm(*g.up, N, v, y)}); mk(4);
        const auto mixk = [&](int m, int k0, int k1) { const float *u = yu + (size_t)m * H4, *n = nm + (size_t)m * H4; float *x = xx + m * HD; for (int k = k0; k < k1; k += 16) { F t = _mm512_setzero_ps(); for (int s = 0; s < 4; s++) { _mm_prefetch((const char *)(u + s * HD + k + 256), _MM_HINT_T0); t = _mm512_fmadd_ps(sig512(_mm512_loadu_ps(u + s * HD + k)), _mm512_loadu_ps(n + s * HD + k), t); } _mm512_storeu_ps(x + k, _mm512_mul_ps(t, _mm512_set1_ps(.25f))); } };
        if (split4) { each(N * 4, [&](int i) { mixk(i / 4, i % 4 * 512, i % 4 * 512 + 512); }); each(N, [&](int m) { post(m); }); mk(5); } else each(N, [&](int m) { mixk(m, 0, HD); post(m); }); mk(5);
    }
    static void add1(float *o, const float *y, float w) { const F f = _mm512_set1_ps(w); for (int k = 0; k < HD; k += 16) _mm512_storeu_ps(o + k, _mm512_fmadd_ps(f, _mm512_loadu_ps(y + k), _mm512_loadu_ps(o + k))); }
    // gated delta attention, one head of 32. The state after any token = stored state (one read per pass) + a few products of two vectors, one per token since; these are worked into the stored state every few passes
    template <int J> static void scan(const uint16_t *B, const float *const *k, F (*o)[8]) { for (int b = 0; b < 8; b++) { F a[J]; for (auto &x : a) x = _mm512_setzero_ps(); for (int r = 0; r < 128; r++) { const F s = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(B + r * 128 + b * 16)));
        #pragma GCC unroll 24
        for (int j = 0; j < J; j++) a[j] = _mm512_fmadd_ps(s, _mm512_set1_ps(k[j][r]), a[j]); } for (int j = 0; j < J; j++) o[j][b] = a[j]; } }
#ifdef __aarch64__
    template <int J> static void scan8(const uint16_t *B, const float *const *k, F (*o)[8]) {     // the same with 8 columns at a time: then the sums of up to 12 vectors stay in registers
        for (int b = 0; b < 16; b++) { float32x4_t a[J][2]; for (auto &x : a) x[0] = x[1] = vdupq_n_f32(0); const uint16_t *p = B + b * 8; for (int r = 0; r < 128; r++, p += 128) { const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(p)); const float32x4_t u = vcvt_f32_f16(vget_low_f16(h)), v = vcvt_high_f32_f16(h);
            #pragma clang loop unroll(full)
            for (int j = 0; j < J; j++) { const float32x4_t q = vld1q_dup_f32(k[j] + r); a[j][0] = vfmaq_f32(a[j][0], u, q); a[j][1] = vfmaq_f32(a[j][1], v, q); } } for (int j = 0; j < J; j++) { o[j][b / 2].v[b % 2 * 2] = a[j][0]; o[j][b / 2].v[b % 2 * 2 + 1] = a[j][1]; } } }
    static void scan_n(const uint16_t *B, const float *const *k, F (*o)[8], int n) { while (n > 0) { switch (n > 12 ? 8 : n) { case 2: scan<2>(B, k, o); return; case 4: scan<4>(B, k, o); return; case 6: scan<6>(B, k, o); return; case 10: scan8<10>(B, k, o); return; case 12: scan8<12>(B, k, o); return; default: scan8<8>(B, k, o); n -= 8; k += 8; o += 8; } } }
#else
    static void scan_n(const uint16_t *B, const float *const *k, F (*o)[8], int n) { while (n > 0) { switch (n) { case 2: scan<2>(B, k, o); return; case 4: scan<4>(B, k, o); return; case 6: scan<6>(B, k, o); return; case 8: scan<8>(B, k, o); return; case 10: scan<10>(B, k, o); return; case 12: scan<12>(B, k, o); return; case 14: scan<14>(B, k, o); return; case 16: scan<16>(B, k, o); return; default: scan<16>(B, k, o); n -= 16; k += 16; o += 16; } } }
#endif
    void delta(const Lay &y, int h, int N, int p0) {
        uint16_t *B = S16 + ((size_t)y.li * 32 + h) * 16384; const size_t lr = (size_t)y.li * RG; const float *R = ring + lr * H4; int b0 = bp[y.li]; const float *K[48], *D[48]; float dc[48];
        for (int k = 0; k < 16384; k += 32) _mm_prefetch((const char *)(B + k), _MM_HINT_T0);
        const auto at = [&](int p, int i) { const size_t r = lr + p % RG; K[i] = uk + r * 2048 + h / 2 * 128; D[i] = ud + r * 4096 + h * 128; dc[i] = udc[r * 32 + h]; };
        if (p0 - b0 >= FOLD) { const int n = p0 - b0; float c[48], C = 1; for (int i = 0; i < n; i++) at(b0 + i, i); for (int i = n - 1; i >= 0; i--) { c[i] = C; C *= dc[i]; } const F cc = _mm512_set1_ps(C); for (int a = 0; a < 128; a++) { F w[48]; for (int i = 0; i < n; i++) w[i] = _mm512_set1_ps(c[i] * K[i][a]); uint16_t *s = B + a * 128; for (int b = 0; b < 128; b += 16) { F x = _mm512_mul_ps(cc, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(s + b)))); for (int i = 0; i < n; i++) x = _mm512_fmadd_ps(w[i], _mm512_loadu_ps(D[i] + b), x); _mm256_storeu_si256((__m256i *)(s + b), _mm512_cvtps_ph(x, 0)); } } b0 = p0; }
        const int r0 = p0 - b0; for (int i = 0; i < r0; i++) at(b0 + i, i); alignas(64) float v[NM][3][128]; const float *kq[2 * NM]; F pq[2 * NM][8]; const int ch[3] = {h / 2 * 128, 2048 + h / 2 * 128, 4096 + h * 128};
        for (int m = 0; m < N; m++) { const int p = p0 + m; const float *q[4]; for (int j = 0; j < 4; j++) q[j] = p - 3 + j >= 0 ? R + (size_t)((p - 3 + j) % RG) * H4 : nullptr;
            for (int i = 0; i < 3; i++) for (int k = 0; k < 128; k += 16) { F s = _mm512_setzero_ps(); for (int j = 0; j < 4; j++) if (q[j]) s = _mm512_fmadd_ps(_mm512_loadu_ps(y.cw + j * H4 + ch[i] + k), _mm512_loadu_ps(q[j] + ch[i] + k), s); _mm512_store_ps(v[m][i] + k, silu512(s)); }
            const F sq = _mm512_set1_ps(1 / std::sqrt(dotf(v[m][0], v[m][0], 128) + 1e-6f) / std::sqrt(128.f)), sk = _mm512_set1_ps(1 / std::sqrt(dotf(v[m][1], v[m][1], 128) + 1e-6f)); for (int k = 0; k < 128; k += 16) { _mm512_store_ps(v[m][0] + k, _mm512_mul_ps(_mm512_load_ps(v[m][0] + k), sq)); _mm512_store_ps(v[m][1] + k, _mm512_mul_ps(_mm512_load_ps(v[m][1] + k), sk)); } kq[2 * m] = v[m][1]; kq[2 * m + 1] = v[m][0]; }
        scan_n(B, kq, pq, 2 * N);
        for (int m = 0; m < N; m++) {
            const int n = r0 + m; const size_t r = lr + (p0 + m) % RG; float c[48], C = 1; for (int i = n - 1; i >= 0; i--) { c[i] = C; C *= dc[i]; } const float *k = v[m][1], *q = v[m][0]; F a[8], o[8]; const F cc = _mm512_set1_ps(C); for (int b = 0; b < 8; b++) { a[b] = _mm512_mul_ps(cc, pq[2 * m][b]); o[b] = _mm512_mul_ps(cc, pq[2 * m + 1][b]); }
            for (int i = 0; i < n; i++) { const F x = _mm512_set1_ps(c[i] * dotf(k, K[i], 128)), z = _mm512_set1_ps(c[i] * dotf(q, K[i], 128)); for (int b = 0; b < 8; b++) { const F d = _mm512_loadu_ps(D[i] + b * 16); a[b] = _mm512_fmadd_ps(x, d, a[b]); o[b] = _mm512_fmadd_ps(z, d, o[b]); } }
            const float d_ = de[m][h]; const F dd = _mm512_set1_ps(d_), be_ = _mm512_set1_ps(be[m][h]), qk = _mm512_set1_ps(dotf(q, k, 128)); float *d = ud + r * 4096 + h * 128; alignas(64) float ms[128]; for (int b = 0; b < 8; b++) { const F x = _mm512_mul_ps(_mm512_fnmadd_ps(a[b], dd, _mm512_load_ps(v[m][2] + b * 16)), be_); _mm512_storeu_ps(d + b * 16, x); _mm512_store_ps(ms + b * 16, _mm512_fmadd_ps(qk, x, _mm512_mul_ps(dd, o[b]))); }
            if (!(h & 1)) memcpy(uk + r * 2048 + h / 2 * 128, k, 512); udc[r * 32 + h] = d_; K[n] = k; D[n] = d; dc[n] = d_; float *g = go + (size_t)m * 4096 + h * 128; const float *z = yz + (size_t)m * 4096 + h * 128; rms(ms, y.nw, g, 128); for (int b = 0; b < 128; b += 16) _mm512_storeu_ps(g + b, _mm512_mul_ps(_mm512_loadu_ps(g + b), sig512(_mm512_loadu_ps(z + b))));
        }
    }
    const int *mp = nullptr; int mn = 0;                                                         // only for texts with pictures: the three places (time, row, column) of the first mn tokens; every later token is one further than the one before
    int place(int p, int i) const { return !mp ? p : p < mn ? mp[p * 3 + i % 3] : mp[mn * 3 - 1] + p - mn + 1; }
    void rope(float *q, int p) const { float c[32], s[32]; for (int i = 0; i < 32; i++) { const float a = place(p, i) * inv[i]; c[i] = std::cos(a); s[i] = std::sin(a); } for (int i = 0; i < 32; i++) { const float a = q[i], b = q[32 + i]; q[i] = a * c[i] - b * s[i]; q[32 + i] = b * c[i] + a * s[i]; } }
    void keys(const Lay &y, int m, int p) { for (int g = 0; g < 2; g++) { alignas(64) float k[256]; rms(ykv + m * 1024 + g * 256, y.kn, k, 256); rope(k, p); uint8_t *o = kat(y.fi, g, p); put(k, 256, o); put(ykv + m * 1024 + 512 + g * 256, 256, o + (size_t)SP * KB); } }
    static constexpr int LAST = 2048;                                                           // the guessing head has no index: it reads the last 2,048 positions
    void attend(const Lay &y, int h0, int m, int p, const std::vector<int> *at = nullptr) { if (fp4) attend_<true>(y, h0, m, p, at); else attend_<false>(y, h0, m, p, at); }
    template <bool Q> void attend_(const Lay &y, int h0, int m, int p, const std::vector<int> *at) {                                             // 4 heads that share their keys
        alignas(64) float q[4][256]; for (int h = 0; h < 4; h++) { rms(yq + (size_t)m * H4 + (h0 + h) * 512, y.qn, q[h], 256); rope(q[h], p); }
        static thread_local std::vector<const uint8_t *> ad; const int g_ = h0 / 8, lo = &y == &L[QL] ? std::max(0, p + 1 - LAST) : 0; const int *pl = at && !at->empty() ? at->data() : nullptr; p = pl ? at->size() - 1 : p - lo; ad.resize(p + 1);          // from here on p counts the positions that are read; ad: where their keys lie
        if (pl) for (int j = 0; j <= p; j++) ad[j] = kat(y.fi, g_, pl[j]); else for (int j = 0; j <= p;) { const uint8_t *k = kat(y.fi, g_, lo + j); for (const int e = std::min(p + 1, ((lo + j) / SP + 1) * SP - lo); j < e; j++, k += KB) ad[j] = k; }
        static thread_local std::vector<float> pr; const int w = (p + 32) & ~15; if ((int)pr.size() < 4 * w) pr.resize(4 * w); const size_t vo_ = (size_t)SP * KB;
        for (int j = 0; j <= p; j++) { F a[4]; for (auto &x : a) x = _mm512_setzero_ps(); const uint8_t *k = ad[j]; for (int i = 0; i < 16; i++) { const F x = get<Q>(k, i, 256); for (int h = 0; h < 4; h++) a[h] = _mm512_fmadd_ps(x, _mm512_load_ps(q[h] + i * 16), a[h]); } for (int h = 0; h < 4; h++) pr[h * w + j] = _mm512_reduce_add_ps(a[h]) / 16; }
        for (int h = 0; h < 4; h++) { float *x = &pr[h * w], mx = -1e30f; for (int j = 0; j <= p; j++) mx = std::max(mx, x[j]); for (int j = p + 1; j < w; j++) x[j] = -1e30f; F s = _mm512_setzero_ps(); for (int j = 0; j <= p; j += 16) { const F e = exp512(_mm512_sub_ps(_mm512_loadu_ps(x + j), _mm512_set1_ps(mx))); _mm512_storeu_ps(x + j, e); s = _mm512_add_ps(s, e); } const F r = _mm512_set1_ps(1 / _mm512_reduce_add_ps(s)); for (int j = 0; j <= p; j += 16) _mm512_storeu_ps(x + j, _mm512_mul_ps(r, _mm512_loadu_ps(x + j))); }
        for (int z = 0; z < 16; z += 4) { F a[4][4]; for (auto &x : a) for (auto &e : x) e = _mm512_setzero_ps(); for (int j = 0; j <= p; j++) { const uint8_t *v = ad[j] + vo_; for (int i = 0; i < 4; i++) { const F x = get<Q>(v, z + i, 256); for (int h = 0; h < 4; h++) a[h][i] = _mm512_fmadd_ps(x, _mm512_set1_ps(pr[h * w + j]), a[h][i]); } }
            for (int h = 0; h < 4; h++) { const float *g = yq + (size_t)m * H4 + (h0 + h) * 512 + 256 + z * 16; for (int i = 0; i < 4; i++) _mm512_storeu_ps(go + (size_t)m * 4096 + (h0 + h) * 256 + (z + i) * 16, _mm512_mul_ps(a[h][i], sig512(_mm512_loadu_ps(g + i * 16)))); } }
    }
    // attend() for the tokens f to N of a pass, in small pieces for all cores, so that a slow core never holds up the others. The 8 heads that share their keys go together.
    // First all scores, a stretch of positions at a time. Who finishes the last stretch turns the scores into shares. Then the sums, 64 of the 256 numbers at a time (32 for a single token). Every result is the sum of the same numbers in the same order as in attend()
    static constexpr int PIECE = 128; struct Look { alignas(64) float q[2][4][256];
#ifdef __aarch64__
        Ask8 a8[2];
#endif
         std::vector<const uint8_t *> ad; std::vector<float> pr; int n, w; std::atomic<int> left; } lk[NM][2];
    template <bool Q> void score(Look &L, int a, int b) const {
#ifdef __aarch64__
        if (Q) { const Nib c; const Ask8 *A[2] = {&L.a8[0], &L.a8[1]}; for (int j = a; j < b; j += 2) { if (j + 12 < L.n) for (int d = 12; d < 14; d++) for (int i = 0; i < KB; i += 64) _mm_prefetch((const char *)(L.ad[std::min(j + d, L.n - 1)] + i), _MM_HINT_T0); const bool two = j + 1 < b; float32x4_t r[2][2]; dot8<256, 2>(c, L.ad[j], L.ad[j + two], S8, A, r);
            for (int c = 0; c < 2; c++) for (int e = 0; e <= two; e++) { const float32x4_t v = vmulq_n_f32(r[c][e], 1 / 16.f); float *p = &L.pr[c * 4 * L.w + j + e]; p[0] = v[0]; p[L.w] = v[1]; p[2 * L.w] = v[2]; p[3 * L.w] = v[3]; } } return; }
#endif
        for (int j = a; j < b; j++) { if (j + 12 < L.n) for (int i = 0; i < KB; i += 64) _mm_prefetch((const char *)(L.ad[j + 12] + i), _MM_HINT_T0); const uint8_t *k = L.ad[j]; alignas(64) float x[256];
            for (int i = 0; i < 16; i++) _mm512_store_ps(x + i * 16, get<Q>(k, i, 256));
            for (int c = 0; c < 2; c++) {
#ifdef __aarch64__
                const float32x4_t r = vdivq_f32(dot4<256, 256>(x, L.q[c][0]), vdupq_n_f32(16)); float *p = &L.pr[c * 4 * L.w + j]; p[0] = r[0]; p[L.w] = r[1]; p[2 * L.w] = r[2]; p[3 * L.w] = r[3];
#else
                for (int h = 0; h < 4; h++) { F s = _mm512_setzero_ps(); for (int i = 0; i < 16; i++) s = _mm512_fmadd_ps(_mm512_load_ps(x + i * 16), _mm512_load_ps(L.q[c][h] + i * 16), s); L.pr[(c * 4 + h) * L.w + j] = _mm512_reduce_add_ps(s) / 16; }
#endif
            } } }
    static void shares(float *x, int n, int w) { float mx = -1e30f; for (int j = 0; j < n; j++) mx = std::max(mx, x[j]); for (int j = n; j < w; j++) x[j] = -1e30f; F s = _mm512_setzero_ps(); for (int j = 0; j < n; j += 16) { const F e = exp512(_mm512_sub_ps(_mm512_loadu_ps(x + j), _mm512_set1_ps(mx))); _mm512_storeu_ps(x + j, e); s = _mm512_add_ps(s, e); } const F r = _mm512_set1_ps(1 / _mm512_reduce_add_ps(s)); for (int j = 0; j < n; j += 16) _mm512_storeu_ps(x + j, _mm512_mul_ps(r, _mm512_loadu_ps(x + j))); }
    template <bool Q, int ZW> void sums(const Look &L, int z, const float *g, float *o) const {                   // numbers 16 z to 16 (z + ZW) - 1 of 8 results
        const size_t vo_ = (size_t)SP * KB; alignas(64) float a[8][ZW * 16] = {};
#ifdef __aarch64__
        if (Q) { const Nib nb; alignas(64) float16_t x[32][ZW * 16], w[2][32][4];
            for (int j0 = 0; j0 < L.n; j0 += 32) { const int m = std::min(32, L.n - j0);
                for (int j = 0; j < m; j++) { if (j0 + j + 12 < L.n) { const uint8_t *v = L.ad[j0 + j + 12] + vo_; _mm_prefetch((const char *)(v + z * 8), _MM_HINT_T0); _mm_prefetch((const char *)(v + 128), _MM_HINT_T0); } const uint8_t *v = L.ad[j0 + j] + vo_, *s = v + 128 + z; const float16_t *S = (const float16_t *)S8h; for (int i = 0; i < ZW; i += 2) nib_half(nb, vld1q_u8(v + (z + i) * 8), S + s[i], S + s[i + 1], x[j] + i * 16);
                    for (int c = 0; c < 2; c++) { const float *p = &L.pr[c * 4 * L.w + j0 + j]; const float32x4_t g = {p[0], p[L.w], p[2 * L.w], p[3 * L.w]}; vst1_f16(w[c][j], vcvt_f16_f32(g)); } }
                for (int c = 0; c < 2; c++) for (int i = 0; i < ZW; i++) sum4h(x[0] + i * 16, ZW * 16, m, w[c], a[c * 4] + i * 16, ZW * 16); } } else
#endif
        { alignas(64) float x[32][ZW * 16], w[32][4];
        for (int j0 = 0; j0 < L.n; j0 += 32) { const int m = std::min(32, L.n - j0);
            for (int j = 0; j < m; j++) { if (j0 + j + 12 < L.n) { const uint8_t *v = L.ad[j0 + j + 12] + vo_; _mm_prefetch((const char *)(v + z * (Q ? 8 : 32)), _MM_HINT_T0); _mm_prefetch((const char *)(v + (Q ? 128 : z * 32 + 64)), _MM_HINT_T0); } const uint8_t *v = L.ad[j0 + j] + vo_;
                for (int i = 0; i < ZW; i++) _mm512_store_ps(x[j] + i * 16, get<Q>(v, z + i, 256)); }
            for (int c = 0; c < 2; c++) { for (int j = 0; j < m; j++) for (int h = 0; h < 4; h++) w[j][h] = L.pr[(c * 4 + h) * L.w + j0 + j];
                for (int i = 0; i < ZW; i++) {
                    for (int h = 0; h < 4; h++) { F s = _mm512_load_ps(a[c * 4 + h] + i * 16); for (int j = 0; j < m; j++) s = _mm512_fmadd_ps(_mm512_load_ps(x[j] + i * 16), _mm512_set1_ps(w[j][h]), s); _mm512_store_ps(a[c * 4 + h] + i * 16, s); }
                } } } }
        for (int h = 0; h < 8; h++) for (int i = 0; i < ZW; i++) _mm512_storeu_ps(o + h * 256 + (z + i) * 16, _mm512_mul_ps(_mm512_load_ps(a[h] + i * 16), sig512(_mm512_loadu_ps(g + h * 512 + 256 + (z + i) * 16)))); }
    void attends(const Lay &y, int f, int N, int p0, bool far) { if (fp4) attends_<true>(y, f, N, p0, far); else attends_<false>(y, f, N, p0, far); }
    template <bool Q> void attends_(const Lay &y, int f, int N, int p0, bool far) {
        struct T3 { int m, g, a; }; static std::vector<T3> T; T.clear(); const bool one = N - f == 1;      // a single token: smaller pieces
        each((N - f) * 2, [&](int i) { const int m = f + i / 2, g = i % 2, p = p0 + m; Look &L = lk[m][g]; for (int h = 0; h < 8; h++) { rms(yq + (size_t)m * H4 + (g * 8 + h) * 512, y.qn, L.q[h / 4][h % 4], 256); rope(L.q[h / 4][h % 4], p); }
#ifdef __aarch64__
            if (Q) for (int c = 0; c < 2; c++) ask8(L.q[c][0], 256, 256, L.a8[c]);
#endif
            if (far && !sel[m].empty()) { L.ad.resize(sel[m].size()); for (size_t j = 0; j < L.ad.size(); j++) L.ad[j] = kat(y.fi, g, sel[m][j]); } else { const int lo = &y == &this->L[QL] ? std::max(0, p + 1 - LAST) : 0, n = p + 1 - lo; L.ad.resize(n); for (int j = 0; j < n;) { const uint8_t *k = kat(y.fi, g, lo + j); for (const int e = std::min(n, ((lo + j) / SP + 1) * SP - lo); j < e; j++, k += KB) L.ad[j] = k; } }
            L.n = L.ad.size(); L.w = (L.n + 31) & ~15; if ((int)L.pr.size() < 8 * L.w) L.pr.resize(8 * L.w); L.left = (L.n + PIECE - 1) / PIECE; });
        for (int m = f; m < N; m++) for (int g = 0; g < 2; g++) for (int a = 0; a < lk[m][g].n; a += PIECE) T.push_back({m, g, a}); const int first = T.size(); for (int m = f; m < N; m++) for (int g = 0; g < 2; g++) for (int z = 0; z < 16; z += one ? 2 : 4) T.push_back({m, g, z});
        each(T.size(), [&](int i) { const auto [m, g, a] = T[i]; Look &L = lk[m][g]; if (i < first) { score<Q>(L, a, std::min(L.n, a + PIECE)); if (L.left.fetch_sub(1, std::memory_order_acq_rel) == 1) { for (int h = 0; h < 8; h++) shares(&L.pr[h * L.w], L.n, L.w); L.left.store(-1, std::memory_order_release); } return; }
            while (L.left.load(std::memory_order_acquire) != -1) _mm_pause(); one ? sums<Q, 2>(L, a, yq + (size_t)m * H4 + g * 4096, go + (size_t)m * 4096 + g * 2048) : sums<Q, 4>(L, a, yq + (size_t)m * H4 + g * 4096, go + (size_t)m * 4096 + g * 2048); }); }
    void ngram(const Lay &y, int N, int p0, const float *const *ng) {                              // layer 1 mixes in the n-gram row of every token
        const Vec8 *v[NM]; float *a[NM], *b[NM]; each(N, [&](int m) { round8(ng[m], HD, vg[m], true); }); for (int m = 0; m < N; m++) { v[m] = &vg[m]; a[m] = yq + (size_t)m * H4; b[m] = yo + m * HD; } fixed(y.st[0], {jm(*y.kp, N, v, a), jm(*y.vp, N, v, b)});
        each(N, [&](int m) { float *h = hy + (size_t)m * H4; alignas(64) float k[HD], q[HD], gv[HD]; float *r = pring + (size_t)((p0 + m) % RG) * H4; for (int s = 0; s < 4; s++) { rms(a[m] + s * HD, y.nk + s * HD, k, HD); rms(h + s * HD, y.nq + s * HD, q, HD); float g = dotf(k, q, HD) / std::sqrt((float)HD); g = (g < 0 ? -1.f : 1.f) * std::sqrt(std::max(std::fabs(g), 1e-6f)); const F f = _mm512_set1_ps(1 / (1 + std::exp(-g))); for (int i = 0; i < HD; i += 16) { F x = _mm512_mul_ps(f, _mm512_loadu_ps(b[m] + i)); _mm512_store_ps(gv + i, x); _mm512_storeu_ps(h + s * HD + i, _mm512_add_ps(_mm512_loadu_ps(h + s * HD + i), x)); } rms(gv, y.nc + s * HD, r + s * HD, HD); } });
        each(N, [&](int m) { float *h = hy + (size_t)m * H4; for (int k = 0; k < H4; k += 16) { F s = _mm512_setzero_ps(); for (int j = 0; j < 4; j++) { const int p = p0 + m - (3 - j) * 3; if (p >= 0) s = _mm512_fmadd_ps(_mm512_loadu_ps(y.pw + j * H4 + k), _mm512_loadu_ps(pring + (size_t)(p % RG) * H4 + k), s); } _mm512_storeu_ps(h + k, _mm512_add_ps(_mm512_loadu_ps(h + k), silu512(s))); } });
    }
    // attention half of a layer; result in yo (not yet added to the streams). only_last: the other tokens only leave their keys and values behind (guessing head)
    template <class A> void attention(int l, int N, int p0, A &&pre, bool only_last = false, bool has_pre = true) {
        Lay &y = L[l]; const bool st = l < QL; gated(y.a, N, pre, [&](int m) { alignas(64) float r[HD]; rotate(xx + m * HD, s2048, r, HD); round8(r, HD, vx[l][m]); if (y.lin) round8(xx + m * HD, HD, vg[m], true); }, inj, st, has_pre);
        const Vec8 *v[NM], *g[NM]; float *a[NM], *b[NM], *c[NM]; for (int m = 0; m < N; m++) { v[m] = &vx[l][m]; g[m] = &vg[m]; } const int f = only_last ? N - 1 : 0;
        if (y.lin) {
            for (int m = 0; m < N; m++) { a[m] = ring + ((size_t)y.li * RG + (p0 + m) % RG) * H4; b[m] = yz + (size_t)m * 4096; c[m] = yab + m * 64; } fixed(y.st[1], {jm(*y.qkv, N, v, a), jm(*y.z, N, v, b), jm(*y.ab, N, g, c)}); mk(6);
            for (int m = 0; m < N; m++) for (int k = 0; k < 32; k += 16) { const F x = _mm512_add_ps(_mm512_loadu_ps(c[m] + k), _mm512_loadu_ps(y.dt + k)); alignas(64) float t[16]; _mm512_store_ps(t, x); for (int i = 0; i < 16; i++) t[i] = t[i] > 20 ? t[i] : std::log1p(std::exp(t[i])); _mm512_storeu_ps(de[m] + k, exp512(_mm512_mul_ps(_mm512_sub_ps(_mm512_setzero_ps(), _mm512_loadu_ps(y.Al + k)), _mm512_load_ps(t)))); _mm512_storeu_ps(be[m] + k, sig512(_mm512_loadu_ps(c[m] + 32 + k))); }
            mk(7); spread(32, [&](int h, int) { delta(y, h, N, p0); }); mk(8); if (p0 - bp[y.li] >= FOLD) bp[y.li] = p0;
        } else {
            for (int m = 0; m < N; m++) { a[m] = yq + (size_t)m * H4; b[m] = ykv + m * 1024; c[m] = yix + m * 640; } if (st) fixed(y.st[1], {jm(*y.q, N - f, v + f, a + f), jm(*y.kv, N, v, b), jm(*y.ix, N, v, c)}); else work({jm(*y.q, N - f, v + f, a + f), jm(*y.kv, N, v, b), jm(*y.ix, N, v, c)}); mk(18); for (int m = 0; m < N; m++) keys(y, m, p0 + m); mk(17); const bool far = IG && l < QL; if (far) { for (int m = 0; m < N; m++) igroup(y, m, p0 + m); if (p0 + N > PICK * 4) search(y, N, p0); else for (auto &x : sel) x.clear(); }
            attends(y, f, N, p0, far); mk(9);
        }
        each(N - f, [&](int i) { const int m = f + i; alignas(64) float r[4096]; rotate(go + (size_t)m * 4096, s4096, r, 4096); round8(r, 4096, vo[m]); }); mk(10); for (int m = 0; m < N; m++) { v[m] = &vo[m]; a[m] = yo + m * HD; } if (st) fixed(y.st[2], {jm(*y.out, N - f, v + f, a + f)}); else work({jm(*y.out, N - f, v + f, a + f)}); mk(11);
    }
    void router(int l, int N) { Lay &y = L[l]; const Vec8 *g[NM], *v[NM]; float *a[NM], *b[NM]; for (int m = 0; m < N; m++) { g[m] = &vg[m]; v[m] = &vx[l][m]; a[m] = yr + m * 512; b[m] = shg + m * 1024; } const std::vector<Job> J = {jm(*y.rt, N, g, a), jm(*y.gu, N, v, b)}; if (l < QL) fixed(y.st[3], J); else work(J); mk(12); }      // router, length helper and the first half of the shared expert
    void mlp_in(int l, int N) { Lay &y = L[l]; gated(y.m, N, [&](int m, int s) { add1(hy + (size_t)m * H4 + s * HD, yo + m * HD, inj[m][s]); }, [&](int m) { alignas(64) float r[HD]; const float *x = xx + m * HD; rotate(x, s2048, r, HD); round8(r, HD, vx[l][m]); round8(x, HD, vg[m], true); sgt[m] = 1 / (1 + std::exp(-dotf(x, y.sg, HD))); }, injm[l], l < QL); router(l, N); }
    // the experts in U (and the shared one) for their tokens; outputs stay in the pairs until add_out
    void experts(std::vector<Use *> &U, int l, int N, bool shared) {
        std::vector<Job> J; const auto push = [&](Use &u, bool d) { J.push_back(je(u.e, d, u.who.size(), d ? u.vh.data() : u.vx.data(), d ? u.py.data() : u.pg.data())); };
        for (Use *u : U) { u->p0 = np; u->vx.clear(); u->vh.clear(); u->pg.clear(); u->py.clear(); for (auto &w : u->who) { Pair &p = P[np++]; p.m = w.first; p.slot = w.second; p.l = u->layer; u->vx.push_back(&vx[u->layer][w.first]); u->vh.push_back(&p.h); u->pg.push_back(p.gu); u->py.push_back(p.y); } push(*u, false); }
        const Vec8 *w[NM]; float *b[NM]; for (int m = 0; m < N; m++) { w[m] = &vs[m]; b[m] = shy + m * HD; } static std::vector<Job> K; K.clear(); K.swap(J); for (Use *u : U) push(*u, true); if (shared) J.push_back(jm(*L[l].sd, N, w, b)); K.swap(J); if (K.empty()) return; static Split PJ, PK; split(J, PJ); split(K, PK); mk(0); if (!J.empty()) exec(J, PJ, -1, 0, &K, &PK); mk(13); const int f = U.empty() ? np : U[0]->p0, n = np - f, tot = n + (shared ? N : 0);
        const auto mid = [&](const float *g, Vec8 &o) { alignas(64) float t[512], r[512]; for (int k = 0; k < 512; k += 16) _mm512_store_ps(t + k, _mm512_mul_ps(silu512(_mm512_loadu_ps(g + k)), _mm512_loadu_ps(g + 512 + k))); rotate(t, s512, r, 512); round8(r, 512, o); };
        each(tot, [&](int i) { if (i < n) mid(P[f + i].gu, P[f + i].h); else mid(shg + (i - n) * 1024, vs[i - n]); }); mk(14); exec(K, PK); mk(15);
    }
    void sum_out(int l, int N, int from, int to) { each(N, [&](int m) { const int a = 0, b = HD; float *o = mo + m * HD; const F s = _mm512_set1_ps(sgt[m]); for (int k = a; k < b; k += 16) _mm512_storeu_ps(o + k, _mm512_mul_ps(s, _mm512_loadu_ps(shy + m * HD + k))); for (int i = from; i < to; i++) if (P[i].m == m && P[i].l == l) { if (live) P[i].len = std::sqrt(dotf(P[i].y, P[i].y, HD)); const F w = _mm512_set1_ps(gw[l][m][P[i].slot]); const float *y = P[i].y; for (int k = a; k < b; k += 16) _mm_prefetch((const char *)(y + k), _MM_HINT_T0); for (int k = a; k < b; k += 16) _mm512_storeu_ps(o + k, _mm512_fmadd_ps(w, _mm512_loadu_ps(y + k), _mm512_loadu_ps(o + k))); } }); mk(20); }      // all experts of a layer together -> mo
    void add_out(int l, int m, int s) { add1(hy + (size_t)m * H4 + s * HD, mo + m * HD, injm[l][m][s]); }
    void add_late(int m, int s, int from, int to) { for (int i = from; i < to; i++) if (P[i].m == m) { if (live && !s) P[i].len = std::sqrt(dotf(P[i].y, P[i].y, HD)); add1(hy + (size_t)m * H4 + s * HD, P[i].y, injm[P[i].l][m][s] * gw[P[i].l][m][P[i].slot]); } }
    // softmax over the router's scores; the 8 best, or the weights of given experts
    static void pick(const float *lg, const int16_t *given, int16_t *ix, float *w) { alignas(64) float p[256]; F mx = _mm512_set1_ps(-1e30f); for (int k = 0; k < 256; k += 16) mx = _mm512_max_ps(mx, _mm512_loadu_ps(lg + k)); const F m = _mm512_set1_ps(_mm512_reduce_max_ps(mx)); for (int k = 0; k < 256; k += 16) _mm512_store_ps(p + k, exp512(_mm512_sub_ps(_mm512_loadu_ps(lg + k), m)));
        if (given) memcpy(ix, given, 16); else { alignas(64) float q[256]; memcpy(q, p, sizeof q); for (int i = 0; i < 8; i++) { F u = _mm512_load_ps(q); for (int k = 16; k < 256; k += 16) u = _mm512_max_ps(u, _mm512_load_ps(q + k)); const float t = _mm512_reduce_max_ps(u); const F tt = _mm512_set1_ps(t); int b = 0; for (int k = 0; k < 256; k += 16) { const __mmask16 e = _mm512_cmp_ps_mask(_mm512_load_ps(q + k), tt, _CMP_EQ_OQ); if (e) { b = k + __builtin_ctz(e); break; } } ix[i] = b; q[b] = -1; } } float s = 0; for (int i = 0; i < 8; i++) s += p[ix[i]]; for (int i = 0; i < 8; i++) w[i] = p[ix[i]] / std::max(s, 1e-20f); }
    // output layer: the 64 best rows of the 2 bpw copy for every token; score of block range [a, b) by all threads
    struct Best { int n = 0; float th = -1e30f; std::pair<float, int> h[64]; void put(float x, int i, int K) { if (n < K) { h[n++] = {x, i}; std::push_heap(h, h + n, std::greater<>()); } else { std::pop_heap(h, h + K, std::greater<>()); h[K - 1] = {x, i}; std::push_heap(h, h + K, std::greater<>()); } if (n == K) th = h[0].first; } };
    void top64(int N, Best *out) {
        static std::vector<Best> loc; loc.assign(TP.T * NM, Best()); const Vec8 *v[NM]; for (int m = 0; m < N; m++) v[m] = &vz[m]; const Mat &A = *head; const int nb = A.R / 16;
        const int pc = TP.even ? TP.T : 128; spread(pc, [&](int c, int t) { alignas(64) float o[NM][16]; float *y[NM]; for (int i = (long)nb * c / pc; i < (long)nb * (c + 1) / pc; i++) { for (int m = 0; m < N; m++) y[m] = o[m] - i * 16; mat_block(A, i, N, v, y); for (int m = 0; m < N; m++) { Best &b = loc[t * NM + m]; __mmask16 k = _mm512_cmp_ps_mask(_mm512_load_ps(o[m]), _mm512_set1_ps(b.th), _CMP_GT_OQ); while (k) { int j = __builtin_ctz(k); k &= k - 1; if (o[m][j] > b.th) b.put(o[m][j], hid[i * 16 + j], 64); } } } });
        for (int m = 0; m < N; m++) { out[m] = Best(); for (int t = 0; t < TP.T; t++) { Best &b = loc[t * NM + m]; for (int i = 0; i < b.n; i++) if (b.h[i].first > out[m].th) out[m].put(b.h[i].first, b.h[i].second, 64); } }
    }
};
