// Simulated device, version 5: several tokens per pass. A pass reads the core once and handles
//   - second looks at tokens that were first seen in the pass before (from the first unsure one on; their answers then count),
//   - the next token, and the guesses of the MTP head after it.
// Everything else follows sim4: the SSD never stops and always reads the part that avoids the most damage per MB; a look can wait for parts that are worth it; experts that land during a pass are added a few layers late.
// Plain C++ (no AVX), so it runs on the server and on a Mac.   g++/clang++ -O3 -march=native -ffast-math -shared -fPIC sim5.cpp -o simdev5.so
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
constexpr int NL = 40, NE = 256, KT = 8, NK = NL * NE, ML = 8, NH = 4, ND = 8;
struct Cfg {
    double cap = 3200, nl = 4, sz[ML] = {.835584, .393216, .393216, .393216}, er[ML + 1] = {0, .151, .055, .016, .0052};
    double dense = .45, head = 5.2, ram = 100, ssd = 1, chunk = .417792, c2 = .032, h2 = .37, lt = .6, mt = 1.6, dup = .0025;   // dense, head: ms to read one layer of the core, the output layer; c2, h2: every further token in the pass; mt: ms per guess of the MTP head; dup: an expert that one more token of the pass uses
    double r1 = 0, r2 = 0, w1 = 9e9, w2 = 9e9, x1 = 9e9, x2 = 9e9;               // first look, second look: wait for the top r, or from this worth per MB on (w: missing expert, x: missing further part)
    double pskip = 3.05, plow = 2.9, clow = 1, cs = 1, fut = .3, late = 1, maxd = 12, bgr = 1, pa = .7;      // cs: damage of a skipped expert when something stands in for it (1 = nothing does); pa: chance that a token is looked at again
    double qth = .4, nd = 0;                                                      // guesses: at most nd per pass, as long as the chance that the whole run is right stays above qth
    double rth = 0;                                                                // above 0: a token gets a second look when its first look lost more than this (instead of the list `again`)
    double fac = 0;                                                                // 1: again[t] / 32 says how little token t gains from a second look (32: normal; more for tokens the model was sure of): it takes that much more loss to look again, and what a second look adds counts that much less
    double rule = 0, t1 = 0, t2 = 1, hi = 4, pre = 0;                                // rules of other papers. 1 (HOBBIT): experts ranked by gate weight; weight ranked before it up to t1: high precision (hi parts), up to t2: lowest precision, above: only if it is in RAM. 2 (MatMoE): share of the gate weight from t1 on: high precision, else lowest. Both wait for what is missing. pre: the experts of the next pre layers are known and loaded ahead
    double la = 0, lq[4] = {.95, .9, .85, .8}, lr = 1;                             // ours: the routers of the next la layers already read the state of this layer; how much such a guess counts, by distance; lr: how fast it falls with the rank
    double log = 0;                                                                // 1: write down every load, eviction and read (replay.py checks them against the hardware)
    double fs = 0;                                                                 // 1: the scores, too, count a use by how unsure the MTP head expects the model to be (list of s5_first)
    double sf = 0;                                                                 // above 0: a second look starts at the layer where the losses of the first look, added up, pass sf x rth; before that the first look stands
    double cb = 9e9, cr = 9e9;                                                     // the scores count a use with at most this much (first part, further parts): whatever is worth more is waited for in the second look, so its absence only costs time
    double um = 0;                                                                 // parts in RAM are only read if they avoid at least this much damage per ms of reading
    double f1 = 8, s1 = 0;                                                        // first look: at most f1 parts of an expert, no use below the contribution s1 (unless a second look of the same pass reads it anyway)
    double raw = 0;                                                                // 1: the weights are already contributions (gate share x expected length), do not divide by their sum
    double orc = 0, orh = 16;                                                     // test only: 1 = the scores know the future uses (half-life orh tokens)
    double hl[NH] = {16, 64, 1000, 4}, ab[NH] = {1, 0, 0, 0}, ar[NH] = {1, 0, 0, 0}, pop = 0, popr = 0;
    double g[NL + 2], sens[NL], senl[NL]; std::vector<float> P;                   // sens, senl: how much a skipped or a coarse use matters in each layer
    Cfg() : P(NK, 0.f) { for (int l = 0; l < NL; l++) sens[l] = senl[l] = 1; const double t[13] = {1, 1, .64, .48, .35, .27, .20, .15, .10, .07, .05, .02, 0}; for (int d = 0; d < NL + 2; d++) g[d] = d < 13 ? t[d] : 0; }
    double *f(const std::string &k) {
        #define F(x) if (k == #x) return &x;
        F(cap) F(nl) F(dense) F(head) F(ram) F(ssd) F(chunk) F(c2) F(h2) F(lt) F(mt) F(dup) F(r1) F(r2) F(w1) F(w2) F(x1) F(x2) F(pskip) F(plow) F(clow) F(cs) F(fut) F(late) F(maxd) F(bgr) F(pa) F(qth) F(nd) F(pop) F(popr) F(orc) F(orh) F(raw) F(f1) F(s1) F(rth) F(fac) F(fs) F(um) F(log) F(sf) F(cb) F(cr) F(la) F(lr) F(rule) F(t1) F(t2) F(hi) F(pre)
        #undef F
        #define A(x, n) if (k.size() == strlen(#x) + 1 && k.compare(0, strlen(#x), #x) == 0) { int i = k.back() - '0'; if (i >= 0 && i < n) return &x[i]; }
        A(lq, 4) A(sz, ML) A(er, ML + 1) A(hl, NH) A(ab, NH) A(ar, NH)
        #undef A
        return nullptr;
    }
    double upto(int L) const { double s = 0; for (int i = 0; i < L; i++) s += sz[i]; return s; }
};
struct Tok { int j; const int16_t *idx; const float *w; double q; bool sec, ghost; double pa; uint8_t *ar, *lv, *lm; const float *wt; const uint8_t *a1; int from = 0; double v = 1; };      // q: chance that this token is needed at all
struct Pend { int key, layer; double v; std::vector<std::pair<int, int>> us; };  // a skipped use that can still be added late in this pass: which tokens and slots
struct Need { int key, layer; double vb, vr; };                                  // will be used at a known place: layer (this pass) or layer + 40 (next pass)
struct Partial { int key; double rem; };
enum { T_ALL, T_DENSE, T_EXP, T_WAIT, T_DRAFT, T_HEAD, N_TOK, N_PASS, N_NEW, N_SEC, N_ACC, N_LOST, N_GUESS, MB, IDLE, REJ, D_SKIP, D_LOW, N_USE, N_SKIP, N_LATE, N_WB, N_WR, LV0, N_FROM = 30, C_N = 40 };
struct Dev {
    std::vector<double> lg; bool on = false; void put(double kind, double a = 0, double b = 0, double c = 0, double d = 0) { if (on) { lg.push_back(kind); lg.push_back(a); lg.push_back(b); lg.push_back(c); lg.push_back(d); } }
    double t = 0, acc = 0, used = 0, t0 = 0, share = .5; int curl = 0, open = 0, cur = -1; std::vector<float> buf; float *Sb, *Sr, *Eb[NH], *Er[NH], *pb, *pr, *nb, *nr, *hb, *hr, *ha; std::vector<uint8_t> lev;
    std::vector<Partial> part; std::vector<Pend> pend, landed; std::vector<Need> need; std::vector<int> reads; bool reading(int k) const { for (int x : reads) if (x == k) return true; return false; } std::vector<int> pinned[2 * NL]; double c[C_N]; const uint8_t *fl = nullptr; const float *xb = nullptr, *xr = nullptr;     // xb, xr [T + 1, NK]: scores worked out elsewhere, row n = known before token n
    Dev() : buf((9 + 2 * NH) * NK, 0.f), lev(NK, 0) { float *m = buf.data(); auto nx = [&] { float *r = m; m += NK; return r; }; Sb = nx(); Sr = nx(); pb = nx(); pr = nx(); nb = nx(); nr = nx(); hb = nx(); hr = nx(); ha = nx(); for (int k = 0; k < NH; k++) { Eb[k] = nx(); Er[k] = nx(); } memset(c, 0, sizeof c); }
};
struct Tab { float dn[ML + 1]; };
struct Eng { Cfg c; std::vector<Dev *> d; ~Eng() { for (auto x : d) delete x; } };
static Tab tabs(const Cfg &c) { Tab t; for (float &x : t.dn) x = 0; t.dn[0] = 1 / c.sz[0]; for (int L = 1; L < (int)c.nl; L++) t.dn[L] = (c.er[L] - c.er[L + 1]) / c.sz[L]; return t; }
static void setlev(const Cfg &c, const Tab &T, Dev &s, int k, int L) {           // keeps the factors for the two scans below
    s.lev[k] = L; const int n = c.nl; s.nb[k] = L == 0 ? T.dn[0] : 0; s.nr[k] = L > 0 && L < n && c.bgr ? T.dn[L] : 0; s.hb[k] = L == 1 ? T.dn[0] : 0; s.hr[k] = L > 1 ? T.dn[L - 1] : 0; s.ha[k] = L == 0 ? 1e30f : 0;
}
static inline float densn(const Cfg &c, const Tab &T, const Dev &s, int k) { int L = s.lev[k]; return L >= (int)c.nl ? 0 : (L == 0 ? s.Sb[k] + s.pb[k] : s.Sr[k] + s.pr[k]) * T.dn[L]; }
static int best_next(const Dev &s, float &bv) {
    float m = 0; const float *a = s.Sb, *b = s.nb, *d = s.Sr, *e = s.nr; for (int k = 0; k < NK; k++) { float v = a[k] * b[k] + d[k] * e[k]; m = v > m ? v : m; }
    bv = m; if (m <= 0) return -1; for (int k = 0; k < NK; k++) if (a[k] * b[k] + d[k] * e[k] >= m) return k; float bm = 0; int r = -1; for (int k = 0; k < NK; k++) { float v = a[k] * b[k] + d[k] * e[k]; if (v > bm) { bm = v; r = k; } } return r;
}
static int worst_held(const Dev &s, int no, float &wv) {                          // experts known to be used soon count with their extra worth
    float *ha = s.ha, keep = no >= 0 ? ha[no] : 0; if (no >= 0) ha[no] = 1e30f; float m = 1e29f; const float *a = s.Sb, *p = s.pb, *b = s.hb, *d = s.Sr, *q = s.pr, *e = s.hr;
    for (int k = 0; k < NK; k++) { float v = (a[k] + p[k]) * b[k] + (d[k] + q[k]) * e[k] + ha[k]; m = v < m ? v : m; }
    int r = -1; if (m < 1e29f) { for (int k = 0; k < NK; k++) if ((a[k] + p[k]) * b[k] + (d[k] + q[k]) * e[k] + ha[k] <= m) { r = k; break; } if (r < 0) { float bm = 1e29f; for (int k = 0; k < NK; k++) { float v = (a[k] + p[k]) * b[k] + (d[k] + q[k]) * e[k] + ha[k]; if (v < bm) { bm = v; r = k; } } } }
    if (no >= 0) ha[no] = keep; wv = m; return r;
}
static bool land(const Cfg &c, const Tab &T, Dev &s, int k, double when = -1) {
    int L = s.lev[k]; if (L >= (int)c.nl) return true; const double need = c.sz[L]; const float dens = densn(c, T, s, k); s.c[MB] += need;
    while (s.used + need > c.cap) { float wv; int v = worst_held(s, k, wv); if (v < 0 || wv >= dens) { s.c[REJ]++; s.put(1, k, L, 0, when); return false; } setlev(c, T, s, v, s.lev[v] - 1); s.put(2, v, s.lev[v]); for (size_t i = 0; i < s.part.size(); i++) if (s.part[i].key == v) { s.part.erase(s.part.begin() + i); if (s.cur == v) s.cur = -1; break; }      // what was read of the part after it is of no use now
        s.used -= c.sz[s.lev[v]]; }
    setlev(c, T, s, k, L + 1); s.used += need; s.put(1, k, L, 1, when); return true;
}
static double left(const Cfg &c, Dev &s, int k, bool take = false) { for (size_t i = 0; i < s.part.size(); i++) if (s.part[i].key == k) { double r = s.part[i].rem; if (take) s.part.erase(s.part.begin() + i); return r; } return c.sz[s.lev[k]]; }
static void pin(const Cfg &c, Dev &s, const Need &n) { if (n.vb / c.fut > s.pb[n.key] || n.vr / c.fut > s.pr[n.key]) { s.pb[n.key] = std::max<float>(s.pb[n.key], n.vb / c.fut); s.pr[n.key] = std::max<float>(s.pr[n.key], n.vr / c.fut); s.pinned[n.layer].push_back(n.key); } }
static void unpin(Dev &s, int l) { for (int k : s.pinned[l]) s.pb[k] = s.pr[k] = 0; s.pinned[l].clear(); }
static void finished(const Cfg &c, const Tab &T, Dev &s, int k, double when) {
    int L = s.lev[k]; for (auto &n : s.need) if (n.key == k) pin(c, s, n); land(c, T, s, k, when);
    if (L == 0) for (size_t i = 0; i < s.pend.size();) if (s.pend[i].key == k) { s.landed.push_back(std::move(s.pend[i])); s.pend.erase(s.pend.begin() + i); } else i++;
}
static int choose(const Cfg &c, const Tab &T, Dev &s) {                          // what the SSD reads next
    float bv; int bk = best_next(s, bv); while (bk >= 0 && s.reading(bk)) { s.nb[bk] = s.nr[bk] = 0; bk = best_next(s, bv); } double b = bv * c.fut; bool imm = false; const int nl = c.nl;
    for (auto &p : s.part) { int L = s.lev[p.key]; if (L >= nl || (L && !c.bgr) || s.reading(p.key)) continue; double v = (L ? s.Sr[p.key] : s.Sb[p.key]) * T.dn[L] * c.sz[L] * c.fut / std::max(p.rem, .02); if (v > b) { b = v; bk = p.key; } }
    if (c.late) for (auto &p : s.pend) {
        if (s.lev[p.key] || s.reading(p.key)) continue; double r = left(c, s, p.key), eta = s.acc + r / c.ssd; int d = s.curl - p.layer + (int)std::max(1.0, std::ceil((eta - s.t0) / c.lt));
        double gi = d < 1 ? 1 : d > (int)c.maxd ? 0 : c.g[std::min(d, NL)]; if (p.layer + d > NL) gi = 0; double v = (s.Sb[p.key] * c.fut + p.v * gi) / std::max(r, .02); if (v > b) { b = v; bk = p.key; imm = gi > 0; }
    }
    for (auto &n : s.need) {
        int L = s.lev[n.key]; if (L >= nl || n.layer < s.open || s.reading(n.key)) continue; double r = left(c, s, n.key), eta = s.acc + r / c.ssd, dl = s.t0 + (n.layer - s.curl) * c.lt + c.dense + (n.layer >= NL ? c.head : 0);
        double z = L ? n.vr * T.dn[L] * c.sz[L] : n.vb, q = 1; if (eta > dl) { if (L || n.layer >= NL) continue; int d = 1 + (int)((eta - dl) / c.lt); q = d > (int)c.maxd || n.layer + d > NL ? 0 : c.g[d]; if (q <= 0) continue; }
        double v = ((L ? s.Sr[n.key] * T.dn[L] * c.sz[L] : s.Sb[n.key]) * c.fut + z * q) / std::max(r, .02); if (v > b) { b = v; bk = n.key; imm = true; }
    }
    if (bk < 0) return -1;
    if (!imm && s.used + c.sz[s.lev[bk]] > c.cap) { float wv; worst_held(s, bk, wv); if (densn(c, T, s, bk) <= wv) return -1; }
    return b > 0 ? bk : -1;
}
static void advance(const Cfg &c, const Tab &T, Dev &s, double to) {
    while (s.acc < to - 1e-9) {
        if (s.cur < 0) { s.cur = choose(c, T, s); if (s.cur < 0) { s.c[IDLE] += to - s.acc; s.acc = to; return; } bool have = false; for (auto &p : s.part) have |= p.key == s.cur; if (!have) { s.part.push_back({s.cur, c.sz[s.lev[s.cur]]}); if (s.part.size() > 8) for (size_t i = 0; i < s.part.size(); i++) if (s.part[i].key != s.cur) { s.part.erase(s.part.begin() + i); break; } } }
        Partial *p = nullptr; for (auto &x : s.part) if (x.key == s.cur) p = &x;
        double st = std::fmod(p->rem, c.chunk); if (st < 1e-9) st = c.chunk; st = std::min(st, p->rem); double av = (to - s.acc) * c.ssd;
        if (st <= av + 1e-12) { p->rem -= st; s.acc += st / c.ssd; int k = s.cur; s.cur = -1; if (p->rem <= 1e-9) { left(c, s, k, true); finished(c, T, s, k, s.acc); } } else { p->rem -= av; s.acc = to; }
    }
}
static inline double Dskip(const Cfg &c, double wn, int l) { return c.cs * std::pow(wn / .215, c.pskip) * c.sens[l]; }
static inline double Dlow(const Cfg &c, double wn, int l) { return c.clow * std::pow(wn / .215, c.plow) * c.senl[l]; }
static void use(const Cfg &c, Dev &s, int k, double vb, double vr) { const float b = std::max(-c.cb, std::min(vb, c.cb)), r = std::max(-c.cr, std::min(vr, c.cr)); for (int j = 0; j < NH; j++) if (c.ab[j] != 0 || c.ar[j] != 0) { s.Eb[j][k] += b; s.Er[j][k] += r; s.Sb[k] += c.ab[j] * b; s.Sr[k] += c.ar[j] * r; } }
static void next_tok(const Cfg &c, Dev &s, int n) {                              // n tokens later
    if (n < 1) return; const float *P = c.P.data(); const float po = c.pop, pr = c.popr; float *Sb = s.Sb, *Sr = s.Sr; for (int k = 0; k < NK; k++) { Sb[k] = po * P[k]; Sr[k] = pr * P[k]; }
    for (int j = 0; j < NH; j++) if (c.ab[j] != 0 || c.ar[j] != 0) { const float f = std::exp2(-(double)n / c.hl[j]), a = c.ab[j], b = c.ar[j]; float *e = s.Eb[j], *r = s.Er[j]; for (int k = 0; k < NK; k++) { e[k] *= f; r[k] *= f; Sb[k] += a * e[k]; Sr[k] += b * r[k]; } }
}
static int wants(const Cfg &c, double before, double wn) { return c.rule == 1 ? (before <= c.t1 ? (int)c.hi : before <= c.t2 ? 1 : 0) : c.rule == 2 ? (wn >= c.t1 ? (int)c.hi : 1) : 0; }
static void ahead(const Cfg &c, Dev &s, int l, const std::vector<Tok> &tk) {     // loading ahead: what layer l will use
    if (l >= NL) return; for (auto &k_ : tk) { const float *w = k_.w + l * KT; int o[KT]; for (int i = 0; i < KT; i++) o[i] = i; std::sort(o, o + KT, [&](int a, int b) { return w[a] > w[b]; }); double ws = 0, b = 0; for (int i = 0; i < KT; i++) ws += w[i];
        for (int r = 0; r < KT; r++) { const double wn = w[o[r]] / ws; const int n = c.rule > 0 ? wants(c, b, wn) : r < c.r1 ? (int)c.nl : 0, key = l * NE + k_.idx[l * KT + o[r]]; b += wn; if (!n) continue; Need nn{key, l, 1e3, n > 1 ? 1e3 : 0.}; if (s.lev[key] < n) s.need.push_back(nn); pin(c, s, nn); } }
}
static void foresee(const Cfg &c, Dev &s, int l, const std::vector<Tok> &tk) {   // ours: what the first looks of this pass will probably use in the next layers
    for (int a = 0; a < (int)c.la && l + 1 + a < NL; a++) { const int m = l + 1 + a; for (auto &k_ : tk) if (!k_.sec) { const float *w = k_.w + m * KT; double ws = 0; for (int i = 0; i < KT; i++) ws += w[i]; if (c.raw > 0) ws = 1;
        for (int i = 0; i < KT; i++) { int o = 0; for (int z = 0; z < KT; z++) o += w[z] > w[i]; const double q = k_.q * c.lq[std::min(a, 3)] * std::pow(c.lr, o), wn = w[i] / ws, Dl = Dlow(c, wn, m) * q, V = std::max(Dskip(c, wn, m) * q - Dl * c.er[1], 0.0); const int key = m * NE + k_.idx[m * KT + i];
            Need *n = nullptr; for (auto &x : s.need) if (x.layer == m && x.key == key) { n = &x; break; } if (a + 1 < (int)c.la && l > 0) continue;      // counted when it came into sight
            if (!n) { s.need.push_back({key, m, 0, 0}); n = &s.need.back(); } n->vb += V; n->vr += Dl; if (s.lev[key]) pin(c, s, *n); } } }
}
static void late_in(const Cfg &c, const Tab &T, Dev &s, int l, std::vector<Tok> &tk) {
    advance(c, T, s, s.t); s.curl = s.open = l; s.t0 = s.t;
    for (auto &p : s.landed) { double e = c.sz[0] / c.ram + c.dup * (p.us.size() - 1); s.put(6, p.key, p.us.size(), s.t); s.t += e; s.c[T_EXP] += e; for (auto &u : p.us) { s.c[N_LATE]++; if (tk[u.first].ar) tk[u.first].ar[p.layer * KT + u.second] = l; } }
    s.landed.clear(); s.pend.erase(std::remove_if(s.pend.begin(), s.pend.end(), [&](const Pend &p) { return l - p.layer > (int)c.maxd; }), s.pend.end());
}
static void layer(const Cfg &c, const Tab &T, Dev &s, int l, std::vector<Tok> &tk_, double pa) {
    static thread_local std::vector<Tok> act; static thread_local std::vector<int> full; bool part = false; for (auto &k : tk_) part |= k.from > l; if (part) { act.clear(); full.clear(); for (size_t i = 0; i < tk_.size(); i++) if (tk_[i].from <= l) { act.push_back(tk_[i]); full.push_back(i); } } std::vector<Tok> &tk = part ? act : tk_; if (tk.empty()) { late_in(c, T, s, l, tk_); s.open = l + 1; unpin(s, l); return; }
    if (c.pre > 0) for (int d = l ? (int)c.pre : 1; d <= (int)c.pre; d++) ahead(c, s, l + d, tk); late_in(c, T, s, l, tk_); const int N = tk.size(); const double de = c.dense + (N - 1) * c.c2, tl = s.t + de; s.c[T_DENSE] += de; advance(c, T, s, tl); s.open = l + 1;
    s.need.erase(std::remove_if(s.need.begin(), s.need.end(), [&](const Need &n) { return n.layer == l; }), s.need.end());
    if (c.la > 0) foresee(c, s, l, tk);
    const uint8_t *Lv = s.lev.data() + l * NE; for (auto &k : tk) if (k.lm) for (int e = 0; e < NE; e += 2) k.lm[l * 128 + e / 2] = Lv[e] | (Lv[e + 1] << 4);
    struct U { int key, n = 0; double zb = 0, zr = 0, vb = 0; bool must = false; int fin = 0; bool wt = false; int ns = 0, nf = 0; double sb = 0, sl = 0; int nlv = 0; }; static thread_local std::vector<U> us; us.clear(); static thread_local std::vector<double> Ds, Dl, Vb, Wn; Wn.resize(N * KT); Ds.resize(N * KT); Dl.resize(N * KT); Vb.resize(N * KT); static thread_local std::vector<int> at; at.resize(N * KT);
    for (int q = 0; q < N; q++) {
        Tok &k_ = tk[q]; float w[KT]; for (int i = 0; i < KT; i++) w[i] = k_.sec && k_.a1 && k_.a1[l * KT + i] != 255 ? k_.wt[l * KT + i] : k_.w[l * KT + i]; const int16_t *ix = k_.idx + l * KT; int o[KT]; for (int i = 0; i < KT; i++) o[i] = i; std::sort(o, o + KT, [&](int a, int b) { return w[a] > w[b]; }); double ws = 0; for (int i = 0; i < KT; i++) ws += w[i]; if (c.raw > 0) ws = 1;
        const double R = k_.sec ? c.r2 : c.r1, W = k_.sec ? c.w2 : c.w1, X = k_.sec ? c.x2 : c.x1;
        double bef = 0; for (int r = 0; r < KT; r++) {
            int i = o[r], k = l * NE + ix[i], z = q * KT + i; double wn = w[i] / ws; Wn[z] = wn; Ds[z] = Dskip(c, wn, l); Dl[z] = Dlow(c, wn, l); Vb[z] = std::max(Ds[z] - Dl[z] * c.er[1], 0.0); if (!k_.sec) { const double g = c.fs > 0 ? k_.v : 1; use(c, s, k, Vb[z] * g, Dl[z] * g); }
            int f = -1; for (size_t a = 0; a < us.size(); a++) if (us[a].key == k) f = a; if (f < 0) { f = us.size(); us.push_back({}); us[f].key = k; } at[z] = f; U &u = us[f]; u.n++; if (k_.sec) u.ns++; else if (wn >= c.s1) u.nf++; u.sb += Vb[z] * k_.q; u.sl += Dl[z] * k_.q; u.zb += Vb[z] * k_.q / W; u.zr += Dl[z] * k_.q / X; u.must |= r < R && k_.q >= c.qth; if (c.rule > 0) { u.nlv = std::max(u.nlv, wants(c, bef, wn)); bef += wn; }
        }
    }
    double comp = 0, x = tl, last = 0; bool nd = false; s.put(3, l, tl, N, de);
    for (auto &u : us) { int L = s.lev[u.key]; u.fin = L; u.wt = L < u.nlv ? true : L == 0 ? (u.must || u.zb / c.sz[0] >= 1) : L < (int)c.nl && u.zr * T.dn[L] >= 1; nd |= u.wt; if (c.um > 0 && L && !u.wt) { const double lim = c.um / c.ram; if (u.sb / c.sz[0] < lim) { u.fin = 0; continue; } int a = 1; while (a < L && u.sl * T.dn[a] >= lim) a++; u.fin = L = a; } if (!u.wt && L && u.ns + u.nf) comp += c.upto(u.ns ? L : std::min<int>(L, c.f1)) / c.ram + c.dup * (u.ns + u.nf - 1); }
    if (nd) {
        if (s.cur >= 0) { bool mine = false; for (auto &u : us) mine |= u.wt && u.key == s.cur; if (!mine) for (size_t i = 0; i < s.part.size(); i++) if (s.part[i].key == s.cur) { double r = std::fmod(s.part[i].rem, c.chunk); s.part[i].rem -= r; x += r / c.ssd; if (s.part[i].rem <= 1e-9) { int k = s.cur; left(c, s, k, true); finished(c, T, s, k, x); } break; } s.cur = -1; }
        for (auto &u : us) if (u.wt) {
            int k = u.key, G = s.lev[k], L = G; bool in = true; if (G >= (int)c.nl) { u.fin = G; continue; } s.c[L ? N_WR : N_WB]++;
            do { x += (G == L ? left(c, s, k, true) : c.sz[G]) / c.ssd; if (in) in = land(c, T, s, k, x); else s.put(1, k, G, 0, x); G++; } while (G < (int)c.nl && (G < u.nlv || u.zr * T.dn[G] >= 1));
            u.fin = G; last = c.upto(G) / c.ram + c.dup * (u.n - 1); comp += last;
        }
        s.acc = std::max(s.acc, x);
    }
    unpin(s, l); if (s.on) for (auto &u : us) if (u.fin) s.put(4, u.key, u.fin, u.wt ? u.n : u.ns + u.nf, u.wt);
    for (int q = 0; q < N; q++) { Tok &k_ = tk[q]; for (int i = 0; i < KT; i++) {
        int z = q * KT + i, k = l * NE + k_.idx[l * KT + i]; U &u = us[at[z]]; const bool cut = u.fin && !k_.sec && !u.ns && !u.wt && Wn[z] < c.s1; if (k_.ar) { k_.ar[l * KT + i] = u.fin && !cut ? 0 : 255; k_.lv[l * KT + i] = !u.fin ? 1 : k_.sec || u.ns || u.wt ? u.fin : std::min<int>(u.fin, c.f1); }
        const double v = Vb[z] * k_.q * (k_.sec ? 1 : 1 - k_.pa); if (!u.fin && !s.lev[k]) { Pend *p = nullptr; for (auto &y : s.pend) if (y.key == k) p = &y; if (!p) { s.pend.push_back({k, l, 0, {}}); p = &s.pend.back(); } p->v += v; p->us.push_back({part ? full[q] : q, i}); }
        if (!k_.sec && k_.pa > 0 && u.fin < (int)c.nl) { Need *n = nullptr; for (size_t a = s.need.size(); a-- > 0 && s.need[a].layer == l + NL;) if (s.need[a].key == k) { n = &s.need[a]; break; } if (!n) { s.need.push_back({k, l + NL, 0, 0}); n = &s.need.back(); } n->vb += Vb[z] * k_.pa * k_.q; n->vr += Dl[z] * k_.pa * k_.q; }
    } }
    const double end = std::max(tl + comp, nd ? x + last : 0.0); s.c[T_EXP] += comp; s.c[T_WAIT] += end - tl - comp; s.t = end; s.put(5, l, end);
}
static void forget(const Cfg &c, Dev &s, const Tok &k) {                         // a token that turned out wrong: take back what it did to the scores
    for (int l = 0; l < NL; l++) { double ws = 0; for (int i = 0; i < KT; i++) ws += k.w[l * KT + i]; if (c.raw > 0) ws = 1; for (int i = 0; i < KT; i++) { double wn = k.w[l * KT + i] / ws, Dl = Dlow(c, wn, l); const double g = c.fs > 0 ? k.v : 1; use(c, s, l * NE + k.idx[l * KT + i], -std::max(Dskip(c, wn, l) - Dl * c.er[1], 0.0) * g, -Dl * g); } }
}
static double lossof(const Cfg &c, const float *w, const float *wt, const uint8_t *ar, const uint8_t *lv) {      // damage of a finished look, as far as the device can know it (experts it did not compute: expected contribution)
    double d = 0; for (int l = 0; l < NL; l++) { double x[KT], ws = 0; for (int i = 0; i < KT; i++) { int z = l * KT + i; x[i] = ar[z] == 255 ? w[z] : wt[z]; ws += x[i]; } if (c.raw > 0) ws = 1; for (int i = 0; i < KT; i++) { int z = l * KT + i, a = ar[z]; double wn = x[i] / ws, ds = Dskip(c, wn, l), dl = Dlow(c, wn, l) * c.er[lv[z]]; d += a == 255 ? ds : a ? (ds - dl) * (1 - c.g[a - l]) + dl : dl; } } return d;
}
static int from_layer(const Cfg &c, const float *w, const float *wt, const uint8_t *ar, const uint8_t *lv) {      // first layer where the losses added up pass sf x rth
    const double lim = c.sf * c.rth; double d = 0; for (int l = 0; l < NL; l++) { double x[KT], ws = 0; for (int i = 0; i < KT; i++) { int z = l * KT + i; x[i] = ar[z] == 255 ? w[z] : wt[z]; ws += x[i]; } if (c.raw > 0) ws = 1; for (int i = 0; i < KT; i++) { int z = l * KT + i, a = ar[z]; double wn = x[i] / ws, ds = Dskip(c, wn, l), dl = Dlow(c, wn, l) * c.er[lv[z]]; d += a == 255 ? ds : a ? (ds - dl) * (1 - c.g[a - l]) + dl : dl; } if (d > lim) return l; } return NL - 1;
}
static void tally(const Cfg &c, Dev &s, const Tok &k) {                          // final state of one token
    for (int l = 0; l < NL; l++) { double ws = 0; for (int i = 0; i < KT; i++) ws += k.wt[l * KT + i]; if (c.raw > 0) ws = 1; for (int i = 0; i < KT; i++) { double wn = k.wt[l * KT + i] / ws; int a = k.ar[l * KT + i], L = k.lv[l * KT + i]; s.c[N_USE]++; double ds = Dskip(c, wn, l), dl = Dlow(c, wn, l) * c.er[L]; if (a == 255) { s.c[N_SKIP]++; s.c[D_SKIP] += ds; } else if (a) { s.c[D_SKIP] += (ds - dl) * (1 - c.g[a - l]); s.c[D_LOW] += dl; } else { s.c[LV0 + L]++; s.c[D_LOW] += dl; } } }
}
extern "C" {
void *s5_new(int B) { Eng *e = new Eng(); for (int i = 0; i < B; i++) e->d.push_back(new Dev()); return e; }
void s5_free(void *h) { delete (Eng *)h; }
int s5_set(void *h, const char *k, double v) { double *p = ((Eng *)h)->c.f(k); if (!p) return 0; *p = v; return 1; }
void s5_tab(void *h, const double *g, const double *sens, const double *senl, const float *P) { Cfg &c = ((Eng *)h)->c; if (senl) memcpy(c.senl, senl, sizeof c.senl); if (g) memcpy(c.g, g, sizeof c.g); if (sens) memcpy(c.sens, sens, sizeof c.sens); if (P) memcpy(c.P.data(), P, NK * 4); }
void s5_ext(void *h, int b, const float *xb, const float *xr) { Dev &s = *((Eng *)h)->d[b]; s.xb = xb; s.xr = xr; }
void s5_first(void *h, int b, const uint8_t *fl) { ((Eng *)h)->d[b]->fl = fl; }      // [T]: 32 / value of the first look of each token
int s5_log(void *h, int b, double *out, int n) { Dev &s = *((Eng *)h)->d[b]; const int m = s.lg.size(); if (out) memcpy(out, s.lg.data(), 8 * (size_t)std::min(n, m)); return m; }
int s5_state(void *h, int b, uint8_t *lev, double *t) { Dev &s = *((Eng *)h)->d[b]; memcpy(lev, s.lev.data(), NK); t[0] = s.t; t[1] = s.acc; t[2] = s.used; return 0; }
void s5_ready(void *h) { Eng *e = (Eng *)h; const Tab T = tabs(e->c); for (auto s : e->d) for (int k = 0; k < NK; k++) setlev(e->c, T, *s, k, s->lev[k]); }
void s5_stats(void *h, double *out, int reset) { Eng *e = (Eng *)h; memset(out, 0, C_N * 8); for (auto s : e->d) { for (int i = 0; i < C_N; i++) out[i] += s->c[i]; if (reset) memset(s->c, 0, sizeof s->c); } }
// One text of T tokens. again [T]: look at this token again; a1ok [T]: the answer of its first look is the next token of the text; chg [T]: the second look changes the answer.
// Guesses made after token t (its answer known): right [T] = how many in a row are right, gp [T, ND] = chance of each. seg: speed is only counted from this token on (t0 .. T).
// Out: ar, lv [T, 40, 8], lm [T, 40, 128] of the look that counts, a1, l1 [T, 40, 8] of the first look; seen [T]: 1 = one look, 2 = two looks
void s5_run(void *h, int b, int T_, const int16_t *idx, const float *w, const float *wt, const uint8_t *again, const uint8_t *a1ok, const uint8_t *chg, const uint8_t *right, const float *gp, int from, double *time, uint8_t *ar, uint8_t *lv, uint8_t *lm, uint8_t *a1, uint8_t *l1, uint8_t *seen) {
    Eng *e = (Eng *)h; Dev &s = *e->d[b]; const Cfg &c = e->c; if (!wt) wt = w; const Tab T = tabs(c); const size_t n8 = NL * KT, n1 = NL * 128; const int nd = std::min<int>(c.nd, ND); std::vector<uint8_t> ba(ar ? 0 : T_ * n8), bv(ar ? 0 : T_ * n8), ga((ND + 2) * n8), gv((ND + 2) * n8), counted(T_, 0); uint8_t *AR = ar ? ar : ba.data(), *LV = lv ? lv : bv.data();
    std::vector<float> FB, FR; if (c.orc > 0) { FB.assign((size_t)(T_ + 1) * NK, 0.f); FR.assign((size_t)(T_ + 1) * NK, 0.f); const float f = std::exp2(-1 / c.orh); for (int j = T_ - 1; j >= 0; j--) { float *b0 = &FB[(size_t)j * NK], *b1 = b0 + NK, *r0 = &FR[(size_t)j * NK], *r1 = r0 + NK; for (int k = 0; k < NK; k++) { b0[k] = f * b1[k]; r0[k] = f * r1[k]; }
        for (int l = 0; l < NL; l++) { const float *wj = w + j * n8 + l * KT; double ws = 0; for (int i = 0; i < KT; i++) ws += wj[i]; for (int i = 0; i < KT; i++) { int key = l * NE + idx[j * n8 + l * KT + i]; double wn = wj[i] / ws, Dl = Dlow(c, wn, l); b0[key] += std::max(Dskip(c, wn, l) - Dl * c.er[1], 0.0); r0[key] += Dl; } } } }
    std::vector<uint8_t> fa; int n = 0; std::vector<int> run; std::vector<Tok> tk; double start = s.t; bool started = false;      // run: accepted tokens of the last pass
    const double pa0 = c.pa; const auto fc = [&](int j) { return c.fac > 0 && again ? std::max<int>(again[j], 1) / 32. : 1.; };
    while (n < T_ || !run.empty()) {
        const double pa = pa0 < 0 ? s.share : pa0;
        if (!started && n >= from) { started = true; start = s.t; memset(s.c, 0, sizeof s.c); }
        size_t f = 0; while (f < run.size() && !(c.rth > 0 ? lossof(c, w + run[f] * n8, wt + run[f] * n8, AR + run[f] * n8, LV + run[f] * n8) > c.rth * fc(run[f]) : again && again[run[f]])) f++;                            // second looks start at the first unsure token
        std::vector<int> sec(run.begin() + f, run.end()); if (n >= T_ && sec.empty()) break;
        s.on = c.log > 0 && started; s.put(7, n, sec.size(), s.t, run.size()); int lost = -1; for (int j : sec) if (chg && again[j] && chg[j]) { lost = j; break; }
        // the MTP head guesses: as long as the whole run is likely enough
        int k = 0; double q = 1; std::vector<double> qs{1}; if (n < T_ && n > 0 && nd > 0) while (k < nd) { q *= gp[(size_t)(n - 1) * ND + k]; if (q < c.qth) { s.t += k < nd ? c.mt : 0; s.c[T_DRAFT] += c.mt; break; } k++; qs.push_back(q); s.t += c.mt; s.c[T_DRAFT] += c.mt; }
        const int good = n < T_ && n > 0 ? std::min<int>(right ? right[n - 1] : 0, T_ - 1 - n) : 0; advance(c, T, s, s.t);
        // what the second looks need is known: keep it, load it
        for (int l = 0; l < 2 * NL; l++) unpin(s, l); s.need.clear();
        std::vector<int> fr(sec.size(), 0); if (c.sf > 0) for (size_t i = 0; i < sec.size(); i++) { const size_t o = sec[i] * n8; fr[i] = from_layer(c, w + o, wt + o, AR + o, LV + o); s.c[N_FROM] += fr[i]; }
        for (size_t q_ = 0; q_ < sec.size(); q_++) for (int j = sec[q_], l = fr[q_]; l < NL; l++) { float wj[KT]; double ws = 0; for (int i = 0; i < KT; i++) { size_t z = j * n8 + l * KT + i; wj[i] = AR[z] != 255 ? wt[z] : w[z]; ws += wj[i]; } if (c.raw > 0) ws = 1; for (int i = 0; i < KT; i++) { int key = l * NE + idx[j * n8 + l * KT + i]; double wn = wj[i] / ws, Dl = Dlow(c, wn, l), V = std::max(Dskip(c, wn, l) - Dl * c.er[1], 0.0); const double gn = 1 / fc(j); Need nn{key, l, V * gn, Dl * gn}; if (s.lev[key] < (int)c.nl) s.need.push_back(nn); if (s.lev[key]) pin(c, s, nn); } }
        if (c.orc > 0) { const float *b = &FB[(size_t)std::min(n, T_) * NK], *r = &FR[(size_t)std::min(n, T_) * NK]; const float q = c.orc; for (int k = 0; k < NK; k++) { s.Sb[k] = (1 - q) * s.Sb[k] + q * b[k]; s.Sr[k] = (1 - q) * s.Sr[k] + q * r[k]; } }
        if (s.xb && n <= T_) { memcpy(s.Sb, s.xb + (size_t)n * NK, NK * 4); memcpy(s.Sr, s.xr + (size_t)n * NK, NK * 4); }
        s.curl = s.open = 0; s.t0 = s.t; tk.clear(); (void)0;
        for (int j : sec) { fa.resize((sec.size() + 1) * n8); const size_t q = tk.size() * n8; memcpy(&fa[q], AR + j * n8, n8); tk.push_back({j, idx + j * n8, w + j * n8, 1 / fc(j), true, false, 0, AR + j * n8, LV + j * n8, lm ? lm + j * n1 : nullptr, wt + j * n8, nullptr}); }
        for (size_t i = 0; i < tk.size(); i++) { tk[i].a1 = &fa[i * n8]; tk[i].from = fr[i]; }
        if (n < T_) for (int i = 0; i <= k; i++) {
            bool gh = lost >= 0 || i > good; int j = gh ? (n + T_ / 2 + 7 * i) % T_ : n + i;
            const double v1 = s.fl ? 32. / std::max<int>(s.fl[j], 1) : 1.;      // first look: how much the answer of this token probably gains from precision, from the chance the MTP head gives its own guess
            tk.push_back({j, idx + j * n8, w + j * n8, qs[i] * v1, false, gh, again ? pa : 0, gh ? ga.data() + i * n8 : AR + j * n8, gh ? gv.data() + i * n8 : LV + j * n8, gh || !lm ? nullptr : lm + j * n1, wt + j * n8, nullptr, 0, v1});
        }
        s.pend.clear(); s.landed.clear(); for (int l = 0; l < NL; l++) layer(c, T, s, l, tk, pa); late_in(c, T, s, NL, tk); s.pend.clear(); const double hd = c.head + (tk.size() - 1) * c.h2; s.put(8, n < T_ ? k + 1 : 0, sec.size(), s.t, hd); advance(c, T, s, s.t + hd); s.t += hd; s.c[T_HEAD] += hd;
        s.c[N_PASS]++; s.c[N_SEC] += sec.size(); s.c[N_NEW] += n < T_ ? k + 1 : 0; s.c[N_GUESS] += k;
        for (auto &t : tk) if (!t.sec) { if (t.ghost || counted[t.j]) forget(c, s, t); else if (t.j <= n + good) { if (a1) { memcpy(a1 + t.j * n8, t.ar, n8); memcpy(l1 + t.j * n8, t.lv, n8); } } }
        for (size_t i = 0; i < f; i++) { tally(c, s, {run[i], idx + run[i] * n8, w + run[i] * n8, 1, false, false, 0, AR + run[i] * n8, LV + run[i] * n8, nullptr, wt + run[i] * n8, nullptr}); if (seen) seen[run[i]] = 1; }      // sure tokens: one look was enough
        int done = f;
        for (int j : sec) { tally(c, s, {j, idx + j * n8, w + j * n8, 1, true, false, 0, AR + j * n8, LV + j * n8, nullptr, wt + j * n8, nullptr}); if (seen) seen[j] = 2; done++; if (j == lost) break; }
        s.c[N_TOK] += done; if (pa0 < 0) for (int i = 0; i < done; i++) s.share += .011 * ((i < (int)f ? 0. : 1.) - s.share);
        if (lost >= 0) { s.c[N_LOST]++; for (int j : run) if (j > lost) counted[j] = 1; n = lost + 1; run.clear(); continue; }
        run.clear(); if (n >= T_) continue;
        int acc = 0; while (acc < std::min(k, good) && (!a1ok || a1ok[n + acc])) acc++;                   // a guess counts if it is the next token and the model says so itself
        for (int i = 0; i <= k; i++) { Tok &t = tk[sec.size() + i]; if (!t.ghost && i > acc && !counted[t.j]) forget(c, s, t); }
        for (int i = 0; i <= acc; i++) { run.push_back(n + i); counted[n + i] = 1; } s.c[N_ACC] += acc; n += acc + 1; next_tok(c, s, acc + 1);
    }
    s.c[T_ALL] = s.t - start; if (time) *time = s.t - start;
}
}
