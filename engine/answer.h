// The program writes its own text. Unlike `run`, nothing is recorded here: guesses come from the MTP head and are checked against the model's own picks, and token and n-gram rows are read while it writes.
// The order of the steps is that of Sim::text(); what happens when a guess is wrong or an answer is taken back is the same as in `run`.
// Lines in:  gen <new tokens> <temperature> <top p> <top k> <seed> <n> <n token ids>  |  stop
// Lines out: w <gpu or cpu: how prompts are read> <from this many tokens> <ms per token of the core, processor> <graphics card> <its name> | ready | t <token> (final, never taken back) | e <why> <prompt> <of it kept from before> <new> <ms prompt> <ms writing> <passes> <second looks> <taken back> <guesses> <right> <MB read> | x <error>
#pragma once
struct Rows {                                                                                    // rows of the word table (4 KB) and of the PLE table (16 rows of 128 weights, picked by a hash of the token and the two before it)
    int fe = -1, pad = 0; bool small = false; std::vector<int> f; std::vector<int64_t> at; int64_t rows = 0, mul[3], voc[16], off[16];
    // the PLE table: in 4.5 bpw (32 weights: fp16 scale and 16 bytes) if it is there, else in BF16 as in the original model. PLE=BF16 or PLE=4.5bpw asks for one of them
    bool table(const std::string &d, const char *idx) {
        FILE *h = fopen((d + idx).c_str(), "r"); if (!h) return false; long long a, b[3]; bool ok = fscanf(h, "%lld %lld %lld %lld %d", &a, b, b + 1, b + 2, &pad) == 5; rows = a; for (int i = 0; ok && i < 3; i++) mul[i] = b[i]; for (auto *v : {voc, off}) for (int i = 0; ok && i < 16; i++) { ok = fscanf(h, "%lld", &a) == 1; v[i] = a; }
        char p[4096]; f.clear(); at.clear(); while (ok && fscanf(h, "%lld %4095[^\n]", &a, p) == 2) { const int x = ssd_open(p[0] == '/' ? std::string(p) : d + "/" + p); if (x < 0) ok = false; else { f.push_back(x); at.push_back(a); } } fclose(h); return ok && !f.empty();
    }
    bool ple(const std::string &d) { const char *w = getenv("PLE"); small = !(w && !strcmp(w, "BF16")) && table(d, "/ple-4.5bpw.idx"); return small || (!(w && !strcmp(w, "4.5bpw")) && table(d, "/ngram.idx")); }
    void init(const std::string &d) { fe = ssd_open(d + "/embed.bin"); if (fe < 0) { perror("embed.bin"); exit(1); } if (!ple(d)) { fprintf(stderr, "the PLE table is missing\n"); exit(1); } }
    static void wide(const uint8_t *b, float *o) { for (int i = 0; i < HD; i++) { uint16_t h; memcpy(&h, b + 2 * i, 2); const uint32_t w = (uint32_t)h << 16; memcpy(o + i, &w, 4); } }
    static void bf16(const uint8_t *q, uint8_t *o) {                                            // a row in 4.5 bpw -> BF16
        static const float V[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        for (int g = 0; g < 4; g++, q += 18, o += 64) { uint16_t s; memcpy(&s, q, 2); const int e = s >> 10 & 31, m = s & 1023; const float d = (s >> 15 ? -1.f : 1.f) * (e ? ldexpf(1024 + m, e - 25) : ldexpf(m, -24)); uint16_t t[16]; for (int k = 0; k < 16; k++) { const float y = d * V[k]; uint32_t u; memcpy(&u, &y, 4); t[k] = (u + 0x7fff + (u >> 16 & 1)) >> 16; } for (int k = 0; k < 16; k++) { memcpy(o + 2 * k, t + (q[2 + k] & 15), 2); memcpy(o + 32 + 2 * k, t + (q[2 + k] >> 4), 2); } } }
    void piece(int i, const int *t, uint8_t *b) const {                                         // piece 0: the word row; 1 to 16: PLE rows. t: the token, the one before, the one before that
        if (!i) { if (pread(fe, b, 4096, (off_t)t[0] * 4096) != 4096) { perror("embed.bin"); abort(); } return; } const int e = i - 1; uint64_t x = 0; for (int p = 0; p < e / 8 + 2; p++) x ^= (uint64_t)(int64_t)t[p] * (uint64_t)mul[p]; int64_t r = (int64_t)x % voc[e]; if (r < 0) r += voc[e]; r += off[e];
        uint8_t q[256], *to = b + 4096 + e * 256; const int z = small ? 72 : 256; if (pread(f[r / rows], small ? q : to, z, at[r / rows] + r % rows * z) != z) { perror("PLE table"); abort(); } if (small) bf16(q, to); }
    void text(Text &t) const { std::vector<uint8_t> b(8192); for (int j = 0; j < (int)t.ids.size(); j++) { const int k[3] = {t.ids[j], j > 0 ? t.ids[j - 1] : pad, j > 1 ? t.ids[j - 2] : pad}; for (int i = 1; i <= 16; i++) piece(i, k, b.data()); wide(b.data() + 4096, &t.ng[(size_t)j * HD]); } }      // a test text brings its rows in BF16; this reads them again from the table in use
};
#include "prompt.h"
struct Ask { std::vector<int> ids; int fresh = 256, topk = 64; float temp = 0, topp = 1; uint64_t seed = 0; };
struct Writer {
    static constexpr int RS = 64, GROUPMAX = 18; static constexpr size_t N8 = NL * KT; Sim &S; Rows W; std::vector<int> eos, txt, g; int n = 0, TM = 0; std::vector<uint8_t> AR, LV, ag, fa, raw; std::vector<int16_t> ix, i1; std::vector<float> w, wt, w1; int key[RS][4]; double cx[21] = {0, .1, .2, .3, .4, .5, .6, .7, .8, .85, .9, .95, .97, .98, .99, .995, .998, .999, .9995, .9999, 1.}, cy[21] = {.02, .02, .11, .16, .24, .29, .37, .51, .51, .54, .62, .74, .74, .84, .84, .87, .92, .96, .96, .97, .99};      // how often a guess is right when the MTP head gives it this chance (from the tuning answers)
    Writer(Sim &s) : S(s), AR(RS * N8), LV(RS * N8), ag(RS, 32), fa((NM + 1) * N8), raw((size_t)RS * 8192), ix(RS * N8), i1(RS * N8), w(RS * N8), wt(RS * N8), w1(RS * N8) { memset(key, -1, sizeof key); S.tx.ring = RS; S.tx.emb.resize((size_t)RS * HD); S.tx.ng.resize((size_t)RS * HD); }
    double cal(double p) const { int i = 0; while (i < 19 && p > cx[i + 1]) i++; return cy[i] + (cy[i + 1] - cy[i]) * (std::min(p, 1.) - cx[i]) / (cx[i + 1] - cx[i]); }
    bool ends(int t) const { return std::find(eos.begin(), eos.end(), t) != eos.end(); }
    static size_t o(int j) { return (size_t)(j % RS) * N8; } int tok(int j) const { return j < 0 ? W.pad : j < (int)txt.size() ? txt[j] : g[j - txt.size()]; }
    void put(int a, int b) {                                                                    // rows of the tokens at places a to b, if they are not there yet
        std::vector<int> t; for (int j = a; j <= b; j++) { int *k = key[j % RS]; const int v[4] = {tok(j), tok(j - 1), tok(j - 2), j}; if (memcmp(k, v, 16)) { memcpy(k, v, 16); t.push_back(j % RS); } } if (t.empty()) return;
        each(t.size() * 17, [&](int i) { const int r = t[i / 17]; W.piece(i % 17, key[r], &raw[(size_t)r * 8192]); }); for (int r : t) { Rows::wide(&raw[(size_t)r * 8192], &S.tx.emb[(size_t)r * HD]); Rows::wide(&raw[(size_t)r * 8192 + 4096], &S.tx.ng[(size_t)r * HD]); } }
    Tok view(int j, bool first = false) { const size_t z = o(j); return {j, first ? &i1[z] : &ix[z], first ? &w1[z] : &w[z], 1, false, false, 0, &AR[z], &LV[z], nullptr, &wt[z], nullptr}; }
    double fc(int j) const { return std::max<int>(ag[j % RS], 1) / 32.; }
    // what is in RAM at the start: the experts that matter most in 4,096 recorded tokens of 16 ordinary texts
    void start(const std::string &f) {
        FILE *h = fopen(f.c_str(), "rb"); int T = 0; if (!h || fread(&T, 4, 1, h) != 1) { perror(f.c_str()); exit(1); } std::vector<uint8_t> id(T * N8); std::vector<uint16_t> v(T * N8); if (fread(id.data(), 1, id.size(), h) != id.size() || fread(v.data(), 2, v.size(), h) != v.size()) exit(1); fclose(h); const Cfg &c = S.R.c; const Tab &Tb = S.R.T; Dev &s = S.R.s; std::vector<int16_t> a(N8); std::vector<float> x(N8); for (int k = 0; k < NK; k++) setlev(c, Tb, s, k, 0);
        for (int t = 0; t < T; t++) { for (size_t i = 0; i < N8; i += 16) _mm512_storeu_ps(&x[i], _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)&v[t * N8 + i]))); for (size_t i = 0; i < N8; i++) { const int l = i / KT; const double Dl = Dlow(c, x[i], l); use(c, s, l * NE + id[t * N8 + i], std::max(Dskip(c, x[i], l) - Dl * c.er[1], 0.0), Dl); } next_tok(c, s, 1); }
        double u = 0; for (;;) { float b; const int k = best_next(s, b); if (k < 0 || u + c.sz[s.lev[k]] > c.cap) break; u += c.sz[s.lev[k]]; setlev(c, Tb, s, k, s.lev[k] + 1); } S.R.fill();
    }
    // the prompt up to place `to`, in blocks as large as the RAM allows; leaves everything as if the tokens had been written one by one
    std::unique_ptr<Sweep> cpu, card; double price = 4;                                        // 4 with 1 GB/s: about 91% top-1 after the tokens of a prompt. A faster SSD reads the same amount, only sooner
    int least = 8, gmin = 1 << 30;                  // gmin: from this many tokens on the graphics card is faster
    std::string ways(bool gpu) {                                                                 // which way is faster on this computer?
        cpu.reset(new Sweep(S, W)); if (gpu) { card.reset(new Sweep(S, W, 1)); if (!card->gp) card.reset(); } if (!card) return "cpu"; const double gb = card->gbytes * 1e-9 + (card->ga.unified ? 0 : .85); card->try4(8); cpu->try4(8); const int a = 16, b = std::min({256, card->Cm, (int)S.R.freeb.size() / 2}); const double c = cpu->try4(b) / b, g0 = std::min(card->try4(a), card->try4(a)), g1 = std::min(card->try4(b), card->try4(b)), k = std::max(0., (g1 - g0) / (b - a)), f = std::max(0., g0 - k * a); if (c > k * 1.1) gmin = (int)(f / (c - k)) + 1;
        char t[256]; snprintf(t, sizeof t, "%s %d %.2f %s", gmin > (1 << 24) ? "slow" : "gpu", gmin, gb, card->ga.name); if (gmin > (1 << 24)) { card->ga.end(); card.reset(); } return t; }
    bool sweep(int to, std::atomic<bool> &stop) {
        Sweep *sw = card && to - n >= gmin ? card.get() : cpu.get(); sw->price = price; sw->halt = &stop; int most = std::max(256, S.R.nb / 8); if (sw->gp) most = std::min(most, sw->Cm); if (n > 0 && c_nd() > 0 && S.mfed < n) { put(n, n); S.guess(S.mfed, n, false, true); }
        while (n < to) { const int left_ = to - n, m = left_ <= most ? left_ : left_ < 2 * most ? (left_ + 1) / 2 : most; const bool ok = sw->block(txt.data(), n, m); if (ok && c_nd() > 0) heads(sw, n, m); sw->finish(); if (!ok) { n = S.mfed = 0; S.N.reset(); return false; } n += m; S.mfed = n - 1; } return true; }
    double c_nd() const { return S.R.c.nd; }
    void heads(Sweep *sw, int a, int m) {                                                                   // the MTP head gets its keys and values for the block
        for (int p = a; p < a + m; p += 16) { const int k = std::min(16, a + m - p); for (int i = 0; i < k; i++) memcpy(S.hs + (size_t)((p + i) % RG) * H4, sw->hy(p + i - a), H4 * 4);
            for (int i = 1; i <= k; i++) { const int j = p + i; if (j < a + m) { memset(key[j % RS], -1, sizeof key[0]); Rows::wide(sw->raw(j - a), &S.tx.emb[(size_t)(j % RS) * HD]); } else put(j, j); } S.guess(p, p + k, false, true); } }
    std::string write(const Ask &q, std::atomic<bool> &stop, FILE *out) {
        Sim &Z = S; const Cfg &c = Z.R.c; Dev &s = Z.R.s; const int np = q.ids.size(), lim = std::min(np + q.fresh - 1, TM - 1); if (np < 1 || np >= TM) return "x the text has " + std::to_string(np) + " tokens, the limit is " + std::to_string(TM - 1);
        const bool keep = n > 0 && n < np && std::equal(txt.begin(), txt.begin() + n, q.ids.begin()); const int from = keep ? n : 0; txt = q.ids; g.clear(); if (!keep) { n = Z.mfed = 0; Z.N.reset(); }
        Z.temp = q.temp; Z.topp = q.topp; Z.topk = q.topk; Z.seed = q.seed; Z.oth = false; Z.RX = nullptr; if ((int)Z.top1.size() < TM + NM) Z.top1.assign(TM + NM, 0); std::vector<int> run, sec; std::vector<Tok> tk; int sent = np, tx_[NM]; bool began = false; static Net::Best best[NM]; memset(s.c, 0, sizeof s.c); Z.N.tm = Tm(); memset(PH, 0, sizeof PH); const double rd0 = Z.R.rd, t0 = now(); double t1 = t0; const char *why = "stop";
        if (np - 1 - n >= least) { if (!sweep(np - 1, stop)) return "e stopped " + std::to_string(np) + " 0 0 0 0 0 0 0 0 0 0"; s.c[N_PASS] = 1; sent = np; }
        Z.R.mu.lock(); s.t = s.t0 = now(); Z.R.mu.unlock(); Z.R.state = 1; const int nd = std::min<int>(c.nd, ND);
        for (;;) {
            size_t f = 0; while (f < run.size() && !(c.rth > 0 && lossof(c, &w[o(run[f])], &wt[o(run[f])], &AR[o(run[f])], &LV[o(run[f])]) > c.rth * fc(run[f]))) f++; sec.assign(run.begin() + f, run.end()); s.c[N_TOK] += f;
            const bool end = n >= np && n < (int)txt.size() && ends(txt[n]), more = n < lim && !end; const int fin = sec.empty() ? n : sec[0]; if (!began && fin >= np) { began = true; t1 = now(); }
            const int s0 = sent; for (; sent <= fin && sent < (int)txt.size(); sent++) fprintf(out, "t %d\n", txt[sent]); if (sent > s0) fflush(out); if (stop) { why = "stopped"; break; } if (sec.empty() && !more) { why = end ? "stop" : "length"; break; }
            int k = 0; double p = 1; std::vector<double> qs{1}; g.clear();
            if (more) { put(n, n); if (n < np - 1) { k = std::min({8, np - 1 - n, NM - 1 - (int)sec.size()}); qs.assign(k + 1, 1.); if (n > 0 && nd > 0) { Z.guess(Z.mfed, n, false, true); Z.mfed = n; } }
                else if (n > 0 && nd > 0) { bool first = true; while (k < nd && n + k + 1 < lim) { if (first) { Z.guess(Z.mfed, n, false); Z.mfed = n; } else Z.guess(n + k - 1, n + k, true); first = false; p *= cal(Z.gp); if (p < c.qth) break; g.push_back(Z.gtok); k++; qs.push_back(p); put(n + k, n + k); } } put(n, n + k); }
            // the same steps as in Sim::text()
            Z.R.mu.lock(); for (int l = 0; l < 2 * NL; l++) unpin(s, l); s.need.clear();
            for (int j : sec) for (int l = 0; l < NL; l++) for (int i = 0; i < KT; i++) { const size_t z = o(j) + l * KT + i; const int e = l * NE + ix[z]; const double wn = AR[z] != 255 ? wt[z] : w[z], Dl = Dlow(c, wn, l), V = std::max(Dskip(c, wn, l) - Dl * c.er[1], 0.0), gn = 1 / fc(j); const Need nn{e, l, V * gn, Dl * gn}; if (s.lev[e] < (int)c.nl) s.need.push_back(nn); if (s.lev[e]) pin(c, s, nn); }
            s.curl = s.open = 0; s.t = s.t0 = now(); tk.clear(); for (int j : sec) { memcpy(&fa[tk.size() * N8], &AR[o(j)], N8); tx_[tk.size()] = j; Tok t = view(j); t.q = 1 / fc(j); t.sec = true; t.a1 = &fa[tk.size() * N8]; tk.push_back(t); } if (more) for (int i = 0; i <= k; i++) { tx_[tk.size()] = n + i; Tok t = view(n + i); t.q = qs[i]; t.pa = c.pa; tk.push_back(t); }
            s.pend.clear(); s.landed.clear(); for (auto &h : Z.R.landed) Z.R.drop(h.second); Z.R.landed.clear(); Z.R.mu.unlock(); const int ns = sec.size(); Z.pass(tk, tx_, n - ns, more ? k + 1 : 0, ns, best);
            Z.R.mu.lock(); s.pend.clear(); s.c[N_PASS]++; s.c[N_SEC] += ns; if (more) { s.c[N_NEW] += k + 1; if (n >= np - 1) s.c[N_GUESS] += k; }
            int lost = -1; for (int i = 0; i < ns && lost < 0; i++) { const int j = sec[i]; s.c[N_TOK]++; if (j + 1 >= np && Z.top1[j] != txt[j + 1]) lost = j; }
            if (lost >= 0) { s.c[N_LOST]++; if (more) for (int i = 0; i <= k; i++) forget(c, s, tk[ns + i]); for (int j : run) if (j > lost) forget(c, s, view(j, true)); n = lost + 1; Z.mfed = std::min(Z.mfed, n - 1); txt.resize(n); txt.push_back(Z.top1[lost]); run.clear(); Z.R.mu.unlock(); continue; }
            run.clear(); if (!more) { Z.R.mu.unlock(); continue; }
            for (int i = 0; i <= k; i++) { const int j = n + i; ag[j % RS] = Sim::unsure(Z.lead[ns + i]); memcpy(&i1[o(j)], &ix[o(j)], N8 * 2); memcpy(&w1[o(j)], &w[o(j)], N8 * 4); }
            const bool q0 = n >= np - 1; int acc = 0; bool over = false; while (acc < k) { const int j = n + acc + 1, t = tok(j); if (j >= np && t != Z.top1[j - 1]) break; if (j >= (int)txt.size()) { txt.push_back(t); g.erase(g.begin()); } if (j >= np && ends(t)) { over = true; break; } acc++; }
            for (int i = acc + 1; i <= k; i++) forget(c, s, tk[ns + i]); for (int i = 0; i <= acc; i++) run.push_back(n + i); if (q0) s.c[N_ACC] += acc; n += acc + 1; if (!over && n >= (int)txt.size()) txt.push_back(Z.top1[n - 1]); next_tok(c, s, acc + 1); Z.R.mu.unlock();
        }
        const double t2 = now(); Z.R.state = 0; char b[400]; snprintf(b, sizeof b, "e %s %d %d %d %.1f %.1f %.0f %.0f %.0f %.0f %.0f %.1f", why, np, from, sent - np, t1 - t0, t2 - t1, s.c[N_PASS], s.c[N_SEC], s.c[N_LOST], s.c[N_GUESS], s.c[N_ACC], Z.R.rd - rd0); return b;
    }
};
static double settings(Sim &S, Eng *e, const char *file) { double spare = 512; FILE *f = fopen(file, "r"); if (!f) { perror(file); exit(1); } char k[64], v[64]; while (fscanf(f, "%63s %63s", k, v) == 2) { if (!strcmp(k, "spare")) spare = atof(v); else if (!strcmp(k, "hold")) S.R.hold_ = atoi(v); else if (!strcmp(k, "label") || !strcmp(k, "live") || !strcmp(k, "six") || !strcmp(k, "nosim")) continue; else if (!s5_set(e, k, atof(v))) { fprintf(stderr, "unknown setting %s\n", k); exit(1); } } fclose(f); return spare; }
static int serve_main(Sim &S, const std::string &d, const std::string &shm, const char *settings_, const char *eos, int ctx, int th) {
    Eng *e = (Eng *)s5_new(1); const double spare = settings(S, e, settings_);
    S.N.live = true; S.init(d, shm, ctx); S.R.init(e->c, shm + "/experts.bin", d + "/rows.bin", (int)spare); Writer W(S); W.price = 4; if (getenv("PRICE")) W.price = atof(getenv("PRICE")); if (getenv("LEAST")) W.least = atoi(getenv("LEAST")); W.TM = ctx; W.W.init(d); { std::stringstream x(eos); std::string p; while (std::getline(x, p, ',')) W.eos.push_back(atoi(p.c_str())); } W.start(d + "/start.bin"); std::thread io([&] { S.R.storage(th); });
    std::mutex mu; std::condition_variable cv; std::deque<Ask> todo; std::atomic<bool> stop{false}; bool over = false;
    std::thread in([&] { std::string l; while (std::getline(std::cin, l)) { std::stringstream x(l); std::string c; x >> c; if (c == "stop") stop = true; else if (c == "gen") { Ask a; int m = 0; x >> a.fresh >> a.temp >> a.topp >> a.topk >> a.seed >> m; a.ids.resize(std::max(0, m)); for (int &t : a.ids) x >> t; if (!x) a.ids.clear(); std::lock_guard<std::mutex> g(mu); stop = false; todo.push_back(a); cv.notify_one(); } } std::lock_guard<std::mutex> g(mu); over = true; stop = true; cv.notify_one(); });
    printf("w %s\n", W.ways(!getenv("PES_GPU") || atoi(getenv("PES_GPU"))).c_str()); printf("ready\n"); fflush(stdout);
    for (;;) { Ask a; { std::unique_lock<std::mutex> g(mu); cv.wait(g, [&] { return over || !todo.empty(); }); if (todo.empty()) break; a = todo.front(); todo.pop_front(); } const std::string r = W.write(a, stop, stdout); printf("%s\n", r.c_str()); fflush(stdout); }
    S.R.state = 2; io.join(); in.join(); TP.end(); fflush(stdout); _exit(0);
}
