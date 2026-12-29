// clang++ -std=c++20 -O2 tests/test_keep.cpp -o /tmp/test_keep && /tmp/test_keep
// Conversations on the SSD, with a toy model whose state and cache are known for every text: random conversations that go on, branch off, come back, are cut short and read long texts.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#include "../engine/shared/keep.h"
#include <fcntl.h>
#include <unistd.h>
static uint64_t mix(uint64_t h, uint64_t x) { h ^= x + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); return h * 0xff51afd7ed558ccdull; }
struct Toy {                                                                                     // state: a number made of all tokens (cannot go back). cache: a number for every position, made of all tokens up to there. RAM for the cache is given back when a short text begins
    uint64_t st[512] = {}; std::vector<uint64_t> kv; int n = 0, open_ = 0, settled = 0; uint64_t late = 0; Keep K; std::vector<int> txt; long read = 0; bool live = false;
    void step(int t, uint64_t pic) { const uint64_t h = mix(mix(st[0], late), 0); (void)h; cur = mix(cur, mix(t, pic)); if ((int)kv.size() <= n) kv.resize((n / 64 + 1) * 64); kv[n] = cur; n++; read++; }
    uint64_t cur = 1;                                                                            // the open work: st is only right after settle()
    void settle(int p) { assert(p == n); for (int i = 0; i < 512; i++) st[i] = mix(cur, i); settled = p; }
    Toy() { K.per = 64; K.state = [this](int) { return std::vector<iovec>{{st, 256 * 8}, {st + 256, 256 * 8}, {&cur, 8}}; }; K.slab = [this](int i) { return std::vector<iovec>{{&kv[(size_t)i * 64], 32 * 8}, {&kv[(size_t)i * 64 + 32], 32 * 8}}; };
        K.room_for = [this](int np) { kv.resize((np / 64 + 2) * 64); }; K.settle = [this](int p) { settle(p); }; K.set = [this](int p) { live = false; if (!p) { cur = 1; std::fill(st, st + 512, 0); } }; K.start(); }
};
int main() {
    setenv("PES_KEEP_GB", "1.5", 1); std::mt19937 r(7); long all = 0, did = 0, bad = 0, asked = 0; const auto rnd = [&](int a, int b) { return std::uniform_int_distribution<int>(a, b)(r); };
    for (int round = 0; round < 60; round++) {
        Toy M; if (round % 3 == 1) M.K.limit = 3e5; if (round % 10 == 9) M.K.limit = 0; struct Conv { std::vector<int> t; Keep::Pics p; int sys; }; std::vector<Conv> C; std::vector<int> sys[2]; for (auto &s : sys) for (int i = rnd(300, 2500); i--;) s.push_back(rnd(0, 9999));
        for (int q = 0; q < 60; q++) {
            int c; if (C.empty() || rnd(0, 5) == 0) { Conv x; x.sys = rnd(0, 1); x.t = sys[x.sys]; if (rnd(0, 4) == 0) { x.t.clear(); x.sys = -1; } C.push_back(x); c = C.size() - 1; } else c = rnd(std::max(0, (int)C.size() - 5), C.size() - 1);
            Conv &x = C[c]; if (rnd(0, 12) == 0 && x.t.size() > 40) { x.t.resize(rnd(20, x.t.size())); while (!x.p.empty() && x.p.back().first >= (int)x.t.size()) x.p.pop_back(); }      // an earlier message was changed
            if (!x.p.empty() && rnd(0, 3) == 0) x.p[rnd(0, x.p.size() - 1)].second = rnd(4, 9);                                                    // the same words with another picture
            if (rnd(0, 9) == 0) { x.p.push_back({(int)x.t.size(), (uint64_t)rnd(1, 3)}); x.t.push_back(77); } for (int i = rnd(0, 7) ? rnd(1, 200) : rnd(3000, 40000); i--;) x.t.push_back(rnd(0, 9999)); const std::vector<int> ids = x.t; const int np = ids.size();
            const auto pic = [&](int j) { for (auto &p : x.p) if (p.first == j) return p.second; return (uint64_t)0; };
            const long r0 = M.read; M.live = true; const int k = M.K.resume(ids, x.p, M.n); M.n = k; assert(k < np && k >= 0); M.txt = ids; asked++;
            // is what it starts from right?
            { uint64_t h = 1; for (int j = 0; j < k; j++) { h = mix(h, mix(ids[j], pic(j))); if (M.kv[j] != h) { bad++; break; } } if (M.cur != h) bad++; if (k && !M.live) for (int i = 0; i < 512; i++) if (M.st[i] != mix(h, i)) { bad++; break; } }
            const bool stop = rnd(0, 14) == 0; bool cut = false; const auto to = [&](int e, int far, bool mark) { while (M.n < e) { const int b = std::min(e, M.n + 1024); if (stop && rnd(0, 6) == 0) { cut = true; M.n = 0; M.cur = 0xdead; return; } while (M.n < b) { M.step(ids[M.n], pic(M.n)); } if (M.n < e && M.n - M.K.newest() >= Keep::STEP) { M.settle(M.n); M.K.shot(M.n, false); } } if (M.n - M.K.newest() >= far) { M.settle(M.n); M.K.shot(M.n, mark); } };
            { std::vector<int> marks; if (x.sys >= 0 && std::equal(sys[x.sys].begin(), sys[x.sys].end(), ids.begin(), ids.end() - std::max(0, np - (int)sys[x.sys].size()))) marks.push_back(sys[x.sys].size()); for (int m : M.K.stops(marks, M.n, np)) if (!cut) { assert(m > M.n && m < np - 1); to(m, 1, true); } } if (!cut && M.n < np - 1) to(np - 1, Keep::SHORT, false); all += np; did += M.read - r0; if (cut) continue;
            M.step(ids[np - 1], pic(np - 1)); for (int i = rnd(1, 300); i--;) { const int t = rnd(0, 9999); M.txt.push_back(t); M.step(t, 0); } M.K.cur->t.assign(M.txt.begin(), M.txt.begin() + M.n);
            if (rnd(0, 2)) x.t = M.txt; else { x.t.push_back(5); for (int j = np; j < (int)M.txt.size(); j += 2) x.t.push_back(M.txt[j]); }                      // the client sends the answer back as it was, or without the thoughts
            size_t u = 0; for (auto &t : M.K.all) u += M.K.size(*t); if (M.K.limit > 0 && u > M.K.limit * 1.01) { bad++; printf("too much on the SSD: %zu of %.0f\n", u, M.K.limit); }
        }
    }
    printf("%ld requests, %.1f%% of their tokens read, %ld wrong\n", asked, 100. * did / all, bad); return bad != 0;
}
