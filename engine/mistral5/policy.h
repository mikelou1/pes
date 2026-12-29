// Which parts of the experts stay in memory, which are read from the SSD, and which are left out. One number, the price, settles it: how much damage to the answer is worth one millisecond.
// Three kinds of reads: now (the calculation waits for them), soon (for the next two blocks with experts: their routers already know most of what they will want), and spare (nothing else to read:
// what the next words will probably need).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
namespace pes {
constexpr int NM = 28, NE = 512, TOPK = 10, LEV = 3;                 // blocks with experts, experts in each, experts per token, parts per expert
constexpr int BA = 1785856, BB = 786432;                             // bytes of part 1, and of part 2 and of part 3
struct Load { int m, e, part, slot; };                               // part 0, 1, 2
struct Job { int e, lev; float w2; };                                // an expert this step needs, the number of parts it is calculated with (0: left out), and the sum of its squared weights
struct Policy {
    std::vector<float> err;                                          // [NM][NE][3] damage per squared weight if the expert is left out, has part 1, has parts 1 and 2
    std::vector<float> prior;                                        // [NM][NE] squared weight per token in ordinary text
    struct X { int slot[3] = {-1, -1, -1}; uint8_t way = 0; float dyn = 0; int last = 0, lock = 0; }; std::vector<X> x;      // way: parts that are on their way from the SSD (bits)
    struct Pool { std::vector<int> own; std::vector<int> freeS; } pool[2];   // which part (x index * 3 + part) sits in a slot
    int t = 0; float price = 1e-3f, tau = 50, mixp = .2f, mbms = 2200, soon = 1, soon2 = 1.5f, spare = .1f, scale = 1; double read = 0, bSoon = 0, bSpare = 0, bDropped = 0; size_t loads = 0;
    // price: damage per ms; mbms: bytes per ms / 1000; soon, soon2, spare: what a read for the next block, for the one after it, and in spare time costs, as a share of the price (0: no such reads); scale: factor on the price for this step
    std::vector<bool> have;                                          // blocks whose experts are on the SSD (all, except in checks)
    static int size(int part) { return part ? BB : BA; }
    void init(int na, int nb) { x.assign(NM * NE, X()); wish.clear(); for (int p = 0; p < 2; p++) { const int n = p ? nb : na; pool[p].own.assign(n, -1); pool[p].freeS.resize(n); for (int i = 0; i < n; i++) pool[p].freeS[i] = n - 1 - i; } }
    float heat(int k) const { const X &a = x[k]; return prior[k] * mixp + a.dyn * std::exp(-(t - a.last) / tau) / tau; }              // expected squared weight per token from now on
    float gain(int k, int part) const { const float *q = &err[(size_t)k * 3]; return part == 0 ? q[0] - q[1] : part == 1 ? q[1] - q[2] : q[2]; }   // damage per squared weight that this part avoids
    float value(int k, int part) const { return heat(k) * gain(k, part) / size(part); }
    int got(int k) const { const X &a = x[k]; int l = 0; while (l < 3 && a.slot[l] >= 0) l++; return l; }                              // parts in memory or on their way
    int level(int k) const { const X &a = x[k]; int l = 0; while (l < 3 && a.slot[l] >= 0 && !(a.way >> l & 1)) l++; return l; }      // parts in memory
    void drop(int k, int part) { Pool &p = pool[part > 0]; const int s = x[k].slot[part]; if (s < 0) return; p.own[s] = -1; p.freeS.push_back(s); x[k].slot[part] = -1; }
    // the least useful part of a pool, looked for in a sample: a full search would take too long
    uint32_t rs = 1; uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
    int victim(int p, float &bv) { Pool &q = pool[p]; int b = -1; bv = 1e30f; for (int i = 0; i < 64; i++) { const int s = rnd() % q.own.size(), o = q.own[s]; if (o < 0) continue; const int k = o / 3, part = o % 3; if (x[k].lock || x[k].way) continue; const float v = part == 1 && x[k].slot[2] >= 0 ? value(k, 1) + value(k, 2) : value(k, part); if (v < bv) { bv = v; b = o; } } return b; }
    int put(int k, int part, float worth = 1e30f) {                  // a slot for this part; throws out what is worth least (only if that is worth less than `worth`)
        Pool &p = pool[part > 0]; if (p.freeS.empty()) { float bv; const int o = victim(part > 0, bv); if (o < 0 || bv >= worth) return -1; const int v = o / 3; for (int q = 2; q >= o % 3; q--) drop(v, q); if (p.freeS.empty()) return -1; }
        const int s = p.freeS.back(); p.freeS.pop_back(); p.own[s] = k * 3 + part; x[k].slot[part] = s; return s; }
    // how many parts are worth having for this use, when a millisecond of reading costs `c`
    int best(int k, float w2, float c) const { const int l = got(k); int b = l; float acc = 0, bv = 0, ms = 0; for (int part = l; part < 3; part++) { ms += size(part) / 1e3f / mbms; acc += gain(k, part) * w2; const float v = acc - c * ms; if (v > bv) { bv = v; b = part + 1; } } return b; }
    void fetch(int m, int e, int to, std::vector<Load> &out, double &count) { const int k = m * NE + e; for (int part = got(k); part < to; part++) { x[k].lock++; const int s = put(k, part); x[k].lock--; if (s < 0) break; x[k].way |= 1 << part; out.push_back({m, e, part, s}); read += size(part); count += size(part); loads++; } }
    // jobs of block m: the level of each, and what has to be read now
    void decide(int m, std::vector<Job> &jobs, std::vector<Load> &out) {
        for (auto &j : jobs) { X &a = x[m * NE + j.e]; a.dyn = a.dyn * std::exp(-(t - a.last) / tau) + j.w2; a.last = t; a.lock++; }
        double none = 0; for (auto &j : jobs) { const int k = m * NE + j.e; fetch(m, j.e, best(k, j.w2, price * scale), out, none); j.lev = got(k); if (j.lev < 3) wish.push_back(k); } for (auto &j : jobs) x[m * NE + j.e].lock--; }
    // the same for a block that comes later: what is read already
    void expect(int m, const std::vector<Job> &jobs, std::vector<Load> &out, float share) { for (auto &j : jobs) x[m * NE + j.e].lock++; for (auto &j : jobs) fetch(m, j.e, best(m * NE + j.e, j.w2, price * scale * share), out, bSoon); for (auto &j : jobs) x[m * NE + j.e].lock--; }
    // spare time: the most useful missing part of an expert that was used just now
    std::vector<int> wish;
    bool next(Load &o) {
        while (wish.size()) {
            size_t bi = 0; float bv = -1; for (size_t i = 0; i < wish.size();) { const int k = wish[i], l = got(k); if (l == 3 || x[k].way || t - x[k].last > 8) { wish[i] = wish.back(); wish.pop_back(); continue; } const float v = value(k, l); if (v > bv) { bv = v; bi = i; } i++; }
            if (wish.empty()) return false; const int k = wish[bi], l = got(k); wish[bi] = wish.back(); wish.pop_back(); if (bv * tau * 1e3f * mbms < spare * price) { wish.clear(); return false; }      // damage avoided over the next words, per ms of reading
            x[k].lock++; const int s = put(k, l, bv); x[k].lock--; if (s < 0) continue; x[k].way |= 1 << l; o = {k / NE, k % NE, l, s}; read += size(l); bSpare += size(l); loads++; return true; }
        return false; }
    // another number of slots for a pool, between two steps: the least useful parts go, the others move into the slots that stay
    struct Move { int p, from, to; };
    void resize(int p, int n, std::vector<Move> &mv) {
        Pool &q = pool[p]; const int old = q.own.size(); int used = old - (int)q.freeS.size();
        if (used > n) { std::vector<std::pair<float, int>> v; for (int o : q.own) if (o >= 0) { const int k = o / 3, part = o % 3; v.push_back({part == 1 && x[k].slot[2] >= 0 ? value(k, 1) + value(k, 2) : value(k, part), o}); } std::sort(v.begin(), v.end()); for (auto &a : v) { if (old - (int)q.freeS.size() <= n) break; for (int part = 2; part >= a.second % 3; part--) drop(a.second / 3, part); } }
        int to = 0; for (int s = n; s < old; s++) if (const int o = q.own[s]; o >= 0) { while (q.own[to] >= 0) to++; q.own[to] = o; x[o / 3].slot[o % 3] = to; mv.push_back({p, s, to}); }
        q.own.resize(n, -1); q.freeS.clear(); for (int s = n - 1; s >= 0; s--) if (q.own[s] < 0) q.freeS.push_back(s); wish.clear(); }
    void arrived(const Load &o) { x[o.m * NE + o.e].way &= ~(1 << o.part); }
    void cancel(const Load &o) { X &a = x[o.m * NE + o.e]; a.way &= ~(1 << o.part); read -= size(o.part); bDropped += size(o.part); drop(o.m * NE + o.e, o.part); }      // a read that never started
    void everything(int m, std::vector<Job> &jobs, std::vector<Load> &out, int cap) {      // all parts of every expert, for checks
        double none = 0; for (auto &j : jobs) { x[m * NE + j.e].lock++; x[m * NE + j.e].last = t; } for (auto &j : jobs) { fetch(m, j.e, cap, out, none); j.lev = std::min(cap, got(m * NE + j.e)); } for (auto &j : jobs) x[m * NE + j.e].lock--; }
    void warm() {                                                    // before the first token: what ordinary text uses most
        for (int p = 0; p < 2; p++) { std::vector<std::pair<float, int>> v; for (int k = 0; k < NM * NE; k++) for (int part = p ? 1 : 0; part < (p ? 3 : 1); part++) v.push_back({prior[k] * gain(k, part) / size(part), k * 3 + part}); std::sort(v.begin(), v.end(), std::greater<>()); for (auto &q : v) { if (pool[p].freeS.empty()) break; const int k = q.second / 3, part = q.second % 3; if (have.size() && !have[k / NE]) continue; if (part && x[k].slot[part - 1] < 0) continue; put(k, part); } } }
};
}
