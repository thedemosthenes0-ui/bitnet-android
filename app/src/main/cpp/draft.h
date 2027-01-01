// Draft model: a small transformer on the CPU that guesses the next tokens, so that one NPU pass can check several at once.
// Trained by tools/draft, exported by tools/draft/export.py. Weights are 8 bit with one scale per row, activations 8 bit per vector.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

class DraftPool {  // workers spin for a short time between the many small products of one draft, then sleep
    std::vector<std::thread> th; std::atomic<int> gen{0}, left{0}; std::atomic<bool> stop{false}; const std::function<void(int, int)>* fn = nullptr;
    void loop(int i) {
        for (int seen = 0;;) {
            int spin = 0;
            while (gen.load(std::memory_order_acquire) == seen) if (++spin > 20000) { gen.wait(seen); spin = 0; }
            if (stop) return;
            ++seen; (*fn)(i, n); left.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
public:
    const int n;
    explicit DraftPool(int n) : n(n) { for (int i = 1; i < n; ++i) th.emplace_back([this, i] { loop(i); }); }
    ~DraftPool() { stop = true; gen.fetch_add(1); gen.notify_all(); for (auto& t : th) t.join(); }
    void run(const std::function<void(int, int)>& f) {
        fn = &f; left = n - 1; gen.fetch_add(1, std::memory_order_release); gen.notify_all(); f(0, n);
        while (left.load(std::memory_order_acquire)) {}
    }
};

class Draft {
public:
    static constexpr int WIN = 256, MAXK = 12, HD = 64, NK = 4, CAP = 4096, EMB = 2560, FEAT = 7680;
    int d = 0, layers = 0, vd = 0;
    std::vector<int> vocab;  // draft id -> BitNet token

private:
    struct Mat { int o = 0, i = 0; std::vector<int8_t> w; std::vector<float> s; };
    struct Layer { Mat q, kv, o, gu, dn; std::vector<float> n1, n2; };
    Mat f, e, a, head; std::vector<Layer> lay; std::vector<float> nf;
    std::vector<float> K, V;      // [layer][pos % RING][NK * HD]
    static constexpr int RING = 512;
    float rc[CAP + MAXK][HD / 2], rs[CAP + MAXK][HD / 2];
    DraftPool pool;
    int first = 0, end = 0;       // context entries [first, end) are in K, V
    std::vector<float> last;      // normed output for the newest context entry

    static int dot(const int8_t* x, const int8_t* y, int n) {
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0; int i = 0;
        for (; i + 64 <= n; i += 64) {
            s0 = vdotq_s32(s0, vld1q_s8(x + i), vld1q_s8(y + i)); s1 = vdotq_s32(s1, vld1q_s8(x + i + 16), vld1q_s8(y + i + 16));
            s2 = vdotq_s32(s2, vld1q_s8(x + i + 32), vld1q_s8(y + i + 32)); s3 = vdotq_s32(s3, vld1q_s8(x + i + 48), vld1q_s8(y + i + 48));
        }
        int r = vaddvq_s32(vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3))); for (; i < n; ++i) r += x[i] * y[i]; return r;
#else
        int r = 0; for (int i = 0; i < n; ++i) r += x[i] * y[i]; return r;
#endif
    }
    void mul(const Mat& m, const float* x, float* y) {
        std::vector<int8_t> q(m.i); float mx = 1e-9f; for (int i = 0; i < m.i; ++i) mx = std::max(mx, std::fabs(x[i]));
        float k = 127 / mx; for (int i = 0; i < m.i; ++i) q[i] = (int8_t)lrintf(x[i] * k);
        auto part = [&](int t, int n) { for (int r = (int)((int64_t)m.o * t / n), z = (int)((int64_t)m.o * (t + 1) / n); r < z; ++r) y[r] = dot(&m.w[(size_t)r * m.i], q.data(), m.i) * m.s[r] / k; };
        if ((int64_t)m.o * m.i < 300000) part(0, 1); else pool.run(part);
    }
    static void norm(const float* x, const float* w, float* y, int n) { double s = 0; for (int i = 0; i < n; ++i) s += (double)x[i] * x[i]; float k = 1 / std::sqrt((float)(s / n) + 1e-6f); for (int i = 0; i < n; ++i) y[i] = x[i] * k * (w ? w[i] : 1); }
    void rot(float* v, int p) const { for (int i = 0; i < HD / 2; ++i) { float x = v[i], y = v[i + HD / 2]; v[i] = x * rc[p][i] - y * rs[p][i]; v[i + HD / 2] = y * rc[p][i] + x * rs[p][i]; } }
    // one position through all layers; attends to entries from..pos
    void step(std::vector<float>& x, int pos, int from, float* out) {
        int nh = d / HD; std::vector<float> h(d), q(d), kv(2 * NK * HD), at(d), y(d), g(6 * d), u(3 * d);
        for (int l = 0; l < layers; ++l) {
            Layer& L = lay[l]; norm(x.data(), L.n1.data(), h.data(), d); mul(L.q, h.data(), q.data()); mul(L.kv, h.data(), kv.data());
            auto at_ = [&](std::vector<float>& C, int p, int n) { return &C[(((size_t)l * RING + p % RING) * NK + n) * HD]; };
            for (int n = 0; n < NK; ++n) { rot(&kv[n * HD], pos); memcpy(at_(K, pos, n), &kv[n * HD], HD * 4); memcpy(at_(V, pos, n), &kv[(NK + n) * HD], HD * 4); }
            std::fill(at.begin(), at.end(), 0.f); int c = pos - from + 1; std::vector<float> s(c);
            for (int j = 0; j < nh; ++j) {
                float* qj = &q[j * HD]; int n = j / (nh / NK); rot(qj, pos); float mx = -1e30f, sum = 0;
                for (int p = 0; p < c; ++p) { const float* k = at_(K, from + p, n); float v = 0; for (int i = 0; i < HD; ++i) v += qj[i] * k[i]; s[p] = v / 8; mx = std::max(mx, s[p]); }
                for (int p = 0; p < c; ++p) sum += s[p] = std::exp(s[p] - mx);
                for (int p = 0; p < c; ++p) { const float* v = at_(V, from + p, n); float w = s[p] / sum; if (w > 1e-7f) for (int i = 0; i < HD; ++i) at[j * HD + i] += w * v[i]; }
            }
            mul(L.o, at.data(), y.data()); for (int i = 0; i < d; ++i) x[i] += y[i];
            norm(x.data(), L.n2.data(), h.data(), d); mul(L.gu, h.data(), g.data());
            for (int i = 0; i < 3 * d; ++i) u[i] = g[i] / (1 + std::exp(-g[i])) * g[3 * d + i];
            mul(L.dn, u.data(), y.data()); for (int i = 0; i < d; ++i) x[i] += y[i];
        }
        norm(x.data(), nf.data(), out, d);
    }

public:
    explicit Draft(int threads) : pool(threads) {
        for (int p = 0; p < CAP + MAXK; ++p) for (int i = 0; i < HD / 2; ++i) { double t = p / std::pow(10000., 2. * i / HD); rc[p][i] = (float)std::cos(t); rs[p][i] = (float)std::sin(t); }
    }
    bool load(const std::string& path) {
        FILE* fp = fopen(path.c_str(), "rb"); if (!fp) return false;
        bool ok = true; auto rd = [&](void* p, size_t n) { ok = ok && fread(p, 1, n, fp) == n; };
        int32_t h[4] = {}; rd(h, 16); ok = ok && h[0] == 0x31445242 && h[1] >= 64 && h[1] <= 4096 && h[1] % (HD * NK) == 0 && h[2] >= 1 && h[2] <= 8 && h[3] >= 1 && h[3] <= 128256;
        if (ok) {
            d = h[1]; layers = h[2]; vd = h[3]; vocab.resize(vd); rd(vocab.data(), vd * 4ul); for (int t : vocab) ok = ok && t >= 0 && t < 128256;
            auto mat = [&](Mat& m, int o, int i) { m.o = o; m.i = i; m.s.resize(o); m.w.resize((size_t)o * i); rd(m.s.data(), o * 4ul); rd(m.w.data(), m.w.size()); };
            auto vec = [&](std::vector<float>& v) { v.resize(d); rd(v.data(), d * 4ul); };
            mat(f, d, FEAT); mat(e, d, EMB); mat(a, d, d); vec(nf); lay.resize(layers);
            for (auto& l : lay) { mat(l.q, d, d); mat(l.kv, 2 * NK * HD, d); mat(l.o, d, d); mat(l.gu, 6 * d, d); mat(l.dn, d, 3 * d); vec(l.n1); vec(l.n2); }
            mat(head, vd, d); K.assign((size_t)layers * RING * NK * HD, 0); V = K; last.assign(d, 0);
        }
        fclose(fp); return ok;
    }
    int size() const { return end; }
    void truncate(int n) { n = std::max(n, 0); if (n < end) end = n; if (first > end) first = end; }  // the entry after a cut must be added again before draft()
    void restart(int pos) { first = end = pos; }                                   // context starts at this position (older text was not seen)
    // Context entry for position size(): BitNet's three residuals at token i (each RMS 1), and the embedding of token i+1.
    void add(const float* feat, const float* emb) {
        std::vector<float> x(d), y(d); mul(f, feat, x.data()); mul(e, emb, y.data()); for (int i = 0; i < d; ++i) x[i] += y[i];
        step(x, end, std::max(first, end - WIN + 1), last.data()); ++end;
    }
    // Guesses up to k tokens after the newest entry. emb(token) gives the embedding. score gets the log-probability of each guess; stops early below min.
    template <class F> int draft(int k, float min, F emb, int* out, float* score) {
        if (end <= first) return 0;
        std::vector<float> o = last, x(d), y(d), lo(vd); int from = std::max(first, end - WIN); double total = 0;
        for (int j = 0; j < k && j < MAXK; ++j) {
            if (j) { mul(a, o.data(), x.data()); mul(e, emb(out[j - 1]), y.data()); for (int i = 0; i < d; ++i) x[i] += y[i]; step(x, end - 1 + j, from, o.data()); }
            mul(head, o.data(), lo.data()); int b = 0; for (int i = 1; i < vd; ++i) if (lo[i] > lo[b]) b = i;
            double s = 0; for (int i = 0; i < vd; ++i) s += std::exp(lo[i] - lo[b]);
            total -= std::log(s); if (j && total < min) return j;
            out[j] = vocab[b]; if (score) score[j] = (float)total;
        }
        return std::min(k, (int)MAXK);
    }
};
