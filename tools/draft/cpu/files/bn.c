// BitNet b1.58 2B4T on AVX2: one step over R rows (any mix of sequences and positions). Weights are ternary + 1 as bytes.
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
enum { H = 2560, I = 6912, QKV = 3840, HD = 128, NL = 30, V = 128256 };
typedef struct { const uint8_t *qkv, *o, *gu, *dn; const float *n1, *n2, *n3, *n4; float sq, sk, sv, so, sd; } Layer;
static Layer L[NL];
static const int8_t* HW; static const float *HS, *FN; static const uint16_t* EMB;
static uint16_t *KC, *VC; static int S; static float *COS, *SIN;
void set_layer(int l, const uint8_t* a, const uint8_t* b, const uint8_t* c, const uint8_t* d, const float* n1, const float* n2, const float* n3, const float* n4, float sq, float sk, float sv, float so, float sd) {
    L[l] = (Layer){a, b, c, d, n1, n2, n3, n4, sq, sk, sv, so, sd};
}
void init(const int8_t* hw, const float* hs, const float* fn, const uint16_t* emb, int slots, int s) {
    HW = hw; HS = hs; FN = fn; EMB = emb; S = s;
    size_t n = (size_t)slots * NL * 5 * S * HD; KC = malloc(n * 2); VC = malloc(n * 2);
    COS = malloc(S * 64 * 4); SIN = malloc(S * 64 * 4);
    for (int p = 0; p < S; ++p) for (int d = 0; d < 64; ++d) { double f = p / pow(500000.0, 2.0 * d / 128); COS[p * 64 + d] = cos(f); SIN[p * 64 + d] = sin(f); }
}
static inline int hsum(__m256i v) { __m128i x = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)); x = _mm_hadd_epi32(x, x); return _mm_extract_epi32(x, 0) + _mm_extract_epi32(x, 1); }
static void tmul(const uint8_t* W, int N, int K, const int8_t* A, const int* sa, int R, float* Y) {
    const __m256i one = _mm256_set1_epi16(1);
#pragma omp parallel for schedule(dynamic)
    for (int nb = 0; nb < N; nb += 16)
        for (int r = 0; r < R; r += 4) {
            const int8_t* a[4]; for (int i = 0; i < 4; ++i) a[i] = A + (size_t)(r + i < R ? r + i : r) * K;
            for (int n = nb; n < nb + 16 && n < N; ++n) {
                const uint8_t* w = W + (size_t)n * K;
                __m256i t0 = _mm256_setzero_si256(), t1 = t0, t2 = t0, t3 = t0;
                for (int k = 0; k < K;) {
                    int e = k + 2048 < K ? k + 2048 : K;
                    __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0;
                    for (; k < e; k += 32) {
                        __m256i x = _mm256_loadu_si256((const __m256i*)(w + k));
                        s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(x, _mm256_loadu_si256((const __m256i*)(a[0] + k))));
                        s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(x, _mm256_loadu_si256((const __m256i*)(a[1] + k))));
                        s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(x, _mm256_loadu_si256((const __m256i*)(a[2] + k))));
                        s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(x, _mm256_loadu_si256((const __m256i*)(a[3] + k))));
                    }
                    t0 = _mm256_add_epi32(t0, _mm256_madd_epi16(s0, one)); t1 = _mm256_add_epi32(t1, _mm256_madd_epi16(s1, one));
                    t2 = _mm256_add_epi32(t2, _mm256_madd_epi16(s2, one)); t3 = _mm256_add_epi32(t3, _mm256_madd_epi16(s3, one));
                }
                int h[4] = {hsum(t0), hsum(t1), hsum(t2), hsum(t3)};
                for (int i = 0; i < 4 && r + i < R; ++i) Y[(size_t)(r + i) * N + n] = (float)(h[i] - sa[r + i]);
            }
        }
}
// RMSNorm(x)*w rounded to 8 bits; returns the scale
static float na8(const float* x, const float* w, int K, int8_t* q, int* sum) {
    float ms = 0, mx = 0;
#pragma omp simd reduction(+ : ms)
    for (int i = 0; i < K; ++i) ms += x[i] * x[i];
    float rs = 1.f / sqrtf(ms / K + 1e-5f);
#pragma omp simd reduction(max : mx)
    for (int i = 0; i < K; ++i) { float v = fabsf(x[i] * w[i]); mx = v > mx ? v : mx; }
    float s = mx * rs / 127.f, inv = 127.f / (mx + 1e-30f); int t = 0;
#pragma omp simd reduction(+ : t)
    for (int i = 0; i < K; ++i) { int v = (int)nearbyintf(x[i] * w[i] * inv); q[i] = (int8_t)v; t += v; }
    *sum = t; return s;
}
static inline __m256 exp8(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-40.f));
    __m256 y = _mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), n = _mm256_round_ps(y, 8), f = _mm256_sub_ps(y, n), p = _mm256_set1_ps(0.00133336f);
    const float c[5] = {0.00961813f, 0.05550411f, 0.24022650f, 0.69314718f, 1.f};
    for (int i = 0; i < 5; ++i) p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(c[i]));
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), _mm256_slli_epi32(_mm256_cvtps_epi32(n), 23)));
}
static void rope(const float* x, int p, float* y) { const float *c = COS + p * 64, *s = SIN + p * 64; for (int d = 0; d < 64; ++d) { y[d] = x[d] * c[d] - x[d + 64] * s[d]; y[d + 64] = x[d + 64] * c[d] + x[d] * s[d]; } }
// logits for the rows listed in want[] go to out[i][V]
void step(int R, const int* ids, const int* slot, const int* pos, int nw, const int* want, float* out) {
    float *x = malloc((size_t)R * H * 4), *y = malloc((size_t)R * 2 * I * 4), *a = malloc((size_t)R * H * 4), *u = malloc((size_t)R * I * 4), *s = malloc(R * 4);
    int8_t* q = aligned_alloc(64, (size_t)R * I); int* sm = malloc(R * 4);
#pragma omp parallel for
    for (int r = 0; r < R; ++r) for (int i = 0; i < H; ++i) { union { uint32_t u; float f; } t = {(uint32_t)EMB[(size_t)ids[r] * H + i] << 16}; x[(size_t)r * H + i] = t.f; }
    for (int l = 0; l < NL; ++l) {
        const Layer* p = &L[l]; const size_t lc = (size_t)5 * S * HD;
#pragma omp parallel for
        for (int r = 0; r < R; ++r) s[r] = na8(x + (size_t)r * H, p->n1, H, q + (size_t)r * H, sm + r);
        tmul(p->qkv, QKV, H, q, sm, R, y);
#pragma omp parallel for
        for (int r = 0; r < R; ++r) for (int h = 0; h < 5; ++h) {
            float k[HD], v[HD]; const float* b = y + (size_t)r * QKV + H + h * HD; size_t at = ((size_t)slot[r] * NL + l) * lc + ((size_t)h * S + pos[r]) * HD;
            rope(b, pos[r], k); for (int i = 0; i < HD; ++i) { k[i] *= s[r] * p->sk; v[i] = b[640 + i] * s[r] * p->sv; }
            for (int i = 0; i < HD; i += 8) { _mm_storeu_si128((__m128i*)(KC + at + i), _mm256_cvtps_ph(_mm256_loadu_ps(k + i), 0)); _mm_storeu_si128((__m128i*)(VC + at + i), _mm256_cvtps_ph(_mm256_loadu_ps(v + i), 0)); }
        }
#pragma omp parallel for schedule(dynamic)
        for (int rh = 0; rh < R * 5; ++rh) {
            int r = rh / 5, h = rh % 5, T = pos[r] + 1; size_t at = ((size_t)slot[r] * NL + l) * lc + (size_t)h * S * HD; float Q[4][HD], sc[4][4096 + 8];
            for (int g = 0; g < 4; ++g) { rope(y + (size_t)r * QKV + (h * 4 + g) * HD, pos[r], Q[g]); float f = s[r] * p->sq / sqrtf(HD); for (int i = 0; i < HD; ++i) Q[g][i] *= f; }
            for (int t = 0; t < T; ++t) {
                __m256 c[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
                for (int i = 0; i < HD; i += 8) { __m256 k = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(KC + at + (size_t)t * HD + i))); for (int g = 0; g < 4; ++g) c[g] = _mm256_fmadd_ps(k, _mm256_loadu_ps(Q[g] + i), c[g]); }
                for (int g = 0; g < 4; ++g) { __m128 z = _mm_add_ps(_mm256_castps256_ps128(c[g]), _mm256_extractf128_ps(c[g], 1)); z = _mm_hadd_ps(z, z); sc[g][t] = _mm_cvtss_f32(_mm_hadd_ps(z, z)); }
            }
            float o[4][HD]; memset(o, 0, sizeof o);
            for (int g = 0; g < 4; ++g) {
                float mx = -1e30f, sum = 0; for (int t = 0; t < T; ++t) mx = sc[g][t] > mx ? sc[g][t] : mx;
                for (int t = 0; t < T; t += 8) _mm256_storeu_ps(sc[g] + t, exp8(_mm256_sub_ps(_mm256_loadu_ps(sc[g] + t), _mm256_set1_ps(mx))));
                for (int t = 0; t < T; ++t) sum += sc[g][t]; for (int t = 0; t < T; ++t) sc[g][t] /= sum;
            }
            for (int t = 0; t < T; ++t) for (int i = 0; i < HD; i += 8) { __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(VC + at + (size_t)t * HD + i))); for (int g = 0; g < 4; ++g) _mm256_storeu_ps(o[g] + i, _mm256_fmadd_ps(v, _mm256_set1_ps(sc[g][t]), _mm256_loadu_ps(o[g] + i))); }
            memcpy(a + (size_t)r * H + h * 4 * HD, o, sizeof o);
        }
#pragma omp parallel for
        for (int r = 0; r < R; ++r) s[r] = na8(a + (size_t)r * H, p->n2, H, q + (size_t)r * H, sm + r);
        tmul(p->o, H, H, q, sm, R, a);
#pragma omp parallel for
        for (int r = 0; r < R; ++r) { float f = s[r] * p->so; for (int i = 0; i < H; ++i) x[(size_t)r * H + i] += a[(size_t)r * H + i] * f; s[r] = na8(x + (size_t)r * H, p->n3, H, q + (size_t)r * H, sm + r); }
        tmul(p->gu, 2 * I, H, q, sm, R, y);  // the scale of gate and up cancels in the next norm
#pragma omp parallel for
        for (int r = 0; r < R; ++r) for (int i = 0; i < I; ++i) { float g = y[(size_t)r * 2 * I + i] * 1e-3f, b = y[(size_t)r * 2 * I + I + i] * 1e-3f; u[(size_t)r * I + i] = g > 0 ? g * g * b : 0.f; }
#pragma omp parallel for
        for (int r = 0; r < R; ++r) s[r] = na8(u + (size_t)r * I, p->n4, I, q + (size_t)r * I, sm + r);
        tmul(p->dn, H, I, q, sm, R, a);
#pragma omp parallel for
        for (int r = 0; r < R; ++r) { float f = s[r] * p->sd; for (int i = 0; i < H; ++i) x[(size_t)r * H + i] += a[(size_t)r * H + i] * f; }
    }
    for (int w = 0; w < nw; ++w) s[w] = na8(x + (size_t)want[w] * H, FN, H, q + (size_t)w * H, sm + w);
    const __m256i one = _mm256_set1_epi16(1);
#pragma omp parallel for schedule(dynamic)
    for (int nb = 0; nb < V; nb += 32) for (int w = 0; w < nw; ++w) for (int n = nb; n < nb + 32; ++n) {
        const int8_t *b = HW + (size_t)n * H, *c = q + (size_t)w * H; __m256i t = _mm256_setzero_si256();
        for (int k = 0; k < H; k += 32) { __m256i e = _mm256_loadu_si256((const __m256i*)(c + k)); t = _mm256_add_epi32(t, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(e), _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(b + k)), e)), one)); }
        out[(size_t)w * V + n] = hsum(t) * HS[n] * s[w];
    }
    free(x); free(y); free(a); free(u); free(s); free(q); free(sm);
}
void copy(int from, int to, int n) {
    for (int l = 0; l < NL; ++l) for (int h = 0; h < 5; ++h) { size_t a = (((size_t)from * NL + l) * 5 + h) * S * HD, b = (((size_t)to * NL + l) * 5 + h) * S * HD; memcpy(KC + b, KC + a, (size_t)n * HD * 2); memcpy(VC + b, VC + a, (size_t)n * HD * 2); }
}
