// bitnet_engine.cpp: native NPU inference engine for Microsoft BitNet b1.58 2B4T
// on MediaTek Dimensity 9500 (MT6993, NPU 990 / mtk-mdla) through the public Neuron Adapter API.
//
// Design (v1.0). NPU time is dominated by a fixed cost per dispatch, so the graph is cut only where
// the CPU has to step in (attention over the KV cache):
//   first net : x -> norm, A8, qkv                                        (layer 0)
//   block net : attention output + residual -> o_proj, whole MLP, next layer's norm and qkv
//   tail net  : o_proj and MLP of layer 29, final norm, int4 lm_head      (decode only)
// That is 31 dispatches per token instead of 121. Every net exists twice: M=1 for decode and
// M=PREFILL rows for prompts. Weights are 2-bit (exact for ternary), activations fp16 with the
// int8 rounding BitNet was trained with. The int4 head only proposes candidates; the best ones are
// rescored on the CPU with the original bf16 embedding, so the sampled logits are exact.
//
// Runs as a child process; JSON lines on stdin/stdout.
//   stdin : {"cmd":"gen",tokens:[full prompt],...} {"cmd":"prefill",tokens:[..]} {"cmd":"stop"} {"cmd":"quit"}
//   stdout: {"ev":"load"|"loaded"|"prefill"|"tok"|"done"|"error"}
// A prompt is always sent whole: the engine keeps the part that is already in the KV cache.

#include <cstdio>
#include <cstdarg>
#include <cstdlib>
#include <iostream>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <ctime>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <list>
#include <queue>
#include <atomic>
#include <chrono>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <dlfcn.h>
#include <unwind.h>
#include <signal.h>
#include <exception>
#include <android/hardware_buffer.h>
#include <android/log.h>
#include <memory>
#include "draft.h"
#include <arm_neon.h>
#include <sched.h>
#include <spawn.h>
#include <sys/wait.h>
#include <dirent.h>
#include <functional>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const char* TAG = "BitNetEngine";

// ---------------------------------------------------------------------------
// Crash diagnostics: async-signal-safe-ish stack dump to stderr (merged into
// the engine log by EngineClient).
// ---------------------------------------------------------------------------
struct BtState { uintptr_t pcs[40]; int n; int skip; };
static _Unwind_Reason_Code bt_cb(struct _Unwind_Context* ctx, void* arg) {
    BtState* b = (BtState*)arg;
    if (b->skip > 0) { b->skip--; return _URC_NO_REASON; }
    if (b->n < 40) {
        b->pcs[b->n++] = _Unwind_GetIP(ctx);
    }
    return _URC_NO_REASON;
}
static void wr(const char* s) {
    size_t n = strlen(s);
    ssize_t r = write(2, s, n);
    (void)r;
}
static void crash_handler(int sig) {
    char buf[512];
    snprintf(buf, sizeof(buf), "\n[crash] signal=%d (%s)\n", sig,
             sig == SIGABRT ? "SIGABRT" : sig == SIGSEGV ? "SIGSEGV" : sig == SIGBUS ? "SIGBUS" :
             sig == SIGILL ? "SIGILL" : sig == SIGFPE ? "SIGFPE" : "?");
    wr(buf);
    BtState st{};
    st.skip = 1;
    _Unwind_Backtrace(bt_cb, &st);
    for (int i = 0; i < st.n; ++i) {
        Dl_info di;
        memset(&di, 0, sizeof(di));
        if (dladdr((void*)st.pcs[i], &di) && di.dli_fname) {
            unsigned long off = di.dli_fbase ? (unsigned long)(st.pcs[i] - (uintptr_t)di.dli_fbase) : 0;
            snprintf(buf, sizeof(buf), "  #%02d %s+0x%lx%s%s\n", i,
                     strrchr(di.dli_fname, '/') ? strrchr(di.dli_fname, '/') + 1 : di.dli_fname,
                     off, di.dli_sname ? " sym=" : "", di.dli_sname ? di.dli_sname : "");
        } else {
            snprintf(buf, sizeof(buf), "  #%02d 0x%llx\n", i, (unsigned long long)st.pcs[i]);
        }
        wr(buf);
    }
    _exit(128 + sig);
}
static void install_crash_handlers() {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = crash_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESETHAND;
    sigaction(SIGABRT, &sa, nullptr);
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGBUS, &sa, nullptr);
    sigaction(SIGILL, &sa, nullptr);
    sigaction(SIGFPE, &sa, nullptr);
}

// ---------------------------------------------------------------------------
// Model architecture constants (BitNet b1.58 2B4T, config.json)
// ---------------------------------------------------------------------------
static const int N_LAYERS_MAX = 30;
static const int HIDDEN = 2560;
static const int INTER = 6912;
static const int NHEADS = 20;
static const int NKV = 5;
static const int HD = 128;
static const int KVDIM = NKV * HD;      // 640
static const int QKVN = HIDDEN + 2 * KVDIM; // 3840
static const int VOCAB = 128256;
static const float ROPE_THETA = 500000.0f;
static const int GQA_REP = NHEADS / NKV; // 4
static const float ATTN_SCALE = 1.0f / 11.313708498984761f; // 1/sqrt(128)

// ---------------------------------------------------------------------------
// Small utilities
// ---------------------------------------------------------------------------
static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
static long read_rss_kb() {
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long rss = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) rss = atol(line + 6);
    }
    fclose(f);
    return rss;
}
static void out_line(const std::string& s) {
    fputs(s.c_str(), stdout);
    fputc('\n', stdout);
    fflush(stdout);
}
static void ev(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void ev(const char* fmt, ...) {
    char buf[4096];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    out_line(buf);
    __android_log_print(ANDROID_LOG_INFO, TAG, "%s", buf);
}
// ---------------------------------------------------------------------------
// Neuron Adapter API (subset)
// ---------------------------------------------------------------------------
enum {
    N_FLOAT32 = 0, N_INT32 = 1, N_UINT32 = 2, N_TENSOR_FLOAT32 = 3, N_TENSOR_INT32 = 4,
    N_TENSOR_QUANT8_ASYMM = 5, N_BOOL = 6, N_TENSOR_QUANT16_SYMM = 7,
    N_TENSOR_FLOAT16 = 8, N_TENSOR_BOOL8 = 9, N_FLOAT16 = 10,
    N_TENSOR_QUANT8_SYMM_PER_CHANNEL = 11,
    N_TENSOR_QUANT4_SYMM = 9005, // NEURON_EXT_TENSOR_QUANT4_SYMM (LiteRT neuron_utils.cc)
};
enum { N_FULLY_CONNECTED = 9 };

struct OperandType {
    int32_t type;
    uint32_t dimensionCount;
    const uint32_t* dimensions;
    float scale;
    int32_t zeroPoint;
};
struct SymmPerChannelQuantParams {
    uint32_t channelDim;
    uint32_t scaleCount;
    const float* scales;
};
struct NApi {
    void* handle = nullptr;
    int (*getDeviceCount)(uint32_t*) = nullptr;
    int (*getDevice)(uint32_t, void**) = nullptr;
    int (*deviceGetName)(const void*, const char**) = nullptr;
    int (*modelCreate)(void**) = nullptr;
    void (*modelFree)(void*) = nullptr;
    int (*modelAddOperand)(void*, const OperandType*) = nullptr;
    int (*modelSetOperandValue)(void*, int32_t, const void*, size_t) = nullptr;
    int (*modelSetSymmPerChannel)(void*, int32_t, const SymmPerChannelQuantParams*) = nullptr;
    int (*modelAddOperation)(void*, int32_t, uint32_t, const uint32_t*, uint32_t, const uint32_t*) = nullptr;
    int (*modelIdentifyIO)(void*, uint32_t, const uint32_t*, uint32_t, const uint32_t*) = nullptr;
    int (*modelFinish)(void*) = nullptr;
    int (*compCreateForDevices)(void*, const void* const*, uint32_t, void**) = nullptr;
    int (*compFinish)(void*) = nullptr;
    void (*compFree)(void*) = nullptr;
    int (*compGetNetworkSize)(void*, size_t*) = nullptr;
    int (*compStoreNetwork)(void*, void*, size_t) = nullptr;
    int (*modelRestore)(void**, void**, const void*, size_t) = nullptr;
    int (*compSetCaching)(void*, const char*, const uint8_t*) = nullptr;
    int (*compSetOptHint)(void*, uint32_t) = nullptr;
    int (*compSetPreference)(void*, int32_t) = nullptr;
    int (*compSetPriority)(void*, int) = nullptr;
    int (*execCreate)(void*, void**) = nullptr;
    void (*execFree)(void*) = nullptr;
    int (*execSetInput)(void*, int32_t, const void*, const void*, size_t) = nullptr;
    int (*execSetOutput)(void*, int32_t, const void*, void*, size_t) = nullptr;
    int (*execSetBoostHint)(void*, uint8_t) = nullptr;
    int (*execCompute)(void*) = nullptr;
    int (*compSetOptString)(void*, const char*) = nullptr;
    int (*memFromAhb)(const AHardwareBuffer*, void**) = nullptr;
    int (*execSetInputMem)(void*, uint32_t, const void*, const void*, size_t, size_t) = nullptr;
    int (*execSetOutputMem)(void*, uint32_t, const void*, const void*, size_t, size_t) = nullptr;
    int (*execSetFlushHint)(void*, uint8_t) = nullptr;
};

static bool api_load(NApi& a) {
    const char* cands[] = {
        "libneuronusdk_adapter.10.mtk.so",
        "/system_ext/lib64/libneuronusdk_adapter.10.mtk.so",
        "libneuronusdk_adapter.9.mtk.so",
        "/system_ext/lib64/libneuronusdk_adapter.9.mtk.so",
        "libneuronusdk_adapter.mtk.so",
    };
    for (const char* c : cands) {
        void* h = dlopen(c, RTLD_NOW | RTLD_GLOBAL);
        if (h) { a.handle = h; break; }
    }
    if (!a.handle) return false;
    void* h = a.handle;
#define LOAD(field, name) \
    a.field = reinterpret_cast<decltype(a.field)>(dlsym(h, name)); \
    if (!a.field) { ev("{\"ev\":\"error\",\"msg\":\"missing symbol " name "\"}"); return false; }
    LOAD(getDeviceCount, "Neuron_getDeviceCount");
    LOAD(getDevice, "Neuron_getDevice");
    LOAD(deviceGetName, "NeuronDevice_getName");
    LOAD(modelCreate, "NeuronModel_create");
    LOAD(modelFree, "NeuronModel_free");
    LOAD(modelAddOperand, "NeuronModel_addOperand");
    LOAD(modelSetOperandValue, "NeuronModel_setOperandValue");
    LOAD(modelSetSymmPerChannel, "NeuronModel_setOperandSymmPerChannelQuantParams");
    LOAD(modelAddOperation, "NeuronModel_addOperation");
    LOAD(modelIdentifyIO, "NeuronModel_identifyInputsAndOutputs");
    LOAD(modelFinish, "NeuronModel_finish");
    LOAD(compCreateForDevices, "NeuronCompilation_createForDevices");
    LOAD(compFinish, "NeuronCompilation_finish");
    LOAD(compFree, "NeuronCompilation_free");
    LOAD(compGetNetworkSize, "NeuronCompilation_getCompiledNetworkSize");
    LOAD(compStoreNetwork, "NeuronCompilation_storeCompiledNetwork");
    LOAD(modelRestore, "NeuronModel_restoreFromCompiledNetwork");
    a.compSetCaching = reinterpret_cast<decltype(a.compSetCaching)>(dlsym(h, "NeuronCompilation_setCaching"));
    LOAD(execCreate, "NeuronExecution_create");
    LOAD(execFree, "NeuronExecution_free");
    LOAD(execSetInput, "NeuronExecution_setInput");
    LOAD(execSetOutput, "NeuronExecution_setOutput");
    LOAD(execCompute, "NeuronExecution_compute");
    LOAD(memFromAhb, "NeuronMemory_createFromAHardwareBuffer");
    LOAD(execSetInputMem, "NeuronExecution_setInputFromMemory");
    LOAD(execSetOutputMem, "NeuronExecution_setOutputFromMemory");
    LOAD(execSetFlushHint, "NeuronExecution_setCacheFlushHint");
    a.compSetOptHint = reinterpret_cast<decltype(a.compSetOptHint)>(dlsym(h, "NeuronCompilation_setOptimizationHint"));
    a.compSetPreference = reinterpret_cast<decltype(a.compSetPreference)>(dlsym(h, "NeuronCompilation_setPreference"));
    a.compSetPriority = reinterpret_cast<decltype(a.compSetPriority)>(dlsym(h, "NeuronCompilation_setPriority"));
    a.execSetBoostHint = reinterpret_cast<decltype(a.execSetBoostHint)>(dlsym(h, "NeuronExecution_setBoostHint"));
    a.compSetOptString = reinterpret_cast<decltype(a.compSetOptString)>(dlsym(h, "NeuronCompilation_setOptimizationString"));
#undef LOAD
    return true;
}

static NApi g_api;
static void* g_dev = nullptr;

// ---------------------------------------------------------------------------
// fp16 helpers (aarch64 __fp16)
// ---------------------------------------------------------------------------
static inline uint16_t f2h(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}
static inline float bf16_to_f32(const uint8_t* p) {
    uint32_t u = (uint32_t)p[0] | ((uint32_t)p[1] << 8);
    u <<= 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// ---------------------------------------------------------------------------
// Safetensors model access (mmap + header parse)
// ---------------------------------------------------------------------------
struct TensorInfo { size_t off = 0; size_t len = 0; };
static std::unordered_map<std::string, TensorInfo> g_tensors;
static const uint8_t* g_mm = nullptr;
static size_t g_mm_size = 0;

static bool st_load(const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) { ev("{\"ev\":\"error\",\"msg\":\"cannot open model file\"}"); return false; }
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return false; }
    g_mm_size = (size_t)st.st_size;
    void* p = mmap(nullptr, g_mm_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) { ev("{\"ev\":\"error\",\"msg\":\"mmap model failed\"}"); return false; }
    g_mm = (const uint8_t*)p;
    uint64_t hlen = 0;
    memcpy(&hlen, g_mm, 8);
    if (hlen == 0 || 8 + hlen > g_mm_size) { ev("{\"ev\":\"error\",\"msg\":\"bad safetensors header\"}"); return false; }
    const char* h = (const char*)(g_mm + 8);
    size_t n = (size_t)hlen;
    size_t i = 0;
    // skip leading whitespace / '{'
    while (i < n && h[i] != '{') ++i;
    ++i;
    while (i < n) {
        while (i < n && (h[i] == ' ' || h[i] == ',' || h[i] == '\n' || h[i] == '\r' || h[i] == '\t')) ++i;
        if (i >= n || h[i] == '}') break;
        if (h[i] != '"') break;
        size_t ks = ++i;
        while (i < n && h[i] != '"') ++i;
        std::string key(h + ks, i - ks);
        ++i;
        while (i < n && h[i] != ':') ++i;
        ++i;
        while (i < n && h[i] != '{') ++i;
        if (i >= n) break;
        size_t os = i;
        int depth = 0;
        while (i < n) {
            if (h[i] == '{') ++depth;
            else if (h[i] == '}') { --depth; if (depth == 0) { ++i; break; } }
            ++i;
        }
        // look for "data_offsets" inside [os, i) (bounded search; mmap is not NUL-terminated)
        const char* seg = h + os;
        size_t slen = i - os;
        const char* pat = "\"data_offsets\"";
        const size_t plen = strlen(pat);
        const char* f = nullptr;
        for (size_t q = 0; q + plen <= slen; ++q) {
            if (seg[q] == '"' && memcmp(seg + q, pat, plen) == 0) { f = seg + q; break; }
        }
        if (f) {
            const char* q = f + strlen(pat);
            while (q < h + i && *q != '[') ++q;
            if (q < h + i) {
                ++q;
                char* endp = nullptr;
                unsigned long long a = strtoull(q, &endp, 10);
                while (endp && *endp != ',') ++endp;
                if (endp) ++endp;
                unsigned long long b = strtoull(endp, &endp, 10);
                g_tensors[key] = TensorInfo{(size_t)a, (size_t)b};
            }
        }
    }
    return !g_tensors.empty();
}
static const uint8_t* st_ptr(const std::string& name, size_t expect) {
    auto it = g_tensors.find(name);
    if (it == g_tensors.end()) return nullptr;
    size_t need = it->second.len - it->second.off;
    if (need < expect) return nullptr;
    size_t base = 8 + (size_t)strtoull("0", nullptr, 10);
    // header length
    uint64_t hlen = 0;
    memcpy(&hlen, g_mm, 8);
    base = 8 + (size_t)hlen;
    if (base + it->second.off + expect > g_mm_size) return nullptr;
    return g_mm + base + it->second.off;
}
static float st_bf16_scalar(const std::string& name) {
    const uint8_t* p = st_ptr(name, 2);
    return p ? bf16_to_f32(p) : 1.0f;
}
static bool st_read_bf16_vec(const std::string& name, float* dst, int count) {
    const uint8_t* p = st_ptr(name, (size_t)count * 2);
    if (!p) return false;
    for (int i = 0; i < count; ++i) dst[i] = bf16_to_f32(p + i * 2);
    return true;
}

static void unpack_ternary(const uint8_t* packed, int N, int K, int8_t* out) {
    // HF pack: packed [N/4, K] uint8; value(n,k) = ((packed[(n%(N/4))*K + k] >> (2*(n/(N/4)))) & 3) - 1
    const int n4 = N / 4;
    const size_t seg = (size_t)n4 * K;
    for (int s = 0; s < 4; ++s) {
        int8_t* dst = out + (size_t)s * seg;
        int shift = 2 * s;
        for (size_t i = 0; i < seg; ++i) {
            dst[i] = (int8_t)(((packed[i] >> shift) & 3) - 1);
        }
    }
}

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------
static const char* NET_VERSION = "f2";      // bump when a graph changes: invalidates compiled nets
static const int PREFILL = 32;              // rows of the prompt nets
static const int PAD_N = 3584;              // N=2560 FCs compile to garbage on Neuron 10.1.4; pad, then slice
static const float XS = 1.0f / 16.0f;       // the residual reaches 1.6e5 (> fp16 max), carry it scaled
static std::string g_model_path, g_cache_dir;
static int g_ctx = 2048;
static int g_rows = 1;                       // tokens per pass while writing: the next one and the drafted ones after it
static std::string g_draft_path;              // no draft model: one row, guesses only from repeated text
static int g_threads = 4;
static int g_jobs = 4;

// ---------------------------------------------------------------------------
// Graph builder
// ---------------------------------------------------------------------------
enum { OP_ADD = 0, OP_CONCAT = 2, OP_DEQUANTIZE = 6, OP_MUL = 18, OP_RELU = 19, OP_RESHAPE = 22, OP_SOFTMAX = 25, OP_DIV = 30,
       OP_MEAN = 31, OP_SUB = 36, OP_TRANSPOSE = 37, OP_ABS = 38, OP_QUANTIZE = 72, OP_REDUCE_MAX = 77, OP_RSQRT = 83,
       OP_SLICE = 86, OP_BATCH_MATMUL = 102 };
enum { T_Q8_SIGNED = 14, T_Q4_SYMM_PC = 9011, T_Q2_SYMM = 9016 };
typedef std::vector<uint32_t> Dims;

struct Graph {
    void* m = nullptr;
    uint32_t n = 0;
    std::string err;
    std::vector<std::vector<uint8_t>> keep;  // constants must outlive the compilation
    Graph() { keep.reserve(512); if (g_api.modelCreate(&m) != 0 || !m) err = "modelCreate"; }
    void chk(int rc, const char* w) { if (rc && err.empty()) err = std::string(w) + " rc=" + std::to_string(rc) + " @" + std::to_string(n); }
    uint32_t operand(int type, const Dims& d, float scale = 0.f) {
        OperandType t{type, (uint32_t)d.size(), d.empty() ? nullptr : d.data(), scale, 0};
        chk(g_api.modelAddOperand(m, &t), "operand");
        return n++;
    }
    uint32_t f16(const Dims& d) { return operand(N_TENSOR_FLOAT16, d); }
    void value(uint32_t id, const void* p, size_t len) {
        keep.emplace_back((const uint8_t*)p, (const uint8_t*)p + len);
        chk(g_api.modelSetOperandValue(m, (int32_t)id, keep.back().data(), len), "value");
    }
    uint32_t i32(int32_t v) { uint32_t o = operand(N_INT32, {}); value(o, &v, 4); return o; }
    uint32_t flag(bool v) { uint32_t o = operand(N_BOOL, {}); uint8_t b = v; value(o, &b, 1); return o; }
    uint32_t i32v(const std::vector<int32_t>& v) { uint32_t o = operand(N_TENSOR_INT32, {(uint32_t)v.size()}); value(o, v.data(), v.size() * 4); return o; }
    uint32_t cvec(const Dims& d, const float* p, size_t cnt) {
        std::vector<uint16_t> h(cnt);
        for (size_t i = 0; i < cnt; ++i) h[i] = f2h(p[i]);
        uint32_t o = f16(d);
        value(o, h.data(), cnt * 2);
        return o;
    }
    uint32_t c(float v) { return cvec({1, 1}, &v, 1); }
    void op(int code, const Dims& in, const Dims& out) {
        chk(g_api.modelAddOperation(m, code, in.size(), in.data(), out.size(), out.data()), "op");
    }
    uint32_t bin(int code, uint32_t a, uint32_t b, const Dims& d) { uint32_t o = f16(d); op(code, {a, b, i32(0)}, {o}); return o; }
    uint32_t mul(uint32_t a, uint32_t b, const Dims& d) { return bin(OP_MUL, a, b, d); }
    uint32_t add(uint32_t a, uint32_t b, const Dims& d) { return bin(OP_ADD, a, b, d); }
    uint32_t un(int code, uint32_t a, const Dims& d) { uint32_t o = f16(d); op(code, {a}, {o}); return o; }
    uint32_t mean(uint32_t a, uint32_t M) { uint32_t o = f16({M, 1}); op(OP_MEAN, {a, i32v({1}), i32(1)}, {o}); return o; }
    uint32_t rmax(uint32_t a, uint32_t M) { uint32_t o = f16({M, 1}); op(OP_REDUCE_MAX, {a, i32v({1}), flag(true)}, {o}); return o; }
    uint32_t slice(uint32_t a, int from, int cnt, uint32_t M) {
        uint32_t o = f16({M, (uint32_t)cnt});
        op(OP_SLICE, {a, i32v({0, from}), i32v({(int)M, cnt})}, {o});
        return o;
    }
    uint32_t reshape(uint32_t a, const Dims& d) { uint32_t o = f16(d); op(OP_RESHAPE, {a, i32v({d.begin(), d.end()})}, {o}); return o; }
    uint32_t transpose(uint32_t a, const std::vector<int32_t>& p, const Dims& d) { uint32_t o = f16(d); op(OP_TRANSPOSE, {a, i32v(p)}, {o}); return o; }
    uint32_t concat(uint32_t a, uint32_t b, int axis, const Dims& d) { uint32_t o = f16(d); op(OP_CONCAT, {a, b, i32(axis)}, {o}); return o; }
    uint32_t part(uint32_t a, const std::vector<int32_t>& from, const Dims& d) { uint32_t o = f16(d); op(OP_SLICE, {a, i32v(from), i32v({d.begin(), d.end()})}, {o}); return o; }
    uint32_t matmul(uint32_t a, uint32_t b, bool transB, const Dims& d) { uint32_t o = f16(d); op(OP_BATCH_MATMUL, {a, b, flag(false), flag(transB)}, {o}); return o; }
    // x / max|x| per row, so that squares and cubes stay inside fp16
    uint32_t unit(uint32_t x, uint32_t M, uint32_t K, uint32_t* mx = nullptr) {
        uint32_t m1 = add(rmax(un(OP_ABS, x, {M, K}), M), c(1e-4f), {M, 1});
        if (mx) *mx = m1;
        return bin(OP_DIV, x, m1, {M, K});
    }
    // A8: q = RMSNorm(x)*w rounded to 8 bits, as unit-range q and factor f with norm(x)*w = q*f
    uint32_t norm_a8(uint32_t x, const std::vector<float>& w, uint32_t M, uint32_t K, uint32_t* f = nullptr) {
        uint32_t u = unit(x, M, K), ms = mean(mul(u, u, {M, K}), M), s;
        uint32_t q = unit(mul(u, cvec({1, K}, w.data(), K), {M, K}), M, K, &s);
        if (f) *f = mul(s, un(OP_RSQRT, ms, {M, 1}), {M, 1});
        uint32_t i8 = operand(T_Q8_SIGNED, {M, K}, 1.f / 127.f);
        op(OP_QUANTIZE, {q}, {i8});
        return un(OP_DEQUANTIZE, i8, {M, K});
    }
    uint32_t fc(uint32_t x, uint32_t w, uint32_t M, uint32_t N) {
        std::vector<float> z(N, 0.f);
        uint32_t b = cvec({N}, z.data(), N), o = f16({M, N});
        op(N_FULLY_CONNECTED, {x, w, b, i32(0)}, {o});
        return o;
    }
    uint32_t fc2(uint32_t x, const int8_t* w, float scale, uint32_t M, uint32_t K, uint32_t N) {
        uint32_t t = operand(T_Q2_SYMM, {N, K}, scale);
        chk(g_api.modelSetOperandValue(m, (int32_t)t, w, (size_t)N * K), "weights");
        return fc(x, t, M, N);
    }
};

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------
struct LayerNorms { std::vector<float> in_norm, post_norm, attn_sub, ffn_sub; };
static LayerNorms g_norms[N_LAYERS_MAX];
static std::vector<float> g_final_norm;
static const uint8_t* g_embed = nullptr;  // bf16 [VOCAB][HIDDEN], mmapped

static std::string lname(int l, const char* s) { char b[128]; snprintf(b, sizeof(b), "model.layers.%d.%s", l, s); return b; }

static bool load_norms() {
    auto rd = [](const std::string& nm, std::vector<float>& v, int n) { v.resize(n); return st_read_bf16_vec(nm, v.data(), n); };
    for (int l = 0; l < N_LAYERS_MAX; ++l) {
        LayerNorms& ln = g_norms[l];
        if (!rd(lname(l, "input_layernorm.weight"), ln.in_norm, HIDDEN) ||
            !rd(lname(l, "post_attention_layernorm.weight"), ln.post_norm, HIDDEN) ||
            !rd(lname(l, "self_attn.attn_sub_norm.weight"), ln.attn_sub, HIDDEN) ||
            !rd(lname(l, "mlp.ffn_sub_norm.weight"), ln.ffn_sub, INTER)) return false;
    }
    g_embed = st_ptr("model.embed_tokens.weight", (size_t)VOCAB * HIDDEN * 2);
    return g_embed && rd("model.norm.weight", g_final_norm, HIDDEN);
}

// Unpacks a ternary tensor to int8 rows at dst; returns its scale.
static float unpack(int l, const char* name, int N, int K, int8_t* dst, std::string& err) {
    const uint8_t* p = st_ptr(lname(l, name) + ".weight", (size_t)(N / 4) * K);
    if (!p) { err = "missing tensor " + lname(l, name); return 1.f; }
    unpack_ternary(p, N, K, dst);
    return st_bf16_scalar(lname(l, name) + ".weight_scale");
}

// ---------------------------------------------------------------------------
// Nets. Index 0 = first, 1..29 = block after attention of layer i-1 (M=PREFILL), 30 = tail (M=1)
// ---------------------------------------------------------------------------
static const int N_NETS = N_LAYERS_MAX + 1;
struct Net {
    void *model = nullptr, *comp = nullptr, *exec = nullptr;
    bool ok() const { return exec != nullptr; }
};
static Net g_tail, g_pre[N_NETS];
// Writing runs on "groups": GROUP_LAYERS whole layers, attention included, in one dispatch. They see the whole KV cache,
// so their graph depends on the context size. Prompts and drafted tokens use the PREFILL nets, attention on the CPU.
static const int GROUP = 100;               // Job::M of a group net, + tier
// The groups read the whole window on every pass, so short chats run on nets with half the window (tier 0).
static const int TIERS = 2;
static int tier_ctx(int t) { return t ? g_ctx : g_ctx / 2; }
static const int GROUP_LAYERS = 6, N_GROUPS = N_LAYERS_MAX / GROUP_LAYERS;
static Net g_grp[TIERS][N_GROUPS];
static bool g_force_rows = false;  // --bench, self test

static std::string net_label(int M, int idx) {
    char b[48];
    if (M >= GROUP) snprintf(b, sizeof(b), "%s_w%d_r%d_s%d", NET_VERSION, tier_ctx(M - GROUP), g_rows, idx);
    else snprintf(b, sizeof(b), "%s_m%d_n%02d", NET_VERSION, M == 1 ? g_rows : M, idx);
    return b;
}
static std::string net_marker(int M, int idx) { return g_cache_dir + "/" + net_label(M, idx) + ".ok"; }
static bool file_exists(const std::string& p) { struct stat st; return stat(p.c_str(), &st) == 0; }

static uint32_t add_qkv(Graph& g, uint32_t x, int l, uint32_t M, std::vector<int8_t>& w) {
    w.resize((size_t)QKVN * HIDDEN);
    float s[3] = {unpack(l, "self_attn.q_proj", HIDDEN, HIDDEN, w.data(), g.err),
                  unpack(l, "self_attn.k_proj", KVDIM, HIDDEN, w.data() + (size_t)HIDDEN * HIDDEN, g.err),
                  unpack(l, "self_attn.v_proj", KVDIM, HIDDEN, w.data() + (size_t)(HIDDEN + KVDIM) * HIDDEN, g.err)};
    std::vector<float> sc(QKVN);
    for (int i = 0; i < QKVN; ++i) sc[i] = i < HIDDEN ? s[0] : i < HIDDEN + KVDIM ? s[1] : s[2];
    uint32_t f, q = g.norm_a8(x, g_norms[l].in_norm, M, HIDDEN, &f);
    uint32_t y = g.fc2(q, w.data(), 1.f, M, HIDDEN, QKVN);
    return g.mul(g.mul(y, f, {M, (uint32_t)QKVN}), g.cvec({1, (uint32_t)QKVN}, sc.data(), QKVN), {M, (uint32_t)QKVN});
}

// Adds o_proj and the MLP of layer l. a = raw attention output, x = scaled residual; returns the new residual.
static uint32_t add_rest(Graph& g, uint32_t a, uint32_t x, int l, uint32_t M, std::vector<int8_t> w[3]) {
    const uint32_t H = HIDDEN, I = INTER;
    w[0].assign((size_t)PAD_N * H, 0);
    w[1].resize((size_t)2 * I * H);
    w[2].assign((size_t)PAD_N * I, 0);
    float so = unpack(l, "self_attn.o_proj", H, H, w[0].data(), g.err);
    unpack(l, "mlp.gate_proj", I, H, w[1].data(), g.err);  // scales of gate and up cancel in ffn_sub_norm
    unpack(l, "mlp.up_proj", I, H, w[1].data() + (size_t)I * H, g.err);
    float sd = unpack(l, "mlp.down_proj", H, I, w[2].data(), g.err);
    const LayerNorms& ln = g_norms[l];
    uint32_t f, q = g.norm_a8(a, ln.attn_sub, M, H, &f);
    uint32_t y = g.slice(g.fc2(q, w[0].data(), 1.f, M, H, PAD_N), 0, H, M);
    x = g.add(x, g.mul(y, g.mul(f, g.c(so * XS), {M, 1}), {M, H}), {M, H});
    q = g.norm_a8(x, ln.post_norm, M, H);
    uint32_t gu = g.fc2(q, w[1].data(), 1.f / 64.f, M, H, 2 * I);
    uint32_t gate = g.unit(g.un(OP_RELU, g.slice(gu, 0, I, M), {M, I}), M, I), up = g.unit(g.slice(gu, I, I, M), M, I);
    q = g.norm_a8(g.mul(g.mul(gate, gate, {M, I}), up, {M, I}), ln.ffn_sub, M, I, &f);
    y = g.slice(g.fc2(q, w[2].data(), 1.f, M, I, PAD_N), 0, H, M);
    return g.add(x, g.mul(y, g.mul(f, g.c(sd * XS), {M, 1}), {M, H}), {M, H});
}

static void parallel_rows(int n, int threads, const std::function<void(int, int)>& fn) {
    std::vector<std::thread> t;
    for (int i = 0; i < threads; ++i) t.emplace_back(fn, n * i / threads, n * (i + 1) / threads);
    for (auto& x : t) x.join();
}

static uint32_t add_head(Graph& g, uint32_t x, uint32_t M, std::vector<int8_t>& w, std::vector<float>& sc, uint32_t* hidden) {
    const uint32_t H = HIDDEN, V = VOCAB;
    uint32_t u = g.unit(x, M, H), ms = g.mean(g.mul(u, u, {M, H}), M);
    uint32_t h = g.mul(g.mul(u, g.un(OP_RSQRT, ms, {M, 1}), {M, H}), g.cvec({1, H}, g_final_norm.data(), H), {M, H});
    *hidden = h;
    w.resize((size_t)V * H);
    sc.resize(V);
    parallel_rows(VOCAB, 4, [&](int a, int b) {
        float t[HIDDEN];
        for (int n = a; n < b; ++n) {
            const uint16_t* r = (const uint16_t*)(g_embed + (size_t)n * HIDDEN * 2);
            float mx = 0.f;
            for (int j = 0; j < HIDDEN; ++j) { uint32_t q = (uint32_t)r[j] << 16; memcpy(&t[j], &q, 4); mx = std::max(mx, fabsf(t[j])); }
            sc[n] = mx > 0.f ? mx / 7.f : 1.f;
            float inv = 1.f / sc[n];
            int8_t* d = w.data() + (size_t)n * HIDDEN;
            for (int j = 0; j < HIDDEN; ++j) d[j] = (int8_t)lrintf(t[j] * inv);
        }
    });
    uint32_t tw = g.operand(T_Q4_SYMM_PC, {V, H});
    SymmPerChannelQuantParams pc{0, V, sc.data()};
    g.chk(g_api.modelSetSymmPerChannel(g.m, (int32_t)tw, &pc), "head scales");
    g.chk(g_api.modelSetOperandValue(g.m, (int32_t)tw, w.data(), w.size()), "head weights");
    return g.fc(h, tw, M, V);
}

static uint32_t add_rope(Graph& g, uint32_t x, uint32_t c, uint32_t s, uint32_t M, uint32_t R) {
    const Dims d{NKV, M, R, HD / 2};
    uint32_t a = g.part(x, {0, 0, 0, 0}, d), b = g.part(x, {0, 0, 0, HD / 2}, d);
    return g.concat(g.bin(OP_SUB, g.mul(a, c, d), g.mul(b, s, d), d), g.add(g.mul(b, c, d), g.mul(a, s, d), d), 3, {NKV, M, R, HD});
}

// M rows (the next token and the drafted ones after it)
// inputs  x[M,H] cos,sin[1,M,1,HD/2] mask[1,M*4,W+M], then K,V[5,W,HD] per layer
// outputs x[M,H] (the last group: a,x for the tail net), then the new k,v[5,M,HD] per layer
static void add_group(Graph& g, int tier, int idx, std::list<std::vector<int8_t>>& w, Dims& ins, Dims& outs) {
    const uint32_t M = g_rows, W = tier_ctx(tier), T = W + M, H = HIDDEN, R = GQA_REP, Q = M * R;
    uint32_t x = g.f16({M, H}), co = g.f16({1, M, 1, HD / 2}), si = g.f16({1, M, 1, HD / 2}), mask = g.f16({1, Q, T}), a = 0;
    ins = {x, co, si, mask};
    Dims kv;
    // [M, heads*HD] -> [NKV, M, r, HD]
    auto heads = [&](uint32_t y, uint32_t r) {
        if (M == 1) return g.reshape(y, {NKV, 1, r, HD});
        return g.transpose(g.reshape(y, {M, NKV, r, HD}), {1, 0, 2, 3}, {NKV, M, r, HD});
    };
    for (int l = idx * GROUP_LAYERS; l < (idx + 1) * GROUP_LAYERS; ++l) {
        uint32_t K = g.f16({NKV, W, HD}), V = g.f16({NKV, W, HD});
        ins.push_back(K);
        ins.push_back(V);
        w.emplace_back();
        uint32_t y = add_qkv(g, x, l, M, w.back());
        uint32_t q = heads(g.slice(y, 0, HIDDEN, M), R), k = heads(g.slice(y, HIDDEN, KVDIM, M), 1);
        uint32_t v = g.reshape(heads(g.slice(y, HIDDEN + KVDIM, KVDIM, M), 1), {NKV, M, HD});
        q = g.reshape(g.mul(add_rope(g, q, co, si, M, R), g.cvec({1, 1, 1, 1}, &ATTN_SCALE, 1), {NKV, M, R, HD}), {NKV, Q, HD});
        k = g.reshape(add_rope(g, k, co, si, M, 1), {NKV, M, HD});
        kv.push_back(k);
        kv.push_back(v);
        // the cache and the new tokens are scored apart: joining K and k first would copy the whole cache
        uint32_t s = g.add(g.concat(g.matmul(q, K, true, {NKV, Q, W}), g.matmul(q, k, true, {NKV, Q, M}), 2, {NKV, Q, T}), mask, {NKV, Q, T});
        uint32_t beta = g.operand(N_FLOAT16, {}), p = g.f16({NKV, Q, T});
        uint16_t one = f2h(1.f);
        g.value(beta, &one, 2);
        g.op(OP_SOFTMAX, {s, beta}, {p});
        uint32_t old = g.matmul(g.part(p, {0, 0, 0}, {NKV, Q, W}), V, false, {NKV, Q, HD});
        uint32_t own = g.matmul(g.part(p, {0, 0, (int)W}, {NKV, Q, M}), v, false, {NKV, Q, HD});
        a = g.add(old, own, {NKV, Q, HD});
        if (M > 1) a = g.transpose(g.reshape(a, {NKV, M, R, HD}), {1, 0, 2, 3}, {M, NKV, R, HD});
        a = g.reshape(a, {M, H});
        if (l == N_LAYERS_MAX - 1) break;  // the tail net does the rest of the last layer
        std::vector<int8_t> r[3];
        x = add_rest(g, a, x, l, M, r);
        for (auto& z : r) w.push_back(std::move(z));
    }
    if (idx == N_GROUPS - 1) outs = {a, x}; else outs = {x};
    outs.insert(outs.end(), kv.begin(), kv.end());
}

static bool net_build(Net& net, int M, int idx, std::string& err) {
    Graph g;
    const uint32_t m = M == 1 ? g_rows : M, H = HIDDEN;
    std::vector<int8_t> w[3], wq;
    std::vector<float> sc;
    std::list<std::vector<int8_t>> gw;
    Dims ins, outs;
    if (M >= GROUP) add_group(g, M - GROUP, idx, gw, ins, outs);
    else if (idx == 0) {
        uint32_t x = g.f16({m, H});
        ins = {x};
        outs = {add_qkv(g, x, 0, m, wq)};
    } else {
        uint32_t a = g.f16({m, H}), x = g.f16({m, H});
        ins = {a, x};
        uint32_t x2 = add_rest(g, a, x, idx - 1, m, w);
        if (idx < N_NETS - 1) {
            outs = {x2, add_qkv(g, x2, idx, m, wq)};
        } else {
            uint32_t h, lg = add_head(g, x2, m, wq, sc, &h);
            outs = {h, lg};
        }
    }
    g.chk(g_api.modelIdentifyIO(g.m, ins.size(), ins.data(), outs.size(), outs.data()), "io");
    g.chk(g_api.modelFinish(g.m), "finish");
    auto fail = [&](const std::string& e) {
        err = net_label(M, idx) + ": " + e;
        if (net.comp) g_api.compFree(net.comp);
        g_api.modelFree(g.m);
        net = Net();
        return false;
    };
    if (!g.err.empty()) return fail(g.err);
    const void* devs[1] = {g_dev};
    for (int attempt = 0; attempt < 2; ++attempt) {  // second try without the compile cache
        int rc = g_api.compCreateForDevices(g.m, devs, 1, &net.comp);
        if (rc) return fail("compCreate rc=" + std::to_string(rc));
        if (attempt == 0 && g_api.compSetCaching && !g_cache_dir.empty()) {
            uint64_t h = 1469598103934665603ULL;
            uint8_t token[32];
            for (char ch : net_label(M, idx)) { h ^= (uint8_t)ch; h *= 1099511628211ULL; }
            for (uint8_t& b : token) { h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; b = (uint8_t)(h >> 56); }
            g_api.compSetCaching(net.comp, g_cache_dir.c_str(), token);
        }
        if (g_api.compSetOptHint) g_api.compSetOptHint(net.comp, 1);         // LOW_LATENCY
        if (g_api.compSetPreference) g_api.compSetPreference(net.comp, 3);   // TURBO_BOOST
        if (g_api.compSetPriority) g_api.compSetPriority(net.comp, 110);     // HIGH
        if (g_api.compSetOptString) g_api.compSetOptString(net.comp, "--mdla-opt-wt=1");  // packed weights: 20 % faster, same bits
        rc = g_api.compFinish(net.comp);
        if (rc == 0) break;
        if (attempt == 1) return fail("compile rc=" + std::to_string(rc));
        g_api.compFree(net.comp);
        net.comp = nullptr;
    }
    int rc = g_api.execCreate(net.comp, &net.exec);
    if (rc || !net.exec) return fail("execCreate rc=" + std::to_string(rc));
    if (g_api.execSetBoostHint) g_api.execSetBoostHint(net.exec, 100);
    net.model = g.m;  // the model object has to stay alive as long as the execution
    return true;
}

static void mkdirs(const std::string& d) {
    for (size_t i = 1; i <= d.size(); ++i)
        if (i == d.size() || d[i] == '/') mkdir(d.substr(0, i).c_str(), 0700);
}

struct Job { int M, idx; };
static std::vector<Job> all_jobs() {
    std::vector<Job> v;
    v.push_back({1, N_NETS - 1});
    for (int i = 0; i < N_NETS - 1; ++i) v.push_back({PREFILL, i});
    for (int t = 0; t < TIERS; ++t) for (int i = 0; i < N_GROUPS; ++i) v.push_back({GROUP + t, i});
    return v;
}
static void mark(const Job& j) { int fd = open(net_marker(j.M, j.idx).c_str(), O_CREAT | O_WRONLY, 0600); if (fd >= 0) close(fd); }

// Child mode: compile the listed nets ("m:idx,m:idx,...") into the cache, then exit.
static int compile_worker(const char* list) {
    for (const char* p = list; p && *p; p = strchr(p, ',') ? strchr(p, ',') + 1 : nullptr) {
        int M = 0, idx = 0;
        if (sscanf(p, "%d:%d", &M, &idx) != 2 || idx < 0 || idx >= N_NETS) return 6;
        Net net;
        std::string err;
        if (!net_build(net, M, idx, err)) { ev("{\"ev\":\"warn\",\"msg\":\"%s\"}", err.c_str()); return 5; }
        mark({M, idx});
    }
    return 0;
}

static int count_missing() { int n = 0; for (const Job& j : all_jobs()) n += !file_exists(net_marker(j.M, j.idx)); return n; }

extern char** environ;
// Compiles missing nets in n child processes. The head needs ~2.5 GB while compiling, so it is left
// for a run with n == 1.
static void run_workers(int n, bool groups) {
    std::vector<std::string> lists(n);
    int k = 0;
    for (const Job& j : all_jobs()) {
        if (file_exists(net_marker(j.M, j.idx)) || (n > 1 && (j.M >= GROUP) != groups) || (n > 1 && j.M == 1 && j.idx == N_NETS - 1)) continue;
        std::string& s = lists[k++ % n];
        s += (s.empty() ? "" : ",") + std::to_string(j.M) + ":" + std::to_string(j.idx);
    }
    std::vector<pid_t> pids;
    const std::string ctx = std::to_string(g_ctx), nrows = std::to_string(g_rows);
    for (const std::string& s : lists) {
        if (s.empty()) continue;
        const char* av[] = {"/proc/self/exe", "--model", g_model_path.c_str(), "--cache", g_cache_dir.c_str(), "--worker", s.c_str(), "--ctx", ctx.c_str(), "--nrows", nrows.c_str(), nullptr};
        pid_t p;
        if (posix_spawn(&p, "/proc/self/exe", nullptr, nullptr, (char* const*)av, environ) == 0) pids.push_back(p);
    }
    for (;;) {
        bool alive = false;
        for (pid_t& p : pids) if (p > 0) { int st; if (waitpid(p, &st, WNOHANG) == p) p = -1; else alive = true; }
        int done = 0, total = 0;  // weighted by compile time
        for (const Job& j : all_jobs()) {
            const int w = j.M >= GROUP ? 12 : j.M == 1 && j.idx == N_NETS - 1 ? 8 : 1;
            total += w;
            if (file_exists(net_marker(j.M, j.idx))) done += w;
        }
        ev("{\"ev\":\"load\",\"phase\":\"compile\",\"done\":%d,\"total\":%d}", done, total);
        if (!alive) break;
        usleep(500000);
    }
}

static void wipe_cache() {
    DIR* d = opendir(g_cache_dir.c_str());
    if (!d) return;
    while (dirent* e = readdir(d)) if (e->d_type == DT_REG || e->d_type == DT_UNKNOWN) unlink((g_cache_dir + "/" + e->d_name).c_str());
    closedir(d);
}

// ---------------------------------------------------------------------------
// CPU side: thread pool, RoPE, attention over an fp16 KV cache
// ---------------------------------------------------------------------------
// run() returns when all tasks are done, not when all workers have woken up: on a busy phone a worker can need a
// millisecond for that. A ticket holds run number, task count and task index, so a late worker never takes a wrong task.
struct Pool {
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<uint64_t> ticket{0};  // run:32 | tasks:16 | index:16
    std::atomic<int> done{0};
    const std::function<void(int)>* fn = nullptr;
    uint32_t runs = 0;
    int workers = 0;
    void start(int n) {
        workers = n;
        for (int i = 0; i < n; ++i) std::thread([this] {
            for (uint32_t seen = 0;;) {
                for (int s = 0; s < 3000 && run_now() == seen; ++s) __asm__ volatile("yield");
                if (run_now() == seen) { std::unique_lock<std::mutex> lk(mu); cv.wait(lk, [&] { return run_now() != seen; }); }
                seen = run_now();
                work();
            }
        }).detach();
    }
    uint32_t run_now() const { return (uint32_t)(ticket.load(std::memory_order_acquire) >> 32); }
    void work() {
        for (;;) {
            const uint64_t t = ticket.load(std::memory_order_acquire);
            if ((t & 0xffff) >= ((t >> 16) & 0xffff)) return;
            uint64_t want = t;
            if (!ticket.compare_exchange_weak(want, t + 1, std::memory_order_acq_rel)) continue;
            (*fn)((int)(t & 0xffff));
            done.fetch_add(1, std::memory_order_acq_rel);
        }
    }
    void run(int tasks, const std::function<void(int)>& f) {
        fn = &f;
        done.store(0);
        { std::lock_guard<std::mutex> lk(mu); ticket.store((uint64_t)++runs << 32 | (uint64_t)tasks << 16, std::memory_order_release); }
        cv.notify_all();
        work();
        while (done.load(std::memory_order_acquire) < tasks) __asm__ volatile("yield");
    }
};
static Pool g_pool;

// Memory the NPU reads and writes in place. Each net is bound to its buffers once: handing plain pointers over on every
// call costs a copy (80 MB of KV cache per token), and so does binding again. With the flush hint below the vendor
// library leaves CPU caches alone, so flush() after the CPU wrote and before it reads what the NPU wrote.
struct Shm {
    void* mem = nullptr;
    __fp16* p = nullptr;
    bool make(size_t n) {
        AHardwareBuffer_Desc d{};
        d.width = (uint32_t)(n * 2);
        d.height = d.layers = 1;
        d.format = AHARDWAREBUFFER_FORMAT_BLOB;
        d.usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN;
        AHardwareBuffer* b = nullptr;
        void* v = nullptr;
        if (AHardwareBuffer_allocate(&d, &b) || AHardwareBuffer_lock(b, d.usage, -1, nullptr, &v) || g_api.memFromAhb(b, &mem)) return false;
        p = (__fp16*)v;
        return true;
    }
};
static void flush(const __fp16* p, size_t n) {
    for (uintptr_t a = (uintptr_t)p & ~63ul; a < (uintptr_t)(p + n); a += 64) __asm__ volatile("dc civac, %0" :: "r"(a));
    __asm__ volatile("dsb sy");
}
static Shm g_k[N_LAYERS_MAX], g_v[N_LAYERS_MAX];  // KV cache: [kv head][ctx][HD] per layer
static Shm g_x[2], g_a, g_qkv, g_hidden, g_logits, g_mask[TIERS], g_rc, g_rs, g_kv;
static int g_tier = 0;  // window in use; the cache is laid out for it
static inline __fp16* kv_at(Shm* c, int l, int kvh, int pos) { return c[l].p + ((size_t)kvh * tier_ctx(g_tier) + pos) * HD; }

struct Bind { const Shm& b; size_t n; };
static bool bind_io(Net& net, const std::vector<Bind>& in, const std::vector<Bind>& out) {
    int i = 0, o = 0, rc = g_api.execSetFlushHint(net.exec, 3);
    for (const Bind& b : in) rc |= g_api.execSetInputMem(net.exec, i++, nullptr, b.b.mem, 0, b.n * 2);
    for (const Bind& b : out) rc |= g_api.execSetOutputMem(net.exec, o++, nullptr, b.b.mem, 0, b.n * 2);
    return rc == 0;
}
static bool make_buffers() {
    const size_t M = PREFILL, kv = (size_t)NKV * g_ctx * HD;
    bool ok = true;
    for (Shm& b : g_k) ok = ok && b.make(kv);
    for (Shm& b : g_v) ok = ok && b.make(kv);
    for (Shm& b : g_x) ok = ok && b.make((M + g_rows) * HIDDEN);
    ok = ok && g_a.make((M + g_rows) * HIDDEN) && g_qkv.make(M * QKVN) && g_hidden.make((size_t)g_rows * HIDDEN) && g_logits.make((size_t)g_rows * VOCAB) &&
         g_rc.make((size_t)g_rows * HD / 2) && g_rs.make((size_t)g_rows * HD / 2) && g_kv.make((size_t)GROUP_LAYERS * 2 * KVDIM * g_rows);
    for (int t = 0; t < TIERS && ok; ++t) {  // every row sees the cache (opened in forward_groups) and the rows up to itself
        const int W = tier_ctx(t), T = W + g_rows;
        ok = g_mask[t].make((size_t)GQA_REP * g_rows * T);
        for (int q = 0; q < GQA_REP * g_rows && ok; ++q) for (int c = 0; c < T; ++c) g_mask[t].p[(size_t)q * T + c] = c >= W && c - W <= q / GQA_REP ? 0.f : -20000.f;
        if (ok) flush(g_mask[t].p, (size_t)GQA_REP * g_rows * T);
    }
    return ok;
}
static bool bind_net(Net& n, int M, int idx) {
    const size_t H = HIDDEN, P = PREFILL * H, Q = (size_t)PREFILL * QKVN;
    if (M >= GROUP) {
        const int t = M - GROUP;
        const size_t R = g_rows, W = tier_ctx(t), kv = (size_t)NKV * W * HD;
        std::vector<Bind> in = {{g_x[idx % 2], R * H}, {g_rc, R * HD / 2}, {g_rs, R * HD / 2}, {g_mask[t], GQA_REP * R * (W + R)}}, out;
        for (int l = idx * GROUP_LAYERS; l < (idx + 1) * GROUP_LAYERS; ++l) { in.push_back({g_k[l], kv}); in.push_back({g_v[l], kv}); }
        if (idx == N_GROUPS - 1) out.push_back({g_a, R * H});
        out.push_back({g_x[(idx + 1) % 2], R * H});
        if (!bind_io(n, in, out)) return false;
        int rc = 0, o = (int)out.size();
        for (int i = 0; i < GROUP_LAYERS * 2; ++i) rc |= g_api.execSetOutputMem(n.exec, o + i, nullptr, g_kv.mem, i * R * KVDIM * 2, R * KVDIM * 2);
        return rc == 0;
    }
    if (M == 1) return bind_io(n, {{g_a, g_rows * H}, {g_x[1], g_rows * H}}, {{g_hidden, g_rows * H}, {g_logits, (size_t)g_rows * VOCAB}});
    if (idx == 0) return bind_io(n, {{g_x[0], P}}, {{g_qkv, Q}});
    return bind_io(n, {{g_a, P}, {g_x[(idx - 1) % 2], P}}, {{g_x[idx % 2], P}, {g_qkv, Q}});
}
static_assert(N_GROUPS % 2 == 1 && N_LAYERS_MAX % 2 == 0, "both paths must leave the last residual in g_x[1]");
static std::vector<float> g_cos, g_sin;

static void init_rope() {
    g_cos.resize((size_t)g_ctx * HD / 2);
    g_sin.resize((size_t)g_ctx * HD / 2);
    for (int d = 0; d < HD / 2; ++d) {
        double f = 1.0 / pow(ROPE_THETA, (double)(2 * d) / HD);
        for (int p = 0; p < g_ctx; ++p) { g_cos[(size_t)p * HD / 2 + d] = (float)cos(p * f); g_sin[(size_t)p * HD / 2 + d] = (float)sin(p * f); }
    }
}
static void rope(const __fp16* x, int pos, __fp16* y) {
    const float *c = &g_cos[(size_t)pos * HD / 2], *s = &g_sin[(size_t)pos * HD / 2];
    for (int d = 0; d < HD / 2; d += 4) {
        float32x4_t a = vcvt_f32_f16(vld1_f16(x + d)), b = vcvt_f32_f16(vld1_f16(x + d + HD / 2));
        float32x4_t cv = vld1q_f32(c + d), sv = vld1q_f32(s + d);
        vst1_f16(y + d, vcvt_f16_f32(vfmsq_f32(vmulq_f32(a, cv), b, sv)));
        vst1_f16(y + d + HD / 2, vcvt_f16_f32(vfmaq_f32(vmulq_f32(b, cv), a, sv)));
    }
}
// Scores of the 4 query heads that share keys K[len][HD]: the keys are read from memory once.
static void scores4(const __fp16* q, const __fp16* K, int len, float* s, int stride) {
    for (int t = 0; t < len; ++t, K += HD) {
        float16x8_t a[4], b[4];
        for (int h = 0; h < 4; ++h) a[h] = b[h] = vdupq_n_f16(0);
        __builtin_prefetch(K + 8 * HD);
        __builtin_prefetch(K + 8 * HD + 32);
        __builtin_prefetch(K + 8 * HD + 64);
        __builtin_prefetch(K + 8 * HD + 96);
        for (int i = 0; i < HD; i += 16) {
            const float16x8_t k0 = vld1q_f16(K + i), k1 = vld1q_f16(K + i + 8);
            for (int h = 0; h < 4; ++h) {
                a[h] = vfmaq_f16(a[h], k0, vld1q_f16(q + h * HD + i));
                b[h] = vfmaq_f16(b[h], k1, vld1q_f16(q + h * HD + i + 8));
            }
        }
        float16x8_t x = vpaddq_f16(vpaddq_f16(vaddq_f16(a[0], b[0]), vaddq_f16(a[1], b[1])), vpaddq_f16(vaddq_f16(a[2], b[2]), vaddq_f16(a[3], b[3])));
        float32x4_t r = vcvt_f32_f16(vget_low_f16(vpaddq_f16(x, x)));
        s[t] = r[0]; s[stride + t] = r[1]; s[2 * stride + t] = r[2]; s[3 * stride + t] = r[3];
    }
}
static inline float32x4_t exp4(float32x4_t x) {  // x <= 0
    x = vmaxq_f32(x, vdupq_n_f32(-40.f));
    float32x4_t y = vmulq_n_f32(x, 1.44269504f), n = vrndmq_f32(y), f = vsubq_f32(y, n);
    float32x4_t p = vdupq_n_f32(0.00133336f);
    for (float c : {0.00961813f, 0.05550411f, 0.24022650f, 0.69314718f, 1.0f}) p = vfmaq_f32(vdupq_n_f32(c), p, f);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vcvtq_s32_f32(n), 23)));
}
// One head: softmax over the scores s (destroyed), then the weighted sum of V.
static void mix(float* s, const __fp16* V, int len, __fp16* out) {
    float mx = -1e30f, sum = 0.f;
    for (int t = 0; t < len; ++t) mx = std::max(mx, s[t]);
    for (int i = len; i < len + 4; ++i) s[i] = -1e30f;
    for (int t = 0; t < len; t += 4) vst1q_f32(s + t, exp4(vsubq_f32(vld1q_f32(s + t), vdupq_n_f32(mx))));
    for (int t = 0; t < len; ++t) sum += s[t];
    const float inv = 1.f / sum;
    for (int d = 0; d < HD; d += 64) {  // half a head at a time keeps the accumulators in registers
        float32x4_t o[16];
        for (auto& v : o) v = vdupq_n_f32(0);
        for (int t = 0; t < len; ++t) {
            const float w = s[t] * inv;
            if (w < 1e-6f) continue;
            const __fp16* v = V + (size_t)t * HD + d;
            for (int i = 0; i < 16; i += 2) {
                float16x8_t h = vld1q_f16(v + i * 4);
                o[i] = vfmaq_n_f32(o[i], vcvt_f32_f16(vget_low_f16(h)), w);
                o[i + 1] = vfmaq_n_f32(o[i + 1], vcvt_high_f32_f16(h), w);
            }
        }
        for (int i = 0; i < 16; i += 2) vst1q_f16(out + d + i * 4, vcvt_high_f16_f32(vcvt_f16_f32(o[i]), o[i + 1]));
    }
}

static double g_t_npu = 0, g_t_attn = 0;
static std::vector<float>* g_trace = nullptr;  // --bench: time of every dispatch
// Writes K/V of `rows` rows at pos0 and the attention output a[rows][HIDDEN].
static void attention(int l, const __fp16* qkv, int rows, int pos0, __fp16* a) {
    double t = now_ms();
    for (int b = 0; b < rows; ++b) {
        const __fp16* r = qkv + (size_t)b * QKVN;
        for (int h = 0; h < NKV; ++h) {
            rope(r + HIDDEN + h * HD, pos0 + b, kv_at(g_k, l, h, pos0 + b));
            memcpy(kv_at(g_v, l, h, pos0 + b), r + HIDDEN + KVDIM + h * HD, HD * 2);
            flush(kv_at(g_k, l, h, pos0 + b), HD);
            flush(kv_at(g_v, l, h, pos0 + b), HD);
        }
    }
    const int stride = g_ctx + 8;
    auto one = [&](int i) {  // one key/value head of one row, with its 4 query heads
        static thread_local std::vector<float> s;
        s.resize((size_t)GQA_REP * stride);
        const int b = i / NKV, kvh = i % NKV, len = pos0 + b + 1;
        __fp16 q[GQA_REP * HD];
        for (int h = 0; h < GQA_REP; ++h) {
            rope(qkv + (size_t)b * QKVN + (kvh * GQA_REP + h) * HD, pos0 + b, q + h * HD);
            for (int j = 0; j < HD; ++j) q[h * HD + j] *= (__fp16)ATTN_SCALE;
        }
        scores4(q, kv_at(g_k, l, kvh, 0), len, s.data(), stride);
        for (int h = 0; h < GQA_REP; ++h) mix(&s[(size_t)h * stride], kv_at(g_v, l, kvh, 0), len, a + (size_t)b * HIDDEN + (kvh * GQA_REP + h) * HD);
    };
    const int tasks = rows * NKV;
    if (!g_pool.workers || (int64_t)rows * (pos0 + rows) < 400) for (int i = 0; i < tasks; ++i) one(i);
    else g_pool.run(tasks, one);
    g_t_attn += now_ms() - t;
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------
static int g_pos = 0;
static std::vector<int> g_hist;  // tokens in the KV cache

static bool net_run(Net& n) {
    const double t = now_ms();
    const int rc = g_api.execCompute(n.exec);
    const double d = now_ms() - t;
    g_t_npu += d;
    if (g_trace) g_trace->push_back((float)d);
    return rc == 0;
}

// Last half layer and output layer for g_rows rows of the newest pass, from `first` on.
static int g_row = 0;  // the row that the sampler reads
static bool tail(int first) {
    static int bound = 0;
    const size_t o = (size_t)first * HIDDEN * 2, n = (size_t)g_rows * HIDDEN * 2;
    g_row = 0;
    if (first != bound) {
        bound = first;
        if (g_api.execSetInputMem(g_tail.exec, 0, nullptr, g_a.mem, o, n) || g_api.execSetInputMem(g_tail.exec, 1, nullptr, g_x[1].mem, o, n)) return false;
    }
    return net_run(g_tail);
}
static void use_row(int r) {
    g_row = r;
    flush(g_hidden.p + (size_t)r * HIDDEN, HIDDEN);
    flush(g_logits.p + (size_t)r * VOCAB, VOCAB);
}

static void embed(int id, __fp16* d) {
    const uint16_t* r = (const uint16_t*)(g_embed + (size_t)(id < 0 || id >= VOCAB ? 0 : id) * HIDDEN * 2);
    for (int j = 0; j < HIDDEN; j += 4)
        vst1_f16(d + j, vcvt_f16_f32(vmulq_n_f32(vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(r + j), 16)), XS)));
    flush(d, HIDDEN);
}

// The draft model reads BitNet's residuals after three layers (TAPS in tools/draft).
static std::unique_ptr<Draft> g_draft;
static std::vector<__fp16> g_feat;  // [position][3][HIDDEN]
static void tap(int which, const __fp16* x, int pos, int n) {
    if (!g_draft) return;
    flush(x, (size_t)n * HIDDEN);
    for (int i = 0; i < n; ++i) memcpy(&g_feat[((size_t)(pos + i) * 3 + which) * HIDDEN], x + (size_t)i * HIDDEN, HIDDEN * 2);
}

// Lays the cache out for the window that fits n positions. It only shrinks at the start of an answer.
static int g_min_tier = 0;  // self test
static void fit_window(int n, bool shrink = false) {
    const int want = std::max(g_min_tier, n <= tier_ctx(0) ? 0 : 1);
    if (want == g_tier || (want < g_tier && g_pos > 0 && !shrink)) return;
    const size_t from = tier_ctx(g_tier), to = tier_ctx(want);
    if (g_pos > 0) {
        const std::function<void(int)> move = [&](int i) {
            __fp16* p = (i % 2 ? g_v : g_k)[i / 2].p;
            for (int j = 0; j < NKV; ++j) {
                const size_t h = to > from ? NKV - 1 - j : j;  // in the order that never overwrites what is still to be moved
                memmove(p + h * to * HD, p + h * from * HD, (size_t)g_pos * HD * 2);
                flush(p + h * to * HD, (size_t)g_pos * HD);
            }
        };
        g_pool.run(N_LAYERS_MAX * 2, move);
    }
    g_tier = want;
}

// n <= g_rows tokens through the groups, with logits for each of them.
static bool forward_groups(const int* ids, int n) {
    if (g_pos + n > g_ctx) return false;
    fit_window(g_pos + n);
    static int opened[TIERS] = {};  // positions the mask lets through
    int& open = opened[g_tier];
    Shm& mask = g_mask[g_tier];
    const size_t T = tier_ctx(g_tier) + g_rows;
    for (int r = 0; r < GQA_REP * g_rows && open != g_pos; ++r) {
        const int a = std::min(open, g_pos), b = std::max(open, g_pos);
        std::fill_n(&mask.p[r * T + a], b - a, (__fp16)(g_pos > open ? 0.f : -20000.f));
        flush(&mask.p[r * T + a], b - a);
    }
    open = g_pos;
    for (int b = 0; b < g_rows; ++b) {  // rows beyond n are padding
        const size_t p = std::min(g_pos + b, g_ctx - 1);
        for (int i = 0; i < HD / 2; ++i) { g_rc.p[b * HD / 2 + i] = g_cos[p * (HD / 2) + i]; g_rs.p[b * HD / 2 + i] = g_sin[p * (HD / 2) + i]; }
        embed(b < n ? ids[b] : 0, g_x[0].p + (size_t)b * HIDDEN);
    }
    flush(g_rc.p, (size_t)g_rows * HD / 2);
    flush(g_rs.p, (size_t)g_rows * HD / 2);
    for (int k = 0; k < N_GROUPS; ++k) {
        if (!net_run(g_grp[g_tier][k])) return false;
        if (k % 2 || k == N_GROUPS - 1) tap(k / 2, g_x[(k + 1) % 2].p, g_pos, n);  // after layers 11, 23 and 28
        flush(g_kv.p, (size_t)GROUP_LAYERS * 2 * KVDIM * g_rows);
        for (int i = 0; i < GROUP_LAYERS * 2; ++i)
            for (int h = 0; h < NKV; ++h) {
                __fp16* d = kv_at(i % 2 ? g_v : g_k, k * GROUP_LAYERS + i / 2, h, g_pos);
                memcpy(d, &g_kv.p[((size_t)i * KVDIM + h * HD) * g_rows], (size_t)n * HD * 2);
                flush(d, (size_t)n * HD);
            }
    }
    g_hist.insert(g_hist.end(), ids, ids + n);
    g_pos += n;
    return tail(0);
}

// Runs n <= PREFILL tokens through the prompt nets; rows beyond n are padding. tail(row) then gives logits.
static bool forward_rows(const int* ids, int n) {
    if (g_pos + n > g_ctx) return false;
    fit_window(g_pos + n);
    for (int b = 0; b < PREFILL; ++b) embed(b < n ? ids[b] : 0, g_x[0].p + (size_t)b * HIDDEN);
    for (int l = 0; l < N_LAYERS_MAX; ++l) {
        if (!net_run(g_pre[l])) return false;
        if (l == 12 || l == 24 || l == 29) tap(l == 12 ? 0 : l == 24 ? 1 : 2, g_x[l % 2].p, g_pos, n);  // net l ends layer l-1
        flush(g_qkv.p, (size_t)n * QKVN);
        attention(l, g_qkv.p, n, g_pos, g_a.p);
        flush(g_a.p, (size_t)n * HIDDEN);
    }
    g_hist.insert(g_hist.end(), ids, ids + n);
    g_pos += n;
    return true;
}

// One token, with logits.
static bool forward(int id) {
    if (!(g_force_rows ? forward_rows(&id, 1) && tail(0) : forward_groups(&id, 1))) return false;
    use_row(0);
    return true;
}

static std::atomic<bool> g_stop{false}, g_quit{false};

// Brings the KV cache to `tokens` (all of them, logits for the last one). Reuses the common prefix.
static bool feed(const std::vector<int>& tokens, bool wantLogits, int* reused) {
    size_t keep = 0, limit = wantLogits ? tokens.size() - 1 : tokens.size();
    while (keep < limit && keep < g_hist.size() && g_hist[keep] == tokens[keep]) ++keep;
    g_hist.resize(keep);
    g_pos = (int)keep;
    *reused = (int)keep;
    size_t off = keep;
    if (g_draft) g_draft->truncate((int)keep - 1);  // entry i also holds token i+1
    fit_window((int)tokens.size() + 256, true);
    while (off < limit) {
        if (wantLogits && !g_force_rows && (int)(limit - off) < g_rows) break;  // the rest fits into the pass that gives the logits
        if (g_stop.load()) return true;
        int n = (int)std::min<size_t>(PREFILL, limit - off);
        if (!forward_rows(tokens.data() + off, n)) return false;
        off += n;
    }
    if (!wantLogits || g_stop.load()) return true;
    if (off == limit) return forward(tokens[limit]);
    if (!forward_groups(tokens.data() + off, (int)(limit - off) + 1)) return false;
    use_row((int)(limit - off));
    return true;
}

// ---------------------------------------------------------------------------
// Sampling: int4 head proposes, bf16 embedding decides
// ---------------------------------------------------------------------------
static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static float rng_f() {
    g_rng ^= g_rng >> 12; g_rng ^= g_rng << 25; g_rng ^= g_rng >> 27;
    return (float)(((g_rng * 2685821657736338717ULL) >> 40)) * (1.0f / 16777216.0f);
}
struct SampleParams { float temp = 0.6f, top_p = 0.9f, rep = 1.05f; int top_k = 40; std::vector<int> stop; };
struct Cand { float p; int id; };

static float exact_logit(int id) {
    const uint16_t* r = (const uint16_t*)(g_embed + (size_t)id * HIDDEN * 2);
    const __fp16* h = g_hidden.p + (size_t)g_row * HIDDEN;
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0;
    for (int j = 0; j < HIDDEN; j += 8) {
        uint16x8_t e = vld1q_u16(r + j);
        float16x8_t x = vld1q_f16(h + j);
        s0 = vfmaq_f32(s0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(e), 16)), vcvt_f32_f16(vget_low_f16(x)));
        s1 = vfmaq_f32(s1, vreinterpretq_f32_u32(vshll_high_n_u16(e, 16)), vcvt_high_f32_f16(x));
    }
    return vaddvq_f32(vaddq_f32(s0, s1));
}

// The K best tokens by exact logit, sorted.
static void top_cands(int K, std::vector<Cand>& out) {
    const __fp16* lg = g_logits.p + (size_t)g_row * VOCAB;
    // threshold from block maxima: cheap upper part of the distribution without touching all of it twice
    static std::vector<float> bm;
    bm.clear();
    for (int i = 0; i < VOCAB; i += 64) {
        float16x8_t m = vld1q_f16(lg + i);
        for (int j = 8; j < 64; j += 8) m = vmaxq_f16(m, vld1q_f16(lg + i + j));
        bm.push_back((float)vmaxvq_f16(m));
    }
    std::vector<float> t(bm);
    std::nth_element(t.begin(), t.begin() + (K - 1), t.end(), std::greater<float>());
    const float th = t[K - 1];  // at least K tokens are >= th
    out.clear();
    for (size_t b = 0; b < bm.size(); ++b) {
        if (bm[b] < th) continue;
        for (int i = (int)b * 64; i < (int)b * 64 + 64; ++i) if ((float)lg[i] >= th) out.push_back({(float)lg[i], i});
    }
    auto gt = [](const Cand& a, const Cand& b) { return a.p > b.p; };
    if ((int)out.size() > K) { std::nth_element(out.begin(), out.begin() + K, out.end(), gt); out.resize(K); }
    for (Cand& c : out) c.p = exact_logit(c.id);
    std::sort(out.begin(), out.end(), gt);
}

// The next token after g_hist[0..end).
static int sample_token(const SampleParams& sp, int genStart, size_t end) {
    static std::vector<Cand> c;
    top_cands(96, c);
    if (sp.rep > 1.001f) {  // only text the model wrote itself: penalising the prompt breaks tool syntax
        size_t from = std::max<size_t>((size_t)genStart, end > 128 ? end - 128 : 0);
        for (Cand& x : c)
            for (size_t i = from; i < end; ++i) if (g_hist[i] == x.id) { x.p = x.p > 0 ? x.p / sp.rep : x.p * sp.rep; break; }
        std::sort(c.begin(), c.end(), [](const Cand& a, const Cand& b) { return a.p > b.p; });
    }
    if (sp.temp <= 0.001f) return c[0].id;
    if (sp.top_k > 0 && (int)c.size() > sp.top_k) c.resize(sp.top_k);
    float mx = c[0].p, sum = 0, acc = 0;
    for (Cand& x : c) { x.p = expf((x.p - mx) / sp.temp); sum += x.p; }
    size_t cut = 0;
    while (cut < c.size()) { acc += c[cut++].p; if (acc >= sp.top_p * sum) break; }
    float r = rng_f() * acc, run = 0;
    for (size_t i = 0; i < cut; ++i) { run += c[i].p; if (r <= run) return c[i].id; }
    return c[cut - 1].id;
}

// ---------------------------------------------------------------------------
// JSON helpers
// ---------------------------------------------------------------------------
static const char* jfind(const std::string& s, const char* key) {
    std::string pat = std::string("\"") + key + "\"";
    size_t p = s.find(pat);
    if (p == std::string::npos) return nullptr;
    p += pat.size();
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) ++p;
    if (p >= s.size() || s[p] != ':') return nullptr;
    ++p;
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) ++p;
    return s.c_str() + p;
}
static double jnum(const std::string& s, const char* key, double def) {
    const char* p = jfind(s, key);
    if (!p) return def;
    return strtod(p, nullptr);
}
static void jint_array(const std::string& s, const char* key, std::vector<int>& out) {
    out.clear();
    const char* p = jfind(s, key);
    if (!p || *p != '[') return;
    ++p;
    while (*p && *p != ']') {
        while (*p == ' ' || *p == ',' || *p == '\n' || *p == '\t') ++p;
        if (*p == ']') break;
        char* e = nullptr;
        long v = strtol(p, &e, 10);
        if (e == p) break;
        out.push_back((int)v);
        p = e;
    }
}

// ---------------------------------------------------------------------------
// Loading and self test
// ---------------------------------------------------------------------------
// Mean NLL of ids[1..] with every token after `split` decoded one by one, the rest read as a prompt.
static double score(const std::vector<int>& ids, int split, int* agree, const std::vector<int>* ref) {
    g_hist.clear();
    g_pos = 0;
    double nll = 0;
    int cnt = 0;
    std::vector<int> pre(ids.begin(), ids.begin() + split);
    int re;
    g_stop = false;
    if (!feed(pre, false, &re)) return 1e9;
    std::vector<Cand> c;
    for (size_t at = split, n; at + 1 < ids.size(); at += n) {
        n = g_force_rows ? 1 : std::min<size_t>(g_rows, ids.size() - 1 - at);
        if (!(g_force_rows ? forward(ids[at]) : forward_groups(&ids[at], (int)n))) return 1e9;
        for (size_t i = at; i < at + n; ++i) {
            use_row((int)(i - at));
            top_cands(96, c);
            const __fp16* lg = g_logits.p + (size_t)g_row * VOCAB;
            float mx = c[0].p, tgt = exact_logit(ids[i + 1]);
            double z = 0;
            for (int v = 0; v < VOCAB; ++v) z += exp((double)lg[v] - mx);
            nll += log(z) - (tgt - mx);
            if (agree && ref) *agree += c[0].id == (*ref)[i];
            cnt++;
        }
    }
    return nll / cnt;
}

// "The quick brown fox ..." style check: garbage nets give > 8, a healthy model ~1.
static bool self_test(double* out) {
    static const std::vector<int> ids = {128000, 1502, 25, 3639, 374, 279, 6864, 315, 9822, 30, 128009, 72803, 25, 578, 6864, 315, 9822, 374, 12366, 13, 1102, 374, 279, 7928, 3363, 304, 279, 3224, 13, 128009};
    *out = score(ids, (int)ids.size() - 9, nullptr, nullptr);
    g_hist.clear();
    g_pos = 0;
    return std::isfinite(*out) && *out < 5.0;
}

static bool open_device() {
    if (!api_load(g_api)) { ev("{\"ev\":\"error\",\"msg\":\"The MediaTek Neuron runtime was not found on this phone\"}"); return false; }
    uint32_t nd = 0;
    g_api.getDeviceCount(&nd);
    for (uint32_t i = 0; i < nd && !g_dev; ++i) {
        void* d = nullptr;
        const char* nm = nullptr;
        if (g_api.getDevice(i, &d) == 0 && g_api.deviceGetName(d, &nm) == 0 && nm && strstr(nm, "mdla")) g_dev = d;
    }
    if (!g_dev) { ev("{\"ev\":\"error\",\"msg\":\"NPU device mtk-mdla not found\"}"); return false; }
    if (!st_load(g_model_path)) return false;
    if (!load_norms()) { ev("{\"ev\":\"error\",\"msg\":\"model file is damaged (missing tensors)\"}"); return false; }
    return true;
}

static long mem_available_mb() {
    FILE* f = fopen("/proc/meminfo", "r");
    char b[128];
    long kb = 0;
    while (f && fgets(b, sizeof(b), f)) if (sscanf(b, "MemAvailable: %ld", &kb) == 1) break;
    if (f) fclose(f);
    return kb / 1024;
}

static bool load_nets(std::string& err) {
    const std::vector<Job> jobs = all_jobs();
    int miss = count_missing();
    if (miss > 0) {
        // a worker needs about 0.7 GB for layer nets and 2.2 GB for a group; more jobs than fit only swap
        auto fit = [](long each) { return (int)std::min<long>(g_jobs, std::max<long>(1, mem_available_mb() / each)); };
        run_workers(fit(900), false);
        run_workers(fit(2300), true);
        run_workers(1, true);                            // head, and what is left after a worker died
    }
    int i = 0;
    for (const Job& j : jobs) {
        ++i;
        Net& n = j.M == 1 ? g_tail : j.M >= GROUP ? g_grp[j.M - GROUP][j.idx] : g_pre[j.idx];
        if (!n.ok() && !net_build(n, j.M, j.idx, err)) return false;
        if (!bind_net(n, j.M, j.idx)) { err = "bind " + net_label(j.M, j.idx); return false; }
        mark(j);
        ev("{\"ev\":\"load\",\"phase\":\"restore\",\"done\":%d,\"total\":%zu}", i, jobs.size());
    }
    return true;
}

static bool engine_load() {
    double t0 = now_ms();
    if (!open_device()) return false;
    if (!g_cache_dir.empty()) mkdirs(g_cache_dir);
    if (!make_buffers()) { ev("{\"ev\":\"error\",\"msg\":\"Not enough free memory. Close other large apps and try again.\"}"); return false; }
    init_rope();
    g_pool.start(g_threads - 1);
    if (g_rows > 1) {
        g_draft = std::make_unique<Draft>(g_threads);
        if (g_draft->load(g_draft_path)) g_feat.assign((size_t)g_ctx * 3 * HIDDEN, 0);
        else { g_draft.reset(); ev("{\"ev\":\"warn\",\"msg\":\"draft model not loaded\"}"); }
    }
    bool fresh = count_missing() > 0;
    std::string err;
    if (!load_nets(err)) { ev("{\"ev\":\"error\",\"msg\":\"NPU compile failed: %s\"}", err.c_str()); return false; }
    double t1 = now_ms(), nll = 0;
    bool good = true;
    if (fresh) {  // new compile: check that path once as well
        g_force_rows = true;
        good = self_test(&nll);
        g_force_rows = false;
    }
    if (good && fresh) {
        g_min_tier = 1;
        good = self_test(&nll);
        g_min_tier = 0;
    }
    if (!good || !self_test(&nll)) {
        wipe_cache();  // a bad compile must not survive in the cache
        ev("{\"ev\":\"error\",\"msg\":\"NPU self test failed (%.2f). Press retry to recompile the model.\"}", nll);
        return false;
    }
    ev("{\"ev\":\"loaded\",\"ms\":%.0f,\"fresh\":%s,\"selftest\":%.3f,\"selftest_ms\":%.0f,\"ctx\":%d,\"rss\":%ld}",
       now_ms() - t0, fresh ? "true" : "false", nll, now_ms() - t1, g_ctx, read_rss_kb());
    return true;
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------
static const int DRAFT = 7;
// Guesses what follows g_hist + id: if the last 3+ tokens appeared before, the tokens that came next then.
static int lookup(int id, int most, std::vector<int>& out) {
    out.clear();
    const int n = (int)g_hist.size();
    int best = 2, at = -1;
    for (int e = n - 1; e >= 3; --e) {  // newest first; e = where id might stand
        if (g_hist[e] != id) continue;
        int m = 1;
        while (m < 12 && m < e && g_hist[e - m] == g_hist[n - m]) ++m;
        if (m > best) { best = m; at = e; }
    }
    if (at > 0) for (int i = at + 1; i < n && (int)out.size() < most; ++i) out.push_back(g_hist[i]);
    return best;
}

static double g_t_draft = 0;
// The draft model's guesses for what follows g_hist + id.
static void guess(int id, int most, std::vector<int>& out) {
    const double t = now_ms();
    static std::vector<float> f(3 * HIDDEN), e(HIDDEN);
    const int n = (int)g_hist.size(), CATCH_UP = 128;  // after a long prompt the newest part is enough
    auto emb = [&](int tok) {
        const uint16_t* r = (const uint16_t*)(g_embed + (size_t)tok * HIDDEN * 2);
        for (int j = 0; j < HIDDEN; j += 4) vst1q_f32(&e[j], vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(r + j), 16)));
        return e.data();
    };
    if (n - g_draft->size() > CATCH_UP) g_draft->restart(n - CATCH_UP);
    for (int i = g_draft->size(); i < n; ++i) {
        for (int k = 0; k < 3; ++k) {
            const __fp16* x = &g_feat[((size_t)i * 3 + k) * HIDDEN];
            double s = 0;
            for (int j = 0; j < HIDDEN; ++j) s += (double)x[j] * x[j];
            const float q = (float)(1 / std::sqrt(s / HIDDEN + 1e-9));
            for (int j = 0; j < HIDDEN; ++j) f[(size_t)k * HIDDEN + j] = x[j] * q;
        }
        g_draft->add(f.data(), emb(i + 1 < n ? g_hist[i + 1] : id));
    }
    out.resize(most);
    out.resize(g_draft->draft(most, -3.5f, emb, out.data(), nullptr));  // below 3 % a guess is not worth its time
    g_t_draft += now_ms() - t;
}

static void run_gen(const std::string& line, bool prefillOnly) {
    std::vector<int> tokens;
    jint_array(line, "tokens", tokens);
    int maxNew = prefillOnly ? 0 : (int)jnum(line, "max_new", 512);
    SampleParams sp;
    sp.temp = (float)jnum(line, "temp", sp.temp);
    sp.top_p = (float)jnum(line, "top_p", sp.top_p);
    sp.top_k = (int)jnum(line, "top_k", sp.top_k);
    sp.rep = (float)jnum(line, "rep", sp.rep);
    jint_array(line, "stop", sp.stop);
    g_rng = (uint64_t)jnum(line, "seed", 1) * 2654435761ULL + 88172645463325252ULL;
    if (tokens.empty() || (int)tokens.size() >= g_ctx) { ev("{\"ev\":\"error\",\"msg\":\"prompt does not fit the context (%zu of %d)\"}", tokens.size(), g_ctx); return; }
    double t0 = now_ms();
    int reused = 0;
    if (!feed(tokens, !prefillOnly, &reused)) { ev("{\"ev\":\"error\",\"msg\":\"NPU compute failed while reading the prompt\"}"); g_quit = true; return; }
    double tPre = now_ms() - t0;
    ev("{\"ev\":\"prefill\",\"ms\":%.1f,\"tokens\":%zu,\"reused\":%d}", tPre, tokens.size() - reused, reused);
    if (prefillOnly) return;
    const int genStart = (int)tokens.size();
    const char* reason = nullptr;
    int gen = 0, passes = 0, drafted = 0, hits = 0;
    double tg = now_ms(), tl = tg;
    g_t_npu = g_t_attn = g_t_draft = 0;
    // Reports a token; false ends the answer.
    auto emit = [&](int id) {
        double t = now_ms();
        ++gen;
        ev("{\"ev\":\"tok\",\"id\":%d,\"dt\":%.2f}", id, t - tl);
        tl = t;
        if (std::find(sp.stop.begin(), sp.stop.end(), id) != sp.stop.end()) reason = "eos";
        else if (g_stop.load()) reason = "stop";
        else if (gen >= maxNew) reason = "max";
        else if (genStart + gen >= g_ctx) reason = "ctx";
        return !reason;
    };
    int id = g_stop.load() ? -1 : sample_token(sp, genStart, g_hist.size());
    if (id < 0) reason = "stop";
    std::vector<int> row, dr;
    float gain = 3.f;  // running mean of tokens won per draft
    while (!reason && emit(id)) {
        ++passes;
        const bool wide = g_rows > 1 && !g_force_rows;  // a pass has room for guesses anyway
        const int most = std::min(wide ? g_rows - 1 : DRAFT, g_ctx - g_pos - 2);
        const int match = lookup(id, most, dr);
        if (wide && g_draft && most > 0 && (match < 8 || (int)dr.size() < most)) guess(id, most, dr);
        if (!wide && (dr.size() < 2 || (gain < 1.2f && passes % 16))) {
            if (!forward(id)) { reason = "error"; break; }
            id = sample_token(sp, genStart, g_hist.size());
            continue;
        }
        // Check the draft in one pass. Every token is still sampled from the model's own logits.
        const size_t base = g_hist.size();
        row.assign(1, id);
        row.insert(row.end(), dr.begin(), dr.end());
        if (!(wide ? forward_groups(row.data(), (int)row.size()) : forward_rows(row.data(), (int)row.size()))) { reason = "error"; break; }
        size_t k = 0;
        for (;; ++k) {
            if (!wide && !tail((int)k)) { reason = "error"; break; }
            use_row(wide ? (int)k : 0);
            id = sample_token(sp, genStart, base + 1 + k);
            if (k == dr.size() || id != dr[k] || !emit(id)) break;
        }
        if (reason && reason[0] != 'e') ++k;  // that token is already in the cache
        g_pos = (int)std::min(base + 1 + k, base + row.size());
        g_hist.resize(g_pos);
        drafted += (int)dr.size();
        hits += (int)k;
        gain = 0.8f * gain + 0.2f * k;
    }
    if (reason[0] == 'e' && reason[1] == 'r') { ev("{\"ev\":\"error\",\"msg\":\"NPU compute failed\"}"); g_quit = true; return; }
    double ms = tl - tg;  // gen-1 forward passes happened between the first and the last token
    int fw = std::max(1, gen - 1);
    ev("{\"ev\":\"done\",\"reason\":\"%s\",\"tokens\":%d,\"decode_ms\":%.1f,\"prefill_ms\":%.1f,\"prompt\":%zu,\"reused\":%d,\"pos\":%d,\"npu\":%.2f,\"attn\":%.2f,\"passes\":%d,\"drafted\":%d,\"hits\":%d,\"draft\":%.2f}",
       reason, gen, ms, tPre, tokens.size(), reused, g_pos, g_t_npu / fw, g_t_attn / fw, passes, drafted, hits, g_t_draft / fw);
}

static std::mutex g_mu;
static std::condition_variable g_cv;
static std::queue<std::string> g_q;
static void stdin_reader() {
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.find("\"cmd\":\"stop\"") != std::string::npos) { g_stop = true; continue; }
        if (line.find("\"cmd\":\"quit\"") != std::string::npos) break;
        std::lock_guard<std::mutex> lk(g_mu);
        if (line.find("\"cmd\":\"gen\"") != std::string::npos) g_stop = false;
        g_q.push(line);
        g_cv.notify_one();
    }
    g_stop = true;  // EOF or quit: the app is gone
    _exit(0);
}

// Both decoders in turn, token by token, so that heat and other load hit them equally. Medians are what counts.
static void run_bench(int n) {
    std::vector<int> ids(1537, 1917);
    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    for (int len : {64, 512, 900, 1500}) {
        g_hist.clear();
        g_pos = 0;
        int re;
        double t0 = now_ms();
        feed(std::vector<int>(ids.begin(), ids.begin() + len), false, &re);
        const double pre = now_ms() - t0;
        std::vector<double> t[2], part[2];
        double attn = 0;
        for (int i = -1; i < n; ++i)
            for (int k = 0; k < 2; ++k) {
                std::vector<float> tr;
                g_trace = &tr;
                g_force_rows = k;
                g_t_attn = 0;
                t0 = now_ms();
                if (!forward(ids[0])) { ev("{\"ev\":\"error\",\"msg\":\"bench\"}"); return; }
                if (i < 0) continue;  // loads the nets
                t[k].push_back(now_ms() - t0);
                part[k].push_back(tr[1]);
                attn += g_t_attn / n;
            }
        g_trace = nullptr;
        ev("{\"ev\":\"bench\",\"ctx\":%d,\"prefill_tok_s\":%.0f,\"groups_med\":%.1f,\"groups_min\":%.1f,\"group\":%.2f,\"rows_med\":%.1f,\"rows_min\":%.1f,\"layer\":%.2f,\"attn\":%.1f}",
           len, len * 1000.0 / pre, med(t[0]), *std::min_element(t[0].begin(), t[0].end()), med(part[0]), med(t[1]), *std::min_element(t[1].begin(), t[1].end()), med(part[1]), attn);
    }
}

static std::vector<int> read_ids(const char* path, const char* key) {
    FILE* f = fopen(path, "rb");
    std::string s;
    std::vector<int> v;
    if (!f) return v;
    char b[65536];
    size_t n;
    while ((n = fread(b, 1, sizeof(b), f)) > 0) s.append(b, n);
    fclose(f);
    jint_array(s, key, v);
    return v;
}

int main(int argc, char** argv) {
    install_crash_handlers();
    const char *scoreFile = nullptr, *worker = nullptr;
    int split = 2, bench = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        const char* v = argv[i + 1];
        if (a == "--model") g_model_path = v;
        else if (a == "--cache") g_cache_dir = v;
        else if (a == "--ctx") g_ctx = std::min(4096, std::max(256, atoi(v)));
        else if (a == "--threads") g_threads = std::min(8, std::max(1, atoi(v)));
        else if (a == "--rows") g_force_rows = atoi(v);
        else if (a == "--draft") { g_draft_path = v; g_rows = 8; }
        else if (a == "--nrows") g_rows = std::min(16, std::max(1, atoi(v)));
        else if (a == "--jobs") g_jobs = std::min(8, std::max(1, atoi(v)));
        else if (a == "--worker") worker = v;
        else if (a == "--score") scoreFile = v;  // {"ids":[..],"argmax":[..]} from tools/reference.py
        else if (a == "--bench") bench = atoi(v);
        else if (a == "--split") split = atoi(v);
    }
    if (worker) {
        int rc = open_device() ? compile_worker(worker) : 3;
        fflush(stdout);
        _exit(rc);  // the vendor library crashes in its static destructors
    }
    if (!engine_load()) { fflush(stdout); _exit(3); }
    if (scoreFile) {
        std::vector<int> ids = read_ids(scoreFile, "ids"), am = read_ids(scoreFile, "argmax");
        int agree = 0;
        double t = now_ms();
        g_t_npu = g_t_attn = 0;
        double nll = score(ids, split, &agree, &am);
        int n = (int)ids.size() - 1 - split;
        ev("{\"ev\":\"score\",\"nll\":%.4f,\"agree\":%d,\"n\":%d,\"ms_tok\":%.2f,\"npu\":%.2f,\"attn\":%.2f}", nll, agree, n,
           (now_ms() - t) / n, g_t_npu / n, g_t_attn / n);
        fflush(stdout);
        _exit(0);
    }
    if (bench) { run_bench(bench); fflush(stdout); _exit(0); }
    std::thread(stdin_reader).detach();
    while (!g_quit) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(g_mu);
            g_cv.wait(lk, [] { return !g_q.empty(); });
            line = g_q.front();
            g_q.pop();
        }
        if (line.find("\"cmd\":\"gen\"") != std::string::npos) run_gen(line, false);
        else if (line.find("\"cmd\":\"prefill\"") != std::string::npos) run_gen(line, true);
    }
    fflush(stdout);
    _exit(1);
}
