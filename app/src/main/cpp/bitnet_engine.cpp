// bitnet_engine.cpp — native NPU inference engine for Microsoft BitNet b1.58 2B4T
// on MediaTek Dimensity 9500 (MT6993, NPU 990 / mtk-mdla) via the Neuron Adapter API
// (libneuronusdk_adapter.10.mtk.so, Neuron 10.1.4).
//
// Hybrid design: every linear projection runs on the NPU as FLOAT16 in x
// QUANT8_SYMM_PER_CHANNEL (int8 rows, per-output-channel fp32 scale) -> FLOAT16
// (validated to 5e-7 abs err, ~0.4-1.0 ms per projection at M=16). RMSNorm, RoPE,
// attention, ReLU^2 and sampling run on the CPU.
//
// Runs as an isolated child process (static libc++); line protocol on stdin/stdout.
//   stdin:  {"cmd":"gen", ...} / {"cmd":"stop"} / {"cmd":"reset"} / {"cmd":"quit"}
//   stdout: {"ev":"load"|"loaded"|"prefill"|"tok"|"done"|"error"|"verify", ...}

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
#include <android/log.h>
#include <arm_neon.h>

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
static const int FFNN = 2 * INTER;      // 13824
static const int VOCAB = 128256;
static const float RMS_EPS = 1e-5f;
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
static long read_hwm_kb() {
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long hwm = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmHWM:", 6) == 0) hwm = atol(line + 6);
    }
    fclose(f);
    return hwm;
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
static std::string json_escape(const std::string& in) {
    std::string o;
    o.reserve(in.size() + 8);
    for (unsigned char c : in) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) {
                    char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); o += b;
                } else o += (char)c;
        }
    }
    return o;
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
static inline float h2f(uint16_t u) {
    __fp16 h;
    memcpy(&h, &u, 2);
    return static_cast<float>(h);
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
// NPU network wrapper
// ---------------------------------------------------------------------------
struct NpuNet {
    void* model = nullptr;
    void* comp = nullptr;
    void* exec = nullptr;
    int M = 0, K = 0, N = 0;
    std::vector<uint16_t> in;   // [M*K]
    std::vector<uint16_t> out;  // [M*N]
    std::string label;
    bool valid() const { return exec != nullptr; }
};

static int g_cache_restored = 0, g_cache_compiled = 0, g_cache_store_ok = 0, g_cache_store_fail = 0, g_cache_restore_fail = 0;
static int g_cache_cc_rc = -99;
static char g_cache_last_err[256] = "";
static std::string g_model_path, g_cache_dir;
static bool g_cache_enabled = true;
// Neuron compile/exec tuning knobs (--opthint, --pref, --boost). Defaults push
// the compiler to use every APU core (LOW_LATENCY | DEEP_FUSION) and run the
// execution at turbo frequency.
static int g_opt_hint = 3;   // 0=off, 1=LOW_LATENCY, 2=DEEP_FUSION, 3=both
static int g_pref = 3;       // 3=TURBO_BOOST, 1=FAST_SINGLE_ANSWER
static int g_priority = 110; // HIGH
static int g_boost = 100;    // 0..100
static int g_opt_rc = -99, g_pref_rc = -99, g_prio_rc = -99, g_boost_rc = -99;
// Weight format: 0=int8 per-channel (QUANT8_SYMM_PER_CHANNEL), 1=w4 (QUANT4_SYMM
// per-tensor, weights still passed as unpacked int8 bytes), 2=probe raw type id.
static int g_wformat = 2;      // default: 2-bit symmetric per-tensor (QUANT2_SYMM, 9016)
static int g_probe_type = 9016;
static int g_w4_mix = -1; // >=0: layers [0, g_w4_mix) use w4, rest stay int8
static int g_layer_from = 0, g_layer_to = -1; // load loop range (for chunked precompile)
static bool g_nolm = false;
static std::string g_optstr; // --optstr: NeuronCompilation_setOptimizationString
static int g_optstr_rc = -99;

static bool file_exists(const std::string& p) {
    struct stat st;
    return stat(p.c_str(), &st) == 0 && st.st_size > 0;
}
static bool read_file(const std::string& p, std::vector<uint8_t>& buf) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return false; }
    buf.resize((size_t)sz);
    size_t rd = fread(buf.data(), 1, (size_t)sz, f);
    fclose(f);
    return rd == (size_t)sz;
}
static bool write_file_atomic(const std::string& p, const void* data, size_t len) {
    std::string tmp = p + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) return false;
    size_t wr = fwrite(data, 1, len, f);
    fclose(f);
    if (wr != len) { unlink(tmp.c_str()); return false; }
    if (rename(tmp.c_str(), p.c_str()) != 0) { unlink(tmp.c_str()); return false; }
    return true;
}

// Build/restore one FC net: fp16 [M,K] x int8 per-channel [N,K] -> fp16 [M,N]
// (w is row-major [N][K], scales[N], no bias). Keeps model+comp+exec alive.
static bool net_prepare(NpuNet& net, int M, int K, int N, const int8_t* w, const float* scales,
                        const std::string& cacheFile, bool allowCache, const char* label,
                        int wtype = 0, float wscale = 1.0f) {
    net.M = M; net.K = K; net.N = N; net.label = label;
    net.in.assign((size_t)M * K, 0);
    net.out.assign((size_t)M * N, 0);

    // 1. try restore from compiled network file
    if (allowCache && !cacheFile.empty() && file_exists(cacheFile)) {
        std::vector<uint8_t> buf;
        if (read_file(cacheFile, buf)) {
            void* model = nullptr; void* comp = nullptr;
            int rc = g_api.modelRestore(&model, &comp, buf.data(), buf.size());
            if (rc == 0 && comp) {
                void* exec = nullptr;
                int re = g_api.execCreate(comp, &exec);
                if (re == 0 && exec) {
                    if (g_boost && g_api.execSetBoostHint) g_boost_rc = g_api.execSetBoostHint(exec, (uint8_t)g_boost);
                    net.model = model; net.comp = comp; net.exec = exec;
                    g_cache_restored++;
                    buf.clear(); buf.shrink_to_fit();
                    return true;
                }
                g_cache_restore_fail++;
                snprintf(g_cache_last_err, sizeof(g_cache_last_err), "execCreate rc=%d sz=%zu", re, buf.size());
                if (comp) g_api.compFree(comp);
                if (model) g_api.modelFree(model);
            } else {
                g_cache_restore_fail++;
                snprintf(g_cache_last_err, sizeof(g_cache_last_err), "restore rc=%d comp=%p sz=%zu", rc, comp, buf.size());
                if (comp) g_api.compFree(comp);
                if (model) g_api.modelFree(model);
            }
        }
        // corrupt/stale cache: remove and fall through to compile
        unlink(cacheFile.c_str());
    }

    // 2. compile
    void* model = nullptr;
    int rc = g_api.modelCreate(&model);
    if (rc != 0 || !model) return false;
    uint32_t dIn[2] = {(uint32_t)M, (uint32_t)K}, dW[2] = {(uint32_t)N, (uint32_t)K};
    uint32_t dB[1] = {(uint32_t)N}, dOut[2] = {(uint32_t)M, (uint32_t)N};
    int wtypeId = wtype == 0 ? N_TENSOR_QUANT8_SYMM_PER_CHANNEL
                 : (wtype == 1 ? N_TENSOR_QUANT4_SYMM : g_probe_type);
    OperandType tIn{N_TENSOR_FLOAT16, 2, dIn, 0.f, 0};
    // QUANT4_SYMM per-tensor: scale goes in OperandType, zeroPoint 0; values are
    // passed unpacked as int8 (1 byte/element) exactly like LiteRT's MediaTek map.
    OperandType tW{wtypeId, 2, dW, wtype == 0 ? 0.f : wscale, 0};
    OperandType tB{N_TENSOR_FLOAT16, 1, dB, 0.f, 0};
    OperandType tAct{N_INT32, 0, nullptr, 0.f, 0};
    OperandType tOut{N_TENSOR_FLOAT16, 2, dOut, 0.f, 0};
    rc |= g_api.modelAddOperand(model, &tIn);
    int rcW = g_api.modelAddOperand(model, &tW);
    if (rcW != 0) ev("{\"ev\":\"error\",\"msg\":\"weight operand rejected %s type=%d rc=%d\"}", label, wtypeId, rcW);
    rc |= rcW;
    rc |= g_api.modelAddOperand(model, &tB);
    rc |= g_api.modelAddOperand(model, &tAct);
    rc |= g_api.modelAddOperand(model, &tOut);
    int rcV = g_api.modelSetOperandValue(model, 1, w, (size_t)N * K);
    if (rcV != 0) ev("{\"ev\":\"error\",\"msg\":\"weight value rejected %s type=%d bytes=%zu rc=%d\"}", label, wtypeId, (size_t)N * K, rcV);
    rc |= rcV;
    {
        std::vector<uint16_t> zeroBias(N, 0);
        rc |= g_api.modelSetOperandValue(model, 2, zeroBias.data(), zeroBias.size() * 2);
    }
    int32_t relu = 0;
    rc |= g_api.modelSetOperandValue(model, 3, &relu, sizeof(relu));
    if (wtype == 0) {
        SymmPerChannelQuantParams pc{0, (uint32_t)N, scales};
        rc |= g_api.modelSetSymmPerChannel(model, 1, &pc);
    }
    uint32_t ins[4] = {0, 1, 2, 3}, outs[1] = {4};
    rc |= g_api.modelAddOperation(model, N_FULLY_CONNECTED, 4, ins, 1, outs);
    uint32_t mi[1] = {0}, mo[1] = {4};
    rc |= g_api.modelIdentifyIO(model, 1, mi, 1, mo);
    rc |= g_api.modelFinish(model);
    if (rc != 0) {
        ev("{\"ev\":\"error\",\"msg\":\"model build failed %s rc=%d\"}", label, rc);
        g_api.modelFree(model);
        return false;
    }
    void* comp = nullptr;
    const void* devs[1] = {g_dev};
    rc = g_api.compCreateForDevices(model, devs, 1, &comp);
    bool ccUsed = false;
    if (rc == 0 && g_api.compSetCaching && !g_cache_dir.empty() && g_cache_enabled) {
        // Neuron's own on-disk compile cache (keyed by 32-byte token). The compiler
        // reuses compiled subgraphs across launches; first launch fills the dir.
        uint64_t hsh = 1469598103934665603ULL;
        for (const char* p = label; *p; ++p) { hsh ^= (uint8_t)*p; hsh *= 1099511628211ULL; }
        // compile options are part of the cache key so stale variants never mix
        hsh ^= (uint64_t)(g_opt_hint * 131 + g_pref * 17 + g_priority); hsh *= 1099511628211ULL;
        const char* cver = wtype == 0 ? "v29" : (wtype == 1 ? "w4b" : "wta");
        for (const char* p = cver; *p; ++p) { hsh ^= (uint8_t)*p; hsh *= 1099511628211ULL; }
        if (wtype != 0) {
            // shape is part of the key for experimental formats (int8 keeps its v29 key)
            uint64_t shp[3] = {(uint64_t)M, (uint64_t)K, (uint64_t)N};
            for (int i = 0; i < 3; ++i) { hsh ^= shp[i]; hsh *= 1099511628211ULL; }
        }
        for (const char* p = g_optstr.c_str(); *p; ++p) { hsh ^= (uint8_t)*p; hsh *= 1099511628211ULL; }
        for (int salt = 0; salt < 4; ++salt) {
            hsh ^= (uint64_t)salt * 0x9E3779B97F4A7C15ULL;
            hsh *= 1099511628211ULL;
            uint8_t token[32];
            for (int i = 0; i < 32; ++i) { hsh ^= hsh >> 33; hsh *= 0xff51afd7ed558ccdULL; token[i] = (uint8_t)(hsh >> 56); }
            std::string ccdir = g_cache_dir + "/neuron";
            int src = g_api.compSetCaching(comp, ccdir.c_str(), token);
            g_cache_cc_rc = src;
            if (src == 0) { ccUsed = true; break; }
        }
    }
    if (rc == 0 && g_opt_hint) {
        if (g_api.compSetOptHint) g_opt_rc = g_api.compSetOptHint(comp, (uint32_t)g_opt_hint);
        else g_opt_rc = -98;
        if (g_opt_rc != 0 && g_opt_hint != 1 && g_api.compSetOptHint) {
            // some hints rejected for this net: retry with plain LOW_LATENCY
            g_opt_rc = g_api.compSetOptHint(comp, 1u);
        }
        if (g_opt_rc == 0) g_opt_rc = 1;
    }
    if (rc == 0 && g_pref) {
        if (g_api.compSetPreference) {
            g_pref_rc = g_api.compSetPreference(comp, g_pref);
            if (g_pref_rc != 0 && g_pref != 1) g_pref_rc = g_api.compSetPreference(comp, 1);
        } else g_pref_rc = -98;
    }
    if (rc == 0 && g_priority) {
        if (g_api.compSetPriority) g_prio_rc = g_api.compSetPriority(comp, g_priority);
        else g_prio_rc = -98;
    }
    if (rc == 0 && !g_optstr.empty()) {
        if (g_api.compSetOptString) g_optstr_rc = g_api.compSetOptString(comp, g_optstr.c_str());
        else g_optstr_rc = -98;
    }
    if (rc == 0) rc = g_api.compFinish(comp);
    if (rc != 0 && ccUsed) {
        // caching path failed: fall back to a plain compile
        ev("{\"ev\":\"error\",\"msg\":\"cached compile failed %s rc=%d, retrying uncached\"}", label, rc);
        if (comp) g_api.compFree(comp);
        comp = nullptr;
        rc = g_api.compCreateForDevices(model, devs, 1, &comp);
        if (rc == 0) rc = g_api.compFinish(comp);
    }
    if (rc != 0) {
        ev("{\"ev\":\"error\",\"msg\":\"NPU compile failed %s rc=%d (M=%d K=%d N=%d)\"}", label, rc, M, K, N);
        if (comp) g_api.compFree(comp);
        g_api.modelFree(model);
        return false;
    }
    void* exec = nullptr;
    rc = g_api.execCreate(comp, &exec);
    if (rc != 0 || !exec) {
        ev("{\"ev\":\"error\",\"msg\":\"exec create failed %s rc=%d\"}", label, rc);
        g_api.compFree(comp);
        g_api.modelFree(model);
        return false;
    }
    if (g_boost && g_api.execSetBoostHint) g_boost_rc = g_api.execSetBoostHint(exec, (uint8_t)g_boost);
    net.model = model; net.comp = comp; net.exec = exec;

    // 3. store compiled network for next launch
    if (allowCache && !cacheFile.empty()) {
        size_t nsz = 0;
        int grc = g_api.compGetNetworkSize(comp, &nsz);
        if (grc == 0 && nsz > 0) {
            std::vector<uint8_t> buf(nsz);
            int src = g_api.compStoreNetwork(comp, buf.data(), nsz);
            if (src == 0) {
                if (write_file_atomic(cacheFile, buf.data(), nsz)) {
                    g_cache_store_ok++;
                } else {
                    g_cache_store_fail++;
                    snprintf(g_cache_last_err, sizeof(g_cache_last_err), "write %s sz=%zu", cacheFile.c_str(), nsz);
                }
            } else {
                g_cache_store_fail++;
                snprintf(g_cache_last_err, sizeof(g_cache_last_err), "store rc=%d sz=%zu", src, nsz);
            }
        } else {
            g_cache_store_fail++;
            snprintf(g_cache_last_err, sizeof(g_cache_last_err), "getsize rc=%d sz=%zu", grc, nsz);
        }
    }
    return true;
}

static void net_release(NpuNet& n) {
    if (n.exec) g_api.execFree(n.exec);
    if (n.comp) g_api.compFree(n.comp);
    if (n.model) g_api.modelFree(n.model);
    n.exec = n.comp = n.model = nullptr;
}

static double g_p_io = 0, g_p_comp = 0, g_p_lm = 0, g_p_fwd = 0;
static double g_p_attn = 0, g_p_prep = 0, g_p_post = 0;
static double g_p_cat[4] = {0, 0, 0, 0};
static int g_p_calls = 0;
static inline bool net_run(NpuNet& n) {
    double a = now_ms();
    int rc = g_api.execSetInput(n.exec, 0, nullptr, n.in.data(), n.in.size() * 2);
    if (rc == 0) rc = g_api.execSetOutput(n.exec, 0, nullptr, n.out.data(), n.out.size() * 2);
    double b = now_ms();
    if (rc == 0) rc = g_api.execCompute(n.exec);
    double c = now_ms();
    g_p_io += b - a;
    g_p_comp += c - b;
    g_p_calls++;
    return rc == 0;
}

// ---------------------------------------------------------------------------
// Global engine state
// ---------------------------------------------------------------------------
struct LayerNorms {
    std::vector<float> in_norm, post_norm, attn_sub, ffn_sub;
};
static LayerNorms g_norms[N_LAYERS_MAX];
static std::vector<float> g_final_norm;

static std::vector<int8_t> g_embed_q;   // [VOCAB][HIDDEN]
static std::vector<float> g_embed_scale; // [VOCAB]

struct LayerIdx { int qkv = 0, o = 1, gateup = 2, down = 3; };
// Some output widths (confirmed: N=2560 on Neuron 10.1.4 / mtk-mdla, o_proj and
// down_proj) compile into nets that emit -inf/garbage at fixed output slots.
// Compiling those projections padded to N=3584 (zero rows) gives exact results.
// (Splitting into two 1280-row nets also worked but the extra compiled nets
// crashed NeuronCompilation_finish around the 130th net in one process.)
static int g_pad2560_to = 3584; // 0 disables padding
struct NpuFC {
    NpuNet net;
    int M = 0, K = 0, N = 0; // logical shape (net.N may be larger: padded rows)
    std::vector<float> rescale; // per-output-column s_t/S (empty unless per-tensor w4)
    bool valid() const { return net.valid(); }
};
static NpuFC g_nets[N_LAYERS_MAX][4];
static NpuNet g_lmhead;
static int g_layers = N_LAYERS_MAX;
static int g_batch = 16;
static int g_ctx = 2048;
static int g_loaded = 0;

static std::vector<float> g_kcache, g_vcache; // [layers][ctx][KVDIM] fp32, no per-token conversion
static int g_pos = 0;

// verify (CPU reference) weights
static bool g_verify = false;
struct CpuLayerW {
    std::vector<int8_t> w[4];
    std::vector<float> sc[4];
    int K[4], N[4];
};
static CpuLayerW g_cpuw[N_LAYERS_MAX];

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

static bool load_norms() {
    char nm[128];
    for (int l = 0; l < g_layers; ++l) {
        LayerNorms& ln = g_norms[l];
        ln.in_norm.resize(HIDDEN); ln.post_norm.resize(HIDDEN);
        ln.attn_sub.resize(HIDDEN); ln.ffn_sub.resize(INTER);
        snprintf(nm, sizeof(nm), "model.layers.%d.input_layernorm.weight", l);
        if (!st_read_bf16_vec(nm, ln.in_norm.data(), HIDDEN)) return false;
        snprintf(nm, sizeof(nm), "model.layers.%d.post_attention_layernorm.weight", l);
        if (!st_read_bf16_vec(nm, ln.post_norm.data(), HIDDEN)) return false;
        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.attn_sub_norm.weight", l);
        if (!st_read_bf16_vec(nm, ln.attn_sub.data(), HIDDEN)) return false;
        snprintf(nm, sizeof(nm), "model.layers.%d.mlp.ffn_sub_norm.weight", l);
        if (!st_read_bf16_vec(nm, ln.ffn_sub.data(), INTER)) return false;
    }
    g_final_norm.resize(HIDDEN);
    if (!st_read_bf16_vec("model.norm.weight", g_final_norm.data(), HIDDEN)) return false;
    return true;
}

static bool load_embedding() {
    const size_t bytes = (size_t)VOCAB * HIDDEN * 2;
    const uint8_t* p = st_ptr("model.embed_tokens.weight", bytes);
    if (!p) { ev("{\"ev\":\"error\",\"msg\":\"embed_tokens.weight missing\"}"); return false; }
    g_embed_q.resize((size_t)VOCAB * HIDDEN);
    g_embed_scale.resize(VOCAB);
    for (int n = 0; n < VOCAB; ++n) {
        const uint8_t* row = p + (size_t)n * HIDDEN * 2;
        float maxabs = 0.f;
        static std::vector<float> tmp(HIDDEN);
        for (int j = 0; j < HIDDEN; ++j) {
            float v = bf16_to_f32(row + j * 2);
            tmp[j] = v;
            float a = fabsf(v);
            if (a > maxabs) maxabs = a;
        }
        float sc = maxabs > 0.f ? maxabs / 127.0f : 1.0f;
        g_embed_scale[n] = sc;
        float inv = 1.0f / sc;
        int8_t* dst = g_embed_q.data() + (size_t)n * HIDDEN;
        for (int j = 0; j < HIDDEN; ++j) {
            int q = (int)lroundf(tmp[j] * inv);
            if (q > 127) q = 127; else if (q < -127) q = -127;
            dst[j] = (int8_t)q;
        }
    }
    return true;
}

// Build one layer net given packed ternary tensors; returns false on error.
static void cmpvec(const char* tag, const float* a, const float* b, int n) {
    double maxabs = 0, rmsA = 0, rmsB = 0, dot = 0;
    float maxA = 0, maxB = 0;
    int nanA = 0, nanB = 0, infA = 0, infB = 0;
    for (int i = 0; i < n; ++i) {
        float va = a[i], vb = b[i];
        if (!std::isfinite(va)) { if (std::isnan(va)) nanA++; else infA++; continue; }
        if (!std::isfinite(vb)) { if (std::isnan(vb)) nanB++; else infB++; continue; }
        double d = fabs((double)va - (double)vb);
        if (d > maxabs) maxabs = d;
        float aa = fabsf(va), ab = fabsf(vb);
        if (aa > maxA) maxA = aa;
        if (ab > maxB) maxB = ab;
        rmsA += (double)va * va;
        rmsB += (double)vb * vb;
        dot += (double)va * vb;
    }
    double cos = (rmsA > 0 && rmsB > 0) ? dot / sqrt(rmsA * rmsB) : 0;
    ev("{\"ev\":\"verify\",\"stage\":\"%s\",\"rms_ref\":%.5g,\"rms_npu\":%.5g,\"max_ref\":%.5g,\"max_npu\":%.5g,"
       "\"maxabs\":%.5g,\"cos\":%.6f,\"nan_ref\":%d,\"nan_npu\":%d,\"inf_ref\":%d,\"inf_npu\":%d}",
       tag, sqrt(rmsA / n), sqrt(rmsB / n), maxA, maxB, maxabs, cos, nanA, nanB, infA, infB);
}

static bool build_layer_net(int l, int which, int M, const char* netName, int K, int N,
                            const std::vector<std::string>& packedNames, const std::vector<int>& outOffsets,
                            const std::vector<int>& outNs, const std::vector<std::string>& scaleNames,
                            int* restoredCount, int* compiledCount) {
    std::vector<int8_t> w((size_t)N * K);
    std::vector<float> sc(N, 1.0f);
    std::vector<float> compScale(packedNames.size(), 1.0f);
    int idx = 0;
    for (size_t t = 0; t < packedNames.size(); ++t) {
        int tn = outNs[t];
        const uint8_t* packed = st_ptr(packedNames[t], (size_t)(tn / 4) * K);
        if (!packed) {
            ev("{\"ev\":\"error\",\"msg\":\"missing tensor %s\"}", packedNames[t].c_str());
            return false;
        }
        float s = 1.0f;
        if (t < scaleNames.size() && !scaleNames[t].empty()) s = st_bf16_scalar(scaleNames[t]);
        compScale[t] = s;
        unpack_ternary(packed, tn, K, w.data() + (size_t)outOffsets[t] * K);
        for (int n = 0; n < tn; ++n) sc[outOffsets[t] + n] = s;
        idx += tn;
    }
    if (g_verify && which >= 0 && l == 0) {
        CpuLayerW& cw = g_cpuw[l];
        cw.w[which] = w; cw.sc[which] = sc; cw.K[which] = K; cw.N[which] = N;
    }
    NpuFC& fc = g_nets[l][which];
    fc.M = M; fc.K = K; fc.N = N;
    int wtype = g_wformat;
    if (g_wformat == 1 && g_w4_mix >= 0 && l >= g_w4_mix) wtype = 0;
    float wscale = 1.0f;
    fc.rescale.clear();
    if (wtype != 0) {
        // Single per-tensor scale S = max component scale; the NPU computes
        // S * dot(act, w) and we rescale each output column by s_t/S on CPU.
        float S = 0.f;
        for (size_t t = 0; t < packedNames.size(); ++t) if (compScale[t] > S) S = compScale[t];
        if (!(S > 0.f)) S = 1.0f;
        wscale = S;
        fc.rescale.assign(N, 1.0f / S);
        for (size_t t = 0; t < packedNames.size(); ++t) {
            float r = compScale[t] / S;
            for (int n = 0; n < outNs[t]; ++n) fc.rescale[outOffsets[t] + n] = r;
        }
    }
    int Nmodel = N;
    if (g_pad2560_to > N && (which == 1 || which == 3) && N == HIDDEN) Nmodel = g_pad2560_to;
    const int8_t* wptr = w.data();
    const float* scptr = sc.data();
    std::vector<int8_t> wpad;
    std::vector<float> scpad;
    if (Nmodel != N) {
        wpad.assign((size_t)Nmodel * K, 0);
        memcpy(wpad.data(), w.data(), (size_t)N * K);
        scpad.assign((size_t)Nmodel, 1.0f);
        memcpy(scpad.data(), sc.data(), (size_t)N * sizeof(float));
        wptr = wpad.data();
        scptr = scpad.data();
    }
    char cachePath[512] = "";
    if (g_cache_enabled && !g_cache_dir.empty())
        snprintf(cachePath, sizeof(cachePath), "%s/l%02d_%s_b%d_n%d.net", g_cache_dir.c_str(), l, netName, M, Nmodel);
    bool existed = cachePath[0] && file_exists(cachePath);
    char label[80];
    snprintf(label, sizeof(label), "l%02d_%s", l, netName);
    double t0 = now_ms();
    bool ok = net_prepare(fc.net, M, K, Nmodel, wptr, scptr, cachePath, g_cache_enabled && M != 0, label, wtype, wscale);
    double dt = now_ms() - t0;
    if (!ok) return false;
    if (existed) ++*restoredCount; else ++*compiledCount;
    ev("{\"ev\":\"load\",\"layer\":%d,\"layers\":%d,\"net\":\"%s\",\"src\":\"%s\",\"ms\":%.1f,\"rss\":%ld}",
       l + 1, g_layers, netName, existed ? "cache" : "compile", dt, read_rss_kb());
    return true;
}

static bool load_layer(int l, int* restoredCount, int* compiledCount) {
    char b[160];
    const int K[HIDDEN ? 4 : 4] = {HIDDEN, HIDDEN, HIDDEN, INTER};
    const int N[4] = {QKVN, HIDDEN, FFNN, HIDDEN};
    const char* names[4] = {"qkv", "o", "gateup", "down"};

    // qkv
    {
        std::vector<std::string> pn, sn;
        std::vector<int> off, ons;
        snprintf(b, sizeof(b), "model.layers.%d.self_attn.q_proj.weight", l); pn.push_back(b);
        snprintf(b, sizeof(b), "model.layers.%d.self_attn.q_proj.weight_scale", l); sn.push_back(b);
        off.push_back(0); ons.push_back(HIDDEN);
        snprintf(b, sizeof(b), "model.layers.%d.self_attn.k_proj.weight", l); pn.push_back(b);
        snprintf(b, sizeof(b), "model.layers.%d.self_attn.k_proj.weight_scale", l); sn.push_back(b);
        off.push_back(HIDDEN); ons.push_back(KVDIM);
        snprintf(b, sizeof(b), "model.layers.%d.self_attn.v_proj.weight", l); pn.push_back(b);
        snprintf(b, sizeof(b), "model.layers.%d.self_attn.v_proj.weight_scale", l); sn.push_back(b);
        off.push_back(HIDDEN + KVDIM); ons.push_back(KVDIM);
        if (!build_layer_net(l, 0, g_batch, names[0], K[0], N[0], pn, off, ons, sn, restoredCount, compiledCount)) return false;
    }
    // o
    {
        std::vector<std::string> pn, sn;
        std::vector<int> off{0}, ons{HIDDEN};
        snprintf(b, sizeof(b), "model.layers.%d.self_attn.o_proj.weight", l); pn.push_back(b);
        snprintf(b, sizeof(b), "model.layers.%d.self_attn.o_proj.weight_scale", l); sn.push_back(b);
        if (!build_layer_net(l, 1, g_batch, names[1], K[1], N[1], pn, off, ons, sn, restoredCount, compiledCount)) return false;
    }
    // gateup
    {
        std::vector<std::string> pn, sn;
        std::vector<int> off{0, INTER}, ons{INTER, INTER};
        snprintf(b, sizeof(b), "model.layers.%d.mlp.gate_proj.weight", l); pn.push_back(b);
        snprintf(b, sizeof(b), "model.layers.%d.mlp.gate_proj.weight_scale", l); sn.push_back(b);
        snprintf(b, sizeof(b), "model.layers.%d.mlp.up_proj.weight", l); pn.push_back(b);
        snprintf(b, sizeof(b), "model.layers.%d.mlp.up_proj.weight_scale", l); sn.push_back(b);
        if (!build_layer_net(l, 2, g_batch, names[2], K[2], N[2], pn, off, ons, sn, restoredCount, compiledCount)) return false;
    }
    // down
    {
        std::vector<std::string> pn, sn;
        std::vector<int> off{0}, ons{HIDDEN};
        snprintf(b, sizeof(b), "model.layers.%d.mlp.down_proj.weight", l); pn.push_back(b);
        snprintf(b, sizeof(b), "model.layers.%d.mlp.down_proj.weight_scale", l); sn.push_back(b);
        if (!build_layer_net(l, 3, g_batch, names[3], K[3], N[3], pn, off, ons, sn, restoredCount, compiledCount)) return false;
    }
    return true;
}

static bool load_lmhead(int* restoredCount, int* compiledCount) {
    std::vector<float> sc = g_embed_scale;
    // g_embed_q is the weight table itself; net_prepare copies it into the model, keep g_embed_q for embedding lookup
    char cachePath[512] = "";
    if (g_cache_enabled && !g_cache_dir.empty())
        snprintf(cachePath, sizeof(cachePath), "%s/lmhead_b1.net", g_cache_dir.c_str());
    bool existed = cachePath[0] && file_exists(cachePath);
    double t0 = now_ms();
    bool ok = net_prepare(g_lmhead, 1, HIDDEN, VOCAB, g_embed_q.data(), sc.data(), cachePath, g_cache_enabled, "lmhead");
    double dt = now_ms() - t0;
    if (!ok) return false;
    if (existed) ++*restoredCount; else ++*compiledCount;
    ev("{\"ev\":\"load\",\"layer\":%d,\"layers\":%d,\"net\":\"lmhead\",\"src\":\"%s\",\"ms\":%.1f,\"rss\":%ld}",
       g_layers, g_layers, existed ? "cache" : "compile", dt, read_rss_kb());
    return true;
}

static bool engine_load() {
    double t0 = now_ms();
    if (!api_load(g_api)) {
        ev("{\"ev\":\"error\",\"msg\":\"Neuron adapter not loadable\"}");
        return false;
    }
    uint32_t nd = 0;
    g_api.getDeviceCount(&nd);
    for (uint32_t i = 0; i < nd && !g_dev; ++i) {
        void* d = nullptr;
        const char* nm = "?";
        if (g_api.getDevice(i, &d) == 0 && g_api.deviceGetName(d, &nm) == 0 && nm && strstr(nm, "mdla")) g_dev = d;
    }
    if (!g_dev) { ev("{\"ev\":\"error\",\"msg\":\"mtk-mdla device not found (devices=%u)\"}", nd); return false; }
    if (!st_load(g_model_path)) return false;
    if (g_cache_enabled && !g_cache_dir.empty()) {
        // mkdir -p (externalFilesDir/npu_cache/v1: parents may not exist yet)
        std::string p;
        for (size_t i = 0; i <= g_cache_dir.size(); ++i) {
            if (i == g_cache_dir.size() || g_cache_dir[i] == '/') {
                if (!p.empty()) mkdir(p.c_str(), 0700);
            }
            if (i < g_cache_dir.size()) p.push_back(g_cache_dir[i]);
        }
        mkdir((g_cache_dir + "/neuron").c_str(), 0700);
    }
    {
        // tunable fake NN_dtype params from config.json are fixed for 2B4T
        if (getenv("BITNET_LAYERS")) g_layers = atoi(getenv("BITNET_LAYERS"));
        if (g_layers < 1 || g_layers > N_LAYERS_MAX) g_layers = N_LAYERS_MAX;
    }
    if (!load_norms()) { ev("{\"ev\":\"error\",\"msg\":\"failed to read norm weights\"}"); return false; }
    if (!load_embedding()) return false;
    ev("{\"ev\":\"load\",\"layer\":0,\"layers\":%d,\"net\":\"embed\",\"src\":\"quant\",\"ms\":%.1f,\"rss\":%ld}",
       g_layers, now_ms() - t0, read_rss_kb());
    int restored = 0, compiled = 0;
    int lf = g_layer_from, lt = g_layer_to < 0 ? g_layers : g_layer_to;
    if (lf < 0) lf = 0;
    if (lt > g_layers) lt = g_layers;
    for (int l = lf; l < lt; ++l) {
        if (!load_layer(l, &restored, &compiled)) return false;
    }
    if (!g_nolm && !load_lmhead(&restored, &compiled)) return false;
    ev("{\"ev\":\"cache\",\"dir\":\"%s\",\"restored\":%d,\"compiled\":%d,\"store_ok\":%d,\"store_fail\":%d,\"restore_fail\":%d,\"cc_rc\":%d,\"opt_rc\":%d,\"pref_rc\":%d,\"prio_rc\":%d,\"boost_rc\":%d,\"ostr_rc\":%d,\"err\":\"%s\",\"rss\":%ld,\"hwm\":%ld}",
       g_cache_dir.c_str(), g_cache_restored, g_cache_compiled, g_cache_store_ok, g_cache_store_fail, g_cache_restore_fail, g_cache_cc_rc, g_opt_rc, g_pref_rc, g_prio_rc, g_boost_rc, g_optstr_rc, g_cache_last_err, read_rss_kb(), read_hwm_kb());
    size_t kv = (size_t)g_layers * g_ctx * KVDIM;
    g_kcache.assign(kv, 0);
    g_vcache.assign(kv, 0);
    g_pos = 0;
    g_loaded = 1;
    ev("{\"ev\":\"loaded\",\"ms\":%.1f,\"restored\":%d,\"compiled\":%d,\"layers\":%d,\"batch\":%d,\"ctx\":%d,\"rss\":%ld}",
       now_ms() - t0, restored, compiled, g_layers, g_batch, g_ctx, read_rss_kb());
    return true;
}

// ---------------------------------------------------------------------------
// Math kernels
// ---------------------------------------------------------------------------
static void rmsnorm(const float* x, const float* w, float* y, int n) {
    float32x4_t s0 = vdupq_n_f32(0.f), s1 = vdupq_n_f32(0.f);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        float32x4_t a = vld1q_f32(x + i);
        float32x4_t b = vld1q_f32(x + i + 4);
        s0 = vmlaq_f32(s0, a, a);
        s1 = vmlaq_f32(s1, b, b);
    }
    for (; i + 3 < n; i += 4) {
        float32x4_t a = vld1q_f32(x + i);
        s0 = vmlaq_f32(s0, a, a);
    }
    float ss = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + RMS_EPS);
    float32x4_t vi = vdupq_n_f32(inv);
    i = 0;
    for (; i + 3 < n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        float32x4_t ww = vld1q_f32(w + i);
        vst1q_f32(y + i, vmulq_f32(vmulq_f32(v, vi), ww));
    }
    for (; i < n; ++i) y[i] = x[i] * inv * w[i];
}

static float g_inv_freq[HD / 2];
static void init_rope() {
    for (int d = 0; d < HD / 2; ++d) {
        g_inv_freq[d] = 1.0f / powf(ROPE_THETA, (float)(2 * d) / (float)HD);
    }
}
// RoPE cos/sin table per position, computed once and shared by all layers/heads.
static std::vector<float> g_rope_cos, g_rope_sin;
static std::vector<uint8_t> g_rope_ready;
static void rope_ensure(int pos) {
    if (pos < 0 || pos >= (int)g_rope_ready.size()) return;
    if (g_rope_ready[pos]) return;
    float* c = g_rope_cos.data() + (size_t)pos * (HD / 2);
    float* s = g_rope_sin.data() + (size_t)pos * (HD / 2);
    for (int d = 0; d < HD / 2; ++d) {
        float ang = (float)pos * g_inv_freq[d];
        c[d] = cosf(ang);
        s[d] = sinf(ang);
    }
    g_rope_ready[pos] = 1;
}
static void rope_apply(float* x, int pos) {
    rope_ensure(pos);
    if (pos < 0 || pos >= (int)g_rope_ready.size()) return;
    const float* c = g_rope_cos.data() + (size_t)pos * (HD / 2);
    const float* s = g_rope_sin.data() + (size_t)pos * (HD / 2);
    for (int d = 0; d < HD / 2; ++d) {
        float x1 = x[d], x2 = x[d + HD / 2];
        float cv = c[d], sv = s[d];
        x[d] = x1 * cv - x2 * sv;
        x[d + HD / 2] = x2 * cv + x1 * sv;
    }
}

// Backend interface for the 4 FCs of a layer
struct Backend {
    virtual ~Backend() {}
    virtual bool fc(int layer, int which, const float* in, int B, float* out) = 0;
};

// W1.58A8: activations are quantized per token to int8 (absmax 127) then
// dequantized before the projection, matching BitNet's trained forward pass.
static void quant_act_row(const float* src, int K, float* dst) {
    float mx = 0.f;
    for (int k = 0; k < K; ++k) { float a = fabsf(src[k]); if (a > mx) mx = a; }
    float qs = mx > 1e-5f ? 127.0f / mx : 127000.0f;
    float inv = 1.0f / qs;
    for (int k = 0; k < K; ++k) {
        int q = (int)lroundf(src[k] * qs);
        if (q > 127) q = 127; else if (q < -128) q = -128;
        dst[k] = (float)q * inv;
    }
}

// NEON: absmax -> int8 round/clamp -> back to float -> fp16, fused in one pass.
static void quant_act_row_f16(const float* src, int K, uint16_t* dst) {
    float32x4_t vmx = vdupq_n_f32(0.f);
    int k = 0;
    for (; k + 3 < K; k += 4) vmx = vmaxq_f32(vmx, vabsq_f32(vld1q_f32(src + k)));
    float mx = vmaxvq_f32(vmx);
    for (; k < K; ++k) { float a = fabsf(src[k]); if (a > mx) mx = a; }
    float qs = mx > 1e-5f ? 127.0f / mx : 127000.0f;
    float inv = 1.0f / qs;
    float32x4_t vqs = vdupq_n_f32(qs), vinv = vdupq_n_f32(inv);
    float32x4_t vlo = vdupq_n_f32(-128.f), vhi = vdupq_n_f32(127.f);
    k = 0;
    for (; k + 3 < K; k += 4) {
        float32x4_t v = vmulq_f32(vld1q_f32(src + k), vqs);
        v = vrndnq_f32(v);
        v = vminq_f32(vmaxq_f32(v, vlo), vhi);
        v = vmulq_f32(v, vinv);
        vst1_u16(dst + k, vreinterpret_u16_f16(vcvt_f16_f32(v)));
    }
    for (; k < K; ++k) {
        int q = (int)lroundf(src[k] * qs);
        if (q > 127) q = 127; else if (q < -128) q = -128;
        dst[k] = f2h((float)q * inv);
    }
}

static void f32_to_f16_row(const float* src, int n, uint16_t* dst) {
    int i = 0;
    for (; i + 3 < n; i += 4) vst1_u16(dst + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i))));
    for (; i < n; ++i) dst[i] = f2h(src[i]);
}

static void f16_to_f32_row(const uint16_t* src, int n, float* dst) {
    int i = 0;
    for (; i + 7 < n; i += 8) {
        float16x8_t h = vld1q_f16((const __fp16*)(src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h)));
    }
    for (; i < n; ++i) dst[i] = h2f(src[i]);
}

struct NpuBackend : Backend {
    bool fc(int layer, int which, const float* in, int B, float* out) override {
        NpuFC& f = g_nets[layer][which];
        if (!f.valid()) return false;
        NpuNet& n = f.net;
        const int K = f.K, N = f.N;
        double tp = now_ms();
        for (int b = 0; b < B; ++b) quant_act_row_f16(in + (size_t)b * K, K, n.in.data() + (size_t)b * K);
        // zero pad rows
        if (B < n.M) {
            size_t zs = (size_t)B * K;
            memset(n.in.data() + zs, 0, (n.in.size() - zs) * 2);
        }
        g_p_prep += now_ms() - tp;
        double tr0 = now_ms();
        if (!net_run(n)) return false;
        if (which >= 0 && which < 4) g_p_cat[which] += now_ms() - tr0;
        // copy logical columns only (n.N may be padded larger than N), fuse f16->f32 with rescale
        double tq = now_ms();
        if (f.rescale.empty()) {
            for (int b = 0; b < B; ++b) f16_to_f32_row(n.out.data() + (size_t)b * n.N, N, out + (size_t)b * N);
        } else {
            const float* rs = f.rescale.data();
            for (int b = 0; b < B; ++b) {
                const uint16_t* src = n.out.data() + (size_t)b * n.N;
                float* dst = out + (size_t)b * N;
                int i = 0;
                for (; i + 7 < N; i += 8) {
                    float16x8_t h = vld1q_f16((const __fp16*)(src + i));
                    vst1q_f32(dst + i, vmulq_f32(vcvt_f32_f16(vget_low_f16(h)), vld1q_f32(rs + i)));
                    vst1q_f32(dst + i + 4, vmulq_f32(vcvt_f32_f16(vget_high_f16(h)), vld1q_f32(rs + i + 4)));
                }
                for (; i < N; ++i) dst[i] = h2f(src[i]) * rs[i];
            }
        }
        g_p_post += now_ms() - tq;
        return true;
    }
};

struct CpuBackend : Backend {
    bool fc(int layer, int which, const float* in, int B, float* out) override {
        const CpuLayerW& cw = g_cpuw[layer];
        const int K = cw.K[which], N = cw.N[which];
        const int8_t* w = cw.w[which].data();
        const float* sc = cw.sc[which].data();
        std::vector<float> qrow;
        if (g_verify) qrow.resize(K);
        for (int b = 0; b < B; ++b) {
            const float* xin = in + (size_t)b * K;
            const float* x = xin;
            if (g_verify) {
                quant_act_row(xin, K, qrow.data());
                x = qrow.data();
            }
            float* y = out + (size_t)b * N;
            for (int n = 0; n < N; ++n) {
                const int8_t* wr = w + (size_t)n * K;
                float acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
                int k = 0;
                for (; k + 3 < K; k += 4) {
                    acc0 += x[k] * (float)wr[k];
                    acc1 += x[k + 1] * (float)wr[k + 1];
                    acc2 += x[k + 2] * (float)wr[k + 2];
                    acc3 += x[k + 3] * (float)wr[k + 3];
                }
                float acc = (acc0 + acc1) + (acc2 + acc3);
                for (; k < K; ++k) acc += x[k] * (float)wr[k];
                y[n] = acc * sc[n];
            }
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// Forward pass
// ---------------------------------------------------------------------------
struct Work {
    int B;
    std::vector<float> x, h, qkv, attn, gu, act, o2, scores;
    std::vector<float> logits;
    std::vector<float> kbuf, vbuf; // [ctx][HD] float tile of one kv head
};

static inline float dot_f32(const float* a, const float* b, int n) {
    float32x4_t s0 = vdupq_n_f32(0.f), s1 = vdupq_n_f32(0.f);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        s0 = vmlaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vmlaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    for (; i + 3 < n; i += 4) s0 = vmlaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    float r = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; ++i) r += a[i] * b[i];
    return r;
}

static inline float dot_f32_s(const float* a, const float* b, int n, int stride) {
    float32x4_t s0 = vdupq_n_f32(0.f), s1 = vdupq_n_f32(0.f);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        s0 = vmlaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + (size_t)i * stride));
        s1 = vmlaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + (size_t)(i + 4) * stride));
    }
    for (; i + 3 < n; i += 4) s0 = vmlaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + (size_t)i * stride));
    float r = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; ++i) r += a[i] * b[(size_t)i * stride];
    return r;
}
static Work g_work;

// fast expf for softmax (x <= 0); ~1e-4 relative error, no libm call
static inline float fast_expf(float x) {
    if (x < -20.f) return 0.f;
    float y = x * 1.44269504f;
    float n = floorf(y);
    float f = y - n;
    float p = 1.0f + f * (0.69314718f + f * (0.24022650f + f * (0.05550411f + f * (0.00961813f + f * 0.00133336f))));
    union { float fv; uint32_t u; } sc;
    sc.u = (uint32_t)((int)n + 127) << 23;
    return p * sc.fv;
}

static void work_init(int B) {
    g_work.B = B;
    g_work.x.resize((size_t)B * HIDDEN);
    g_work.h.resize((size_t)B * HIDDEN);
    g_work.qkv.resize((size_t)B * QKVN);
    g_work.attn.resize((size_t)B * HIDDEN);
    g_work.gu.resize((size_t)B * FFNN);
    g_work.act.resize((size_t)B * INTER);
    g_work.o2.resize((size_t)B * HIDDEN);
    g_work.scores.resize(g_ctx + 8);
    g_work.logits.resize(VOCAB);
    g_work.kbuf.resize((size_t)g_ctx * HD);
    g_work.vbuf.resize((size_t)g_ctx * HD);
    g_rope_cos.assign((size_t)g_ctx * (HD / 2), 0.f);
    g_rope_sin.assign((size_t)g_ctx * (HD / 2), 0.f);
    g_rope_ready.assign((size_t)g_ctx, 0);
}

static bool layer_forward(int l, int validB, int pos0, Backend& bk) {
    Work& w = g_work;
    const int B = w.B;
    LayerNorms& ln = g_norms[l];
    float* x = w.x.data();
    float* h = w.h.data();

    // input norm
    for (int b = 0; b < B; ++b) rmsnorm(x + (size_t)b * HIDDEN, ln.in_norm.data(), h + (size_t)b * HIDDEN, HIDDEN);
    // qkv
    if (!bk.fc(l, 0, h, validB, w.qkv.data())) return false;
    // rope + kv store (only valid rows); KV cache is fp32
    double tatt = now_ms();
    float* kc = g_kcache.data() + (size_t)l * g_ctx * KVDIM;
    float* vc = g_vcache.data() + (size_t)l * g_ctx * KVDIM;
    for (int b = 0; b < validB; ++b) {
        int pos = pos0 + b;
        float* row = w.qkv.data() + (size_t)b * QKVN;
        for (int hd = 0; hd < NHEADS; ++hd) rope_apply(row + hd * HD, pos);
        float* k = row + HIDDEN;
        for (int kv = 0; kv < NKV; ++kv) rope_apply(k + kv * HD, pos);
        float* v = row + HIDDEN + KVDIM;
        memcpy(kc + (size_t)pos * KVDIM, k, KVDIM * sizeof(float));
        memcpy(vc + (size_t)pos * KVDIM, v, KVDIM * sizeof(float));
    }
    // attention on fp32 KV cache (NEON dot / weighted accumulation)
    for (int b = 0; b < validB; ++b) {
        int pos = pos0 + b;
        int len = pos + 1;
        const float* row = w.qkv.data() + (size_t)b * QKVN;
        float* aout = w.attn.data() + (size_t)b * HIDDEN;
        float* sc = w.scores.data();
        for (int kvh = 0; kvh < NKV; ++kvh) {
            const int kvo = kvh * HD;
            for (int r = 0; r < GQA_REP; ++r) {
                int hd = kvh * GQA_REP + r;
                const float* q = row + hd * HD;
                float maxs = -1e30f;
                for (int t = 0; t < len; ++t) {
                    float dot = dot_f32(q, kc + (size_t)t * KVDIM + kvo, HD) * ATTN_SCALE;
                    sc[t] = dot;
                    if (dot > maxs) maxs = dot;
                }
                float sum = 0.f;
                for (int t = 0; t < len; ++t) {
                    float e = fast_expf(sc[t] - maxs);
                    sc[t] = e;
                    sum += e;
                }
                float inv = 1.0f / sum;
                float* o = aout + hd * HD;
                memset(o, 0, HD * sizeof(float));
                for (int t = 0; t < len; ++t) {
                    float wt = sc[t] * inv;
                    const float* vt = vc + (size_t)t * KVDIM + kvo;
                    float32x4_t wv = vdupq_n_f32(wt);
                    for (int d = 0; d < HD; d += 4) {
                        float32x4_t oo = vld1q_f32(o + d);
                        oo = vfmaq_f32(oo, wv, vld1q_f32(vt + d));
                        vst1q_f32(o + d, oo);
                    }
                }
            }
        }
    }
    g_p_attn += now_ms() - tatt;
    // attn sub norm (valid rows; padded rows harmless: norm them too but they are not used)
    for (int b = 0; b < validB; ++b) {
        float* a = w.attn.data() + (size_t)b * HIDDEN;
        rmsnorm(a, ln.attn_sub.data(), a, HIDDEN);
    }
    if (!bk.fc(l, 1, w.attn.data(), validB, w.o2.data())) return false;
    for (int b = 0; b < validB; ++b) {
        float* xr = x + (size_t)b * HIDDEN;
        const float* dr = w.o2.data() + (size_t)b * HIDDEN;
        for (int i = 0; i < HIDDEN; ++i) xr[i] += dr[i];
    }
    // mlp
    for (int b = 0; b < validB; ++b) rmsnorm(x + (size_t)b * HIDDEN, ln.post_norm.data(), h + (size_t)b * HIDDEN, HIDDEN);
    if (!bk.fc(l, 2, h, validB, w.gu.data())) return false;
    for (int b = 0; b < validB; ++b) {
        const float* gate = w.gu.data() + (size_t)b * FFNN;
        const float* up = gate + INTER;
        float* act = w.act.data() + (size_t)b * INTER;
        for (int j = 0; j < INTER; ++j) {
            float g = gate[j];
            float r = g > 0.f ? g : 0.f;
            act[j] = r * r * up[j];
        }
        rmsnorm(act, ln.ffn_sub.data(), act, INTER);
    }
    if (!bk.fc(l, 3, w.act.data(), validB, w.o2.data())) return false;
    for (int b = 0; b < validB; ++b) {
        float* xr = x + (size_t)b * HIDDEN;
        const float* dr = w.o2.data() + (size_t)b * HIDDEN;
        for (int i = 0; i < HIDDEN; ++i) xr[i] += dr[i];
    }
    return true;
}

// Returns logits for row (validB-1)
static bool forward_chunk(int ntok, const int* tokenIds, int pos0, float* logitsOut) {
    Work& w = g_work;
    if (ntok < 1 || ntok > g_batch) return false;
    // embeddings
    for (int b = 0; b < ntok; ++b) {
        int id = tokenIds[b];
        if (id < 0 || id >= VOCAB) id = 0;
        const int8_t* er = g_embed_q.data() + (size_t)id * HIDDEN;
        float sc = g_embed_scale[id];
        float* dst = w.x.data() + (size_t)b * HIDDEN;
        for (int j = 0; j < HIDDEN; ++j) dst[j] = (float)er[j] * sc;
    }
    for (int b = ntok; b < w.B; ++b) {
        // zero padded rows
        memset(w.x.data() + (size_t)b * HIDDEN, 0, HIDDEN * sizeof(float));
    }
    NpuBackend bk;
    for (int l = 0; l < g_layers; ++l) {
        if (!layer_forward(l, ntok, pos0, bk)) return false;
    }
    // final norm on the last token row
    int last = ntok - 1;
    double tlm = now_ms();
    {
        float tmp[HIDDEN];
        rmsnorm(w.x.data() + (size_t)last * HIDDEN, g_final_norm.data(), tmp, HIDDEN);
        f32_to_f16_row(tmp, HIDDEN, g_lmhead.in.data());
    }
    if (!net_run(g_lmhead)) return false;
    f16_to_f32_row(g_lmhead.out.data(), VOCAB, logitsOut);
    g_p_lm += now_ms() - tlm;
    return true;
}

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------
static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static uint32_t rng_next() {
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    return (uint32_t)((g_rng * 2685821657736338717ULL) >> 32);
}
static float rng_f() { return (float)(rng_next() >> 8) * (1.0f / 16777216.0f); }

// history for repetition penalty: token ids in KV order
static std::vector<int> g_tok_hist;

struct SampleParams {
    float temp = 0.7f, top_p = 0.95f, rep = 1.15f;
    int top_k = 50;
    std::vector<int> stopIds;
};

struct Cand { float p; int id; };
static int sample_token(const float* logits, const SampleParams& sp) {
    static std::vector<Cand> cands;
    cands.clear();
    float temp = sp.temp;
    // quick greedy path
    // repetition penalty over last 96 tokens
    int histFrom = (int)g_tok_hist.size() - 96;
    if (histFrom < 0) histFrom = 0;
    // copy & apply penalty
    static std::vector<float> lg;
    lg.resize(VOCAB);
    memcpy(lg.data(), logits, sizeof(float) * VOCAB);
    if (sp.rep > 1.001f) {
        for (int i = histFrom; i < (int)g_tok_hist.size(); ++i) {
            int t = g_tok_hist[i];
            if (t < 0 || t >= VOCAB) continue;
            bool seen = false;
            for (int m = i - 1; m >= histFrom; --m) if (g_tok_hist[m] == t) { seen = true; break; }
            if (seen) continue;
            float v = lg[t];
            lg[t] = v > 0.f ? v / sp.rep : v * sp.rep;
        }
    }
    int best = 0;
    if (temp <= 0.001f) {
        float bv = lg[0];
        for (int i = 1; i < VOCAB; ++i) if (lg[i] > bv) { bv = lg[i]; best = i; }
        return best;
    }
    // top-k selection
    int k = sp.top_k;
    if (k <= 0 || k > VOCAB) k = VOCAB;
    // find k largest via partial sort of indices (use nth_element on cands after filling all V is expensive but fine: V=128k)
    cands.resize(VOCAB);
    for (int i = 0; i < VOCAB; ++i) { cands[i].id = i; cands[i].p = lg[i]; }
    if (k < VOCAB) {
        std::nth_element(cands.begin(), cands.begin() + k, cands.end(), [](const Cand& a, const Cand& b) { return a.p > b.p; });
        cands.resize(k);
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.p > b.p; });
    // softmax with temperature
    float maxv = cands[0].p;
    float sum = 0.f;
    for (auto& c : cands) { c.p = expf((c.p - maxv) / temp); sum += c.p; }
    // top-p
    float acc = 0.f;
    int cut = (int)cands.size();
    for (int i = 0; i < (int)cands.size(); ++i) {
        acc += cands[i].p / sum;
        if (acc >= sp.top_p) { cut = i + 1; break; }
    }
    float norm = 0.f;
    for (int i = 0; i < cut; ++i) norm += cands[i].p;
    float r = rng_f() * norm;
    float accum = 0.f;
    for (int i = 0; i < cut; ++i) {
        accum += cands[i].p;
        if (r <= accum) return cands[i].id;
    }
    return cands[cut - 1].id;
}

// ---------------------------------------------------------------------------
// JSON command parsing helpers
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
static bool jbool(const std::string& s, const char* key, bool def) {
    const char* p = jfind(s, key);
    if (!p) return def;
    return strncmp(p, "true", 4) == 0;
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
// Generation
// ---------------------------------------------------------------------------
static std::atomic<bool> g_stopReq{false};
static std::atomic<bool> g_quit{false};

static bool run_gen(const std::string& line) {
    std::vector<int> tokens;
    jint_array(line, "tokens", tokens);
    int maxNew = (int)jnum(line, "max_new", 256);
    bool reset = jbool(line, "reset", true);
    SampleParams sp;
    sp.temp = (float)jnum(line, "temp", 0.7);
    sp.top_p = (float)jnum(line, "top_p", 0.95);
    sp.top_k = (int)jnum(line, "top_k", 50);
    sp.rep = (float)jnum(line, "rep", 1.15);
    uint64_t seed = (uint64_t)jnum(line, "seed", 1234);
    jint_array(line, "stop", sp.stopIds);
    if (seed == 0) seed = (uint64_t)time(nullptr) * 2654435761ULL + 1;
    g_rng = seed ? seed : 1;
    g_stopReq.store(false);

    double t0 = now_ms();
    if (reset) {
        g_pos = 0;
        g_tok_hist.clear();
    }
    if (tokens.empty() && g_pos == 0) {
        ev("{\"ev\":\"error\",\"msg\":\"empty prompt\"}");
        return true;
    }
    if (g_pos + (int)tokens.size() > g_ctx) {
        ev("{\"ev\":\"error\",\"msg\":\"context overflow\",\"pos\":%d,\"prompt\":%zu,\"max_new\":%d,\"ctx\":%d}",
           g_pos, tokens.size(), maxNew, g_ctx);
        return true;
    }
    // prefill prompt tokens in batch chunks
    double tp = now_ms();
    size_t off = 0;
    float* logits = g_work.logits.data();
    bool haveLogits = false;
    while (off < tokens.size()) {
        int n = (int)std::min<size_t>((size_t)g_batch, tokens.size() - off);
        if (!forward_chunk(n, tokens.data() + off, g_pos, logits)) {
            ev("{\"ev\":\"error\",\"msg\":\"NPU compute failed during prefill\"}");
            return false;
        }
        for (int i = 0; i < n; ++i) g_tok_hist.push_back(tokens[off + i]);
        g_pos += n;
        off += n;
        haveLogits = true;
    }
    ev("{\"ev\":\"prefill\",\"ms\":%.1f,\"tokens\":%zu,\"pos\":%d}", now_ms() - tp, tokens.size(), g_pos);

    int generated = 0;
    double genStart = now_ms();
    double lastTokStart = genStart;
    std::string reason = "max";
    int curLogitsValid = haveLogits ? 1 : 0;
    // decode-phase profiling accumulators
    g_p_io = g_p_comp = g_p_lm = g_p_fwd = 0;
    g_p_attn = g_p_prep = g_p_post = 0;
    g_p_calls = 0;
    for (int i = 0; i < 4; ++i) g_p_cat[i] = 0;
    int decodeFwd = 0;
    while (generated < maxNew) {
        if (g_stopReq.load()) { reason = "stop"; break; }
        if (!curLogitsValid) { ev("{\"ev\":\"error\",\"msg\":\"no logits\"}"); return false; }
        int id = sample_token(logits, sp);
        bool isStop = false;
        for (int s : sp.stopIds) if (s == id) isStop = true;
        double tn = now_ms();
        if (generated == 0) genStart = tn;
        ev("{\"ev\":\"tok\",\"id\":%d,\"t\":%.2f,\"dt\":%.2f,\"n\":%d}", id, tn - genStart, tn - lastTokStart, generated + 1);
        lastTokStart = tn;
        g_tok_hist.push_back(id);
        generated++;
        if (isStop) { reason = "eos"; break; }
        if (generated >= maxNew) break;
        if (g_pos + 1 >= g_ctx) { reason = "ctx"; break; }
        // forward this token to get next logits
        double tf = now_ms();
        if (!forward_chunk(1, &id, g_pos, logits)) {
            ev("{\"ev\":\"error\",\"msg\":\"NPU compute failed during decode\"}");
            return false;
        }
        g_p_fwd += now_ms() - tf;
        decodeFwd++;
        g_pos += 1;
        curLogitsValid = 1;
    }
    if (decodeFwd > 0) {
        ev("{\"ev\":\"perf\",\"n\":%d,\"calls\":%d,\"io\":%.2f,\"comp\":%.2f,\"lm\":%.2f,\"fwd\":%.2f,"
           "\"attn\":%.2f,\"prep\":%.2f,\"post\":%.2f,\"qkv\":%.2f,\"oproj\":%.2f,\"gu\":%.2f,\"dn\":%.2f}",
           decodeFwd, g_p_calls, g_p_io / decodeFwd, g_p_comp / decodeFwd, g_p_lm / decodeFwd, g_p_fwd / decodeFwd,
           g_p_attn / decodeFwd, g_p_prep / decodeFwd, g_p_post / decodeFwd,
           g_p_cat[0] / decodeFwd, g_p_cat[1] / decodeFwd, g_p_cat[2] / decodeFwd, g_p_cat[3] / decodeFwd);
    }
    double total = now_ms() - t0;
    double tokMs = generated > 0 ? (lastTokStart - genStart) : 0.0;
    (void)tokMs;
    double decodeMs = generated > 0 ? (now_ms() - genStart) : 0.0;
    ev("{\"ev\":\"done\",\"reason\":\"%s\",\"tokens\":%d,\"ms\":%.1f,\"decode_ms\":%.1f,\"tok_s\":%.2f,\"pos\":%d}",
       reason.c_str(), generated, total, decodeMs, decodeMs > 0 ? generated * 1000.0 / decodeMs : 0.0, g_pos);
    return true;
}

// ---------------------------------------------------------------------------
// Verify: compare NPU vs CPU reference after each layer for one token
// ---------------------------------------------------------------------------
static void run_verify() {
    if (!g_verify) return;
    // Layer-0 stage-by-stage NPU-vs-CPU check on the real model weights
    // (token 9906 = "Hello", position 0). CPU reference = same unpacked int8
    // weights, float32 math, with the same A8 activation quantization.
    Work& w = g_work;
    const int token = 9906;
    g_pos = 0;
    g_tok_hist.clear();
    memset(w.x.data(), 0, w.x.size() * sizeof(float));
    std::vector<float> x0(HIDDEN);
    {
        const int8_t* er = g_embed_q.data() + (size_t)token * HIDDEN;
        float sc = g_embed_scale[token];
        for (int j = 0; j < HIDDEN; ++j) x0[j] = (float)er[j] * sc;
    }
    LayerNorms& ln = g_norms[0];
    NpuBackend nb;
    CpuBackend cb;

    std::vector<float> h(HIDDEN);
    rmsnorm(x0.data(), ln.in_norm.data(), h.data(), HIDDEN);
    std::vector<float> qkv_n(QKVN), qkv_c(QKVN);
    nb.fc(0, 0, h.data(), 1, qkv_n.data());
    cb.fc(0, 0, h.data(), 1, qkv_c.data());
    cmpvec("qkv", qkv_c.data(), qkv_n.data(), QKVN);

    // attention computed from the CPU qkv (shared code path)
    std::vector<float> attn(HIDDEN);
    {
        float* row = qkv_c.data();
        for (int hd = 0; hd < NHEADS; ++hd) rope_apply(row + hd * HD, 0);
        float* k = row + HIDDEN;
        for (int kv = 0; kv < NKV; ++kv) rope_apply(k + kv * HD, 0);
        float* v = row + HIDDEN + KVDIM;
        for (int hd = 0; hd < NHEADS; ++hd) {
            int kvh = hd / GQA_REP;
            // single token: softmax weight 1.0 on itself
            const float* vv = v + kvh * HD;
            float* o = attn.data() + hd * HD;
            for (int d = 0; d < HD; ++d) o[d] = vv[d];
        }
    }
    rmsnorm(attn.data(), ln.attn_sub.data(), attn.data(), HIDDEN);
    std::vector<float> o_n(HIDDEN), o_c(HIDDEN);
    nb.fc(0, 1, attn.data(), 1, o_n.data());
    cb.fc(0, 1, attn.data(), 1, o_c.data());
    cmpvec("o", o_c.data(), o_n.data(), HIDDEN);

    std::vector<float> x1(HIDDEN);
    for (int i = 0; i < HIDDEN; ++i) x1[i] = x0[i] + o_c[i];
    std::vector<float> h2(HIDDEN);
    rmsnorm(x1.data(), ln.post_norm.data(), h2.data(), HIDDEN);
    std::vector<float> gu_n(FFNN), gu_c(FFNN);
    nb.fc(0, 2, h2.data(), 1, gu_n.data());
    cb.fc(0, 2, h2.data(), 1, gu_c.data());
    cmpvec("gateup", gu_c.data(), gu_n.data(), FFNN);

    std::vector<float> act(INTER);
    for (int j = 0; j < INTER; ++j) {
        float g = gu_c[j];
        float r = g > 0.f ? g : 0.f;
        act[j] = r * r * gu_c[INTER + j];
    }
    rmsnorm(act.data(), ln.ffn_sub.data(), act.data(), INTER);
    std::vector<float> d_n(HIDDEN), d_c(HIDDEN);
    nb.fc(0, 3, act.data(), 1, d_n.data());
    cb.fc(0, 3, act.data(), 1, d_c.data());
    cmpvec("down", d_c.data(), d_n.data(), HIDDEN);
    std::vector<float> cpu_final(HIDDEN);
    for (int i = 0; i < HIDDEN; ++i) cpu_final[i] = x1[i] + d_c[i];

    // full NPU layer_forward on the same input
    memset(w.x.data(), 0, w.x.size() * sizeof(float));
    memcpy(w.x.data(), x0.data(), HIDDEN * sizeof(float));
    g_pos = 0;
    bool ok = layer_forward(0, 1, 0, nb);
    std::vector<float> npu_final(w.x.begin(), w.x.begin() + HIDDEN);
    if (ok) cmpvec("layer0_full", cpu_final.data(), npu_final.data(), HIDDEN);

    // --- inf positions in the bad outputs ---
    {
        auto emit_bad = [&](const char* tag, const std::vector<float>& v) {
            int cnt = 0;
            std::string pos;
            for (int i = 0; i < (int)v.size(); ++i) {
                if (!std::isfinite(v[i]) || fabsf(v[i]) > 100.f) {
                    if (cnt < 12) { char b[24]; snprintf(b, sizeof(b), "%d:%.3g ", i, v[i]); pos += b; }
                    cnt++;
                }
            }
            ev("{\"ev\":\"verify\",\"stage\":\"%s_bad\",\"rms_ref\":%.5g,\"cos\":%.6f,\"nan_npu\":0,\"inf_npu\":0,\"count\":%d,\"text\":\"%s\"}",
               tag, 0.0, 0.0, cnt, pos.c_str());
        };
        emit_bad("o", o_n);
        emit_bad("down", d_n);
    }

    // --- Probe A: loaded nets with constant-1 input (tests weights+scales alone) ---
    {
        auto ones_probe = [&](int which, const char* tag) {
            NpuFC& f = g_nets[0][which];
            NpuNet& net = f.net;
            const int K = f.K, N = f.N;
            for (int b = 0; b < net.M; ++b)
                for (int k = 0; k < K; ++k) net.in[(size_t)b * K + k] = f2h(b == 0 ? 1.0f : 0.0f);
            std::vector<float> got(N, 0.f);
            if (!net_run(net)) {
                ev("{\"ev\":\"verify\",\"stage\":\"%s_ones\",\"cos\":-2,\"maxabs\":0,\"rms_ref\":0,\"rms_npu\":0,\"nan_npu\":0,\"inf_npu\":0}", tag);
                return;
            }
            for (int n = 0; n < N; ++n) got[n] = h2f(net.out[n]);
            if (!f.rescale.empty()) for (int n = 0; n < N; ++n) got[n] *= f.rescale[n];
            const CpuLayerW& cw = g_cpuw[0];
            std::vector<float> exp(N, 0.f);
            for (int n = 0; n < N; ++n) {
                int acc = 0;
                const int8_t* wr = cw.w[which].data() + (size_t)n * K;
                for (int k = 0; k < K; ++k) acc += wr[k];
                exp[n] = (float)acc * cw.sc[which][n];
            }
            cmpvec(tag, exp.data(), got.data(), N);
        };
        ones_probe(0, "qkv_ones");
        for (int r = 0; r < 2; ++r) { char tg[32]; snprintf(tg, sizeof(tg), "o_ones_r%d", r); ones_probe(1, tg); }
        ones_probe(2, "gateup_ones");
        ones_probe(3, "down_ones");
        // lm_head (N=128256) with ones input
        if (g_lmhead.valid()) {
            NpuNet& net = g_lmhead;
            const int K = net.K, N = net.N;
            for (int k = 0; k < K; ++k) net.in[k] = f2h(1.0f);
            std::vector<float> got(N, 0.f);
            if (net_run(net)) {
                for (int n = 0; n < N; ++n) got[n] = h2f(net.out[n]);
                std::vector<float> exp(N, 0.f);
                for (int n = 0; n < N; ++n) {
                    const int8_t* wr = g_embed_q.data() + (size_t)n * K;
                    int acc = 0;
                    for (int k = 0; k < K; ++k) acc += wr[k];
                    exp[n] = (float)acc * g_embed_scale[n];
                }
                cmpvec("lmhead_ones", exp.data(), got.data(), N);
            }
        }
    }

    memset(w.x.data(), 0, w.x.size() * sizeof(float));
    g_pos = 0;
    g_tok_hist.clear();
}

// ---------------------------------------------------------------------------
// Command loop
// ---------------------------------------------------------------------------
struct CmdQueue {
    std::mutex mu;
    std::condition_variable cv;
    std::queue<std::string> q;
};
static CmdQueue g_cmd;

static void stdin_reader() {
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        if (line.find("\"stop\"") != std::string::npos && line.find("\"cmd\"") == std::string::npos) {
            g_stopReq.store(true);
            continue;
        }
        if (line.size() > 5 && line.compare(0, 2, "{\"") == 0) {
            if (line.find("\"cmd\":\"stop\"") != std::string::npos ||
                line.find("\"cmd\": \"stop\"") != std::string::npos) {
                g_stopReq.store(true);
                continue;
            }
            if (line.find("\"cmd\":\"quit\"") != std::string::npos) {
                g_stopReq.store(true);
                g_quit.store(true);
                g_cmd.cv.notify_all();
                break;
            }
        }
        {
            std::lock_guard<std::mutex> lk(g_cmd.mu);
            g_cmd.q.push(line);
        }
        g_cmd.cv.notify_one();
    }
    // EOF: treat as quit after pending work
    g_stopReq.store(true);
    g_quit.store(true);
    g_cmd.cv.notify_all();
}

int main(int argc, char** argv) {
    install_crash_handlers();
    bool compileOnly = false;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (strcmp(a, "--model") == 0 && i + 1 < argc) g_model_path = argv[++i];
        else if (strcmp(a, "--cache") == 0 && i + 1 < argc) g_cache_dir = argv[++i];
        else if (strcmp(a, "--batch") == 0 && i + 1 < argc) g_batch = atoi(argv[++i]);
        else if (strcmp(a, "--ctx") == 0 && i + 1 < argc) g_ctx = atoi(argv[++i]);
        else if (strcmp(a, "--layers") == 0 && i + 1 < argc) g_layers = atoi(argv[++i]);
        else if (strcmp(a, "--verify") == 0) g_verify = true;
        else if (strcmp(a, "--compile-only") == 0) compileOnly = true;
        else if (strcmp(a, "--nocache") == 0) g_cache_enabled = false;
        else if (strcmp(a, "--nopad") == 0) g_pad2560_to = 0;
        else if (strcmp(a, "--opthint") == 0 && i + 1 < argc) g_opt_hint = atoi(argv[++i]);
        else if (strcmp(a, "--pref") == 0 && i + 1 < argc) g_pref = atoi(argv[++i]);
        else if (strcmp(a, "--priority") == 0 && i + 1 < argc) g_priority = atoi(argv[++i]);
        else if (strcmp(a, "--boost") == 0 && i + 1 < argc) g_boost = atoi(argv[++i]);
        else if (strcmp(a, "--w4") == 0) g_wformat = 1;
        else if (strcmp(a, "--w4mix") == 0 && i + 1 < argc) { g_w4_mix = atoi(argv[++i]); g_wformat = 1; }
        else if (strcmp(a, "--wtype") == 0 && i + 1 < argc) { g_probe_type = atoi(argv[++i]); g_wformat = 2; }
        else if (strcmp(a, "--padto") == 0 && i + 1 < argc) g_pad2560_to = atoi(argv[++i]);
        else if (strcmp(a, "--optstr") == 0 && i + 1 < argc) g_optstr = argv[++i];
        else if (strcmp(a, "--layer-from") == 0 && i + 1 < argc) g_layer_from = atoi(argv[++i]);
        else if (strcmp(a, "--layer-to") == 0 && i + 1 < argc) g_layer_to = atoi(argv[++i]);
        else if (strcmp(a, "--noverify") == 0) g_verify = false;
        else if (strcmp(a, "--nolm") == 0) g_nolm = true;
    }
    if (g_wformat != 0 && !g_cache_dir.empty()) {
        // distinct cache dirs so w4 / probe nets never collide with int8 tokens
        char suf[32];
        if (g_wformat == 1) snprintf(suf, sizeof(suf), "/w4");
        else snprintf(suf, sizeof(suf), "/wt%d", g_probe_type);
        g_cache_dir += suf;
    }
    if (g_batch < 1) g_batch = 1;
    if (g_batch > 64) g_batch = 64;
    if (g_ctx < 64) g_ctx = 64;
    if (g_ctx > 4096) g_ctx = 4096;
    if (g_layers < 1 || g_layers > N_LAYERS_MAX) g_layers = N_LAYERS_MAX;
    init_rope();
    work_init(g_batch);
    bool loadedOk = false;
    try {
        loadedOk = engine_load();
    } catch (const std::exception& e) {
        ev("{\"ev\":\"error\",\"msg\":\"load exception: %s\"}", json_escape(e.what()).c_str());
        return 4;
    } catch (...) {
        ev("{\"ev\":\"error\",\"msg\":\"load exception: unknown\"}");
        return 4;
    }
    if (!loadedOk) {
        return 3;
    }
    if (g_verify) {
        try { run_verify(); } catch (const std::exception& e) {
            ev("{\"ev\":\"error\",\"msg\":\"verify exception: %s\"}", json_escape(e.what()).c_str());
        }
    }
    if (compileOnly) return 0;

    std::thread reader(stdin_reader);
    reader.detach();
    while (true) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(g_cmd.mu);
            g_cmd.cv.wait(lk, [] { return !g_cmd.q.empty() || g_quit.load(); });
            if (g_cmd.q.empty()) {
                if (g_quit.load()) break;
                continue;
            }
            line = g_cmd.q.front();
            g_cmd.q.pop();
        }
        if (line.find("\"gen\"") != std::string::npos) {
            bool cont = false;
            try { cont = run_gen(line); } catch (const std::exception& e) {
                ev("{\"ev\":\"error\",\"msg\":\"gen exception: %s\"}", json_escape(e.what()).c_str());
                cont = true;
            } catch (...) {
                ev("{\"ev\":\"error\",\"msg\":\"gen exception: unknown\"}");
                cont = true;
            }
            if (!cont) break;
        } else if (line.find("\"truncate\"") != std::string::npos) {
            int p = (int)jnum(line, "pos", g_pos);
            if (p < 0) p = 0;
            if (p > g_pos) p = g_pos;
            if (p > g_ctx) p = g_ctx;
            g_pos = p;
            while ((int)g_tok_hist.size() > p) g_tok_hist.pop_back();
            ev("{\"ev\":\"truncated\",\"pos\":%d}", g_pos);
        } else if (line.find("\"reset\"") != std::string::npos) {
            g_pos = 0;
            g_tok_hist.clear();
            ev("{\"ev\":\"reset\"}");
        } else if (line.find("\"load\"") != std::string::npos) {
            // model already loaded at startup
            ev("{\"ev\":\"loaded\",\"ms\":0,\"layers\":%d,\"batch\":%d,\"ctx\":%d}", g_layers, g_batch, g_ctx);
        } else if (line.find("\"status\"") != std::string::npos) {
            ev("{\"ev\":\"status\",\"layers\":%d,\"batch\":%d,\"ctx\":%d,\"pos\":%d,\"rss\":%ld}", g_layers, g_batch, g_ctx, g_pos, read_rss_kb());
        }
        if (g_quit.load()) break;
    }
    return 0;
}
