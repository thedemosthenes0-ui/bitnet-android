// npu_probe.cpp — in-app MediaTek NeuroPilot / Neuron Adapter NPU probe.
//
// Loads the system adapter (libneuronusdk_adapter.mtk.so) through the app's
// linker namespace, enumerates NPU devices, and runs typed FULLY_CONNECTED
// graphs on mtk-mdla to find which precision formats the NPU 990 accepts:
//   * FLOAT16 x FLOAT16 -> FLOAT16
//   * QUANT8_ASYMM x QUANT8_ASYMM -> QUANT8_ASYMM
//   * QUANT8_ASYMM_SIGNED x QUANT8_SYMM_PER_CHANNEL -> QUANT8_ASYMM_SIGNED
//   * QUANT16_SYMM       x QUANT8_SYMM_PER_CHANNEL -> QUANT16_SYMM   (A16W8)
//   * FLOAT16            x QUANT8_SYMM_PER_CHANNEL -> FLOAT16        (mixed)
// then measures real BitNet matmul shapes (M=1, K=2560, N=2560 / 6912 /
// 32768) for whichever formats work.

#include <jni.h>
#include <android/log.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <unwind.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <ctime>
#include <string>
#include <vector>

#define TAG "BitNetNPU"

static std::string g_log;
static FILE* g_trace = nullptr;
static bool g_with_q16 = false;
static std::string g_only;
static std::string g_adapterFilter;
static std::string g_cacheDir;

static bool want(const char* name) {
    return g_only.empty() || g_only == name;
}
static bool only(const char* name) {
    return !g_only.empty() && g_only == name;
}

static _Unwind_Reason_Code unwind_cb(struct _Unwind_Context* ctx, void* arg) {
    int fd = *(int*)arg;
    uintptr_t ip = _Unwind_GetIP(ctx);
    char b[64];
    int n = snprintf(b, sizeof(b), "  ip=%p%c", (void*)ip, 10);
    ssize_t w = write(fd, b, n); (void)w;
    return _URC_NO_REASON;
}

static void crash_handler(int sig, siginfo_t* info, void* /*ctx*/) {
    int fd = g_trace ? fileno(g_trace) : 1;
    if (fd >= 0) {
        char b[256];
        int n = snprintf(b, sizeof(b), "%c%c%cCRASH signal=%d code=%d addr=%p%c", 10, 10, 10, sig,
                         info ? info->si_code : 0, info ? info->si_addr : nullptr, 10);
        ssize_t w = write(fd, b, n); (void)w;
        _Unwind_Backtrace(unwind_cb, &fd);
    }
    _exit(128 + sig);
}

static void install_crash_handlers() {
    static char altstack[65536];
    stack_t ss; ss.ss_sp = altstack; ss.ss_size = sizeof(altstack); ss.ss_flags = 0;
    sigaltstack(&ss, nullptr);
    struct sigaction sa; memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = crash_handler;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigemptyset(&sa.sa_mask);
    int sigs[] = {SIGSEGV, SIGBUS, SIGILL, SIGABRT, SIGFPE};
    for (int s : sigs) sigaction(s, &sa, nullptr);
}

static void emit(const char* fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    g_log += buf;
    g_log += '\n';
    __android_log_print(ANDROID_LOG_INFO, TAG, "%s", buf);
    if (g_trace) {
        fputs(buf, g_trace);
        fputc(10, g_trace);
        fflush(g_trace);
    }
#ifdef BITNET_PROBE_MAIN
    fputs(buf, stdout);
    fputc('\n', stdout);
    fflush(stdout);
#endif
}

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static void log_mem(const char* tag) {
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256];
    long rss = -1, hwm = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) rss = atol(line + 6);
        if (strncmp(line, "VmHWM:", 6) == 0) hwm = atol(line + 6);
    }
    fclose(f);
    emit("MEM[%s] VmRSS=%ld kB VmHWM=%ld kB", tag, rss, hwm);
}

// ---------------------------------------------------------------------------
// Neuron Adapter API (NNAPI-like subset). Values from NeuronAdapter.h 8.x.
// ---------------------------------------------------------------------------
enum {
    N_FLOAT32 = 0,
    N_INT32 = 1,
    N_UINT32 = 2,
    N_TENSOR_FLOAT32 = 3,
    N_TENSOR_INT32 = 4,
    N_TENSOR_QUANT8_ASYMM = 5,
    N_BOOL = 6,
    N_TENSOR_QUANT16_SYMM = 7,
    N_TENSOR_FLOAT16 = 8,
    N_TENSOR_BOOL8 = 9,
    N_FLOAT16 = 10,
    N_TENSOR_QUANT8_SYMM_PER_CHANNEL = 11,
    N_TENSOR_QUANT16_ASYMM = 12,
    N_TENSOR_QUANT8_SYMM = 13,
    N_TENSOR_QUANT8_ASYMM_SIGNED = 14,
};

enum {
    N_FULLY_CONNECTED = 9,
    N_NO_ERROR = 0,
};

struct RuntimeVersion {
    uint8_t major;
    uint8_t minor;
    uint8_t patch;
};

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

struct Api {
    void* handle = nullptr;
    const char* loadedName = nullptr;

    int (*getVersion)(RuntimeVersion*) = nullptr;
    int (*getL1MemorySizeKb)(uint32_t*) = nullptr;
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
    int (*compCreate)(void*, void**) = nullptr;
    int (*compCreateForDevices)(void*, const void* const*, uint32_t, void**) = nullptr;
    int (*compFinish)(void*) = nullptr;
    void (*compFree)(void*) = nullptr;
    int (*compSetCaching)(void*, const char*, const uint8_t*) = nullptr;
    int (*compGetNetworkSize)(void*, size_t*) = nullptr;
    int (*compStoreNetwork)(void*, void*, size_t) = nullptr;
    int (*modelRestore)(void**, void**, const void*, size_t) = nullptr;
    int (*execCreate)(void*, void**) = nullptr;
    void (*execFree)(void*) = nullptr;
    int (*execSetInput)(void*, int32_t, const void*, const void*, size_t) = nullptr;
    int (*execSetOutput)(void*, int32_t, const void*, void*, size_t) = nullptr;
    int (*execCompute)(void*) = nullptr;
};

static bool load_symbols(Api& a) {
    void* h = a.handle;
#define LOAD(field, name)                                                        \
    do {                                                                         \
        a.field = reinterpret_cast<decltype(a.field)>(dlsym(h, name));           \
        if (!a.field) {                                                          \
            emit("  MISSING symbol %s", name);                                   \
            return false;                                                        \
        }                                                                        \
    } while (0)

    LOAD(getVersion, "Neuron_getVersion");
    LOAD(getL1MemorySizeKb, "Neuron_getL1MemorySizeKb");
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
    a.compCreate = reinterpret_cast<decltype(a.compCreate)>(dlsym(h, "NeuronCompilation_create"));
    LOAD(compFinish, "NeuronCompilation_finish");
    LOAD(compFree, "NeuronCompilation_free");
    a.compSetCaching = reinterpret_cast<decltype(a.compSetCaching)>(dlsym(h, "NeuronCompilation_setCaching"));
    a.compGetNetworkSize = reinterpret_cast<decltype(a.compGetNetworkSize)>(dlsym(h, "NeuronCompilation_getCompiledNetworkSize"));
    a.compStoreNetwork = reinterpret_cast<decltype(a.compStoreNetwork)>(dlsym(h, "NeuronCompilation_storeCompiledNetwork"));
    a.modelRestore = reinterpret_cast<decltype(a.modelRestore)>(dlsym(h, "NeuronModel_restoreFromCompiledNetwork"));
    LOAD(execCreate, "NeuronExecution_create");
    LOAD(execFree, "NeuronExecution_free");
    LOAD(execSetInput, "NeuronExecution_setInput");
    LOAD(execSetOutput, "NeuronExecution_setOutput");
    LOAD(execCompute, "NeuronExecution_compute");
#undef LOAD
    return true;
}

static uint16_t float_to_half(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t u = 0;
    memcpy(&u, &h, sizeof(u));
    return u;
}

static float half_to_float(uint16_t u) {
    __fp16 h = 0;
    memcpy(&h, &u, sizeof(h));
    return static_cast<float>(h);
}

static bool is_float_type(int32_t t) { return t == N_TENSOR_FLOAT16; }
static bool is_q8_type(int32_t t) {
    return t == N_TENSOR_QUANT8_ASYMM || t == N_TENSOR_QUANT8_ASYMM_SIGNED || t == N_TENSOR_QUANT8_SYMM;
}
static bool is_q16_type(int32_t t) { return t == N_TENSOR_QUANT16_SYMM; }

// ---------------------------------------------------------------------------
// FC test runner
// ---------------------------------------------------------------------------
struct FcSpec {
    const char* label;
    int32_t inType;
    int32_t wType;
    int32_t outType;
    int32_t biasType;
    uint32_t M, K, N;
    float sIn;
    float wScale;
    float sOut;
    int outScaleDiv;   // sOut = sIn * wScale * outScaleDiv (quant tests)
    bool perChannel;
    bool ternary;
    bool validate;
    int iters;
};

static bool run_fc(const Api& g, void* dev, const FcSpec& s, int* out_rc_compile = nullptr,
                   double* out_compile_ms = nullptr, double* out_min_ms = nullptr,
                   double* out_avg_ms = nullptr) {
    const uint32_t M = s.M, K = s.K, N = s.N;
    const bool inF = is_float_type(s.inType);
    const bool outF = is_float_type(s.outType);
    const bool inQ8s = (s.inType == N_TENSOR_QUANT8_ASYMM_SIGNED);
    const bool inQ8u = (s.inType == N_TENSOR_QUANT8_ASYMM);
    const bool inQ16 = is_q16_type(s.inType);
    const bool wF = is_float_type(s.wType);
    const bool wPerCh = (s.wType == N_TENSOR_QUANT8_SYMM_PER_CHANNEL);
    const bool wQ8u = (s.wType == N_TENSOR_QUANT8_ASYMM);
    const bool outQ8s = (s.outType == N_TENSOR_QUANT8_ASYMM_SIGNED);
    const bool outQ8u = (s.outType == N_TENSOR_QUANT8_ASYMM);

    if (s.perChannel && !wPerCh) { emit("bad spec perChannel"); return false; }

    const size_t inBytes = static_cast<size_t>(M) * K * (inF || inQ16 ? 2 : 1);
    const size_t wBytes = static_cast<size_t>(N) * K * (wF ? 2 : 1);
    const size_t outBytes = static_cast<size_t>(M) * N * (outF || is_q16_type(s.outType) ? 2 : 1);

    emit("TEST %-26s M=%u K=%u N=%u in=%d w=%d out=%d weights=%.1fMB",
         s.label, M, K, N, s.inType, s.wType, s.outType, wBytes / 1048576.0);

    // ---- allocate + fill weights ------------------------------------------
    std::vector<uint8_t> wbuf(wBytes, 0);
    std::vector<float> wscales(wPerCh ? N : 1, s.wScale);
    if (wF) {
        uint16_t* w = reinterpret_cast<uint16_t*>(wbuf.data());
        for (size_t i = 0; i < static_cast<size_t>(N) * K; ++i) {
            int t = static_cast<int>(i % 5) - 2;  // -2..2
            float v = s.ternary ? (t > 0 ? s.wScale : (t < 0 ? -s.wScale : 0.f)) : t * s.wScale;
            w[i] = float_to_half(v);
        }
    } else if (wPerCh) {
        int8_t* w = reinterpret_cast<int8_t*>(wbuf.data());
        for (size_t i = 0; i < static_cast<size_t>(N) * K; ++i) {
            if (s.ternary) {
                int32_t t = static_cast<int32_t>((i * 2654435761u) % 3);
                w[i] = static_cast<int8_t>(t == 0 ? -1 : (t == 1 ? 0 : 1));
            } else {
                w[i] = static_cast<int8_t>((static_cast<int32_t>((i * 2654435761u) % 253)) - 126);
            }
        }
    } else if (wQ8u) {
        uint8_t* w = reinterpret_cast<uint8_t*>(wbuf.data());
        for (size_t i = 0; i < static_cast<size_t>(N) * K; ++i) {
            int t = static_cast<int>((i * 2654435761u) % 3) - 1;  // -1,0,1
            w[i] = static_cast<uint8_t>(128 + t * 40);
        }
    } else {
        emit("  unsupported wType"); return false;
    }

    // ---- allocate + fill input -------------------------------------------
    std::vector<uint8_t> inbuf(inBytes, 0);
    if (inF) {
        uint16_t* x = reinterpret_cast<uint16_t*>(inbuf.data());
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t j = 0; j < K; ++j) {
                float v = static_cast<float>(static_cast<int>((j * 13 + m * 7) % 17) - 8) * 0.02f;
                x[static_cast<size_t>(m) * K + j] = float_to_half(v);
            }
    } else if (inQ8s) {
        int8_t* x = reinterpret_cast<int8_t*>(inbuf.data());
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t j = 0; j < K; ++j)
                x[static_cast<size_t>(m) * K + j] = static_cast<int8_t>(static_cast<int>((j * 37 + m * 11) % 201) - 100);
    } else if (inQ8u) {
        uint8_t* x = inbuf.data();
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t j = 0; j < K; ++j)
                x[static_cast<size_t>(m) * K + j] = static_cast<uint8_t>(128 + static_cast<int>((j * 37 + m * 11) % 201) - 100);
    } else if (inQ16) {
        int16_t* x = reinterpret_cast<int16_t*>(inbuf.data());
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t j = 0; j < K; ++j)
                x[static_cast<size_t>(m) * K + j] = static_cast<int16_t>(10 * (static_cast<int>((j * 37 + m * 11) % 201) - 100));
    } else {
        emit("  unsupported inType"); return false;
    }

    // ---- bias -------------------------------------------------------------
    const float biasScale = s.sIn * s.wScale;
    std::vector<uint8_t> bbuf(static_cast<size_t>(N) * (is_float_type(s.biasType) ? 2 : 4), 0);
    if (is_float_type(s.biasType)) {
        uint16_t* b = reinterpret_cast<uint16_t*>(bbuf.data());
        for (uint32_t n = 0; n < N; ++n) b[n] = float_to_half(0.0f);
    } else {
        int32_t* b = reinterpret_cast<int32_t*>(bbuf.data());
        for (uint32_t n = 0; n < N; ++n) b[n] = 0;
    }

    // ---- decode helper for output ----------------------------------------
    const float sOut = (inF || outF) ? 0.0f : (s.sOut > 0.0f ? s.sOut : s.sIn * s.wScale * static_cast<float>(s.outScaleDiv));
    const int32_t outZp = outQ8u ? 128 : 0;
    const int32_t inZp = inQ8u ? 128 : 0;
    const int32_t wZp = wQ8u ? 128 : 0;

    // ---- build model ------------------------------------------------------
    void* model = nullptr;
    int rc = 0;
    auto R = [&](const char* what, int r) {
        if (r != 0) emit("  %s rc=%d", what, r);
        return r;
    };
    R("modelCreate", g.modelCreate(&model));
    uint32_t dIn[2] = {M, K}, dW[2] = {N, K}, dB[1] = {N}, dOut[2] = {M, N};
    OperandType tIn{s.inType, 2, dIn, inF ? 0.f : s.sIn, inF ? 0 : inZp};
    OperandType tW{s.wType, 2, dW, wF ? 0.f : (wQ8u ? s.wScale : 0.f), wF ? 0 : wZp};
    OperandType tB{s.biasType, 1, dB, is_float_type(s.biasType) ? 0.f : biasScale, 0};
    OperandType tAct{N_INT32, 0, nullptr, 0.f, 0};
    OperandType tOut{s.outType, 2, dOut, outF ? 0.f : sOut, outF ? 0 : outZp};

    R("addOperand in", g.modelAddOperand(model, &tIn));
    R("addOperand w", g.modelAddOperand(model, &tW));
    R("addOperand b", g.modelAddOperand(model, &tB));
    R("addOperand act", g.modelAddOperand(model, &tAct));
    R("addOperand out", g.modelAddOperand(model, &tOut));

    R("setValue w", g.modelSetOperandValue(model, 1, wbuf.data(), wBytes));
    R("setValue b", g.modelSetOperandValue(model, 2, bbuf.data(), bbuf.size()));
    int32_t relu = 0;
    R("setValue act", g.modelSetOperandValue(model, 3, &relu, sizeof(relu)));
    if (wPerCh) {
        SymmPerChannelQuantParams pc{0, N, wscales.data()};
        R("setSymmPerChannel w", g.modelSetSymmPerChannel(model, 1, &pc));
    }

    uint32_t ins[4] = {0, 1, 2, 3}, outs[1] = {4};
    R("addOperation FC", g.modelAddOperation(model, N_FULLY_CONNECTED, 4, ins, 1, outs));
    uint32_t modelIn[1] = {0}, modelOut[1] = {4};
    R("identifyIO", g.modelIdentifyIO(model, 1, modelIn, 1, modelOut));
    rc = R("modelFinish", g.modelFinish(model));
    if (rc != 0) { g.modelFree(model); return false; }

    void* comp = nullptr;
    const void* devs[1] = {dev};
    double t0 = now_ms();
    if (dev) {
        rc = R("compilationCreateForDevices", g.compCreateForDevices(model, devs, 1, &comp));
    } else if (g.compCreate) {
        rc = R("compilationCreate(default)", g.compCreate(model, &comp));
    } else {
        emit("  no compCreate symbol and no device");
        rc = -1;
    }
    if (rc == 0) rc = R("compilationFinish", g.compFinish(comp));
    double compileMs = now_ms() - t0;
    if (rc != 0) {
        emit("  RESULT %s: COMPILE FAILED rc=%d", s.label, rc);
        if (out_rc_compile) *out_rc_compile = rc;
        if (out_compile_ms) *out_compile_ms = compileMs;
        if (comp) g.compFree(comp);
        g.modelFree(model);
        return false;
    }
    emit("  compile ok in %.1f ms", compileMs);

    // ---- execute (model must stay alive while the compilation uses it) ----
    std::vector<uint8_t> outbuf(outBytes, 0);
    void* exec = nullptr;
    emit("  step: executionCreate");
    rc = R("executionCreate", g.execCreate(comp, &exec));
    if (rc == 0) { emit("  step: setInput"); rc = R("setInput", g.execSetInput(exec, 0, nullptr, inbuf.data(), inBytes)); }
    if (rc == 0) { emit("  step: setOutput"); rc = R("setOutput", g.execSetOutput(exec, 0, nullptr, outbuf.data(), outBytes)); }
    double best = 1e30, total = 0.0;
    int runs = 0;
    if (rc == 0) {
        for (int it = 0; it < s.iters; ++it) {
            double t = now_ms();
            int r = g.execCompute(exec);
            double dt = now_ms() - t;
            if (r != 0) { rc = r; R("execCompute", r); break; }
            if (it > 0) { total += dt; ++runs; if (dt < best) best = dt; }
        }
    }
    if (exec) { emit("  step: execFree"); g.execFree(exec); }
    if (rc != 0) {
        emit("  RESULT %s: EXEC FAILED rc=%d", s.label, rc);
        g.modelFree(model);
        g.compFree(comp);
        return false;
    }
    double avgMs = runs ? total / runs : 0.0;
    double gops = best < 1e29 ? (2.0 * M * K * N) / (best * 1e6) : 0.0;
    emit("  exec ok: min=%.2f ms avg=%.2f ms (%d runs) -> %.1f GOPS (M=%u K=%u N=%u)",
         best, avgMs, runs, gops, M, K, N);
    if (out_rc_compile) *out_rc_compile = 0;
    if (out_compile_ms) *out_compile_ms = compileMs;
    if (out_min_ms) *out_min_ms = best;
    if (out_avg_ms) *out_avg_ms = avgMs;

    // ---- validate a sample of outputs -------------------------------------
    if (s.validate) {
        emit("  step: validate");
        double maxAbs = 0.0, sumAbs = 0.0, maxLsbs = 0.0;
        int cnt = 0;
        uint32_t rows = std::min<uint32_t>(M, 2);
        uint32_t cols = N;
        for (uint32_t m = 0; m < rows; ++m) {
            for (uint32_t n = 0; n < cols; ++n) {
                double acc = 0.0;  // in raw integer/float domain
                for (uint32_t j = 0; j < K; ++j) {
                    size_t idxIn = static_cast<size_t>(m) * K + j;
                    size_t idxW = static_cast<size_t>(n) * K + j;
                    if (inF) {
                        float x = half_to_float(reinterpret_cast<uint16_t*>(inbuf.data())[idxIn]);
                        float w = wPerCh
                                ? static_cast<float>(reinterpret_cast<const int8_t*>(wbuf.data())[idxW])
                                : half_to_float(reinterpret_cast<uint16_t*>(wbuf.data())[idxW]);
                        acc += static_cast<double>(x) * w;
                    } else if (inQ8s) {
                        int x = reinterpret_cast<int8_t*>(inbuf.data())[idxIn];
                        int w = wPerCh ? reinterpret_cast<int8_t*>(wbuf.data())[idxW]
                                       : (int)reinterpret_cast<uint8_t*>(wbuf.data())[idxW] - 128;
                        acc += static_cast<double>(x) * w;
                    } else if (inQ8u) {
                        int x = (int)inbuf[idxIn] - 128;
                        int w = (int)wbuf[idxW] - 128;
                        acc += static_cast<double>(x) * w;
                    } else if (inQ16) {
                        int x = reinterpret_cast<int16_t*>(inbuf.data())[idxIn];
                        int w = reinterpret_cast<int8_t*>(wbuf.data())[idxW];
                        acc += static_cast<double>(x) * w;
                    }
                }
                double got, expect;
                if (inF) {
                    got = half_to_float(reinterpret_cast<uint16_t*>(outbuf.data())[static_cast<size_t>(m) * N + n]);
                    expect = acc * (wPerCh ? static_cast<double>(s.wScale) : 1.0);
                } else if (outQ8s) {
                    int q = reinterpret_cast<int8_t*>(outbuf.data())[static_cast<size_t>(m) * N + n];
                    got = (q - outZp) * (double)sOut;
                    expect = acc * (double)s.sIn * (double)s.wScale;
                    double lsb = std::fabs(got - expect) / sOut;
                    if (lsb > maxLsbs) maxLsbs = lsb;
                } else if (outQ8u) {
                    int q = outbuf[static_cast<size_t>(m) * N + n];
                    got = (q - outZp) * (double)sOut;
                    expect = acc * (double)s.sIn * (double)s.wScale;
                    double lsb = std::fabs(got - expect) / sOut;
                    if (lsb > maxLsbs) maxLsbs = lsb;
                } else if (is_q16_type(s.outType)) {
                    int q = reinterpret_cast<int16_t*>(outbuf.data())[static_cast<size_t>(m) * N + n];
                    got = q * (double)sOut;
                    expect = acc * (double)s.sIn * (double)s.wScale;
                    double lsb = std::fabs(got - expect) / sOut;
                    if (lsb > maxLsbs) maxLsbs = lsb;
                } else {
                    got = 0; expect = 0;
                }
                double err = std::fabs(got - expect);
                if (err > maxAbs) maxAbs = err;
                sumAbs += err;
                ++cnt;
            }
        }
        emit("  validate: samples=%d meanAbsErr=%.6g maxAbsErr=%.6g maxErrInOutputLSB=%.3f",
             cnt, cnt ? sumAbs / cnt : 0.0, maxAbs, maxLsbs);
        // show a few values
        for (uint32_t n = 0; n < std::min<uint32_t>(N, 3); ++n) {
            emit("    out[0][%u] = %.6g", n, [&]() -> double {
                if (inF) return half_to_float(reinterpret_cast<uint16_t*>(outbuf.data())[n]);
                if (outQ8s) return reinterpret_cast<int8_t*>(outbuf.data())[n] * (double)sOut;
                if (outQ8u) return (outbuf[n] - 128) * (double)sOut;
                if (is_q16_type(s.outType)) return reinterpret_cast<int16_t*>(outbuf.data())[n] * (double)sOut;
                return 0.0;
            }());
        }
    }

    emit("  step: modelFree + compFree");
    g.modelFree(model);
    g.compFree(comp);
    return true;
}

// ---------------------------------------------------------------------------
// Compiled-network caching / restore test (fp16_perch 2560x2560)
// ---------------------------------------------------------------------------
static void run_cache_test(const Api& g, void* dev) {
    if (!g.compSetCaching || !g.compGetNetworkSize || !g.compStoreNetwork || !g.modelRestore) {
        emit("CACHE: caching symbols missing"); return;
    }
    std::string dir = g_cacheDir.empty() ? "/data/local/tmp/npu_cache" : g_cacheDir;
    mkdir(dir.c_str(), 0700);
    emit("CACHE: dir=%s", dir.c_str());
    const uint32_t M = 1, K = 2560, N = 2560;
    const size_t wBytes = static_cast<size_t>(K) * N;
    std::vector<int8_t> w(wBytes);
    for (size_t i = 0; i < wBytes; ++i) {
        int32_t t = static_cast<int32_t>((i * 2654435761u) % 3);
        w[i] = static_cast<int8_t>(t == 0 ? -1 : (t == 1 ? 0 : 1));
    }
    std::vector<float> wsc(N, 0.02f);
    std::vector<uint16_t> in(K), out(N, 0);
    for (uint32_t j = 0; j < K; ++j)
        in[j] = float_to_half(static_cast<float>(static_cast<int>((j * 13) % 17) - 8) * 0.02f);

    auto build_model = [&]() -> void* {
        void* model = nullptr;
        g.modelCreate(&model);
        uint32_t dIn[2] = {M, K}, dW[2] = {N, K}, dB[1] = {N}, dOut[2] = {M, N};
        OperandType tIn{N_TENSOR_FLOAT16, 2, dIn, 0.f, 0};
        OperandType tW{N_TENSOR_QUANT8_SYMM_PER_CHANNEL, 2, dW, 0.f, 0};
        OperandType tB{N_TENSOR_FLOAT16, 1, dB, 0.f, 0};
        OperandType tOut{N_TENSOR_FLOAT16, 2, dOut, 0.f, 0};
        g.modelAddOperand(model, &tIn); g.modelAddOperand(model, &tW);
        g.modelAddOperand(model, &tB); g.modelAddOperand(model, &tOut);
        g.modelSetOperandValue(model, 1, w.data(), wBytes);
        std::vector<uint16_t> b(N, 0);
        g.modelSetOperandValue(model, 2, b.data(), N * 2);
        SymmPerChannelQuantParams pc{0, N, wsc.data()};
        g.modelSetSymmPerChannel(model, 1, &pc);
        uint32_t ins[3] = {0, 1, 2}, outs[1] = {3};
        g.modelAddOperation(model, N_FULLY_CONNECTED, 3, ins, 1, outs);
        uint32_t mi[1] = {0}, mo[1] = {3};
        g.modelIdentifyIO(model, 1, mi, 1, mo);
        int rc = g.modelFinish(model);
        if (rc != 0) emit("CACHE: modelFinish rc=%d", rc);
        return model;
    };
    auto compile_cached = [&](uint8_t tokenByte, const char* label) -> void* {
        void* model = build_model();
        void* comp = nullptr;
        const void* devs[1] = {dev};
        double t0 = now_ms();
        int rc = g.compCreateForDevices(model, devs, 1, &comp);
        uint8_t token[32]; memset(token, tokenByte, 32);
        int rc2 = comp ? g.compSetCaching(comp, dir.c_str(), token) : -1;
        int rc3 = (comp && rc == 0) ? g.compFinish(comp) : -1;
        emit("CACHE[%s]: create rc=%d setCaching rc=%d finish rc=%d time=%.1f ms",
             label, rc, rc2, rc3, now_ms() - t0);
        g.modelFree(model);
        return (rc3 == 0) ? comp : nullptr;
    };

    void* comp1 = compile_cached(0xA5, "first");
    if (comp1) {
        size_t nsz = 0;
        int rcg = g.compGetNetworkSize(comp1, &nsz);
        emit("CACHE: getCompiledNetworkSize rc=%d size=%zu (%.1f MB)", rcg, nsz, nsz / 1048576.0);
        if (rcg == 0 && nsz > 0) {
            std::vector<uint8_t> buf(nsz);
            int rcs = g.compStoreNetwork(comp1, buf.data(), nsz);
            emit("CACHE: storeCompiledNetwork rc=%d", rcs);
            if (rcs == 0) {
                std::string path = dir + "/probe_net.bin";
                FILE* f = fopen(path.c_str(), "wb");
                if (f) { fwrite(buf.data(), 1, nsz, f); fclose(f); emit("CACHE: wrote %s", path.c_str()); }
                void* model2 = nullptr; void* comp2 = nullptr;
                double t0 = now_ms();
                int rcr = g.modelRestore(&model2, &comp2, buf.data(), nsz);
                emit("CACHE: restoreFromCompiledNetwork rc=%d model=%p comp=%p time=%.1f ms",
                     rcr, model2, comp2, now_ms() - t0);
                if (rcr == 0 && comp2) {
                    void* exec = nullptr;
                    int rce = g.execCreate(comp2, &exec);
                    emit("CACHE: restored execCreate rc=%d", rce);
                    if (rce == 0) {
                        int r1 = g.execSetInput(exec, 0, nullptr, in.data(), K * 2);
                        int r2 = g.execSetOutput(exec, 0, nullptr, out.data(), N * 2);
                        double t1 = now_ms();
                        int rcc = g.execCompute(exec);
                        emit("CACHE: restored setInput=%d setOutput=%d compute=%d time=%.2f ms", r1, r2, rcc, now_ms() - t1);
                        for (int n = 0; n < 3; ++n) {
                            double ref = 0.0;
                            for (uint32_t j = 0; j < K; ++j)
                                ref += static_cast<double>(half_to_float(in[j])) * w[static_cast<size_t>(n) * K + j] * 0.02;
                            emit("CACHE: restored out[0][%d]=%.6g ref=%.6g", n,
                                 static_cast<double>(half_to_float(out[n])), ref);
                        }
                    }
                    if (exec) g.execFree(exec);
                    if (comp2) g.compFree(comp2);
                    if (model2) g.modelFree(model2);
                }
            }
        }
        g.compFree(comp1);
    }
    void* comp2 = compile_cached(0xA5, "second_same_token");
    if (comp2) {
        size_t nsz2 = 0;
        g.compGetNetworkSize(comp2, &nsz2);
        emit("CACHE: second compiled size=%zu (getSize may fail on restored)", nsz2);
        g.compFree(comp2);
    }
    void* comp3 = compile_cached(0x5A, "fresh_other_token");
    if (comp3) g.compFree(comp3);
}

// ---------------------------------------------------------------------------
// v0.9: memory footprint of compiled networks + cache variants
// ---------------------------------------------------------------------------
static void read_status_kb(long& rss, long& hwm) {
    rss = hwm = -1;
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) rss = atol(line + 6);
        if (strncmp(line, "VmHWM:", 6) == 0) hwm = atol(line + 6);
    }
    fclose(f);
}
static void memlog(const char* tag, long baseKb) {
    long r = -1, h = -1;
    read_status_kb(r, h);
    emit("MEM2[%s] VmRSS=%ld kB VmHWM=%ld kB delta=%+ld kB", tag, r, h, r - baseKb);
}

struct HeldNet { void* model = nullptr; void* comp = nullptr; void* exec = nullptr; };

// Builds a 1xK -> N fp16 FC (weights fp16 or int8 per-channel), compiles it on dev.
// If cacheDir != nullptr, calls NeuronCompilation_setCaching(comp, cacheDir, token32).
// Frees model after compile when keepModel=false. Returns comp (nullptr on failure).
static void* build_fc_net(const Api& g, void* dev, uint32_t K, uint32_t N, bool int8w,
                          bool keepModel, HeldNet* outHeld, const char* cacheDir,
                          const uint8_t* token32, const char* label, int* outFinishRc = nullptr) {
    if (outHeld) { outHeld->model = nullptr; outHeld->comp = nullptr; outHeld->exec = nullptr; }
    if (outFinishRc) *outFinishRc = -99;
    void* model = nullptr;
    int rc = g.modelCreate(&model);
    if (rc != 0) { emit("NET[%s]: modelCreate rc=%d", label, rc); return nullptr; }
    uint32_t dIn[2] = {1, K}, dW[2] = {N, K}, dB[1] = {N}, dOut[2] = {1, N};
    OperandType tIn{N_TENSOR_FLOAT16, 2, dIn, 0.f, 0};
    OperandType tW{int8w ? N_TENSOR_QUANT8_SYMM_PER_CHANNEL : N_TENSOR_FLOAT16, 2, dW, 0.f, 0};
    OperandType tB{N_TENSOR_FLOAT16, 1, dB, 0.f, 0};
    OperandType tAct{N_INT32, 0, nullptr, 0.f, 0};
    OperandType tOut{N_TENSOR_FLOAT16, 2, dOut, 0.f, 0};
    g.modelAddOperand(model, &tIn);
    g.modelAddOperand(model, &tW);
    g.modelAddOperand(model, &tB);
    g.modelAddOperand(model, &tAct);
    g.modelAddOperand(model, &tOut);
    if (int8w) {
        std::vector<int8_t> w(static_cast<size_t>(K) * N);
        for (size_t i = 0; i < w.size(); ++i)
            w[i] = static_cast<int8_t>(static_cast<int32_t>((i * 2654435761u) % 3) - 1);
        std::vector<float> wsc(N, 0.02f);
        g.modelSetOperandValue(model, 1, w.data(), w.size());
        SymmPerChannelQuantParams pc{0, N, wsc.data()};
        g.modelSetSymmPerChannel(model, 1, &pc);
    } else {
        std::vector<uint16_t> w(static_cast<size_t>(K) * N);
        for (size_t i = 0; i < w.size(); ++i)
            w[i] = float_to_half(static_cast<float>(static_cast<int>((i * 2654435761u) % 5) - 2) * 0.02f);
        g.modelSetOperandValue(model, 1, w.data(), w.size() * 2);
    }
    {
        std::vector<uint16_t> b(N, 0);
        g.modelSetOperandValue(model, 2, b.data(), b.size() * 2);
    }
    int32_t relu = 0;
    g.modelSetOperandValue(model, 3, &relu, sizeof(relu));
    uint32_t ins[4] = {0, 1, 2, 3}, outs[1] = {4};
    g.modelAddOperation(model, N_FULLY_CONNECTED, 4, ins, 1, outs);
    uint32_t mi[1] = {0}, mo[1] = {4};
    g.modelIdentifyIO(model, 1, mi, 1, mo);
    int rmf = g.modelFinish(model);
    if (rmf != 0) {
        emit("NET[%s]: modelFinish rc=%d K=%u N=%u", label, rmf, K, N);
        g.modelFree(model);
        return nullptr;
    }
    void* comp = nullptr;
    const void* devs[1] = {dev};
    double t0 = now_ms();
    int rcc = g.compCreateForDevices(model, devs, 1, &comp);
    int rcs = -1;
    if (rcc == 0) {
        if (cacheDir) rcs = g.compSetCaching(comp, cacheDir, token32);
        int rcf = g.compFinish(comp);
        if (outFinishRc) *outFinishRc = rcf;
        if (rcf != 0) {
            emit("NET[%s]: compile FAILED create=%d setCaching=%d finish=%d time=%.1f ms (K=%u N=%u int8w=%d)",
                 label, rcc, rcs, rcf, now_ms() - t0, K, N, int8w ? 1 : 0);
            g.compFree(comp);
            g.modelFree(model);
            return nullptr;
        }
        emit("NET[%s]: compiled create=%d setCaching=%d finish=0 time=%.1f ms (K=%u N=%u int8w=%d)",
             label, rcc, rcs, now_ms() - t0, K, N, int8w ? 1 : 0);
    } else {
        emit("NET[%s]: compCreate rc=%d", label, rcc);
        g.modelFree(model);
        return nullptr;
    }
    if (!keepModel) {
        g.modelFree(model);
        model = nullptr;
    }
    if (outHeld) { outHeld->model = model; outHeld->comp = comp; }
    return comp;
}

static void run_mem_test(const Api& g, void* dev) {
    long base = 0, h = 0;
    read_status_kb(base, h);
    emit("MEMTEST baseline VmRSS=%ld kB VmHWM=%ld kB", base, h);

    // (1) does a compiled network still work after its model is freed?
    {
        HeldNet n;
        void* comp = build_fc_net(g, dev, 2560, 3840, true, true, &n, nullptr, nullptr, "qkv_keepmodel");
        memlog("qkv compiled (model+comp)", base);
        if (comp) {
            int re = g.execCreate(comp, &n.exec);
            std::vector<uint16_t> in(2560, 0), out(3840, 0);
            int r1 = g.execSetInput(n.exec, 0, nullptr, in.data(), in.size() * 2);
            int r2 = g.execSetOutput(n.exec, 0, nullptr, out.data(), out.size() * 2);
            double t = now_ms();
            int r3 = g.execCompute(n.exec);
            emit("MEMTEST qkv exec: create=%d setIn=%d setOut=%d compute=%d time=%.2f ms",
                 re, r1, r2, r3, now_ms() - t);
            memlog("qkv +exec", base);
            if (n.exec) g.execFree(n.exec);
            g.compFree(comp);
            if (n.model) g.modelFree(n.model);
        }
        memlog("qkv all freed", base);
    }

    // (2) one full BitNet layer of compiled networks (qkv, o, gateup, down)
    {
        const uint32_t ks[4] = {2560, 2560, 2560, 6912};
        const uint32_t ns[4] = {3840, 2560, 13824, 2560};
        const char* names[4] = {"qkv 2560x3840", "o 2560x2560", "gateup 2560x13824", "down 6912x2560"};
        HeldNet layer[4];
        int ok = 0;
        for (int i = 0; i < 4; ++i) {
            char tag[64]; snprintf(tag, sizeof(tag), "compile_l%d", i);
            void* comp = build_fc_net(g, dev, ks[i], ns[i], true, true, &layer[i], nullptr, nullptr, tag);
            if (comp) {
                if (g.execCreate(comp, &layer[i].exec) != 0) layer[i].exec = nullptr;
                ++ok;
            }
            char tag2[96]; snprintf(tag2, sizeof(tag2), "layer[%d] %s", i, names[i]);
            memlog(tag2, base);
        }
        long r = 0, hw = 0;
        read_status_kb(r, hw);
        long delta = r - base;
        emit("MEMTEST one-layer delta=%+ld kB (%d/4 nets) -> 30 layers projected %+ld kB = %.2f GB; lm_head separately",
             delta, ok, delta * 30, delta * 30.0 / 1048576.0);
        long steady = r;
        for (int i = 0; i < 4; ++i) {
            if (layer[i].exec) g.execFree(layer[i].exec);
            if (layer[i].comp) g.compFree(layer[i].comp);
            if (layer[i].model) g.modelFree(layer[i].model);
        }
        long r2 = 0; read_status_kb(r2, hw);
        emit("MEMTEST layer freed: VmRSS=%ld kB (was %ld)", r2, steady);
    }

    // (3) lm_head standalone
    {
        HeldNet lm;
        void* comp = build_fc_net(g, dev, 2560, 128256, true, true, &lm, nullptr, nullptr, "lmhead");
        if (comp && g.execCreate(comp, &lm.exec) == 0) {
            std::vector<uint16_t> in(2560, 0), out(128256, 0);
            g.execSetInput(lm.exec, 0, nullptr, in.data(), in.size() * 2);
            g.execSetOutput(lm.exec, 0, nullptr, out.data(), out.size() * 2);
            for (int i = 0; i < 3; ++i) {
                double t = now_ms();
                int rc = g.execCompute(lm.exec);
                emit("MEMTEST lmhead exec %d rc=%d %.2f ms", i, rc, now_ms() - t);
            }
            long r = 0, hw = 0; read_status_kb(r, hw);
            emit("MEMTEST lmhead compiled+exec delta=%+ld kB (%.1f MB)", r - base, (r - base) / 1024.0);
            g.execFree(lm.exec);
        }
        if (comp) g.compFree(comp);
        if (lm.model) g.modelFree(lm.model);
        memlog("lmhead freed", base);
    }
    log_mem("memtest end");
}

static void run_cache_variants(const Api& g, void* dev) {
    if (!g.compSetCaching || !g.compGetNetworkSize || !g.compStoreNetwork || !g.modelRestore) {
        emit("CACHEV: caching symbols missing"); return;
    }
    std::string dir = g_cacheDir.empty() ? "/data/local/tmp/npu_cache" : g_cacheDir;
    mkdir(dir.c_str(), 0700);
    std::string dirSub = dir + "/sub";
    mkdir(dirSub.c_str(), 0700);
    emit("CACHEV: dir=%s", dir.c_str());
    auto tok = [](const char* s) { std::vector<uint8_t> v(32, 0); memcpy(v.data(), s, strlen(s) > 32 ? 32 : strlen(s)); return v; };
    uint8_t zeroTok[32]; memset(zeroTok, 0, 32);
    struct V { const char* label; uint32_t K, N; bool int8w; const char* dir; const char* tok; bool useCache; };
    const V vs[] = {
        {"fp16_512_ascii",       512,  256,  false, nullptr, nullptr, false}, // control, no cache
        {"fp16_512_ascii_c",     512,  256,  false, "d", "bitnet-probe-cache-token-0000001", true},
        {"fp16_512_zerotok_c",   512,  256,  false, "d", nullptr, true},
        {"perch_512_ascii_c",    512,  256,  true,  "d", "bitnet-probe-cache-token-0000002", true},
        {"perch_2560_ascii_c",   2560, 2560, true,  "d", "bitnet-probe-cache-token-0000003", true},
        {"perch_2560_subdir_c",  2560, 2560, true,  "s", "bitnet-probe-cache-token-0000004", true},
        {"perch_2560_nocache",   2560, 2560, true,  nullptr, nullptr, false},
    };
    void* held = nullptr; void* heldModel = nullptr; const char* heldLabel = nullptr;
    for (const V& v : vs) {
        const char* d = v.dir ? (v.dir[0] == 's' ? dirSub.c_str() : dir.c_str()) : nullptr;
        const uint8_t* t = nullptr;
        std::vector<uint8_t> tv; // keep token alive for the call
        if (v.dir) {
            if (v.tok) {
                tv.assign(32, 0);
                memcpy(tv.data(), v.tok, strlen(v.tok) > 32 ? 32 : strlen(v.tok));
                t = tv.data();
            } else {
                t = zeroTok;
            }
        } else {
            t = nullptr;
        }
        int frc = -99;
        HeldNet hv;
        void* comp = build_fc_net(g, dev, v.K, v.N, v.int8w, true, &hv, v.useCache ? d : nullptr, t, v.label, &frc);
        if (comp && !held && v.useCache) { held = comp; heldModel = hv.model; heldLabel = v.label; comp = nullptr; }
        else if (comp) { g.compFree(comp); if (hv.model) g.modelFree(hv.model); }
        if (held) break; // first success: run store/restore test below
    }
    if (!held) { emit("CACHEV: no variant produced a cached compilation"); return; }
    size_t nsz = 0;
    int rcg = g.compGetNetworkSize(held, &nsz);
    emit("CACHEV[%s]: getCompiledNetworkSize rc=%d size=%zu (%.1f MB)", heldLabel, rcg, nsz, nsz / 1048576.0);
    if (rcg == 0 && nsz > 0) {
        std::vector<uint8_t> buf(nsz);
        int rcs = g.compStoreNetwork(held, buf.data(), nsz);
        emit("CACHEV: storeCompiledNetwork rc=%d", rcs);
        if (rcs == 0) {
            void* model2 = nullptr; void* comp2 = nullptr;
            double t0 = now_ms();
            int rcr = g.modelRestore(&model2, &comp2, buf.data(), nsz);
            emit("CACHEV: restore rc=%d model=%p comp=%p time=%.1f ms", rcr, model2, comp2, now_ms() - t0);
            if (rcr == 0 && comp2) {
                void* exec = nullptr;
                int rce = g.execCreate(comp2, &exec);
                emit("CACHEV: restored execCreate rc=%d", rce);
                if (rce == 0) {
                    std::vector<uint16_t> in(2560, 0), out(2560, 0);
                    int r1 = g.execSetInput(exec, 0, nullptr, in.data(), in.size() * 2);
                    int r2 = g.execSetOutput(exec, 0, nullptr, out.data(), out.size() * 2);
                    double t1 = now_ms();
                    int rcc = g.execCompute(exec);
                    emit("CACHEV: restored compute rc=%d time=%.2f ms (set=%d,%d out0=%.6g)",
                         rcc, now_ms() - t1, r1, r2, static_cast<double>(half_to_float(out[0])));
                }
                if (exec) g.execFree(exec);
                if (comp2) g.compFree(comp2);
                if (model2) g.modelFree(model2);
            }
        }
    }
    g.compFree(held);
    if (heldModel) g.modelFree(heldModel);
}

// ---------------------------------------------------------------------------
// Main probe
// ---------------------------------------------------------------------------
static void run_probe() {
    log_mem("start");
    emit("=== BitNet NPU Probe (MT6993 / Dimensity 9500) ===");

    // NeuroPilot magic number: tells which usdk adapter variant the platform expects
    // (NP10 -> .10, NeuronService -> .9, else default).
    {
        void* su = dlopen("libneuron_sys_util.mtk.so", RTLD_NOW | RTLD_LOCAL);
        if (!su) su = dlopen("/system_ext/lib64/libneuron_sys_util.mtk.so", RTLD_NOW | RTLD_LOCAL);
        if (su) {
            typedef int (*MagicFn)(int32_t*);
            MagicFn fn = reinterpret_cast<MagicFn>(dlsym(su, "NeuronService_getNeuroPilotMagicNumber"));
            int32_t magic = -999;
            int rc = fn ? fn(&magic) : -1;
            emit("libneuron_sys_util: NeuroPilotMagicNumber=%d (rc=%d, fn=%s)", magic, rc, fn ? "yes" : "no");
        } else {
            emit("libneuron_sys_util: dlopen failed: %s", dlerror());
        }
    }

    // 1. dlopen attempts + per-adapter enumeration
    const char* candidates[] = {
        "libneuronusdk_adapter.mtk.so",
        "libneuronusdk_adapter.10.mtk.so",
        "libneuronusdk_adapter.9.mtk.so",
        "libneuronusdk_adapter.11.mtk.so",
        "libneuronusdk_adapter.12.mtk.so",
        "/system_ext/lib64/libneuronusdk_adapter.mtk.so",
        "/system_ext/lib64/libneuronusdk_adapter.10.mtk.so",
        "/system_ext/lib64/libneuronusdk_adapter.9.mtk.so",
        "libneuron_runtime.so",
        "/vendor/lib64/libneuron_runtime.so",
    };
    Api api;
    void* mdla = nullptr;
    std::string mdlaName;
    std::vector<void*> tried;
    for (const char* name : candidates) {
        if (!g_adapterFilter.empty() && !strstr(name, g_adapterFilter.c_str())) continue;
        dlerror();
        void* h = dlopen(name, RTLD_NOW | RTLD_GLOBAL);
        if (!h) {
            const char* e = dlerror();
            emit("dlopen(%s) -> FAIL: %s", name, e ? e : "?");
            continue;
        }
        emit("dlopen(%s) -> OK", name);
        if (!strstr(name, "adapter")) continue;
        bool dup = false;
        for (void* t : tried) if (t == h) dup = true;
        if (dup) { emit("  (same handle, skip)"); continue; }
        tried.push_back(h);

        Api cand; cand.handle = h; cand.loadedName = name;
        if (!load_symbols(cand)) { emit("  [%s] symbols missing", name); continue; }
        RuntimeVersion v{0, 0, 0};
        int rc = cand.getVersion(&v);
        uint32_t l1 = 0;
        cand.getL1MemorySizeKb(&l1);
        uint32_t nd = 0;
        rc = cand.getDeviceCount(&nd);
        emit("ADAPTER %s -> version %u.%u.%u L1=%u kB devices=%u (rc=%d)",
             name, v.major, v.minor, v.patch, l1, nd, rc);
        if (nd > 0) {
            for (uint32_t i = 0; i < nd; ++i) {
                void* d = nullptr;
                const char* nm = "?";
                int r1 = cand.getDevice(i, &d);
                int r2 = r1 == 0 ? cand.deviceGetName(d, &nm) : -1;
                emit("  device[%u] name=%s (rc=%d,%d)", i, nm ? nm : "?", r1, r2);
                if (r2 == 0 && nm && strstr(nm, "mdla") && !mdla) {
                    mdla = d;
                    mdlaName = nm;
                    api = cand;
                }
            }
        }
        if (!api.handle) api = cand;  // keep first working adapter for default-device try
    }
    if (!api.handle) {
        emit("RESULT: no neuronusdk adapter library loadable from this app");
        return;
    }
    emit("using adapter: %s", api.loadedName);
    if (mdla) emit("target device: %s", mdlaName.c_str());
    else emit("no mdla device enumerated; will try default-device NeuronCompilation_create");

    const bool dflt = g_only.empty();
    struct Shape { const char* label; uint32_t M, K, N; int iters; };

    // --- fp16_perch small validation (default + --only fp16_perch) ---
    if (dflt || only("fp16_perch")) {
        FcSpec s{"fp16_perch_512x256", N_TENSOR_FLOAT16, N_TENSOR_QUANT8_SYMM_PER_CHANNEL,
                 N_TENSOR_FLOAT16, N_TENSOR_FLOAT16,
                 1, 512, 256, 0.02f, 0.02f, 0.f, 0, true, true, true, 5};
        run_fc(api, mdla, s);
    }

    // --- real BitNet 2B4T shapes with fp16_perch (default + --only fp16shapes) ---
    if (dflt || only("fp16shapes")) {
        emit("--- fp16_perch BitNet 2B4T shapes (M=1 decode / prefill / fused) ---");
        const Shape shapes[] = {
            {"fp16_attn_q_1x2560x2560",       1, 2560, 2560,  12},
            {"fp16_attn_kv_1x2560x640",       1, 2560, 640,   12},
            {"fp16_attn_qkv_1x2560x3840",     1, 2560, 3840,  12},
            {"fp16_ffn_gateup_1x2560x13824",  1, 2560, 13824, 12},
            {"fp16_ffn_down_1x6912x2560",     1, 6912, 2560,  12},
            {"fp16_prefill16_gateup",         16, 2560, 13824, 8},
            {"fp16_prefill64_gateup",         64, 2560, 13824, 6},
            {"fp16_lmhead_1x2560x128256",     1, 2560, 128256, 5},
        };
        for (const Shape& sh : shapes) {
            FcSpec s{sh.label, N_TENSOR_FLOAT16, N_TENSOR_QUANT8_SYMM_PER_CHANNEL,
                     N_TENSOR_FLOAT16, N_TENSOR_FLOAT16,
                     sh.M, sh.K, sh.N, 0.02f, 0.02f, 0.f, 0, true, true, false, sh.iters};
            run_fc(api, mdla, s);
            log_mem(sh.label);
        }
    }

    // --- compiled-network caching / restore variants ---
    if (dflt || only("cache")) {
        run_cache_variants(api, mdla);
    }
    // --- memory footprint of compiled networks (default + --only mem) ---
    if (dflt || only("mem")) {
        run_mem_test(api, mdla);
    }

    // --- q8s_perch shapes (--only q8s) ---
    if (only("q8s")) {
        FcSpec small{"q8s_perch_512x256", N_TENSOR_QUANT8_ASYMM_SIGNED, N_TENSOR_QUANT8_SYMM_PER_CHANNEL,
                     N_TENSOR_QUANT8_ASYMM_SIGNED, N_TENSOR_INT32,
                     1, 512, 256, 0.02f, 0.02f, 0.f, 64, true, true, true, 5};
        run_fc(api, mdla, small);
        emit("--- q8s_perch BitNet 2B4T shapes ---");
        const Shape shapes[] = {
            {"q8s_attn_q_1x2560x2560",     1, 2560, 2560,  12},
            {"q8s_attn_kv_1x2560x640",     1, 2560, 640,   12},
            {"q8s_ffn_gate_1x2560x6912",   1, 2560, 6912,  12},
            {"q8s_ffn_down_1x6912x2560",   1, 6912, 2560,  12},
            {"q8s_prefill_16x2560x6912",   16, 2560, 6912, 8},
            {"q8s_lmhead_1x2560x128256",   1, 2560, 128256, 6},
        };
        for (const Shape& sh : shapes) {
            FcSpec s{sh.label, N_TENSOR_QUANT8_ASYMM_SIGNED, N_TENSOR_QUANT8_SYMM_PER_CHANNEL,
                     N_TENSOR_QUANT8_ASYMM_SIGNED, N_TENSOR_INT32,
                     sh.M, sh.K, sh.N, 0.02f, 0.02f, 0.f, 64, true, true, false, sh.iters};
            run_fc(api, mdla, s);
        }
    }
    // --- individual legacy tests via --only ---
    if (only("fp16")) {
        FcSpec s{"fp16_512x256", N_TENSOR_FLOAT16, N_TENSOR_FLOAT16, N_TENSOR_FLOAT16, N_TENSOR_FLOAT16,
                 1, 512, 256, 0.f, 0.02f, 0.f, 0, false, true, true, 5};
        run_fc(api, mdla, s);
    }
    if (only("q8u")) {
        FcSpec s{"q8u_512x256", N_TENSOR_QUANT8_ASYMM, N_TENSOR_QUANT8_ASYMM, N_TENSOR_QUANT8_ASYMM, N_TENSOR_INT32,
                 1, 512, 256, 0.02f, 0.02f, 0.f, 64, false, false, true, 5};
        run_fc(api, mdla, s);
    }
    if (only("q8u_perch")) {
        FcSpec s{"q8u_perch_512x256", N_TENSOR_QUANT8_ASYMM, N_TENSOR_QUANT8_SYMM_PER_CHANNEL,
                 N_TENSOR_QUANT8_ASYMM, N_TENSOR_INT32,
                 1, 512, 256, 0.02f, 0.02f, 0.f, 64, true, true, true, 5};
        run_fc(api, mdla, s);
    }
    if (g_with_q16 && (dflt || only("q16"))) {
        emit("--- q16_perch (opt-in) ---");
        FcSpec s{"q16_perch_512x256", N_TENSOR_QUANT16_SYMM, N_TENSOR_QUANT8_SYMM_PER_CHANNEL,
                 N_TENSOR_QUANT16_SYMM, N_TENSOR_INT32,
                 1, 512, 256, 0.0005f, 0.02f, 0.f, 32, true, true, true, 5};
        run_fc(api, mdla, s);
    }
    log_mem("after tests");

    emit("RESULT: probe finished");
}

#ifdef BITNET_PROBE_MAIN
int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--with-q16") == 0) g_with_q16 = true;
        else if (strcmp(argv[i], "--only") == 0 && i + 1 < argc) g_only = argv[++i];
        else if (strcmp(argv[i], "--adapter") == 0 && i + 1 < argc) g_adapterFilter = argv[++i];
        else if (strcmp(argv[i], "--cachedir") == 0 && i + 1 < argc) g_cacheDir = argv[++i];
    }
    if (!g_cacheDir.empty()) mkdir(g_cacheDir.c_str(), 0700);
    install_crash_handlers();
    g_log.clear();
    run_probe();
    log_mem("end");
    fflush(stdout);
    return 0;
}
#else
extern "C" JNIEXPORT jstring JNICALL
Java_com_bitnet_android_MainActivity_nativeRunProbe(JNIEnv* env, jobject /*thiz*/, jint traceFd) {
    g_log.clear();
    if (traceFd >= 0) {
        int fd = dup(traceFd);
        if (fd >= 0) {
            lseek(fd, 0, SEEK_END);
            g_trace = fdopen(fd, "a");
        }
    }
    install_crash_handlers();
    emit("=== native probe enter (fd=%d trace=%s) ===", (int)traceFd, g_trace ? "ok" : "null");
    run_probe();
    log_mem("end");
    emit("=== native probe exit ===");
    if (g_trace) { fflush(g_trace); fclose(g_trace); g_trace = nullptr; }
    return env->NewStringUTF(g_log.c_str());
}
#endif
