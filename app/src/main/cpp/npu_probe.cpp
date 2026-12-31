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

static bool want(const char* name) {
    return g_only.empty() || g_only == name;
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

    // 2. small FP16 baseline
    if (want("fp16")) {
        FcSpec s{"fp16_512x256", N_TENSOR_FLOAT16, N_TENSOR_FLOAT16, N_TENSOR_FLOAT16, N_TENSOR_FLOAT16,
                 1, 512, 256, 0.f, 0.02f, 0.f, 0, false, true, true, 5};
        run_fc(api, mdla, s);
    }
    // 3. unsigned quant8 baseline (weights per-tensor QUANT8_ASYMM)
    if (want("q8u")) {
        FcSpec s{"q8u_512x256", N_TENSOR_QUANT8_ASYMM, N_TENSOR_QUANT8_ASYMM, N_TENSOR_QUANT8_ASYMM, N_TENSOR_INT32,
                 1, 512, 256, 0.02f, 0.02f, 0.f, 64, false, false, true, 5};
        run_fc(api, mdla, s);
    }
    // 4. signed int8 activations x per-channel int8 ternary weights
    bool q8s_ok = false;
    if (want("q8s")) {
        FcSpec s{"q8s_perch_512x256", N_TENSOR_QUANT8_ASYMM_SIGNED, N_TENSOR_QUANT8_SYMM_PER_CHANNEL,
                 N_TENSOR_QUANT8_ASYMM_SIGNED, N_TENSOR_INT32,
                 1, 512, 256, 0.02f, 0.02f, 0.f, 64, true, true, true, 5};
        q8s_ok = run_fc(api, mdla, s);
    }
    // 5. real BitNet b1.58 2B4T shapes with the WORKING q8s_perch format
    if (want("q8s") || want("shapes")) {
        if (!q8s_ok && g_only != "shapes") {
            emit("--- q8s small test failed, skipping shapes ---");
        } else {
            emit("--- q8s_perch BitNet 2B4T shapes (M=1 decode / prefill) ---");
            struct Shape { const char* label; uint32_t M, K, N; int iters; };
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
                log_mem(sh.label);
            }
        }
    }

    // 6. unsigned int8 activations x per-channel int8 ternary weights
    if (want("q8u_perch")) {
        FcSpec s{"q8u_perch_512x256", N_TENSOR_QUANT8_ASYMM, N_TENSOR_QUANT8_SYMM_PER_CHANNEL,
                 N_TENSOR_QUANT8_ASYMM, N_TENSOR_INT32,
                 1, 512, 256, 0.02f, 0.02f, 0.f, 64, true, true, true, 5};
        run_fc(api, mdla, s);
    }
    // 7. mixed FP16 activations x per-channel int8 weights (if supported)
    if (want("fp16_perch")) {
        FcSpec s{"fp16_perch_512x256", N_TENSOR_FLOAT16, N_TENSOR_QUANT8_SYMM_PER_CHANNEL,
                 N_TENSOR_FLOAT16, N_TENSOR_FLOAT16,
                 1, 512, 256, 0.02f, 0.02f, 0.f, 0, true, true, true, 5};
        run_fc(api, mdla, s);
    }
    log_mem("after small tests");

    // 8. Q16 (known to SIGSEGV inside the adapter on this device) — opt-in only
    if (g_with_q16 && want("q16")) {
        emit("--- q16_perch (opt-in) ---");
        FcSpec s{"q16_perch_512x256", N_TENSOR_QUANT16_SYMM, N_TENSOR_QUANT8_SYMM_PER_CHANNEL,
                 N_TENSOR_QUANT16_SYMM, N_TENSOR_INT32,
                 1, 512, 256, 0.0005f, 0.02f, 0.f, 32, true, true, true, 5};
        run_fc(api, mdla, s);
    }

    emit("RESULT: probe finished");
}

#ifdef BITNET_PROBE_MAIN
int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--with-q16") == 0) g_with_q16 = true;
        else if (strcmp(argv[i], "--only") == 0 && i + 1 < argc) g_only = argv[++i];
        else if (strcmp(argv[i], "--adapter") == 0 && i + 1 < argc) g_adapterFilter = argv[++i];
    }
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
