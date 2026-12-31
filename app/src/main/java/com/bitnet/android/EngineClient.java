package com.bitnet.android;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

/** Runs the native NPU engine (libbitnet_engine.so) as an isolated child process and speaks its JSON-line protocol. */
public class EngineClient {
    public interface Listener {
        void onEvent(String ev, JSONObject obj);
        void onLog(String line);
        void onExit(int code);
    }

    private final android.content.Context ctx;
    private Process proc;
    private BufferedWriter stdin;
    private Thread readerThread;
    private Thread waitThread;
    private Listener listener;
    private final AtomicInteger gen = new AtomicInteger(0);
    private volatile boolean stopping = false;
    private final java.util.ArrayDeque<String> tail = new java.util.ArrayDeque<>();
    private java.io.PrintWriter logw;

    public synchronized String logTail(int n) {
        StringBuilder sb = new StringBuilder();
        int skip = Math.max(0, tail.size() - n);
        int i = 0;
        for (String s : tail) {
            if (i++ < skip) continue;
            sb.append(s).append('\n');
        }
        return sb.toString();
    }

    private synchronized void record(long t0, String line) {
        String s = "+" + (System.currentTimeMillis() - t0) + "ms " + line;
        tail.addLast(s);
        while (tail.size() > 80) tail.removeFirst();
        try {
            if (logw == null) {
                java.io.File f = new java.io.File(ctx.getExternalFilesDir(null), "engine.log");
                logw = new java.io.PrintWriter(new java.io.BufferedWriter(new java.io.OutputStreamWriter(
                        new java.io.FileOutputStream(f, false), StandardCharsets.UTF_8)));
            }
            logw.println(s);
            logw.flush();
        } catch (Throwable ignored) {}
    }

    public EngineClient(android.content.Context c) { ctx = c.getApplicationContext(); }

    public synchronized boolean isRunning() { return proc != null && proc.isAlive(); }

    public synchronized void start(Listener l, String... args) throws Exception {
        stop();
        listener = l;
        String exe = new File(ctx.getApplicationInfo().nativeLibraryDir, "libbitnet_engine.so").getAbsolutePath();
        List<String> cmd = new ArrayList<>();
        cmd.add(exe);
        for (String a : args) cmd.add(a);
        ProcessBuilder pb = new ProcessBuilder(cmd);
        pb.redirectErrorStream(true);
        proc = pb.start();
        stdin = new BufferedWriter(new OutputStreamWriter(proc.getOutputStream(), StandardCharsets.UTF_8));
        stopping = false;
        final long t0 = System.currentTimeMillis();
        readerThread = new Thread(() -> {
            try (BufferedReader br = new BufferedReader(new InputStreamReader(proc.getInputStream(), StandardCharsets.UTF_8), 65536)) {
                String line;
                while ((line = br.readLine()) != null) {
                    record(t0, line);
                    if (line.startsWith("{")) {
                        try {
                            JSONObject o = new JSONObject(line);
                            String ev = o.optString("ev", "");
                            Listener ll = listener;
                            if (ll != null) ll.onEvent(ev, o);
                        } catch (Throwable t) {
                            Listener ll = listener;
                            if (ll != null) ll.onLog("BADJSON " + line);
                        }
                    } else {
                        Listener ll = listener;
                        if (ll != null) ll.onLog(line);
                    }
                }
            } catch (Throwable ignored) {
            }
        }, "engine-reader");
        readerThread.start();
        final Process p = proc;
        waitThread = new Thread(() -> {
            int code = -1;
            try { code = p.waitFor(); } catch (Throwable ignored) {}
            try { Thread.sleep(150); } catch (Throwable ignored) {}
            Listener ll = listener;
            if (ll != null) ll.onExit(code);
        }, "engine-wait");
        waitThread.start();
    }

    public synchronized void send(String line) {
        if (stdin == null) return;
        try {
            stdin.write(line);
            stdin.write('\n');
            stdin.flush();
        } catch (Throwable ignored) {}
    }

    public void gen(List<Integer> tokens, int maxNew, boolean reset, float temp, int topK, float topP, float rep, int[] stopIds, int seed) {
        try {
            JSONObject o = new JSONObject();
            o.put("cmd", "gen");
            JSONArray arr = new JSONArray();
            for (int t : tokens) arr.put(t);
            o.put("tokens", arr);
            o.put("max_new", maxNew);
            o.put("reset", reset);
            o.put("temp", temp);
            o.put("top_k", topK);
            o.put("top_p", topP);
            o.put("rep", rep);
            o.put("seed", seed);
            JSONArray st = new JSONArray();
            if (stopIds != null) for (int s : stopIds) st.put(s);
            o.put("stop", st);
            send(o.toString());
        } catch (Throwable ignored) {}
    }

    public void stopGen() { send("{\"cmd\":\"stop\"}"); }
    public void reset() { send("{\"cmd\":\"reset\"}"); }

    public void truncate(int pos) {
        try {
            JSONObject o = new JSONObject();
            o.put("cmd", "truncate");
            o.put("pos", pos);
            send(o.toString());
        } catch (Throwable ignored) {}
    }

    public synchronized void stop() {
        stopping = true;
        try { if (stdin != null) { stdin.write("{\"cmd\":\"quit\"}\n"); stdin.flush(); } } catch (Throwable ignored) {}
        try { if (proc != null) proc.destroy(); } catch (Throwable ignored) {}
        stdin = null;
        proc = null;
    }
}
