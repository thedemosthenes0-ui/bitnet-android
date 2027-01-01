package com.bitnet.android;

import android.content.Context;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.List;

/**
 * Runs the native engine (libbitnet_engine.so) as a child process and speaks its JSON-line protocol.
 * A crash in the vendor NPU library therefore never takes the app down: the listener gets onExit and
 * can start it again. Callbacks arrive on background threads; those of a replaced process are dropped.
 */
public class EngineClient {
    public interface Listener {
        void onEvent(String ev, JSONObject obj);
        void onExit(int code);
    }

    private final Context ctx;
    private final ArrayDeque<String> tail = new ArrayDeque<>();
    private Process proc;
    private BufferedWriter stdin;

    public EngineClient(Context c) { ctx = c.getApplicationContext(); }

    public synchronized boolean isRunning() { return proc != null && proc.isAlive(); }

    public synchronized String log() { return String.join("\n", tail); }

    private synchronized void record(PrintWriter file, long t0, String line) {
        if (line.startsWith("{\"ev\":\"tok\"")) return; // the conversation stays out of the log
        String s = "+" + (System.currentTimeMillis() - t0) + " ms " + line;
        tail.addLast(s);
        while (tail.size() > 120) tail.removeFirst();
        if (file != null) { file.println(s); file.flush(); }
    }

    public synchronized void start(Listener l) throws IOException {
        stop();
        String exe = new File(ctx.getApplicationInfo().nativeLibraryDir, "libbitnet_engine.so").getAbsolutePath();
        ProcessBuilder pb = new ProcessBuilder(exe, "--model", ModelStore.modelFile(ctx).getAbsolutePath(),
                "--cache", ModelStore.cacheDir(ctx).getAbsolutePath(), "--ctx", String.valueOf(AgentHarness.CTX));
        pb.redirectErrorStream(true);
        final Process p = pb.start();
        proc = p;
        stdin = new BufferedWriter(new OutputStreamWriter(p.getOutputStream(), StandardCharsets.UTF_8));
        final long t0 = System.currentTimeMillis();
        new Thread(() -> {
            PrintWriter file = null;
            try { file = new PrintWriter(new OutputStreamWriter(new FileOutputStream(new File(ctx.getExternalFilesDir(null), "engine.log")), StandardCharsets.UTF_8)); } catch (Exception ignored) {}
            try (BufferedReader br = new BufferedReader(new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8), 65536)) {
                String line;
                while ((line = br.readLine()) != null) {
                    record(file, t0, line);
                    if (!line.startsWith("{") || !current(p)) continue;
                    JSONObject o;
                    try { o = new JSONObject(line); } catch (JSONException e) { continue; }
                    l.onEvent(o.optString("ev"), o);
                }
            } catch (IOException ignored) {}
            int code = -1;
            try { code = p.waitFor(); } catch (InterruptedException ignored) {}
            record(file, t0, "exit code " + code);
            if (file != null) file.close();
            if (current(p)) l.onExit(code);
        }, "engine").start();
    }

    private synchronized boolean current(Process p) { return proc == p; }

    private synchronized void send(String line) {
        if (stdin == null) return;
        try { stdin.write(line); stdin.write('\n'); stdin.flush(); } catch (IOException ignored) {} // onExit follows
    }

    private static JSONArray ids(List<Integer> l) { return new JSONArray(l); }

    /** tokens is always the whole prompt: the engine reuses the part that is already in its KV cache. */
    public void gen(List<Integer> tokens, int maxNew, Style s, int[] stop, int seed) {
        try {
            send(new JSONObject().put("cmd", "gen").put("tokens", ids(tokens)).put("max_new", maxNew)
                    .put("temp", s.temp).put("top_k", s.topK).put("top_p", s.topP).put("rep", s.rep)
                    .put("stop", new JSONArray(stop)).put("seed", seed).toString());
        } catch (JSONException e) { throw new IllegalStateException(e); }
    }

    /** Puts a prompt into the KV cache ahead of time so the first answer starts sooner. */
    public void prefill(List<Integer> tokens) {
        try { send(new JSONObject().put("cmd", "prefill").put("tokens", ids(tokens)).toString()); } catch (JSONException e) { throw new IllegalStateException(e); }
    }

    public void stopGen() { send("{\"cmd\":\"stop\"}"); }

    public synchronized void stop() {
        Process p = proc;
        send("{\"cmd\":\"quit\"}");
        proc = null;
        stdin = null;
        if (p != null) p.destroy();
    }

    /** Sampling presets shown in Settings. */
    public enum Style {
        PRECISE(0.0, 1, 1.0, 1.05), BALANCED(0.6, 40, 0.9, 1.05), CREATIVE(0.9, 60, 0.95, 1.05);
        final double temp, topP, rep;
        final int topK;
        Style(double t, int k, double p, double r) { temp = t; topK = k; topP = p; rep = r; }
    }
}
