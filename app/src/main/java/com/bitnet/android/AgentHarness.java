package com.bitnet.android;

import org.json.JSONObject;

import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.WeakHashMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Agent loop on top of the native engine: turns a Chat into a prompt (template "Role: text<|eot_id|>"),
 * streams the answer into a Chat.Message, runs the tool the model asks for and lets it continue.
 * Each request carries the whole prompt; the engine only computes what changed since the last one.
 */
public class AgentHarness {
    public interface Ui {
        /** The message changed (text, steps). Called often, from a background thread. */
        void onUpdate();
        /** The answer is complete, stopped or failed (message.error). */
        void onFinished(Chat.Message m);
    }

    public static final int CTX = 2048; // the engine compiles its graphs for this size
    private static final int MAX_NEW = 640;
    private static final int MIN_NEW = 320;
    private static final int MAX_ROUNDS = 3;
    private static final int[] STOP = {Tokenizer.EOT, Tokenizer.END_OF_TEXT};
    private static final Pattern OPTIONS = Pattern.compile("(?m)^\\s*A[).][\\s\\S]*^\\s*B[).]");
    private static final Pattern TOOL = Pattern.compile("<tool\\s+name=\"([^\"]+)\"\\s*>\\s*([\\s\\S]*?)\\s*(</tool>|$)");

    private final EngineClient engine;
    private final Tokenizer tok;
    private final Ui ui;

    public volatile boolean toolsOn = true;
    public volatile String custom = "";
    public volatile EngineClient.Style style = EngineClient.Style.BALANCED;

    private Chat chat;
    private Chat.Message msg;
    /** Exact ids the model produced, per Step or Message: re-encoding its text could split differently and lose the KV cache. */
    private final Map<Object, List<Integer>> exact = new WeakHashMap<>();
    private int firstKept;        // oldest message still in the prompt
    private boolean busy, stopped, toolFound;
    private int rounds;
    private double decodeMs;
    private int decoded;
    private long startedAt;
    private String before = "";   // answer text of earlier rounds
    private List<Integer> gen = new ArrayList<>();
    private Tokenizer.Stream stream;
    private final StringBuilder raw = new StringBuilder();
    private int seed = (int) (System.nanoTime() & 0xffffff);

    public AgentHarness(EngineClient engine, Tokenizer tok, Ui ui) { this.engine = engine; this.tok = tok; this.ui = ui; }

    public synchronized boolean isBusy() { return busy; }

    public synchronized void setChat(Chat c, boolean reset) {
        if (busy) return;
        if (reset || chat != c) firstKept = 0;
        chat = c;
    }

    // ------------------------------------------------------------------ prompt
    static String system(boolean tools, String custom) {
        String s = "You are BitNet, a helpful assistant on the user's phone. Today is "
                + new SimpleDateFormat("EEEE, d MMMM yyyy", Locale.ENGLISH).format(new Date()) + ". Give clear, correct and concise answers.";
        if (!custom.trim().isEmpty()) s += "\n" + custom.trim();
        if (tools) s += "\nYou have live web access through tools. To use one, reply with only the call:\n"
                + "<tool name=\"web_search\">{\"query\": \"...\"}</tool> for news, prices, weather, sports, products and anything after 2023\n"
                + "<tool name=\"run_code\">{\"code\": \"print(...)\"}</tool> to calculate with JavaScript\n"
                + "Otherwise answer directly.";
        return s;
    }

    /** Example turns: the model follows these far better than a description of the tools. */
    private static final String[][] EXAMPLES = {
            {"User", "bitcoin price"}, {"Assistant", "<tool name=\"web_search\">{\"query\": \"bitcoin price today\"}</tool>"},
            {"Tool", "1. Bitcoin price\nhttps://coin.example\nBTC 61,240 USD"}, {"Assistant", "Bitcoin is at about 61,240 US dollars."},
            {"User", "python one-liner to reverse a string s"}, {"Assistant", "```python\ns[::-1]\n```"},
            {"User", "quiz me on planets"}, {"Assistant", "Which planet is the largest?\nA) Mars\nB) Jupiter\nC) Venus\nD) Earth"},
            {"User", "873*49"}, {"Assistant", "<tool name=\"run_code\">{\"code\": \"print(873*49)\"}</tool>"},
            {"Tool", "42777"}, {"Assistant", "873 × 49 = 42,777"}};

    private static final Pattern URL = Pattern.compile("https?://[^\\s<>\"]+[^\\s<>\".,;:!?)\\]']");
    private static final Pattern ASKS_SEARCH = Pattern.compile("^(please |can you |could you )?(search( the web| online)?( for)?|look up|google|find online)\\s+(.+)", Pattern.CASE_INSENSITIVE | Pattern.DOTALL);
    private static final Pattern RECENT = Pattern.compile("\\b(latest|newest|news|weather|forecast|who won|current (president|price|ceo|version|prime minister)|stock price|right now|202[4-9])\\b", Pattern.CASE_INSENSITIVE);

    /** A tool call that the message clearly asks for, as {name, args}; the model is too small to always see it. */
    static String[] obvious(String text) {
        String t = text.trim();
        try {
            Matcher m = URL.matcher(t);
            if (m.find()) return new String[]{"web_fetch", new JSONObject().put("url", m.group()).toString()};
            m = ASKS_SEARCH.matcher(t);
            if (t.length() < 200 && m.matches()) return new String[]{"web_search", new JSONObject().put("query", m.group(5).split("[.\\n]")[0].trim()).toString()};
            if (t.length() < 100 && !t.contains("\n") && RECENT.matcher(t).find() && !t.matches("(?i)(write|draft|create|make|translate|explain|fix) .*"))
                return new String[]{"web_search", new JSONObject().put("query", t.replaceAll("[?!.]+$", "")).toString()};
        } catch (org.json.JSONException ignored) {}
        return null;
    }

    private void turn(List<Integer> out, String role, String text) {
        tok.encodeText(role + ": " + text.trim(), out);
        out.add(Tokenizer.EOT);
    }

    private List<Integer> systemTokens() {
        List<Integer> out = new ArrayList<>();
        out.add(Tokenizer.BOS);
        turn(out, "System", system(toolsOn, custom));
        if (toolsOn) for (String[] x : EXAMPLES) turn(out, x[0], x[1]);
        return out;
    }

    private void assistant(List<Integer> out, Object key, String text) {
        List<Integer> ids = exact.get(key);
        tok.encodeText("Assistant: ", out);
        if (ids != null) out.addAll(ids); else tok.encodeText(text.trim(), out);
        out.add(Tokenizer.EOT);
    }

    /** Keeps the start and the end of a text that is too long for the context. */
    private List<Integer> shorten(List<Integer> ids, int max) {
        if (ids.size() <= max) return ids;
        List<Integer> cut = new ArrayList<>(ids.subList(0, max * 7 / 10));
        tok.encodeText("\n[…]\n", cut);
        cut.addAll(ids.subList(ids.size() - max * 3 / 10 + 8, ids.size()));
        return cut;
    }

    private List<Integer> encode(Chat.Message m, double f) {
        List<Integer> out = new ArrayList<>();
        if (m.user) {
            turn(out, "User", m.text);
            return shorten(out, (int) (900 * f));
        }
        for (int i = 0; i < m.steps.size(); i++) {
            Chat.Step s = m.steps.get(i);
            if (s.result == null) continue;
            List<Integer> c = new ArrayList<>();
            assistant(c, s, s.raw);
            out.addAll(f < 1 ? shorten(c, (int) (300 * f)) : c);
            List<Integer> r = new ArrayList<>();
            turn(r, "Tool", s.result);
            out.addAll(shorten(r, (int) (f * (m == msg && i == m.steps.size() - 1 ? 560 : 260)))); // an older result matters less
        }
        if (m != msg && !m.text.isEmpty()) assistant(out, m, m.text);
        return out;
    }

    /** System + conversation + "Assistant: ". Old messages are dropped in bulk, so the KV cache stays useful for many turns. */
    private List<Integer> prompt() {
        for (double f = 1; ; f *= 0.7) { // a turn with long tool results can be too much even on its own
            List<Integer> p = prompt(f);
            if (p.size() <= CTX - MIN_NEW || f < 0.1) return p;
        }
    }

    private List<Integer> prompt(double f) {
        List<Integer> sys = systemTokens();
        List<List<Integer>> parts = new ArrayList<>();
        int total = sys.size() + 8, budget = CTX - MIN_NEW - 8;
        for (int i = 0; i < chat.messages.size(); i++) {
            List<Integer> p = encode(chat.messages.get(i), f);
            parts.add(p);
            if (i >= firstKept) total += p.size();
        }
        int last = lastUser();
        if (total > budget) while (firstKept < last && (total > budget * 6 / 10 || !chat.messages.get(firstKept).user)) total -= parts.get(firstKept++).size();
        List<Integer> out = new ArrayList<>(sys);
        for (int i = Math.min(firstKept, last); i < parts.size(); i++) out.addAll(parts.get(i));
        tok.encodeText("Assistant: ", out);
        return out;
    }

    private int lastUser() {
        int i = chat.messages.size() - 1;
        while (i > 0 && !chat.messages.get(i).user) i--;
        return Math.max(i, 0);
    }

    /** Loads the system prompt (and an opened chat) into the engine while the user is still typing. */
    public synchronized void warm() {
        if (busy || chat == null) return;
        msg = null;
        List<Integer> p = chat.messages.isEmpty() ? systemTokens() : prompt();
        engine.prefill(p);
    }

    // ------------------------------------------------------------------ run
    /** Answers the last user message of the chat into m, which must be the last message of that chat. */
    public synchronized void answer(Chat.Message m) {
        msg = m;
        busy = true;
        stopped = false;
        rounds = 0;
        decodeMs = 0;
        decoded = 0;
        before = "";
        startedAt = System.currentTimeMillis();
        gen = new ArrayList<>();
        String[] call = toolsOn ? obvious(chat.messages.get(lastUser()).text) : null;
        if (call == null) { round(); return; }
        raw.setLength(0);
        raw.append("<tool name=\"").append(call[0]).append("\">").append(call[1]).append("</tool>");
        runTool(call[0], call[1]);
    }

    private void round() {
        gen = new ArrayList<>();
        stream = new Tokenizer.Stream(tok);
        raw.setLength(0);
        toolFound = false;
        List<Integer> p = prompt();
        engine.gen(p, Math.min(MAX_NEW, CTX - p.size() - 2), style, STOP, seed = (seed * 31 + 17) & 0x7fffffff);
    }

    public synchronized void stop() {
        if (!busy) return;
        stopped = true;
        engine.stopGen();
        if (!msg.steps.isEmpty() && msg.steps.get(msg.steps.size() - 1).result == null) { // a tool is running: do not wait for it
            Chat.Step s = msg.steps.get(msg.steps.size() - 1);
            s.result = "stopped";
            s.failed = true;
            finish("");
        }
    }

    /** The engine process died. */
    public synchronized void fail(String why) { if (busy) finish(why); }

    public synchronized void onEvent(String ev, JSONObject o) {
        if (!busy) return;
        if (ev.equals("tok")) {
            if (toolFound) return; // tokens after </tool>
            int id = o.optInt("id", -1);
            if (id == Tokenizer.EOT || id == Tokenizer.END_OF_TEXT) return;
            if (msg.ttftMs < 0) msg.ttftMs = System.currentTimeMillis() - startedAt;
            gen.add(id);
            raw.append(stream.push(id));
            msg.tokens++;
            if (raw.indexOf("</tool>") >= 0) { toolFound = true; engine.stopGen(); }
            show();
        } else if (ev.equals("done")) {
            raw.append(stream.finish());
            decodeMs += o.optDouble("decode_ms", 0);
            decoded += Math.max(0, o.optInt("tokens") - 1);
            if (decodeMs > 0) msg.tokPerSec = decoded * 1000.0 / decodeMs;
            show();
            Matcher t = TOOL.matcher(raw);
            if (!stopped && toolsOn && rounds < MAX_ROUNDS && t.find() && !t.group(2).isEmpty() && !asksUser(raw.substring(0, t.start()))) runTool(t.group(1).trim(), t.group(2));
            else finish("");
        } else if (ev.equals("error")) {
            finish(o.optString("msg", "engine error"));
        }
    }

    /** A quiz question is the end of the turn: BitNet sometimes goes on to look up the answer, which gives it away. */
    static boolean asksUser(String text) {
        return OPTIONS.matcher(text).find() || text.trim().endsWith("?");
    }

    private void runTool(String name, String args) {
        final Chat.Step s = new Chat.Step();
        s.tool = name;
        s.args = args;
        s.raw = raw.toString().trim();
        if (!gen.isEmpty()) exact.put(s, gen);
        final Chat.Message m = msg;
        m.steps.add(s);
        before = m.text.isEmpty() ? "" : m.text.trim() + "\n\n";
        ui.onUpdate();
        new Thread(() -> {
            String r = Tools.run(s);
            synchronized (AgentHarness.this) {
                if (!busy || msg != m || s.result != null) return; // stopped meanwhile
                s.failed = r.startsWith("error");
                s.result = r;
                rounds++;
                ui.onUpdate();
                round();
            }
        }, "tool").start();
    }

    /** Splits the raw stream into reasoning and answer, hiding tool markup that is still being written. */
    private void show() {
        String s = raw.toString();
        Matcher r = Pattern.compile("<(reasoning|think)>([\\s\\S]*?)(</\\1>|$)").matcher(s);
        if (r.find()) { msg.reasoning = r.group(2).trim(); s = s.substring(0, r.start()) + s.substring(r.end()); }
        int t = s.indexOf("<tool");
        if (t >= 0) s = s.substring(0, t);
        for (String tag : new String[]{"<tool", "<reasoning>", "<think>"})
            for (int n = Math.min(tag.length() - 1, s.length()); n > 0; n--)
                if (s.endsWith(tag.substring(0, n))) { s = s.substring(0, s.length() - n); break; }
        msg.text = before + s.replaceFirst("^\\s+", "");
        ui.onUpdate();
    }

    private void finish(String error) {
        Chat.Message m = msg;
        m.text = m.text.trim();
        m.error = error;
        m.stopped = stopped;
        if (before.isEmpty() && m.reasoning.isEmpty() && !gen.isEmpty() && raw.indexOf("<tool") < 0) exact.put(m, gen);
        msg = null;
        busy = false;
        chat.updated = System.currentTimeMillis();
        ui.onFinished(m);
    }
}
