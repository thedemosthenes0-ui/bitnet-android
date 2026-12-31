package com.bitnet.android;

import org.json.JSONObject;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Agent loop on top of the native NPU engine:
 * builds the chat prompt with the BitNet template (Role: content<|eot_id|>),
 * streams tokens, parses [reasoning] and [tool] calls, executes tools, keeps the
 * engine KV cache in sync (incremental continuation + truncate on early stop),
 * and rebuilds/truncates history when the context budget is exceeded.
 */
public class AgentHarness {
    public interface Ui {
        void onAssistantStart();
        void onReasoning(String reasoning, boolean closed);
        void onAnswer(String answer);
        void onTool(String name, String args, String result, boolean running);
        void onTok(int n, double dtMs);
        void onTurnDone(int tokens, double tokPerSec, int rounds);
        void onError(String msg);
        void onStatus(String status);
        void onSitesChanged();
    }

    public static final String SYSTEM_PROMPT =
            "You are BitNet, an offline AI assistant running locally on the MediaTek NPU of this phone. " +
            "You think before you answer: put your private step-by-step reasoning inside <reasoning>...</reasoning> tags, " +
            "then write the answer the user sees.\n\n" +
            "You have three tools:\n" +
            "1. web_search - search the web. Format: <tool name=\"web_search\">{\"query\": \"search words\"}</tool>\n" +
            "2. web_fetch - read a web page. Format: <tool name=\"web_fetch\">{\"url\": \"https://...\"}</tool>\n" +
            "3. run_code - run JavaScript and get printed output. Format: <tool name=\"run_code\">{\"code\": \"print(2+2)\"}</tool>\n\n" +
            "Rules:\n" +
            "- Write a tool call exactly in that XML-like format with JSON arguments inside.\n" +
            "- A tool call is the end of your turn: write </tool> and nothing after it. Never invent or write tool results.\n" +
            "- After the tag, the system runs the tool and sends you a line starting with Tool: containing the result. Then continue your reasoning and answer.\n" +
            "- Use web_search for current facts, news, prices, people, or anything you are unsure about. Use web_fetch to read a result. Use run_code for arithmetic or data work.\n" +
            "- Keep final answers concise, accurate and plain text. If a tool fails, say so or try another way.";

    private static final int CTX = 2048;
    private static final int MAX_NEW = 340;
    private static final int MAX_ROUNDS = 5;
    private static final int[] STOP_IDS = new int[]{Tokenizer.EOT, Tokenizer.END_OF_TEXT};
    private static final Pattern TOOL_PAT = Pattern.compile("<tool\\s+name=\"([^\"]+)\"\\s*>([\\s\\S]*?)</tool>");

    private final EngineClient engine;
    private final Tokenizer tok;
    private final Ui ui;

    private final List<Integer> convTokens = new ArrayList<>(); // prompt tokens of the current round
    private final List<Integer> kvTokens = new ArrayList<>();   // token prefix currently in the engine KV cache
    private final List<String> transcript = new ArrayList<>();  // template-format turns for history rebuild

    private volatile boolean busy = false;
    private volatile boolean stopRequested = false;
    private int round = 0;
    private int totalGenTokens = 0;
    private double totalDecodeMs = 0;
    private float genTemp = 0.55f;
    private long seedCounter = 12345;

    // per-round generation state
    private List<Integer> genTokens = new ArrayList<>();
    private Tokenizer.Stream stream;
    private final StringBuilder roundRaw = new StringBuilder();
    private int acceptCount = -1;
    private boolean stoppingForTool = false;
    private String pendingToolName = null;
    private String pendingToolArgs = null;

    // accumulators across tool rounds of one assistant message
    private String reasoningAcc = "";
    private String answerAcc = "";
    private final List<Integer> allGenIds = new ArrayList<>();

    public String debugGenIds() {
        StringBuilder sb = new StringBuilder();
        int n = Math.min(allGenIds.size(), 18);
        for (int i = 0; i < n; i++) {
            if (i > 0) sb.append(' ');
            sb.append(allGenIds.get(i));
        }
        if (allGenIds.size() > n) sb.append(" …");
        return sb.toString();
    }

    public String debugPromptInfo() {
        return "p=" + convTokens.size() + " ids=" + debugGenIds();
    }

    public AgentHarness(EngineClient engine, Tokenizer tok, Ui ui) {
        this.engine = engine;
        this.tok = tok;
        this.ui = ui;
    }

    public boolean isBusy() { return busy; }

    public void resetState() {
        stopRequested = true;
        engine.stopGen();
        busy = false;
        round = 0;
        convTokens.clear();
        kvTokens.clear();
        transcript.clear();
        reasoningAcc = "";
        answerAcc = "";
        genTokens = new ArrayList<>();
        roundRaw.setLength(0);
        engine.reset();
    }

    public void cancel() {
        if (!busy) return;
        stopRequested = true;
        engine.stopGen();
        ui.onStatus("stopping…");
    }

    public synchronized void sendUser(final String text) {
        if (busy) return;
        busy = true;
        stopRequested = false;
        round = 0;
        totalGenTokens = 0;
        totalDecodeMs = 0;
        reasoningAcc = "";
        answerAcc = "";
        allGenIds.clear();
        transcript.add("User: " + text.trim() + "<|eot_id|>");
        if (convTokens.isEmpty()) {
            rebuildHistory();
            // rebuild already appended "Assistant: "; convTokens empty only on first message or after reset
        } else {
            appendEncoded("User: " + text.trim() + "<|eot_id|>");
            appendEncoded("Assistant: ");
        }
        ui.onAssistantStart();
        startGeneration();
    }

    private void appendEncoded(String s) {
        for (int id : tok.encode(s)) convTokens.add(id);
    }

    private static void addAll(List<Integer> dst, int[] src) {
        for (int v : src) dst.add(v);
    }

    private static boolean isPrefix(List<Integer> prefix, List<Integer> full) {
        if (prefix.size() > full.size()) return false;
        for (int i = 0; i < prefix.size(); i++) if (!prefix.get(i).equals(full.get(i))) return false;
        return true;
    }

    /** Start or continue generation for the current convTokens. */
    private void startGeneration() {
        if (stopRequested) {
            busy = false;
            ui.onTurnDone(totalGenTokens, totalDecodeMs > 0 ? totalGenTokens * 1000.0 / totalDecodeMs : 0, round);
            return;
        }
        if (!isPrefix(kvTokens, convTokens) || convTokens.size() + MAX_NEW + 12 > CTX) {
            rebuildHistory();
        }
        boolean reset = kvTokens.isEmpty();
        List<Integer> delta = new ArrayList<>(convTokens.subList(kvTokens.size(), convTokens.size()));
        if (delta.isEmpty()) {
            // Safety: nothing new to feed; rebuild from transcript
            rebuildHistory();
            reset = true;
            delta = new ArrayList<>(convTokens);
        }
        genTokens = new ArrayList<>();
        stream = new Tokenizer.Stream(tok);
        roundRaw.setLength(0);
        acceptCount = -1;
        stoppingForTool = false;
        pendingToolName = null;
        pendingToolArgs = null;
        long seed = seedCounter++;
        engine.gen(delta, MAX_NEW, reset, genTemp, 40, 0.92f, 1.08f, STOP_IDS, (int) (seed & 0x7fffffff) + 1);
    }

    /** Rebuilds the prompt from transcript within the context budget and resets KV. */
    private void rebuildHistory() {
        convTokens.clear();
        kvTokens.clear();
        int budget = CTX - MAX_NEW - 16;
        List<Integer> sys = new ArrayList<>();
        sys.add(Tokenizer.BOS);
        addAll(sys, tok.encode("System: " + SYSTEM_PROMPT + "<|eot_id|>"));
        List<String> keep = new ArrayList<>();
        int used = sys.size();
        boolean dropped = false;
        for (int i = transcript.size() - 1; i >= 0; i--) {
            String e = transcript.get(i);
            int[] tt = tok.encode(e);
            if (used + tt.length + 6 > budget) {
                if (keep.isEmpty()) {
                    // newest entry too long: cut text to fit
                    String cut = e;
                    int maxLen = cut.length();
                    while (maxLen > 40) {
                        maxLen = maxLen * 3 / 4;
                        String cand = cut.substring(0, Math.min(cut.length(), maxLen)) + " …[truncated]<|eot_id|>";
                        int[] ct = tok.encode(cand);
                        if (used + ct.length + 6 <= budget) { e = cand; tt = ct; break; }
                    }
                    if (used + tt.length + 6 > budget) { dropped = true; break; }
                } else {
                    dropped = true;
                    break;
                }
            }
            keep.add(0, e);
            used += tt.length;
        }
        convTokens.addAll(sys);
        if (dropped) appendEncoded("\n[Earlier conversation omitted.]\n");
        for (String e : keep) appendEncoded(e);
        appendEncoded("Assistant: ");
    }

    // ------------------------------------------------------------------ events
    public void onEvent(String ev, JSONObject o) {
        try {
            if ("tok".equals(ev)) {
                int id = o.optInt("id", -1);
                if (id < 0) return;
                genTokens.add(id);
                allGenIds.add(id);
                String txt = stream != null ? stream.push(id) : "";
                roundRaw.append(txt);
                totalGenTokens++;
                ui.onTok(totalGenTokens, o.optDouble("dt", 0));
                parseStream();
            } else if ("done".equals(ev)) {
                onDone(o);
            } else if ("error".equals(ev)) {
                String msg = o.optString("msg", "engine error");
                busy = false;
                stopRequested = false;
                ui.onError(msg);
            }
        } catch (Throwable t) {
            busy = false;
            ui.onError("harness: " + t);
        }
    }

    private String[] displayState() {
        String raw = roundRaw.toString();
        String curReasoning = "", curAnswer = "";
        boolean closed = false;
        int rs = raw.indexOf("<reasoning>");
        int re = raw.indexOf("</reasoning>");
        if (rs >= 0) {
            int start = rs + 11;
            if (re >= start) {
                curReasoning = raw.substring(start, re);
                curAnswer = raw.substring(re + 12);
                closed = true;
            } else {
                curReasoning = raw.substring(start);
                // while streaming the opening tag, hide partial prefix like "<reas"
            }
        } else if (re >= 0) {
            curReasoning = raw.substring(0, re);
            curAnswer = raw.substring(re + 12);
            closed = true;
        } else {
            curAnswer = raw;
            // hide a partially streamed opening tag at the very start
            String t = raw.trim();
            if (t.startsWith("<") && t.length() < 11 && "<reasoning>".startsWith(t)) curAnswer = "";
        }
        int ti = curAnswer.indexOf("<tool");
        if (ti >= 0) curAnswer = curAnswer.substring(0, ti);
        String fullR = reasoningAcc.isEmpty() ? curReasoning : (curReasoning.isEmpty() ? reasoningAcc : reasoningAcc + "\n" + curReasoning);
        String fullA = answerAcc + curAnswer;
        return new String[]{fullR, fullA, closed ? "1" : "0"};
    }

    private void parseStream() {
        String raw = roundRaw.toString();
        Matcher tm = TOOL_PAT.matcher(raw);
        if (tm.find()) {
            String name = tm.group(1).trim();
            String args = tm.group(2).trim();
            if (pendingToolName == null) {
                pendingToolName = name;
                pendingToolArgs = args;
            }
            if (acceptCount < 0) {
                // accept tokens up to the one that completed </tool>
                acceptCount = genTokens.size();
                stoppingForTool = true;
                engine.stopGen();
            }
        }
        String[] st = displayState();
        ui.onReasoning(st[0], "1".equals(st[2]));
        ui.onAnswer(st[1]);
    }

    private void freezeRound() {
        String[] st = displayState();
        reasoningAcc = st[0];
        answerAcc = st[1];
    }

    private void onDone(JSONObject o) {
        int pos = o.optInt("pos", -1);
        int genCount = genTokens.size();
        double decodeMs = o.optDouble("decode_ms", 0);
        totalDecodeMs += decodeMs;
        if (stream != null) {
            String fin = stream.finish();
            if (!fin.isEmpty()) roundRaw.append(fin);
        }
        int forwarded = pos >= 0 ? Math.max(0, Math.min(genCount, pos - convTokens.size())) : Math.max(0, genCount - 1);
        int accepted = genCount;
        if (acceptCount > 0) accepted = Math.min(accepted, acceptCount);
        if (forwarded > accepted) {
            engine.truncate(convTokens.size() + accepted);
        }
        int keepKv = Math.min(forwarded, accepted);
        List<Integer> acceptedGen = new ArrayList<>(genTokens.subList(0, accepted));
        kvTokens.clear();
        kvTokens.addAll(convTokens);
        for (int i = 0; i < keepKv; i++) kvTokens.add(genTokens.get(i));

        final String rawThisRound = roundRaw.toString();

        if (pendingToolName != null && round < MAX_ROUNDS && !stopRequested) {
            final String tname = pendingToolName;
            final String targs = pendingToolArgs;
            pendingToolName = null;
            pendingToolArgs = null;
            acceptCount = -1;
            stoppingForTool = false;
            freezeRound();
            // assistant turn with the tool call is part of the conversation
            transcript.add("Assistant: " + rawThisRound.trim() + "<|eot_id|>");
            convTokens.addAll(acceptedGen);
            if (convTokens.isEmpty() || convTokens.get(convTokens.size() - 1) != Tokenizer.EOT) convTokens.add(Tokenizer.EOT);
            ui.onTool(tname, targs, "", true);
            new Thread(() -> {
                String res;
                try {
                    res = Tools.run(tname, targs);
                } catch (Throwable t) {
                    res = "error: " + t;
                }
                final String result = res == null ? "" : res;
                ui.onSitesChanged();
                ui.onTool(tname, targs, result, false);
                if (stopRequested) {
                    busy = false;
                    ui.onTurnDone(totalGenTokens, totalDecodeMs > 0 ? totalGenTokens * 1000.0 / totalDecodeMs : 0, round);
                    return;
                }
                String clipped = result.length() > 1700 ? result.substring(0, 1700) + " …[truncated]" : result;
                transcript.add("Tool: " + clipped + "<|eot_id|>");
                appendEncoded("Tool: " + clipped + "<|eot_id|>");
                appendEncoded("Assistant: ");
                round++;
                startGeneration();
            }, "bitnet-tool").start();
        } else {
            // finalize this assistant message
            freezeRound();
            convTokens.addAll(acceptedGen);
            if (convTokens.isEmpty() || convTokens.get(convTokens.size() - 1) != Tokenizer.EOT) convTokens.add(Tokenizer.EOT);
            transcript.add("Assistant: " + rawThisRound.trim() + "<|eot_id|>");
            busy = false;
            stopRequested = false;
            double avg = totalDecodeMs > 0 ? totalGenTokens * 1000.0 / totalDecodeMs : 0;
            ui.onTurnDone(totalGenTokens, avg, round);
        }
    }
}
