package com.bitnet.android;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.UUID;

/** One conversation, and its storage as a small JSON file in the app's private files. */
public class Chat {
    public static class Site {
        public final String title, url, snippet;
        public Site(String title, String url, String snippet) { this.title = title; this.url = url; this.snippet = snippet; }
    }

    /** One tool call made while answering. result == null while it runs. */
    public static class Step {
        public String tool = "", args = "", raw = "";
        public volatile boolean failed;
        public volatile String result; // set last: everything else is complete then
        public final List<Site> sites = new ArrayList<>();
    }

    public static class Message {
        public final boolean user;
        public String text = "";
        public String reasoning = "";
        public final List<Step> steps = new ArrayList<>();
        public String error = "";
        public int tokens;
        public double tokPerSec;
        public long ttftMs = -1;
        public boolean stopped;
        public boolean running; // not stored
        public Message(boolean user) { this.user = user; }
    }

    public String id = UUID.randomUUID().toString();
    public long updated = System.currentTimeMillis();
    public final List<Message> messages = new ArrayList<>();

    public String title() {
        for (Message m : messages) {
            if (!m.user) continue;
            String t = m.text.trim().replaceAll("\\s+", " ");
            return t.length() > 80 ? t.substring(0, 80) + "…" : t;
        }
        return "New chat";
    }

    public List<Site> sites() {
        List<Site> out = new ArrayList<>();
        java.util.HashSet<String> seen = new java.util.HashSet<>();
        for (Message m : messages) for (Step s : new ArrayList<>(m.steps)) for (Site x : s.sites) if (seen.add(x.url)) out.add(x);
        return out;
    }

    // ------------------------------------------------------------------ storage
    private static File dir(File base) { File d = new File(base, "chats"); d.mkdirs(); return d; }

    JSONObject toJson() throws JSONException {
        JSONArray ms = new JSONArray();
        for (Message m : messages) {
            JSONArray st = new JSONArray();
            for (Step s : new ArrayList<>(m.steps)) {
                JSONArray si = new JSONArray();
                for (Site x : s.sites) si.put(new JSONObject().put("t", x.title).put("u", x.url).put("s", x.snippet));
                st.put(new JSONObject().put("tool", s.tool).put("args", s.args).put("raw", s.raw)
                        .put("result", s.result == null ? "" : s.result).put("failed", s.failed).put("sites", si));
            }
            ms.put(new JSONObject().put("user", m.user).put("text", m.text).put("reasoning", m.reasoning).put("steps", st)
                    .put("error", m.error).put("tokens", m.tokens).put("tps", m.tokPerSec).put("ttft", m.ttftMs).put("stopped", m.stopped));
        }
        return new JSONObject().put("id", id).put("updated", updated).put("messages", ms);
    }

    static Chat fromJson(JSONObject o) throws JSONException {
        Chat c = new Chat();
        c.id = o.getString("id");
        c.updated = o.getLong("updated");
        JSONArray ms = o.getJSONArray("messages");
        for (int i = 0; i < ms.length(); i++) {
            JSONObject j = ms.getJSONObject(i);
            Message m = new Message(j.getBoolean("user"));
            m.text = j.optString("text");
            m.reasoning = j.optString("reasoning");
            m.error = j.optString("error");
            m.tokens = j.optInt("tokens");
            m.tokPerSec = j.optDouble("tps", 0);
            m.ttftMs = j.optLong("ttft", -1);
            m.stopped = j.optBoolean("stopped");
            JSONArray st = j.optJSONArray("steps");
            for (int k = 0; st != null && k < st.length(); k++) {
                JSONObject q = st.getJSONObject(k);
                Step s = new Step();
                s.tool = q.optString("tool");
                s.args = q.optString("args");
                s.raw = q.optString("raw");
                s.result = q.optString("result");
                s.failed = q.optBoolean("failed");
                JSONArray si = q.optJSONArray("sites");
                for (int n = 0; si != null && n < si.length(); n++) {
                    JSONObject x = si.getJSONObject(n);
                    s.sites.add(new Site(x.optString("t"), x.optString("u"), x.optString("s")));
                }
                m.steps.add(s);
            }
            c.messages.add(m);
        }
        return c;
    }

    public void save(File base) {
        if (messages.isEmpty()) return;
        try {
            File f = new File(dir(base), id + ".json"), tmp = new File(dir(base), id + ".tmp");
            try (FileOutputStream o = new FileOutputStream(tmp)) { o.write(toJson().toString().getBytes(StandardCharsets.UTF_8)); }
            if (!tmp.renameTo(f)) tmp.delete();
        } catch (Exception ignored) {}
    }

    public static void delete(File base, String id) { new File(dir(base), id + ".json").delete(); }

    /** All saved chats, newest first. Unreadable files are skipped, not deleted. */
    public static List<Chat> loadAll(File base) {
        List<Chat> out = new ArrayList<>();
        File[] fs = dir(base).listFiles((d, n) -> n.endsWith(".json"));
        if (fs == null) return out;
        for (File f : fs) {
            try (FileInputStream in = new FileInputStream(f)) {
                byte[] b = new byte[(int) f.length()];
                int off = 0, r;
                while (off < b.length && (r = in.read(b, off, b.length - off)) > 0) off += r;
                out.add(fromJson(new JSONObject(new String(Arrays.copyOf(b, off), StandardCharsets.UTF_8))));
            } catch (Exception ignored) {}
        }
        out.sort((a, b) -> Long.compare(b.updated, a.updated));
        return out;
    }
}
