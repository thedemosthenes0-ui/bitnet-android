package com.bitnet.android;

import org.json.JSONArray;
import org.json.JSONObject;
import org.mozilla.javascript.BaseFunction;
import org.mozilla.javascript.Context;
import org.mozilla.javascript.ContextFactory;
import org.mozilla.javascript.Scriptable;
import org.mozilla.javascript.ScriptableObject;
import org.mozilla.javascript.Undefined;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.net.URLDecoder;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Agent tools: web search (DuckDuckGo lite + Wikipedia fallback), web fetch, JavaScript code execution (Rhino). */
public class Tools {
    public static final String UA = "Mozilla/5.0 (Linux; Android 15; Pixel 9) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36";

    public static class Site {
        public final String type;   // "search" or "page"
        public final String title;
        public final String url;
        public final String snippet;
        public final String time;
        public Site(String type, String title, String url, String snippet, String time) {
            this.type = type; this.title = title; this.url = url; this.snippet = snippet; this.time = time;
        }
    }

    public static final List<Site> sites = Collections.synchronizedList(new ArrayList<>());

    public static String nowTime() {
        java.text.SimpleDateFormat f = new java.text.SimpleDateFormat("HH:mm", java.util.Locale.US);
        return f.format(new java.util.Date());
    }

    public static void addSite(String type, String title, String url, String snippet) {
        String sn = snippet == null ? "" : snippet.trim();
        if (sn.length() > 220) sn = sn.substring(0, 220) + "…";
        sites.add(0, new Site(type, title == null ? "" : title, url == null ? "" : url, sn, nowTime()));
        while (sites.size() > 200) sites.remove(sites.size() - 1);
    }

    public static String run(String name, String argsJson) {
        try {
            JSONObject a = null;
            try { a = new JSONObject(argsJson.trim()); } catch (Throwable ignored) {}
            if ("web_search".equals(name)) {
                String q = a != null ? a.optString("query", "") : argsJson.trim();
                if (q.isEmpty() && a != null) q = a.optString("q", "");
                if (q.isEmpty()) q = argsJson.trim();
                return webSearch(q);
            } else if ("web_fetch".equals(name)) {
                String u = a != null ? a.optString("url", "") : argsJson.trim();
                if (u.isEmpty() && a != null) u = a.optString("href", "");
                if (u.isEmpty()) u = argsJson.trim();
                return webFetch(u);
            } else if ("run_code".equals(name)) {
                String c = null;
                if (a != null) c = a.optString("code", null);
                if (c == null || c.isEmpty()) c = argsJson;
                c = c.trim();
                if (c.startsWith("{\"code\"") || c.startsWith("\"code\"")) {
                    // regex fallback for malformed JSON
                    Matcher m = Pattern.compile("\"code\"\\s*:\\s*\"((?:[^\"\\\\]|\\\\.)*)\"").matcher(argsJson);
                    if (m.find()) c = m.group(1).replace("\\n", "\n").replace("\\\"", "\"").replace("\\\\", "\\");
                }
                return runCode(c);
            }
            return "error: unknown tool \"" + name + "\". Available tools: web_search, web_fetch, run_code.";
        } catch (Throwable t) {
            String m = t.getMessage();
            return "error: " + (m == null ? t.toString() : m);
        }
    }

    // ------------------------------------------------------------------ HTTP
    private static HttpURLConnection open(String urlStr, int connectMs, int readMs) throws IOException {
        URL url = new URL(urlStr);
        for (int hop = 0; hop < 6; hop++) {
            HttpURLConnection c = (HttpURLConnection) url.openConnection();
            c.setInstanceFollowRedirects(false);
            c.setConnectTimeout(connectMs);
            c.setReadTimeout(readMs);
            c.setRequestProperty("User-Agent", UA);
            c.setRequestProperty("Accept-Language", "en-US,en;q=0.9");
            c.setRequestProperty("Accept", "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8");
            int code = c.getResponseCode();
            if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                String loc = c.getHeaderField("Location");
                c.disconnect();
                if (loc == null) throw new IOException("redirect without location");
                if (loc.startsWith("/")) {
                    URL base = url;
                    loc = base.getProtocol() + "://" + base.getHost() + loc;
                }
                url = new URL(loc);
                continue;
            }
            if (code < 200 || code >= 300) {
                c.disconnect();
                throw new IOException("HTTP " + code);
            }
            return c;
        }
        throw new IOException("too many redirects");
    }

    private static String readBody(HttpURLConnection c, int maxBytes) throws IOException {
        try (InputStream in = c.getInputStream()) {
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[16384];
            int n;
            while (bos.size() < maxBytes && (n = in.read(buf)) > 0) {
                int take = Math.min(n, maxBytes - bos.size());
                bos.write(buf, 0, take);
            }
            return new String(bos.toByteArray(), StandardCharsets.UTF_8);
        } finally {
            c.disconnect();
        }
    }

    // ------------------------------------------------------------------ search
    private static String webSearch(String query) {
        String enc = URLEncoder.encode(query);
        String ddgUrl = "https://duckduckgo.com/?q=" + enc;
        String result = null;
        String via = "DuckDuckGo";
        try {
            String html = readBody(open("https://lite.duckduckgo.com/lite/?q=" + enc, 12000, 20000), 900000);
            result = parseDdgLite(html);
        } catch (Throwable ignored) {}
        if (result == null || result.isEmpty()) {
            try {
                String html = readBody(open("https://html.duckduckgo.com/html/?q=" + enc, 12000, 20000), 900000);
                result = parseDdgHtml(html);
            } catch (Throwable ignored) {}
        }
        if (result == null || result.isEmpty()) {
            try {
                result = wikiSearch(query);
                via = "Wikipedia";
            } catch (Throwable ignored) {}
        }
        if (result == null || result.isEmpty()) {
            addSite("search", "Search: " + query, ddgUrl, "no results");
            return "No search results found for: " + query;
        }
        addSite("search", "Search: " + query, ddgUrl, via + " · " + result.replace('\n', ' '));
        return result;
    }

    private static String stripTags(String s) {
        return decodeEntities(s.replaceAll("<[^>]+>", "")).replaceAll("\\s+", " ").trim();
    }

    private static String parseDdgLite(String html) {
        List<String> links = new ArrayList<>();
        List<String> titles = new ArrayList<>();
        List<String> snippets = new ArrayList<>();
        Matcher m = Pattern.compile("href=\"([^\"]+)\"[^>]*class='result-link'[^>]*>(.*?)</a>", Pattern.DOTALL).matcher(html);
        while (m.find()) {
            String href = decodeEntities(m.group(1));
            if (href.contains("uddg=")) {
                try {
                    int i = href.indexOf("uddg=");
                    String u = href.substring(i + 5);
                    int amp = u.indexOf('&');
                    if (amp >= 0) u = u.substring(0, amp);
                    href = URLDecoder.decode(u, "UTF-8");
                } catch (Throwable ignored) {}
            } else if (href.startsWith("//")) {
                href = "https:" + href;
            }
            links.add(href);
            titles.add(stripTags(m.group(2)));
        }
        Matcher sm = Pattern.compile("<td class='result-snippet'>(.*?)</td>", Pattern.DOTALL).matcher(html);
        while (sm.find()) snippets.add(stripTags(sm.group(1)));
        if (links.isEmpty()) return null;
        StringBuilder sb = new StringBuilder();
        int n = Math.min(6, links.size());
        int total = 0;
        for (int i = 0; i < n; i++) {
            String sn = i < snippets.size() ? snippets.get(i) : "";
            String line = (i + 1) + ". " + titles.get(i) + "\n   " + links.get(i) + "\n   " + sn + "\n";
            if (total + line.length() > 1700) break;
            sb.append(line);
            total += line.length();
        }
        return sb.toString().trim();
    }

    private static String parseDdgHtml(String html) {
        List<String> links = new ArrayList<>();
        List<String> titles = new ArrayList<>();
        List<String> snippets = new ArrayList<>();
        Matcher m = Pattern.compile("class=\"result__a\"[^>]*href=\"([^\"]+)\"[^>]*>(.*?)</a>", Pattern.DOTALL).matcher(html);
        while (m.find()) {
            String href = decodeEntities(m.group(1));
            if (href.contains("uddg=")) {
                try {
                    int i = href.indexOf("uddg=");
                    String u = href.substring(i + 5);
                    int amp = u.indexOf('&');
                    if (amp >= 0) u = u.substring(0, amp);
                    href = URLDecoder.decode(u, "UTF-8");
                } catch (Throwable ignored) {}
            } else if (href.startsWith("//")) {
                href = "https:" + href;
            }
            links.add(href);
            titles.add(stripTags(m.group(2)));
        }
        Matcher sm = Pattern.compile("class=\"result__snippet\"[^>]*>(.*?)</a>", Pattern.DOTALL).matcher(html);
        while (sm.find()) snippets.add(stripTags(sm.group(1)));
        if (links.isEmpty()) return null;
        StringBuilder sb = new StringBuilder();
        int n = Math.min(6, links.size());
        int total = 0;
        for (int i = 0; i < n; i++) {
            String sn = i < snippets.size() ? snippets.get(i) : "";
            String line = (i + 1) + ". " + titles.get(i) + "\n   " + links.get(i) + "\n   " + sn + "\n";
            if (total + line.length() > 1700) break;
            sb.append(line);
            total += line.length();
        }
        return sb.toString().trim();
    }

    private static String wikiSearch(String query) throws Exception {
        String enc = URLEncoder.encode(query);
        String json = readBody(open("https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=" + enc + "&srlimit=5&format=json&utf8=1", 12000, 20000), 400000);
        JSONObject root = new JSONObject(json);
        JSONArray arr = root.getJSONObject("query").getJSONArray("search");
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < Math.min(5, arr.length()); i++) {
            JSONObject r = arr.getJSONObject(i);
            String title = r.getString("title");
            String sn = stripTags(r.optString("snippet", ""));
            String url = "https://en.wikipedia.org/wiki/" + URLEncoder.encode(title.replace(' ', '_')).replace("%3A", ":");
            sb.append(i + 1).append(". ").append(title).append("\n   ").append(url).append("\n   ").append(sn).append("\n");
        }
        return sb.toString().trim();
    }

    // ------------------------------------------------------------------ fetch
    private static String webFetch(String urlStr) {
        String u = urlStr.trim();
        if (u.isEmpty()) return "error: empty url";
        if (!u.startsWith("http://") && !u.startsWith("https://")) {
            if (u.startsWith("//")) u = "https:" + u;
            else if (u.matches("[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}.*")) u = "https://" + u;
            else return "error: url must start with http:// or https://";
        }
        try {
            HttpURLConnection c = open(u, 15000, 20000);
            String finalUrl = c.getURL().toString();
            String ct = c.getContentType() == null ? "" : c.getContentType().toLowerCase();
            String body = readBody(c, 700000);
            String title = "";
            String text;
            if (ct.contains("html") || ct.isEmpty() || body.trim().startsWith("<")) {
                Matcher tm = Pattern.compile("<title[^>]*>(.*?)</title>", Pattern.DOTALL | Pattern.CASE_INSENSITIVE).matcher(body);
                if (tm.find()) title = stripTags(tm.group(1));
                String s = body;
                s = s.replaceAll("(?is)<script[^>]*>.*?</script>", " ");
                s = s.replaceAll("(?is)<style[^>]*>.*?</style>", " ");
                s = s.replaceAll("(?is)<noscript[^>]*>.*?</noscript>", " ");
                s = s.replaceAll("(?is)<svg[^>]*>.*?</svg>", " ");
                s = s.replaceAll("(?is)<head[^>]*>.*?</head>", " ");
                s = s.replaceAll("(?is)<!--.*?-->", " ");
                s = s.replaceAll("(?i)<br\\s*/?>|</p>|</div>|</li>|</h[1-6]>|</tr>", "\n");
                s = s.replaceAll("<[^>]+>", " ");
                s = decodeEntities(s);
                s = s.replaceAll("[ \\t\\x0B\\f\\r]+", " ").replaceAll("\\n\\s*\\n+", "\n").trim();
                text = s;
            } else if (ct.contains("json")) {
                title = u;
                text = body;
            } else {
                title = u;
                text = body;
            }
            if (title.isEmpty()) title = finalUrl;
            if (text.length() > 2400) text = text.substring(0, 2400) + " …[truncated]";
            addSite("page", title, finalUrl, text);
            StringBuilder sb = new StringBuilder();
            if (!title.isEmpty()) sb.append("# ").append(title).append("\n");
            sb.append("URL: ").append(finalUrl).append("\n\n").append(text);
            return sb.toString();
        } catch (Throwable t) {
            String msg = t.getMessage();
            return "error fetching " + u + ": " + (msg == null ? t.toString() : msg);
        }
    }

    // ------------------------------------------------------------------ code
    private static String runCode(String code) {
        final StringBuilder out = new StringBuilder();
        final long deadline = System.currentTimeMillis() + 4000;
        final long[] steps = {0};
        ContextFactory cf = new ContextFactory() {
            @Override
            protected void observeInstructionCount(Context cx, int instructionCount) {
                steps[0] += instructionCount;
                if (System.currentTimeMillis() > deadline) throw new RuntimeException("execution timed out (4 s)");
            }
        };
        Context cx = null;
        try {
            cx = cf.enterContext();
            cx.setOptimizationLevel(-1);
            cx.setInstructionObserverThreshold(10000);
            cx.setLanguageVersion(Context.VERSION_ES6);
            cx.setClassShutter(className -> false);
            Scriptable scope = cx.initStandardObjects();
            ScriptableObject.putProperty(scope, "print", new BaseFunction() {
                @Override
                public Object call(Context c, Scriptable sc, Scriptable thisObj, Object[] args) {
                    for (int i = 0; i < args.length; i++) {
                        if (i > 0) out.append(' ');
                        out.append(Context.toString(args[i]));
                    }
                    out.append('\n');
                    return Undefined.instance;
                }
            });
            Object res = cx.evaluateString(scope, code, "run_code", 1, null);
            String rs = Context.toString(res);
            if (res != null && !(res instanceof Undefined)) {
                if (out.length() > 0 && !out.toString().endsWith("\n")) out.append('\n');
                out.append("=> ").append(rs).append('\n');
            }
            String s = out.toString().trim();
            if (s.isEmpty()) s = "(no output)";
            if (s.length() > 2200) s = s.substring(0, 2200) + " …[truncated]";
            return "JavaScript output:\n" + s;
        } catch (Throwable t) {
            String msg = t.getMessage();
            String s = out.toString().trim();
            String err = (msg == null ? t.toString() : msg);
            if (err.length() > 400) err = err.substring(0, 400);
            return "JavaScript error: " + err + (s.isEmpty() ? "" : "\npartial output:\n" + s);
        } finally {
            if (cx != null) Context.exit();
        }
    }

    // ------------------------------------------------------------------ entities
    public static String decodeEntities(String s) {
        if (s == null || s.indexOf('&') < 0) return s == null ? "" : s;
        StringBuilder sb = new StringBuilder(s.length());
        Matcher m = Pattern.compile("&(#x?[0-9a-fA-F]+|[a-zA-Z]{2,10});").matcher(s);
        int last = 0;
        while (m.find()) {
            sb.append(s, last, m.start());
            String e = m.group(1);
            int cp = -1;
            try {
                if (e.startsWith("#x") || e.startsWith("#X")) cp = Integer.parseInt(e.substring(2), 16);
                else if (e.startsWith("#")) cp = Integer.parseInt(e.substring(1));
                else {
                    switch (e) {
                        case "amp": cp = '&'; break;
                        case "lt": cp = '<'; break;
                        case "gt": cp = '>'; break;
                        case "quot": cp = '"'; break;
                        case "apos": cp = '\''; break;
                        case "nbsp": cp = ' '; break;
                        case "ndash": cp = '–'; break;
                        case "mdash": cp = '—'; break;
                        case "hellip": cp = '…'; break;
                        case "rsquo": cp = '’'; break;
                        case "lsquo": cp = '‘'; break;
                        case "ldquo": cp = '“'; break;
                        case "rdquo": cp = '”'; break;
                        case "middot": cp = '·'; break;
                        case "copy": cp = '©'; break;
                        case "reg": cp = '®'; break;
                        case "deg": cp = '°'; break;
                        default: cp = -1;
                    }
                }
            } catch (Throwable ignored) { cp = -1; }
            if (cp >= 0) sb.appendCodePoint(cp); else sb.append(m.group());
            last = m.end();
        }
        sb.append(s, last, s.length());
        return sb.toString();
    }
}
