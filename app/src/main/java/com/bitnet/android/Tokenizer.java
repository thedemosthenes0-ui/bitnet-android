package com.bitnet.android;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileInputStream;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.CharBuffer;
import java.nio.charset.CharsetDecoder;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Llama-3 style byte-level BPE tokenizer loaded from HuggingFace tokenizer.json
 * (model: BPE with ignore_merges=true, 128000 vocab + 256 added special tokens).
 */
public class Tokenizer {
    public static final int VOCAB = 128256;
    public static final int BOS = 128000;
    public static final int EOT = 128009;
    public static final int END_OF_TEXT = 128001;

    // Llama-3 / tiktoken pre-tokenizer regex, compiled as ordered anchored alternatives
    // (Android's java.util.regex does not support scoped inline flags like (?i:...)).
    private static final String[] ALT_SRC = {
            "'s|'t|'re|'ve|'m|'ll|'d",
            "[^\\r\\n\\p{L}\\p{N}]?\\p{L}+",
            "\\p{N}{1,3}",
            " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*",
            "\\s*[\\r\\n]+",
            "\\s+(?!\\S)",
            "\\s+",
    };

    private final Map<String, Integer> vocab = new HashMap<>(160000);
    private final String[] idToToken = new String[VOCAB];
    private final Map<String, Integer> merges = new HashMap<>(300000);
    private final Map<String, Integer> specials = new HashMap<>(300);
    private final Pattern[] splitAlts;
    private final Pattern specialPat;

    private final char[] byteToChar = new char[256];
    private final int[] charToByte = new int[65536];
    private final int[] byteToCharInt = new int[256];

    private Tokenizer() {
        for (int i = 0; i < charToByte.length; i++) charToByte[i] = -1;
        int n = 0;
        for (int b = 0; b < 256; b++) {
            int cp;
            if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
                cp = b;
            } else {
                cp = 256 + n;
                n++;
            }
            byteToChar[b] = (char) cp;
            byteToCharInt[b] = cp;
            if (cp < charToByte.length) charToByte[cp] = b;
        }
        splitAlts = new Pattern[ALT_SRC.length];
        for (int i = 0; i < ALT_SRC.length; i++) {
            int flags = i == 0 ? (Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CASE) : 0;
            splitAlts[i] = Pattern.compile(ALT_SRC[i], flags);
        }
        specialPat = Pattern.compile("<\\|[a-zA-Z0-9_]+\\|>");
    }

    public static Tokenizer load(File tokenizerJson) throws Exception {
        Tokenizer t = new Tokenizer();
        String json;
        try (InputStream in = new FileInputStream(tokenizerJson)) {
            byte[] buf = new byte[(int) tokenizerJson.length()];
            int off = 0, r;
            while (off < buf.length && (r = in.read(buf, off, buf.length - off)) > 0) off += r;
            json = new String(buf, 0, off, StandardCharsets.UTF_8);
        }
        JSONObject root = new JSONObject(json);
        JSONObject model = root.getJSONObject("model");
        JSONObject voc = model.getJSONObject("vocab");
        java.util.Iterator<String> it = voc.keys();
        while (it.hasNext()) {
            String k = it.next();
            int id = voc.getInt(k);
            t.vocab.put(k, id);
            if (id >= 0 && id < VOCAB) t.idToToken[id] = k;
        }
        JSONArray mg = model.getJSONArray("merges");
        for (int i = 0; i < mg.length(); i++) {
            Object o = mg.get(i);
            String key;
            if (o instanceof String) {
                key = (String) o;
            } else if (o instanceof JSONArray) {
                JSONArray a = (JSONArray) o;
                key = a.getString(0) + " " + a.getString(1);
            } else continue;
            t.merges.put(key, i);
        }
        JSONArray added = root.optJSONArray("added_tokens");
        if (added != null) {
            for (int i = 0; i < added.length(); i++) {
                JSONObject a = added.getJSONObject(i);
                int id = a.optInt("id", -1);
                String content = a.optString("content", "");
                if (id >= 0 && id < VOCAB) {
                    t.idToToken[id] = content;
                    if (a.optBoolean("special", false) || id >= 128000) {
                        t.specials.put(content, id);
                    }
                }
            }
        }
        return t;
    }

    public boolean isSpecial(int id) {
        return id >= 128000;
    }

    /** Token id -> raw byte string (byte-level decoded). Empty for special tokens. */
    public byte[] tokenBytes(int id) {
        if (id < 0 || id >= VOCAB) return new byte[0];
        String s = idToToken[id];
        if (s == null || id >= 128000) return new byte[0];
        byte[] out = new byte[s.length()];
        int n = 0;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            int b = c < charToByte.length ? charToByte[c] : -1;
            if (b >= 0) out[n++] = (byte) b;
            else {
                byte[] utf = String.valueOf(c).getBytes(StandardCharsets.UTF_8);
                if (n + utf.length <= out.length) {
                    System.arraycopy(utf, 0, out, n, utf.length);
                    n += utf.length;
                }
            }
        }
        if (n == out.length) return out;
        byte[] r = new byte[n];
        System.arraycopy(out, 0, r, 0, n);
        return r;
    }

    public String decode(int[] ids) {
        java.io.ByteArrayOutputStream bos = new java.io.ByteArrayOutputStream();
        for (int id : ids) {
            byte[] b = tokenBytes(id);
            bos.write(b, 0, b.length);
        }
        return new String(bos.toByteArray(), StandardCharsets.UTF_8);
    }

    public int[] encode(String text) {
        List<Integer> out = new ArrayList<>(text.length() / 3 + 8);
        Matcher sm = specialPat.matcher(text);
        int last = 0;
        while (sm.find()) {
            Integer sid = specials.get(sm.group());
            if (sid != null) {
                if (sm.start() > last) encodeOrdinary(text.substring(last, sm.start()), out);
                out.add(sid);
                last = sm.end();
            }
        }
        if (last < text.length()) encodeOrdinary(text.substring(last), out);
        int[] arr = new int[out.size()];
        for (int i = 0; i < arr.length; i++) arr[i] = out.get(i);
        return arr;
    }

    /** Plain text: "<|eot_id|>" and friends inside it stay text and cannot end or forge a turn. */
    public void encodeText(String text, List<Integer> out) { encodeOrdinary(text, out); }

    private void encodeOrdinary(String text, List<Integer> out) {
        if (text.isEmpty()) return;
        int len = text.length();
        int pos = 0;
        while (pos < len) {
            int end = -1;
            for (Pattern p : splitAlts) {
                Matcher m = p.matcher(text);
                m.region(pos, len);
                if (m.lookingAt() && m.end() > pos) { end = m.end(); break; }
            }
            if (end < 0) {
                // cannot happen for the Llama-3 regex (final \s+ / letter branches cover everything);
                // stay safe and emit the remaining code point as bytes
                int cp = text.codePointAt(pos);
                end = pos + Character.charCount(cp);
            }
            bpe(byteLevel(text.substring(pos, end)), out);
            pos = end;
        }
    }

    private String byteLevel(String s) {
        byte[] bytes = s.getBytes(StandardCharsets.UTF_8);
        StringBuilder sb = new StringBuilder(bytes.length);
        for (byte b : bytes) sb.append(byteToChar[b & 0xFF]);
        return sb.toString();
    }

    private void bpe(String piece, List<Integer> out) {
        if (piece.isEmpty()) return;
        Integer direct = vocab.get(piece);
        if (direct != null) { out.add(direct); return; }
        // symbols as code points (all chars < 0x8000 here)
        List<String> syms = new ArrayList<>(piece.length());
        for (int i = 0; i < piece.length(); ) {
            int cp = piece.codePointAt(i);
            int len = Character.charCount(cp);
            syms.add(piece.substring(i, i + len));
            i += len;
        }
        while (syms.size() > 1) {
            int bestRank = Integer.MAX_VALUE;
            int bestIdx = -1;
            for (int i = 0; i + 1 < syms.size(); i++) {
                String key = syms.get(i) + " " + syms.get(i + 1);
                Integer r = merges.get(key);
                if (r != null && r < bestRank) {
                    bestRank = r;
                    bestIdx = i;
                }
            }
            if (bestIdx < 0) break;
            String a = syms.get(bestIdx), b = syms.get(bestIdx + 1);
            String merged = a + b;
            List<String> next = new ArrayList<>(syms.size());
            for (int i = 0; i < syms.size(); ) {
                if (i + 1 < syms.size() && syms.get(i).equals(a) && syms.get(i + 1).equals(b)) {
                    next.add(merged);
                    i += 2;
                } else {
                    next.add(syms.get(i));
                    i++;
                }
            }
            syms = next;
        }
        for (String s : syms) {
            Integer id = vocab.get(s);
            if (id != null) {
                out.add(id);
            } else {
                // fall back to bytes one by one
                byte[] bytes = s.getBytes(StandardCharsets.UTF_8);
                for (byte b : bytes) {
                    Integer bid = vocab.get(String.valueOf(byteToChar[b & 0xFF]));
                    if (bid != null) out.add(bid);
                }
            }
        }
    }

    /** Incremental UTF-8 decoder for streaming token pieces. */
    public static class Stream {
        private final Tokenizer tok;
        private final CharsetDecoder dec;

        public Stream(Tokenizer t) {
            tok = t;
            dec = StandardCharsets.UTF_8.newDecoder()
                    .onMalformedInput(CodingErrorAction.REPLACE)
                    .onUnmappableCharacter(CodingErrorAction.REPLACE);
        }

        /** Feeds one token id and returns the newly decodable text (may be empty). */
        public String push(int id) {
            byte[] b = tok.tokenBytes(id);
            if (b.length == 0) return "";
            ByteBuffer bb = ByteBuffer.wrap(b);
            CharBuffer cb = CharBuffer.allocate(b.length + 8);
            dec.decode(bb, cb, false);
            cb.flip();
            return cb.toString();
        }

        public String finish() {
            ByteBuffer bb = ByteBuffer.allocate(0);
            CharBuffer cb = CharBuffer.allocate(16);
            dec.decode(bb, cb, true);
            dec.flush(cb);
            cb.flip();
            return cb.toString();
        }
    }
}
