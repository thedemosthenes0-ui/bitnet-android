package com.bitnet.android;

import android.graphics.Typeface;
import android.text.SpannableStringBuilder;
import android.text.Spanned;
import android.text.style.BackgroundColorSpan;
import android.text.style.ForegroundColorSpan;
import android.text.style.RelativeSizeSpan;
import android.text.style.StyleSpan;
import android.text.style.TypefaceSpan;
import android.text.style.URLSpan;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** The markdown a chat model writes: paragraphs, headings, lists, quotes, tables, code. */
final class Md {
    static final int TEXT = 0, HEADING = 1, ITEM = 2, QUOTE = 3, CODE = 4, TABLE = 5;

    static final class Block {
        final int type, level;
        final String label, text; // label: list marker or code language
        Block(int type, int level, String label, String text) { this.type = type; this.level = level; this.label = label; this.text = text; }
        boolean same(Block o) { return sameShape(o) && text.equals(o.text); }
        boolean sameShape(Block o) { return type == o.type && level == o.level && label.equals(o.label); }
    }

    private static final Pattern HEAD = Pattern.compile("^(#{1,6})\\s+(.*?)\\s*#*$");
    private static final Pattern LIST = Pattern.compile("^(\\s*)([-*+•]|\\d{1,3}[.)])\\s+(.*)$");
    private static final Pattern RULE = Pattern.compile("^\\s*([-*_])(\\s*\\1){2,}\\s*$");

    static List<Block> parse(String src) {
        List<Block> out = new ArrayList<>();
        StringBuilder para = new StringBuilder();
        String[] lines = src.split("\n", -1);
        for (int i = 0; i < lines.length; i++) {
            String l = lines[i], t = l.trim();
            if (t.startsWith("```")) {
                flush(out, para);
                StringBuilder code = new StringBuilder();
                int indent = l.indexOf('`');
                while (++i < lines.length && !lines[i].trim().startsWith("```")) {
                    String c = lines[i];
                    int cut = 0;
                    while (cut < indent && cut < c.length() && c.charAt(cut) == ' ') cut++;
                    code.append(c.substring(cut)).append('\n');
                }
                if (code.length() > 0) code.setLength(code.length() - 1);
                out.add(new Block(CODE, 0, t.substring(3).trim(), code.toString()));
                continue;
            }
            Matcher m;
            if (t.isEmpty() || RULE.matcher(l).matches()) flush(out, para);
            else if ((m = HEAD.matcher(t)).matches()) { flush(out, para); out.add(new Block(HEADING, m.group(1).length(), "", m.group(2))); }
            else if ((m = LIST.matcher(l)).matches()) {
                flush(out, para);
                String mark = m.group(2);
                out.add(new Block(ITEM, Math.min(3, m.group(1).replace("\t", "    ").length() / 2), Character.isDigit(mark.charAt(0)) ? mark : "•", m.group(3)));
            } else if (t.startsWith(">")) { flush(out, para); out.add(new Block(QUOTE, 0, "", t.substring(1).trim())); }
            else if (t.startsWith("|") && t.length() > 1) {
                flush(out, para);
                List<String[]> rows = new ArrayList<>();
                for (; i < lines.length && lines[i].trim().startsWith("|"); i++) {
                    String r = lines[i].trim();
                    if (r.matches("[|:\\-\\s]+")) continue;
                    String[] c = r.substring(1, r.endsWith("|") && r.length() > 1 ? r.length() - 1 : r.length()).split("\\|", -1);
                    for (int k = 0; k < c.length; k++) c[k] = c[k].replaceAll("\\*\\*|`", "").trim();
                    rows.add(c);
                }
                i--;
                out.add(new Block(TABLE, 0, "", table(rows)));
            } else { if (para.length() > 0) para.append(' '); para.append(t); if (l.endsWith("  ")) para.append('\n'); }
        }
        flush(out, para);
        return out;
    }

    private static void flush(List<Block> out, StringBuilder p) {
        String s = p.toString().trim();
        p.setLength(0);
        if (!s.isEmpty()) out.add(new Block(TEXT, 0, "", s));
    }

    private static String table(List<String[]> rows) {
        int n = 0;
        for (String[] r : rows) n = Math.max(n, r.length);
        int[] w = new int[n];
        for (String[] r : rows) for (int k = 0; k < r.length; k++) w[k] = Math.max(w[k], r[k].length());
        StringBuilder s = new StringBuilder();
        for (int i = 0; i < rows.size(); i++) {
            if (i > 0) s.append('\n');
            String[] r = rows.get(i);
            for (int k = 0; k < n; k++) {
                String c = k < r.length ? r[k] : "";
                s.append(c);
                if (k < n - 1) for (int x = c.length(); x < w[k] + 2; x++) s.append(' ');
            }
        }
        return s.toString();
    }

    private static final Pattern INLINE = Pattern.compile(
            "`([^`]+)`|\\*\\*(?=\\S)(.+?)(?<=\\S)\\*\\*|__(?=\\S)(.+?)(?<=\\S)__|(?<![*\\w])\\*(?=[^\\s*])([^*\\n]+?)(?<=\\S)\\*(?![*\\w])|\\[([^\\]]+)\\]\\((https?://[^\\s)]+)\\)|(https?://[^\\s<>()\\[\\]]*[^\\s<>()\\[\\].,;:!?'\"])");

    static CharSequence inline(String s) {
        SpannableStringBuilder b = new SpannableStringBuilder();
        inline(s, b);
        return b;
    }

    private static void inline(String s, SpannableStringBuilder b) {
        Matcher m = INLINE.matcher(s);
        int at = 0;
        while (m.find()) {
            b.append(s, at, m.start());
            at = m.end();
            int from = b.length();
            if (m.group(1) != null) {
                b.append(m.group(1));
                span(b, from, new TypefaceSpan("monospace"), new RelativeSizeSpan(0.92f), new BackgroundColorSpan(0xFF23272E));
            } else if (m.group(2) != null || m.group(3) != null) {
                inline(m.group(2) != null ? m.group(2) : m.group(3), b);
                span(b, from, new StyleSpan(Typeface.BOLD));
            } else if (m.group(4) != null) {
                inline(m.group(4), b);
                span(b, from, new StyleSpan(Typeface.ITALIC));
            } else {
                String url = m.group(6) != null ? m.group(6) : m.group(7);
                b.append(m.group(5) != null ? m.group(5) : url);
                span(b, from, new URLSpan(url), new ForegroundColorSpan(0xFF7FB4FF));
            }
        }
        b.append(s, at, s.length());
    }

    private static void span(SpannableStringBuilder b, int from, Object... spans) {
        for (Object o : spans) b.setSpan(o, from, b.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
    }
}
