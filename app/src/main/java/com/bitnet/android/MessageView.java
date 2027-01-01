package com.bitnet.android;

import android.net.Uri;
import android.text.method.LinkMovementMethod;
import android.graphics.Typeface;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.HorizontalScrollView;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;

import org.json.JSONObject;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/** One assistant message. update() only touches the parts that changed, so streaming stays cheap. */
class MessageView extends LinearLayout {
    interface Actions { void copy(String text); void retry(); void open(String url); }

    private final W w;
    private final Actions act;
    private final Chat.Message m;
    private final LinearLayout steps, body, foot;
    private final TextView waiting, thinkLabel, think, error, stats;
    private final ImageView retry;
    private final List<Md.Block> shown = new ArrayList<>();
    private final List<String> stepState = new ArrayList<>();
    private String lastText = null;

    MessageView(W w, Chat.Message m, Actions act) {
        super(w.c);
        this.w = w;
        this.m = m;
        this.act = act;
        setOrientation(VERTICAL);
        thinkLabel = w.text("Show reasoning", 13.5f, W.DIM);
        thinkLabel.setGravity(Gravity.CENTER_VERTICAL);
        thinkLabel.setMinHeight(w.dp(48));
        think = w.text("", 14, W.DIM);
        think.setLineSpacing(0, 1.25f);
        think.setVisibility(GONE);
        thinkLabel.setOnClickListener(v -> {
            boolean open = think.getVisibility() != VISIBLE;
            think.setVisibility(open ? VISIBLE : GONE);
            thinkLabel.setText(open ? "Hide reasoning" : "Show reasoning");
        });
        steps = w.col();
        body = w.col();
        waiting = w.text("", 15, W.DIM);
        error = w.text("", 14, W.BAD);
        foot = w.row();
        foot.addView(w.icon(R.drawable.ic_copy, "Copy answer", W.FAINT, v -> act.copy(m.text)), w.lp(w.dp(48), w.dp(48)));
        retry = w.icon(R.drawable.ic_refresh, "Answer again", W.FAINT, v -> act.retry());
        foot.addView(retry, w.lp(w.dp(48), w.dp(48)));
        stats = w.text("", 12.5f, W.FAINT);
        foot.addView(stats, w.lp(W.WRAP, W.WRAP, 6, 0, 0, 0));
        addView(thinkLabel);
        addView(think, w.lp(W.MATCH, W.WRAP, 0, 0, 0, 8));
        addView(steps);
        addView(body);
        addView(waiting, w.lp(W.MATCH, W.WRAP, 0, 4, 0, 4));
        addView(error, w.lp(W.MATCH, W.WRAP, 0, 6, 0, 0));
        addView(foot, w.lp(W.MATCH, W.WRAP, -14, 0, 0, 0));
    }

    /** last: only the newest answer can be regenerated. */
    void update(boolean last, boolean showStats, String waitText) {
        boolean hasThink = !m.reasoning.isEmpty();
        thinkLabel.setVisibility(hasThink ? VISIBLE : GONE);
        if (hasThink) think.setText(m.reasoning); else think.setVisibility(GONE);
        updateSteps();
        String text = m.text;
        if (!text.equals(lastText)) { lastText = text; updateBody(Md.parse(text)); }
        boolean toolRunning = !m.steps.isEmpty() && m.steps.get(m.steps.size() - 1).result == null;
        boolean wait = m.running && text.isEmpty() && !toolRunning;
        waiting.setVisibility(wait ? VISIBLE : GONE);
        if (wait) waiting.setText(waitText);
        String e = !m.error.isEmpty() ? m.error : !m.running && text.isEmpty() ? (m.stopped ? "Stopped before an answer." : "No answer came back. Try again.") : "";
        error.setVisibility(e.isEmpty() ? GONE : VISIBLE);
        error.setText(e);
        foot.setVisibility(m.running ? GONE : VISIBLE);
        retry.setVisibility(last ? VISIBLE : GONE);
        boolean st = showStats && m.tokPerSec > 0;
        stats.setVisibility(st ? VISIBLE : GONE);
        if (st) stats.setText(String.format(Locale.US, "%.1f tok/s · %d tokens · first after %.1f s%s", m.tokPerSec, m.tokens, m.ttftMs / 1000.0, m.stopped ? " · stopped" : ""));
    }

    // ------------------------------------------------------------------ tools
    private void updateSteps() {
        for (int i = 0; i < m.steps.size(); i++) {
            Chat.Step s = m.steps.get(i);
            String state = s.result == null ? "run" : s.failed ? "fail" : "ok";
            if (i < stepState.size() && stepState.get(i).equals(state)) continue;
            View v = stepView(s);
            if (i < stepState.size()) { steps.removeViewAt(i); stepState.set(i, state); } else stepState.add(state);
            steps.addView(v, i, w.lp(W.MATCH, W.WRAP, 0, 2, 0, 8));
        }
    }

    private static String arg(Chat.Step s, String key) {
        try { return new JSONObject(s.args).optString(key, s.args); } catch (Exception e) { return s.args; }
    }

    private View stepView(Chat.Step s) {
        boolean run = s.result == null;
        int icon = R.drawable.ic_code;
        String title = run ? "Running code" : s.failed ? "Code failed" : "Ran code", sub = arg(s, "code");
        if (s.tool.equals("web_search")) {
            icon = R.drawable.ic_search;
            sub = arg(s, "query");
            title = run ? "Searching the web" : s.failed ? "Search failed" : s.sites.isEmpty() ? "No results" : "Searched the web · " + s.sites.size() + (s.sites.size() == 1 ? " page" : " pages");
        } else if (s.tool.equals("web_fetch")) {
            icon = R.drawable.ic_page;
            sub = arg(s, "url");
            title = run ? "Reading a page" : s.failed ? "Could not read the page" : "Read a page";
        } else if (!s.tool.equals("run_code")) { title = "Unknown tool: " + s.tool; sub = s.args; }
        LinearLayout card = w.col();
        card.setBackground(w.round(W.PANEL, 14));
        LinearLayout head = w.row();
        head.setPadding(w.dp(14), w.dp(10), w.dp(8), w.dp(10));
        head.setMinimumHeight(w.dp(56));
        head.addView(w.glyph(icon, s.failed ? W.BAD : run ? W.ACCENT : W.DIM), w.lp(w.dp(20), w.dp(20)));
        LinearLayout t = w.col();
        t.addView(w.line(w.bold(title, 14, W.TEXT)));
        t.addView(w.line(w.text(sub.replaceAll("\\s+", " ").trim(), 13, W.DIM)));
        head.addView(t, w.lp(0, W.WRAP, 1));
        ((LayoutParams) t.getLayoutParams()).setMarginStart(w.dp(12));
        card.addView(head);
        if (run) return card;
        ImageView chev = w.glyph(R.drawable.ic_chevron, W.DIM);
        head.addView(chev, w.lp(w.dp(24), w.dp(24)));
        head.setBackground(w.press(null, 14));
        head.setContentDescription(title + ", " + sub + ". Show details");
        LinearLayout detail = w.col();
        detail.setVisibility(GONE);
        detail.setPadding(w.dp(14), 0, w.dp(14), w.dp(12));
        head.setOnClickListener(v -> {
            if (detail.getChildCount() == 0) fillDetail(detail, s);
            boolean open = detail.getVisibility() != VISIBLE;
            detail.setVisibility(open ? VISIBLE : GONE);
            chev.animate().rotation(open ? 180 : 0).setDuration(150);
        });
        card.addView(detail);
        return card;
    }

    private void fillDetail(LinearLayout d, Chat.Step s) {
        if (s.tool.equals("run_code")) {
            d.addView(code("javascript", arg(s, "code")), w.lp(W.MATCH, W.WRAP));
            d.addView(w.text("Output", 13, W.DIM), w.lp(W.WRAP, W.WRAP, 0, 10, 0, 4));
            TextView o = w.text(s.result, 13.5f, W.TEXT);
            o.setTypeface(Typeface.MONOSPACE);
            o.setTextIsSelectable(true);
            d.addView(o);
        } else if (s.sites.isEmpty()) {
            TextView o = w.text(s.result, 13.5f, W.DIM);
            o.setTextIsSelectable(true);
            d.addView(o);
        } else for (Chat.Site x : s.sites) d.addView(site(w, x, act::open));
    }

    interface Open { void open(String url); }

    static View site(W w, Chat.Site x, Open open) {
        LinearLayout r = w.col();
        r.setPadding(0, w.dp(8), 0, w.dp(8));
        r.setMinimumHeight(w.dp(48));
        TextView t = w.bold(x.title.isEmpty() ? x.url : x.title, 14.5f, W.ACCENT);
        t.setMaxLines(2);
        r.addView(t);
        String host = Uri.parse(x.url).getHost();
        r.addView(w.line(w.text(host == null ? x.url : host, 12.5f, W.FAINT)));
        if (!x.snippet.isEmpty()) { TextView s = w.text(x.snippet, 13.5f, W.DIM); s.setMaxLines(3); s.setEllipsize(android.text.TextUtils.TruncateAt.END); r.addView(s); }
        r.setBackground(w.press(null, 8));
        r.setOnClickListener(v -> open.open(x.url));
        return r;
    }

    // ------------------------------------------------------------------ text
    private void updateBody(List<Md.Block> now) {
        int i = 0;
        while (i < shown.size() && i < now.size() && shown.get(i).same(now.get(i))) i++;
        if (i < shown.size() && i < now.size() && shown.get(i).sameShape(now.get(i))) { // the block being written
            setText(body.getChildAt(i), now.get(i));
            shown.set(i, now.get(i));
            i++;
        }
        if (i < shown.size()) { body.removeViews(i, shown.size() - i); shown.subList(i, shown.size()).clear(); }
        for (; i < now.size(); i++) { shown.add(now.get(i)); body.addView(block(now.get(i), i == 0)); }
    }

    private void setText(View v, Md.Block b) {
        TextView t = v.findViewWithTag("t");
        t.setText(b.type == Md.CODE || b.type == Md.TABLE ? b.text : Md.inline(b.text));
    }

    private View block(Md.Block b, boolean first) {
        int top = first ? 0 : b.type == Md.HEADING ? 18 : b.type == Md.ITEM ? 5 : 11;
        View v;
        if (b.type == Md.CODE || b.type == Md.TABLE) v = code(b.type == Md.TABLE ? "table" : b.label, b.text);
        else {
            TextView t = b.type == Md.HEADING ? w.bold("", b.level <= 1 ? 21 : b.level == 2 ? 19 : 17, W.TEXT) : w.text("", 16, b.type == Md.QUOTE ? W.DIM : W.TEXT);
            t.setTag("t");
            t.setLineSpacing(0, 1.22f);
            t.setTextIsSelectable(true);
            t.setMovementMethod(LinkMovementMethod.getInstance());
            v = t;
            if (b.type == Md.ITEM) {
                LinearLayout r = w.row();
                r.setGravity(Gravity.TOP);
                TextView k = w.text(b.label, 16, W.DIM);
                k.setLineSpacing(0, 1.22f);
                k.setMinWidth(w.dp(b.label.equals("•") ? 18 : 26));
                r.addView(k);
                r.addView(t, w.lp(0, W.WRAP, 1));
                r.setPadding(w.dp(4 + 18 * b.level), 0, 0, 0);
                v = r;
            } else if (b.type == Md.QUOTE) t.setPadding(w.dp(16), 0, 0, 0);
            setText(v, b);
        }
        v.setLayoutParams(w.lp(W.MATCH, W.WRAP, 0, top, 0, 0));
        return v;
    }

    private View code(String lang, String text) {
        LinearLayout c = w.col();
        c.setBackground(w.round(W.PANEL, 12));
        TextView t = w.text(text, 13.5f, 0xFFD7DBE0);
        t.setTypeface(Typeface.MONOSPACE);
        t.setLineSpacing(0, 1.2f);
        t.setTag("t");
        t.setTextIsSelectable(true);
        LinearLayout h = w.row();
        h.setPadding(w.dp(14), 0, 0, 0);
        h.addView(w.text(lang.isEmpty() ? "code" : lang, 12.5f, W.FAINT), w.lp(0, W.WRAP, 1));
        h.addView(w.icon(R.drawable.ic_copy, "Copy " + (lang.equals("table") ? "table" : "code"), W.DIM, v -> act.copy(t.getText().toString())), w.lp(w.dp(48), w.dp(44)));
        c.addView(h);
        HorizontalScrollView s = new HorizontalScrollView(w.c);
        s.setHorizontalScrollBarEnabled(false);
        s.addView(t, new ViewGroup.LayoutParams(W.WRAP, W.WRAP));
        s.setPadding(w.dp(14), 0, w.dp(14), w.dp(14));
        s.setClipToPadding(false);
        c.addView(s);
        return c;
    }
}
