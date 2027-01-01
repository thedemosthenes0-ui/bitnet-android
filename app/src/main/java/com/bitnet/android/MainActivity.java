package com.bitnet.android;

import android.app.Activity;
import android.app.AlertDialog;
import android.app.DownloadManager;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.res.ColorStateList;
import android.graphics.Insets;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.text.Editable;
import android.text.InputType;
import android.text.TextWatcher;
import android.text.format.DateUtils;
import android.view.Gravity;
import android.view.HapticFeedbackConstants;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowManager;
import android.view.inputmethod.InputMethodManager;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.PopupMenu;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONObject;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** The whole app: model download, chat, history, sources and settings, on plain views. */
public class MainActivity extends Activity implements AgentHarness.Ui, EngineClient.Listener, MessageView.Actions {
    private static final String[][] IDEAS = {
            {"Explain something", "Explain how a neural processing unit differs from a GPU, in simple terms."},
            {"Write code", "Write a Python function that finds the longest word in a sentence."},
            {"Draft a message", "Draft a short, polite message asking a colleague to move our meeting to tomorrow."},
            {"Look something up", "Search the web for today's top technology news and summarise it."}};

    private enum State { STARTING, COMPILING, READY, FAILED }

    private final Handler ui = new Handler(Looper.getMainLooper());
    private final ExecutorService work = Executors.newSingleThreadExecutor();
    private W w;
    private SharedPreferences prefs;

    private FrameLayout root, chatArea;
    private View chatScreen, setupScreen, sheet;
    private LinearLayout messages, empty, prepCard;
    private ScrollView scroll;
    private EditText input;
    private TextView status, toolsChip, prepTitle, prepText;
    private ProgressBar prepBar;
    private ImageView send, sources, jump;

    private TextView setupText, setupButton;
    private ProgressBar setupBar;
    private long downloadId = -1, lastBytes, lastTime;
    private double speed;

    private EngineClient engine;
    private Tokenizer tokenizer;
    private AgentHarness harness;
    private State state = State.STARTING;
    private int loadDone, loadTotal = 1, crashes;
    private long loadStart;
    private boolean started, destroyed, atBottom = true, updatePosted;
    private String failure = "";

    private Chat chat = new Chat();
    private Chat.Message live;      // answer being written, or waiting for the engine
    private boolean queued;         // live waits for the engine
    private MessageView liveView;
    private List<Chat> history = new ArrayList<>();

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        w = new W(this);
        prefs = getSharedPreferences("bitnet", MODE_PRIVATE);
        engine = new EngineClient(this);
        root = new FrameLayout(this);
        root.setBackgroundColor(W.BG);
        getWindow().setDecorFitsSystemWindows(false);
        getWindow().setStatusBarColor(0);
        getWindow().setNavigationBarColor(0);
        root.setOnApplyWindowInsetsListener((v, in) -> {
            Insets i = in.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.ime() | WindowInsets.Type.displayCutout());
            v.setPadding(i.left, i.top, i.right, i.bottom);
            return WindowInsets.CONSUMED;
        });
        setContentView(root);
        if (Build.VERSION.SDK_INT >= 33) getOnBackInvokedDispatcher().registerOnBackInvokedCallback(0, this::back);
        history = Chat.loadAll(getFilesDir());
        if (!history.isEmpty() && System.currentTimeMillis() - history.get(0).updated < 60 * 60000L) chat = history.get(0);
        if (ModelStore.modelReady(this) && ModelStore.tokenizerReady(this)) showChat(); else showSetup();
        shared(getIntent());
    }

    @Override protected void onNewIntent(Intent i) { super.onNewIntent(i); shared(i); }

    /** Text shared from another app goes into the message box. */
    private void shared(Intent i) {
        String t = i == null || !Intent.ACTION_SEND.equals(i.getAction()) ? null : i.getStringExtra(Intent.EXTRA_TEXT);
        if (t == null || input == null) return;
        input.setText(t);
        input.setSelection(0);
    }

    @Override protected void onStop() { super.onStop(); chat.save(getFilesDir()); }

    @Override protected void onDestroy() {
        destroyed = true;
        ui.removeCallbacksAndMessages(null);
        engine.stop();
        work.shutdownNow();
        super.onDestroy();
    }

    private void back() { if (sheet != null) closeSheet(); else moveTaskToBack(true); }

    @Override @SuppressWarnings("deprecation") public void onBackPressed() { back(); }

    // ------------------------------------------------------------------ setup: model download
    private void showSetup() {
        LinearLayout c = w.col();
        c.setGravity(Gravity.CENTER_VERTICAL);
        c.setPadding(w.dp(28), w.dp(24), w.dp(28), w.dp(24));
        ImageView mark = new ImageView(this);
        mark.setImageResource(R.drawable.ic_mark);
        c.addView(mark, w.lp(w.dp(112), w.dp(112), -30, 0, 0, 0));
        c.addView(w.bold("Set up BitNet", 28, W.TEXT));
        TextView t = w.text("BitNet is a chat model that runs on this phone's NPU. Download it once (1.2 GB) and it works without internet. Web search is optional.", 16, W.DIM);
        t.setLineSpacing(0, 1.25f);
        c.addView(t, w.lp(W.MATCH, W.WRAP, 0, 10, 0, 28));
        setupBar = bar();
        c.addView(setupBar, w.lp(W.MATCH, w.dp(6)));
        setupText = w.text("", 14, W.DIM);
        setupText.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        c.addView(setupText, w.lp(W.MATCH, W.WRAP, 0, 12, 0, 20));
        setupButton = w.button("Download model", true, v -> startDownload());
        c.addView(setupButton, w.lp(W.MATCH, W.WRAP));
        ScrollView s = new ScrollView(this);
        s.setFillViewport(true);
        s.addView(c);
        setupScreen = s;
        root.addView(s);
        downloadId = ModelStore.findOngoing(this);
        if (ModelStore.modelReady(this)) fetchTokenizer();
        else if (downloadId >= 0) { setupButton.setVisibility(View.GONE); pollDownload(); }
        else { setupBar.setVisibility(View.GONE); setupText.setText("From huggingface.co. Wi-Fi is recommended."); }
    }

    private ProgressBar bar() {
        ProgressBar p = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        p.setMax(1000);
        p.setProgressTintList(ColorStateList.valueOf(W.ACCENT));
        p.setProgressBackgroundTintList(ColorStateList.valueOf(W.LINE));
        return p;
    }

    private void setupFailed(String why) {
        setupBar.setVisibility(View.GONE);
        setupText.setText(why);
        setupButton.setText("Try again");
        setupButton.setVisibility(View.VISIBLE);
    }

    private void startDownload() {
        if (ModelStore.modelReady(this)) { fetchTokenizer(); return; }
        if (getExternalFilesDir(null).getUsableSpace() < 2_600_000_000L) { setupFailed("Not enough storage. BitNet needs about 2.5 GB free."); return; }
        downloadId = ModelStore.startModelDownload(this);
        if (downloadId < 0) { setupFailed("The system downloader did not start. Check that Downloads is enabled in system settings."); return; }
        setupButton.setVisibility(View.GONE);
        setupBar.setVisibility(View.VISIBLE);
        setupText.setText("Starting…");
        lastTime = 0;
        speed = 0;
        pollDownload();
    }

    private void pollDownload() {
        if (destroyed) return;
        long[] q = ModelStore.queryDownload(this, downloadId);
        if (q == null) { setupFailed("The download was cancelled."); return; }
        if (q[2] == DownloadManager.STATUS_SUCCESSFUL) {
            if (ModelStore.modelReady(this)) fetchTokenizer(); else setupFailed("The downloaded file is incomplete.");
            return;
        }
        if (q[2] == DownloadManager.STATUS_FAILED) { setupFailed("The download failed after " + ModelStore.humanBytes(q[0]) + "."); return; }
        long now = SystemClock.uptimeMillis();
        if (lastTime > 0 && now > lastTime) speed = speed * 0.8 + 0.2 * (q[0] - lastBytes) * 1000.0 / (now - lastTime);
        lastTime = now;
        lastBytes = q[0];
        setupBar.setVisibility(View.VISIBLE);
        setupBar.setProgress((int) (q[0] * 1000 / ModelStore.MODEL_BYTES));
        long left = speed > 20000 ? (long) ((ModelStore.MODEL_BYTES - q[0]) / speed) : -1;
        setupText.setText(q[2] == DownloadManager.STATUS_PAUSED ? "Waiting for a connection · " + ModelStore.humanBytes(q[0]) + " done"
                : ModelStore.humanBytes(q[0]) + " of " + ModelStore.humanBytes(ModelStore.MODEL_BYTES) + (left < 0 ? "" : left >= 60 ? " · about " + (left / 60 + 1) + " min left" : " · less than a minute left"));
        ui.postDelayed(this::pollDownload, 700);
    }

    private void fetchTokenizer() {
        setupButton.setVisibility(View.GONE);
        setupText.setText("Finishing…");
        work.execute(() -> {
            try {
                ModelStore.downloadTokenizerFiles(this);
                ui.post(() -> { root.removeView(setupScreen); setupScreen = null; showChat(); });
            } catch (Exception e) { ui.post(() -> setupFailed("Could not finish the download: " + Tools.reason(e))); }
        });
    }

    // ------------------------------------------------------------------ chat screen
    private void showChat() {
        LinearLayout c = w.col();
        LinearLayout h = w.row();
        h.setPadding(w.dp(4), w.dp(4), w.dp(4), w.dp(4));
        h.addView(w.icon(R.drawable.ic_menu, "Chats and settings", W.TEXT, v -> openDrawer()), w.lp(w.dp(48), w.dp(48)));
        LinearLayout t = w.col();
        t.addView(w.bold("BitNet", 18, W.TEXT));
        status = w.line(w.text("Starting…", 13, W.DIM));
        t.addView(status);
        t.setOnClickListener(v -> { if (state == State.FAILED) startEngine(); });
        h.addView(t, w.lp(0, W.WRAP, 1));
        ((LinearLayout.LayoutParams) t.getLayoutParams()).setMarginStart(w.dp(8));
        sources = w.icon(R.drawable.ic_globe, "Web pages used in this chat", W.TEXT, v -> openSources());
        h.addView(sources, w.lp(w.dp(48), w.dp(48)));
        h.addView(w.icon(R.drawable.ic_add, "New chat", W.TEXT, v -> openChat(new Chat())), w.lp(w.dp(48), w.dp(48)));
        c.addView(h);

        prepCard = w.col();
        prepCard.setBackground(w.round(W.PANEL, 16));
        prepCard.setPadding(w.dp(16), w.dp(14), w.dp(16), w.dp(16));
        prepTitle = w.bold("", 15, W.TEXT);
        prepCard.addView(prepTitle);
        prepText = w.text("", 14, W.DIM);
        prepText.setLineSpacing(0, 1.2f);
        prepCard.addView(prepText, w.lp(W.MATCH, W.WRAP, 0, 4, 0, 12));
        prepBar = bar();
        prepCard.addView(prepBar, w.lp(W.MATCH, w.dp(6)));
        prepCard.setVisibility(View.GONE);
        c.addView(prepCard, w.lp(W.MATCH, W.WRAP, 12, 4, 12, 4));

        chatArea = new FrameLayout(this);
        scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setClipToPadding(false);
        messages = w.col();
        messages.setPadding(w.dp(18), w.dp(8), w.dp(18), w.dp(20));
        scroll.addView(messages);
        scroll.setOnScrollChangeListener((v, x, y, ox, oy) -> {
            boolean bottom = y + scroll.getHeight() >= messages.getHeight() - w.dp(48);
            if (bottom || y < oy) atBottom = bottom; // growing text alone never unpins
            jump.setVisibility(atBottom || messages.getHeight() <= scroll.getHeight() ? View.GONE : View.VISIBLE);
        });
        messages.addOnLayoutChangeListener((v, l, tp, r, bt, ol, ot, or, ob) -> { if (atBottom && bt != ob) scroll.post(this::toBottom); });
        scroll.addOnLayoutChangeListener((v, l, tp, r, bt, ol, ot, or, ob) -> { if (atBottom && bt != ob) scroll.post(this::toBottom); });
        chatArea.addView(scroll);
        jump = w.icon(R.drawable.ic_down, "Go to the newest message", W.TEXT, v -> { atBottom = true; scroll.smoothScrollTo(0, messages.getHeight()); });
        jump.setBackground(w.press(w.outline(W.RAISED, W.LINE, 24), 24));
        jump.setVisibility(View.GONE);
        FrameLayout.LayoutParams jp = new FrameLayout.LayoutParams(w.dp(48), w.dp(48), Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL);
        jp.bottomMargin = w.dp(10);
        chatArea.addView(jump, jp);
        c.addView(chatArea, w.lp(W.MATCH, 0, 1));

        LinearLayout box = w.col();
        box.setBackground(w.round(W.PANEL, 24));
        box.setPadding(w.dp(6), w.dp(4), w.dp(6), w.dp(6));
        input = new EditText(this);
        input.setHint("Message BitNet");
        input.setHintTextColor(W.FAINT);
        input.setTextColor(W.TEXT);
        input.setTextSize(16);
        input.setBackground(null);
        input.setMaxLines(7);
        input.setMinHeight(w.dp(48));
        input.setGravity(Gravity.CENTER_VERTICAL);
        input.setPadding(w.dp(14), w.dp(8), w.dp(14), w.dp(4));
        input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES | InputType.TYPE_TEXT_FLAG_AUTO_CORRECT);
        input.addTextChangedListener(new TextWatcher() {
            public void beforeTextChanged(CharSequence s, int a, int b, int c) {}
            public void onTextChanged(CharSequence s, int a, int b, int c) {}
            public void afterTextChanged(Editable e) { refreshSend(); }
        });
        box.addView(input, w.lp(W.MATCH, W.WRAP));
        LinearLayout row = w.row();
        toolsChip = w.text("", 14, W.DIM);
        toolsChip.setGravity(Gravity.CENTER_VERTICAL);
        toolsChip.setMinHeight(w.dp(48));
        toolsChip.setPadding(w.dp(14), 0, w.dp(16), 0);
        toolsChip.setCompoundDrawablePadding(w.dp(8));
        toolsChip.setBackground(w.press(null, 24));
        toolsChip.setOnClickListener(v -> {
            prefs.edit().putBoolean("tools", !toolsOn()).apply();
            refreshTools();
            applySettings();
        });
        row.addView(toolsChip);
        row.addView(new View(this), w.lp(0, 1, 1));
        send = w.icon(R.drawable.ic_up, "Send", 0xFF0B1220, v -> { if (live != null) stopAnswer(); else submit(); });
        row.addView(send, w.lp(w.dp(48), w.dp(48)));
        box.addView(row);
        c.addView(box, w.lp(W.MATCH, W.WRAP, 10, 4, 10, 10));
        chatScreen = c;
        root.addView(c);
        refreshTools();
        render();
        if (!started) { started = true; startEngine(); }
    }

    private boolean toolsOn() { return prefs.getBoolean("tools", true); }

    private void refreshTools() {
        boolean on = toolsOn();
        toolsChip.setText(on ? "Web and code on" : "Web and code off");
        toolsChip.setTextColor(on ? W.ACCENT : W.DIM);
        android.graphics.drawable.Drawable d = getDrawable(R.drawable.ic_globe).mutate();
        d.setTint(on ? W.ACCENT : W.DIM);
        d.setBounds(0, 0, w.dp(20), w.dp(20));
        toolsChip.setCompoundDrawablesRelative(d, null, null, null);
        toolsChip.setContentDescription(on ? "Web search and code are on. Tap to turn off" : "Web search and code are off. Tap to turn on");
    }

    private void refreshSend() {
        boolean busy = live != null, can = busy || input.getText().toString().trim().length() > 0;
        send.setImageResource(busy ? R.drawable.ic_stop : R.drawable.ic_up);
        send.setContentDescription(busy ? "Stop" : "Send");
        send.setTooltipText(busy ? "Stop" : "Send");
        send.setEnabled(can);
        send.setImageTintList(ColorStateList.valueOf(busy ? W.TEXT : can ? 0xFF0B1220 : W.FAINT));
        send.setBackground(w.press(w.round(busy || !can ? W.RAISED : W.ACCENT, 24), 24));
    }

    private void toBottom() { scroll.scrollTo(0, messages.getHeight()); }

    /** Rebuilds the message list; streaming goes through refreshLive instead. */
    private void render() {
        messages.removeAllViews();
        liveView = null;
        int n = chat.messages.size();
        for (int i = 0; i < n; i++) {
            Chat.Message m = chat.messages.get(i);
            if (m.user) addUser(m);
            else {
                MessageView v = new MessageView(w, m, this);
                v.update(i == n - 1, showStats(), waitText());
                messages.addView(v, w.lp(W.MATCH, W.WRAP, 0, 10, 0, 6));
                if (m == live) liveView = v;
            }
        }
        if (n == 0) addEmpty();
        atBottom = true;
        jump.setVisibility(View.GONE);
        sources.setVisibility(chat.sites().isEmpty() ? View.GONE : View.VISIBLE);
        refreshSend();
    }

    private void addEmpty() {
        LinearLayout e = w.col();
        e.setGravity(Gravity.CENTER_VERTICAL);
        e.addView(w.bold("What can I help with?", 25, W.TEXT));
        TextView s = w.text("Runs on this phone. Your chats stay here.", 15, W.DIM);
        e.addView(s, w.lp(W.MATCH, W.WRAP, 0, 6, 0, 18));
        for (String[] x : IDEAS) {
            LinearLayout r = w.col();
            r.setPadding(w.dp(16), w.dp(12), w.dp(16), w.dp(12));
            r.addView(w.bold(x[0], 15, W.TEXT));
            r.addView(w.text(x[1], 14, W.DIM));
            r.setBackground(w.press(w.outline(0, W.LINE, 16), 16));
            r.setOnClickListener(v -> { input.setText(x[1]); input.setSelection(x[1].length()); input.requestFocus(); getSystemService(InputMethodManager.class).showSoftInput(input, 0); });
            e.addView(r, w.lp(W.MATCH, W.WRAP, 0, 0, 0, 10));
        }
        empty = e;
        messages.addView(e, w.lp(W.MATCH, W.MATCH));
    }

    private void addUser(Chat.Message m) {
        LinearLayout r = w.row();
        r.setGravity(Gravity.END);
        TextView t = w.text(m.text, 16, W.TEXT);
        t.setLineSpacing(0, 1.18f);
        t.setBackground(w.press(w.round(W.RAISED, 20), 20));
        t.setPadding(w.dp(16), w.dp(11), w.dp(16), w.dp(11));
        t.setOnLongClickListener(v -> { userMenu(t, m); return true; });
        r.addView(t);
        r.setPadding(w.dp(48), 0, 0, 0);
        messages.addView(r, w.lp(W.MATCH, W.WRAP, 0, 12, 0, 6));
    }

    private void userMenu(View at, Chat.Message m) {
        PopupMenu p = new PopupMenu(this, at, Gravity.END);
        p.getMenu().add("Copy");
        if (live == null) p.getMenu().add("Edit and resend");
        p.setOnMenuItemClickListener(i -> {
            if (i.getTitle().equals("Copy")) copy(m.text);
            else {
                int k = chat.messages.indexOf(m);
                if (k < 0 || live != null) return true;
                chat.messages.subList(k, chat.messages.size()).clear();
                if (chat.messages.isEmpty()) Chat.delete(getFilesDir(), chat.id);
                input.setText(m.text);
                input.setSelection(m.text.length());
                render();
            }
            return true;
        });
        p.show();
    }

    // ------------------------------------------------------------------ sending
    private void submit() {
        String t = input.getText().toString().trim();
        if (t.isEmpty() || live != null) return;
        input.setText("");
        send.performHapticFeedback(HapticFeedbackConstants.CONFIRM);
        Chat.Message u = new Chat.Message(true);
        u.text = t;
        chat.messages.add(u);
        ask();
    }

    private void ask() {
        live = new Chat.Message(false);
        live.running = true;
        chat.messages.add(live);
        chat.updated = System.currentTimeMillis();
        if (!history.contains(chat)) history.add(0, chat);
        render();
        queued = state != State.READY;
        if (state == State.FAILED) startEngine();
        if (!queued) begin();
        keepAwake();
    }

    private void begin() {
        queued = false;
        final Chat c = chat;
        final Chat.Message m = live;
        work.execute(() -> { harness.setChat(c, false); harness.answer(m); });
        refreshStatus();
    }

    private void stopAnswer() {
        if (queued) { live.stopped = true; queued = false; onFinished(live); return; }
        work.execute(() -> harness.stop());
    }

    @Override public void retry() {
        if (live != null || chat.messages.isEmpty()) return;
        chat.messages.remove(chat.messages.size() - 1);
        ask();
    }

    @Override public void copy(String text) {
        getSystemService(ClipboardManager.class).setPrimaryClip(ClipData.newPlainText("BitNet", text));
        if (Build.VERSION.SDK_INT < 33) Toast.makeText(this, "Copied", Toast.LENGTH_SHORT).show(); // newer versions show it themselves
    }

    @Override public void open(String url) {
        try { startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(url))); } catch (Exception e) { Toast.makeText(this, "No app can open this link", Toast.LENGTH_SHORT).show(); }
    }

    private boolean showStats() { return prefs.getBoolean("stats", true); }

    private String waitText() { return queued || state != State.READY ? "Your message is queued. It is answered as soon as BitNet is ready." : "Thinking…"; }

    private void keepAwake() {
        if (live != null || state == State.COMPILING) getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }

    // ------------------------------------------------------------------ harness callbacks (background thread)
    @Override public void onUpdate() {
        if (updatePosted) return;
        updatePosted = true;
        ui.postDelayed(this::refreshLive, 50);
    }

    private void refreshLive() {
        updatePosted = false;
        if (live == null || liveView == null) return;
        liveView.update(true, showStats(), waitText());
        refreshStatus();
        if (sources.getVisibility() != View.VISIBLE && !chat.sites().isEmpty()) sources.setVisibility(View.VISIBLE);
    }

    @Override public void onFinished(Chat.Message m) {
        ui.post(() -> {
            m.running = false;
            if (live != m) return;
            MessageView v = liveView;
            live = null;
            liveView = null;
            if (v != null) v.update(true, showStats(), "");
            chat.save(getFilesDir());
            refreshSend();
            refreshStatus();
            keepAwake();
        });
    }

    // ------------------------------------------------------------------ engine
    private void startEngine() {
        state = State.STARTING;
        loadDone = 0;
        loadStart = SystemClock.uptimeMillis();
        refreshStatus();
        work.execute(() -> {
            try {
                if (tokenizer == null) {
                    tokenizer = Tokenizer.load(ModelStore.tokenizerFile(this));
                    harness = new AgentHarness(engine, tokenizer, this);
                }
                engine.start(this);
            } catch (Exception e) { ui.post(() -> engineFailed("BitNet could not start: " + Tools.reason(e))); }
        });
    }

    private void engineFailed(String why) {
        state = State.FAILED;
        failure = why;
        if (live != null) {
            live.error = why;
            queued = false;
            onFinished(live);
        }
        refreshStatus();
        keepAwake();
    }

    @Override public void onEvent(String ev, JSONObject o) {
        switch (ev) {
            case "load": {
                boolean compile = o.optString("phase").equals("compile");
                int d = o.optInt("done"), t = o.optInt("total", 1);
                ui.post(() -> { state = compile ? State.COMPILING : State.STARTING; loadDone = d; loadTotal = Math.max(1, t); refreshStatus(); keepAwake(); });
                break;
            }
            case "loaded":
                ui.post(() -> { state = State.READY; crashes = 0; ready(); });
                break;
            case "error":
                if (state != State.READY) { String m = o.optString("msg"); ui.post(() -> engineFailed(m)); break; }
            default:
                harness.onEvent(ev, o);
        }
    }

    private void ready() {
        refreshStatus();
        keepAwake();
        work.execute(() -> ModelStore.deleteOldCaches(this));
        if (live != null && queued) begin(); else applySettings();
    }

    @Override public void onExit(int code) {
        ui.post(() -> {
            if (destroyed || state == State.FAILED) return;
            boolean wasReady = state == State.READY;
            if (wasReady) work.execute(() -> harness.fail("BitNet stopped unexpectedly. It is starting again; tap the arrow to retry."));
            if (++crashes <= 2) startEngine();
            else engineFailed("BitNet stopped unexpectedly (code " + code + "). Close other large apps and try again.");
        });
    }

    /** Hands the settings to the harness and preloads the prompt, so the first answer starts sooner. */
    private void applySettings() {
        final Chat c = chat;
        final boolean tools = toolsOn(), idle = live == null && state == State.READY;
        final String custom = prefs.getString("custom", "");
        final EngineClient.Style style = EngineClient.Style.valueOf(prefs.getString("style", "BALANCED"));
        work.execute(() -> {
            if (harness == null) return;
            harness.toolsOn = tools;
            harness.custom = custom;
            harness.style = style;
            harness.setChat(c, true);
            if (idle) harness.warm();
        });
    }

    private void refreshStatus() {
        if (status == null) return;
        String s;
        int color = W.DIM;
        boolean card = false;
        if (state == State.COMPILING) {
            int pct = loadDone * 100 / loadTotal;
            s = "Preparing the NPU · " + pct + "%";
            card = true;
            prepTitle.setText("Preparing the NPU");
            prepText.setText("This happens once after an update and takes a few minutes. You can already write a message. Keep the app open.");
            prepBar.setVisibility(View.VISIBLE);
            prepBar.setProgress(loadDone * 1000 / loadTotal);
        } else if (state == State.STARTING) s = loadDone > 0 ? "Starting · " + loadDone * 100 / loadTotal + "%" : "Starting…";
        else if (state == State.FAILED) {
            s = "Not running. Tap to start again";
            color = W.BAD;
            card = true;
            prepTitle.setText("BitNet is not running");
            prepText.setText(failure);
            prepBar.setVisibility(View.GONE);
        } else if (live == null) s = "Ready · on this phone";
        else if (live.tokPerSec > 0 || live.tokens > 1) {
            s = live.tokPerSec > 0 && showStats() ? String.format(Locale.US, "Writing · %.0f tok/s", live.tokPerSec) : "Writing";
        } else s = "Reading your message";
        status.setText(s);
        status.setTextColor(color);
        prepCard.setVisibility(card ? View.VISIBLE : View.GONE);
        if (live != null && liveView != null && live.text.isEmpty()) liveView.update(true, showStats(), waitText());
    }

    // ------------------------------------------------------------------ drawer and sheets
    private void hideKeyboard() {
        getSystemService(InputMethodManager.class).hideSoftInputFromWindow(root.getWindowToken(), 0);
        input.clearFocus();
    }

    private void closeSheet() {
        if (sheet == null) return;
        root.removeView(sheet);
        sheet = null;
        chatScreen.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_AUTO);
    }

    /** Panel over the chat: from the left edge (drawer) or the bottom. */
    private LinearLayout panel(String title, boolean drawer) {
        closeSheet();
        hideKeyboard();
        FrameLayout f = new FrameLayout(this);
        View shade = new View(this);
        shade.setBackgroundColor(0x99000000);
        shade.setContentDescription("Close");
        shade.setOnClickListener(v -> closeSheet());
        f.addView(shade);
        LinearLayout c = w.col();
        c.setClickable(true);
        c.setBackground(w.round(W.PANEL, 20));
        LinearLayout h = w.row();
        h.setPadding(w.dp(20), w.dp(8), w.dp(6), w.dp(4));
        TextView t = w.bold(title, 20, W.TEXT);
        t.setAccessibilityHeading(true);
        h.addView(t, w.lp(0, W.WRAP, 1));
        h.addView(w.icon(R.drawable.ic_close, "Close", W.DIM, v -> closeSheet()), w.lp(w.dp(48), w.dp(48)));
        c.addView(h);
        int width = getResources().getDisplayMetrics().widthPixels;
        FrameLayout.LayoutParams p = drawer ? new FrameLayout.LayoutParams(Math.min(w.dp(330), width - w.dp(56)), W.MATCH, Gravity.START)
                : new FrameLayout.LayoutParams(Math.min(w.dp(560), width), W.WRAP, Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL);
        if (!drawer) p.topMargin = w.dp(64);
        f.addView(c, p);
        sheet = f;
        root.addView(f);
        chatScreen.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS);
        shade.setAlpha(0);
        shade.animate().alpha(1).setDuration(160);
        if (drawer) { c.setTranslationX(-w.dp(330)); c.animate().translationX(0).setDuration(200).setInterpolator(new android.view.animation.DecelerateInterpolator(2)); }
        else { c.setTranslationY(w.dp(240)); c.animate().translationY(0).setDuration(200).setInterpolator(new android.view.animation.DecelerateInterpolator(2)); }
        return c;
    }

    private LinearLayout scrolling(LinearLayout panel, boolean fill) {
        ScrollView s = new ScrollView(this);
        LinearLayout l = w.col();
        s.addView(l);
        panel.addView(s, w.lp(W.MATCH, fill ? 0 : W.WRAP, 1));
        return l;
    }

    private void openChat(Chat c) {
        if (live != null) { Toast.makeText(this, "Stop the answer first", Toast.LENGTH_SHORT).show(); return; }
        chat.save(getFilesDir());
        chat = c;
        closeSheet();
        render();
        applySettings();
    }

    private void openDrawer() {
        LinearLayout p = panel("Chats", true);
        LinearLayout list = scrolling(p, true);
        history.sort((a, b) -> Long.compare(b.updated, a.updated));
        if (history.isEmpty()) list.addView(w.text("Your chats will be listed here.", 15, W.DIM), w.lp(W.MATCH, W.WRAP, 20, 12, 20, 0));
        for (Chat c : new ArrayList<>(history)) {
            LinearLayout r = w.row();
            r.setPadding(w.dp(12), 0, 0, 0);
            r.setBackground(w.press(c == chat ? w.round(W.RAISED, 12) : null, 12));
            LinearLayout t = w.col();
            t.addView(w.line(w.text(c.title(), 15.5f, W.TEXT)));
            t.addView(w.text(System.currentTimeMillis() - c.updated < 60000 ? "Just now" : DateUtils.getRelativeTimeSpanString(c.updated, System.currentTimeMillis(), DateUtils.MINUTE_IN_MILLIS), 12.5f, W.FAINT));
            r.addView(t, w.lp(0, W.WRAP, 1));
            r.addView(w.icon(R.drawable.ic_delete, "Delete chat", W.FAINT, v -> confirm("Delete this chat?", c.title(), "Delete", () -> { remove(c); openDrawer(); })), w.lp(w.dp(48), w.dp(56)));
            r.setOnClickListener(v -> { if (c == chat) closeSheet(); else openChat(c); });
            list.addView(r, w.lp(W.MATCH, W.WRAP, 8, 1, 8, 1));
        }
        LinearLayout s = w.row();
        s.setPadding(w.dp(20), 0, w.dp(20), 0);
        s.setMinimumHeight(w.dp(56));
        s.addView(w.glyph(R.drawable.ic_settings, W.DIM), w.lp(w.dp(22), w.dp(22)));
        s.addView(w.text("Settings", 16, W.TEXT), w.lp(W.WRAP, W.WRAP, 14, 0, 0, 0));
        s.setBackground(w.press(null, 12));
        s.setOnClickListener(v -> openSettings());
        p.addView(s, w.lp(W.MATCH, W.WRAP, 0, 4, 0, 8));
    }

    private void remove(Chat c) {
        if (c == chat && live != null) { Toast.makeText(this, "Stop the answer first", Toast.LENGTH_SHORT).show(); return; }
        history.remove(c);
        Chat.delete(getFilesDir(), c.id);
        if (c == chat) { chat = new Chat(); render(); applySettings(); }
    }

    private void confirm(String title, String text, String yes, Runnable r) {
        new AlertDialog.Builder(this).setTitle(title).setMessage(text).setNegativeButton("Cancel", null).setPositiveButton(yes, (d, i) -> r.run()).show();
    }

    private void openSources() {
        LinearLayout l = scrolling(panel("Web pages used", false), false);
        l.setPadding(w.dp(20), 0, w.dp(20), w.dp(20));
        for (Chat.Site s : chat.sites()) l.addView(MessageView.site(w, s, this::open), w.lp(W.MATCH, W.WRAP));
    }

    private void openSettings() {
        LinearLayout l = scrolling(panel("Settings", false), false);
        l.setPadding(w.dp(20), 0, w.dp(20), w.dp(20));
        l.addView(w.bold("Answer style", 15, W.TEXT));
        LinearLayout seg = w.row();
        String[][] styles = {{"PRECISE", "Precise"}, {"BALANCED", "Balanced"}, {"CREATIVE", "Creative"}};
        for (String[] s : styles) {
            TextView t = w.button(s[1], false, null);
            t.setPadding(0, 0, 0, 0);
            t.setOnClickListener(v -> { prefs.edit().putString("style", s[0]).apply(); paintStyles(seg, styles); applySettings(); });
            LinearLayout.LayoutParams p = w.lp(0, w.dp(48), 1);
            if (seg.getChildCount() > 0) p.setMarginStart(w.dp(8));
            seg.addView(t, p);
        }
        paintStyles(seg, styles);
        l.addView(seg, w.lp(W.MATCH, W.WRAP, 0, 10, 0, 22));

        l.addView(w.bold("Custom instructions", 15, W.TEXT));
        l.addView(w.text("Added to every chat, for example your name or how you like answers.", 14, W.DIM));
        EditText e = new EditText(this);
        e.setText(prefs.getString("custom", ""));
        e.setHint("Answer in British English.");
        e.setHintTextColor(W.FAINT);
        e.setTextColor(W.TEXT);
        e.setTextSize(15.5f);
        e.setMaxLines(5);
        e.setFilters(new android.text.InputFilter[]{new android.text.InputFilter.LengthFilter(600)});
        e.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
        e.setBackground(w.round(W.RAISED, 14));
        e.setPadding(w.dp(14), w.dp(12), w.dp(14), w.dp(12));
        l.addView(e, w.lp(W.MATCH, W.WRAP, 0, 10, 0, 16));
        e.addOnAttachStateChangeListener(new View.OnAttachStateChangeListener() {
            public void onViewAttachedToWindow(View v) {}
            public void onViewDetachedFromWindow(View v) {
                String s = e.getText().toString().trim();
                if (destroyed || s.equals(prefs.getString("custom", ""))) return;
                prefs.edit().putString("custom", s).apply();
                applySettings();
            }
        });

        android.widget.Switch sw = new android.widget.Switch(this);
        sw.setText("Show speed under answers");
        sw.setTextColor(W.TEXT);
        sw.setTextSize(15.5f);
        sw.setMinHeight(w.dp(52));
        sw.setChecked(showStats());
        sw.setOnCheckedChangeListener((v, on) -> { prefs.edit().putBoolean("stats", on).apply(); if (live == null) render(); });
        l.addView(sw, w.lp(W.MATCH, W.WRAP));

        l.addView(w.bold("About", 15, W.TEXT), w.lp(W.WRAP, W.WRAP, 0, 18, 0, 4));
        String v = "";
        try { v = getPackageManager().getPackageInfo(getPackageName(), 0).versionName; } catch (Exception ignored) {}
        TextView a = w.text("BitNet " + v + "\nModel: Microsoft BitNet b1.58 2B 4T, running on the MediaTek NPU.\nIt is a small model. It can be wrong, so check what matters.", 14, W.DIM);
        a.setLineSpacing(0, 1.25f);
        l.addView(a, w.lp(W.MATCH, W.WRAP, 0, 0, 0, 14));
        l.addView(w.button("Copy diagnostics", false, x -> copy(diagnostics())), w.lp(W.MATCH, W.WRAP, 0, 0, 0, 10));
        TextView del = w.button("Delete all chats", false, x -> confirm("Delete all chats?", "This cannot be undone.", "Delete all", () -> {
            if (live != null) { Toast.makeText(this, "Stop the answer first", Toast.LENGTH_SHORT).show(); return; }
            for (Chat c : new ArrayList<>(history)) remove(c);
            closeSheet();
        }));
        del.setTextColor(W.BAD);
        l.addView(del, w.lp(W.MATCH, W.WRAP));
    }

    private void paintStyles(LinearLayout seg, String[][] styles) {
        String now = prefs.getString("style", "BALANCED");
        for (int i = 0; i < styles.length; i++) {
            boolean on = styles[i][0].equals(now);
            TextView t = (TextView) seg.getChildAt(i);
            t.setTextColor(on ? 0xFF0B1220 : W.TEXT);
            t.setBackground(w.press(w.round(on ? W.ACCENT : W.RAISED, 14), 14));
            t.setSelected(on);
        }
    }

    private String diagnostics() {
        return Build.MANUFACTURER + " " + Build.MODEL + ", " + Build.HARDWARE + ", Android " + Build.VERSION.RELEASE + "\nState: " + state + " " + failure + "\n" + engine.log();
    }
}
