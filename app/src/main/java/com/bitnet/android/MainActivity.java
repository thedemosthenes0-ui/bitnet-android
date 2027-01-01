package com.bitnet.android;

import android.app.Activity;
import android.app.DownloadManager;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Color;
import android.graphics.Insets;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.text.InputType;
import android.text.TextUtils;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowInsets;
import android.view.inputmethod.InputMethodManager;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;

import org.json.JSONObject;

import java.io.File;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

/** BitNet b1.58 2B4T on the MediaTek NPU: downloader, engine loader, chat UI, agent view. */
public class MainActivity extends Activity implements EngineClient.Listener, AgentHarness.Ui {
    private static final int BG = 0xFF0E0F11;
    private static final int PANEL = 0xFF17191C;
    private static final int PANEL2 = 0xFF131518;
    private static final int LINE = 0xFF1E2126;
    private static final int TEXT = 0xFFECEDEF;
    private static final int DIM = 0xFF9AA0A8;
    private static final int FAINT = 0xFF666C74;
    private static final int ACCENT = 0xFF7FB4FF;
    private static final int GREEN = 0xFF7FE0A8;
    private static final int GREEN_BG = 0xFF143026;
    private static final int YELLOW = 0xFFF2C94C;
    private static final int YELLOW_BG = 0xFF332A14;
    private static final int RED = 0xFFFF8A80;
    private static final int RED_BG = 0xFF2A1D1D;
    private static final int TEAL = 0xFF6FD3C7;

    private static final String PREFS = "bitnet";
    private static final String PREF_DL_ID = "dl_id";

    private FrameLayout root;
    private LinearLayout downloadView, chatView, sitesPanel, loadOverlay;
    private final Handler ui = new Handler(Looper.getMainLooper());

    // download views
    private ProgressBar dlProgress;
    private TextView tvDlStatus, tvTokStatus, btnDownload;
    private long downloadId = -1;
    private boolean downloadPolling = false;
    private long lastBytes = 0, lastTime = 0;
    private boolean tokenizerDlRunning = false;

    // chat views
    private ScrollView chatScroll;
    private LinearLayout msgContainer;
    private TextView welcomeView, tvNpu, tvRate, tvSites, tvNew, btnSend;
    private EditText input;
    private TextView tvReasonLabel, tvReason, tvAnswer, tvFooter;
    private LinearLayout toolsBox;
    private LinearLayout curMsg;
    private String curReasoning = "", curAnswer = "";
    private boolean reasonTouched = false;
    private TextView curToolStatus, curToolResult;
    private final ArrayDeque<Long> tokTimes = new ArrayDeque<>();
    private String lastRateText = "";
    private String lastPerf = "";
    private String lastPrefill = "";
    private long turnStartMs = 0;
    private long ttftMs = -1;

    // sites panel
    private LinearLayout sitesList;
    private TextView tvSitesCount;

    // load overlay
    private TextView tvLoadTitle, tvLoadDetail, tvLoadPct, btnRetry, tvLoadLog;
    private ProgressBar loadProgress;
    private long loadStart = 0;
    private boolean loadFailed = false;
    private String lastLoadDetail = "";

    // engine
    private EngineClient engine;
    private Tokenizer tokenizer;
    private AgentHarness harness;
    private final StringBuilder diagText = new StringBuilder();
    private boolean engineStartedOnce = false;
    private volatile boolean engineReady = false;
    private boolean started = false;
    private boolean destroyed = false;

    private final Runnable downloadTick = new Runnable() {
        @Override public void run() {
            if (destroyed || !downloadPolling) return;
            pollDownloadOnce();
            if (downloadPolling) ui.postDelayed(this, 500);
        }
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().setStatusBarColor(BG);
        getWindow().setNavigationBarColor(BG);
        engine = new EngineClient(this);
        root = new FrameLayout(this);
        root.setBackgroundColor(BG);
        root.setOnApplyWindowInsetsListener((v, insets) -> {
            Insets i = insets.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.ime());
            v.setPadding(0, i.top, 0, i.bottom);
            return insets;
        });
        buildDownloadView();
        buildChatView();
        buildLoadOverlay();
        buildSitesPanel();
        root.addView(downloadView);
        root.addView(chatView);
        root.addView(loadOverlay);
        root.addView(sitesPanel);
        setContentView(root);
        route();
    }

    @Override
    protected void onDestroy() {
        destroyed = true;
        downloadPolling = false;
        if (engine != null) engine.stop();
        super.onDestroy();
    }

    @Override
    public void onBackPressed() {
        if (sitesPanel != null && sitesPanel.getVisibility() == View.VISIBLE) {
            sitesPanel.setVisibility(View.GONE);
            return;
        }
        super.onBackPressed();
    }

    // ------------------------------------------------------------------ helpers
    private int dp(float v) { return Math.round(v * getResources().getDisplayMetrics().density); }

    private GradientDrawable roundBg(int color, float radiusDp) {
        GradientDrawable g = new GradientDrawable();
        g.setColor(color);
        g.setCornerRadius(dp(radiusDp));
        return g;
    }

    private GradientDrawable roundBgStroke(int color, int stroke, float radiusDp, float strokeDp) {
        GradientDrawable g = new GradientDrawable();
        g.setColor(color);
        g.setCornerRadius(dp(radiusDp));
        g.setStroke(dp(strokeDp), stroke);
        return g;
    }

    private TextView monoText(String text, float sizeSp, int color, boolean bold) {
        TextView t = new TextView(this);
        t.setText(text);
        t.setTextSize(TypedValue.COMPLEX_UNIT_SP, sizeSp);
        t.setTextColor(color);
        t.setTypeface(Typeface.create("monospace", bold ? Typeface.BOLD : Typeface.NORMAL));
        return t;
    }

    private TextView pillButton(String text, float sizeSp) {
        TextView t = monoText(text, sizeSp, 0xFFC9CCD1, true);
        t.setBackground(roundBg(PANEL, 14));
        t.setPadding(dp(12), dp(7), dp(12), dp(7));
        t.setClickable(true);
        t.setGravity(Gravity.CENTER);
        return t;
    }

    private LinearLayout.LayoutParams lp(int w, int h) { return new LinearLayout.LayoutParams(w, h); }
    private LinearLayout.LayoutParams lp(int w, int h, float weight) { return new LinearLayout.LayoutParams(w, h, weight); }
    private LinearLayout.LayoutParams lpMargins(int w, int h, int l, int t, int r, int b) {
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(w, h);
        p.setMargins(dp(l), dp(t), dp(r), dp(b));
        return p;
    }

    private void toastStatus(String s) {
        // brief non-blocking status shown as a toast-free input hint is noisy; ignore
    }

    // ------------------------------------------------------------------ download view
    private void buildDownloadView() {
        downloadView = new LinearLayout(this);
        downloadView.setOrientation(LinearLayout.VERTICAL);
        downloadView.setBackgroundColor(BG);
        downloadView.setPadding(dp(24), dp(8), dp(24), dp(16));
        downloadView.setGravity(Gravity.CENTER_HORIZONTAL);

        View topSpace = new View(this);
        downloadView.addView(topSpace, lp(ViewGroup.LayoutParams.MATCH_PARENT, 0, 0.55f));

        TextView title = new TextView(this);
        title.setText("BitNet b1.58");
        title.setTextColor(TEXT);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 34);
        title.setTypeface(Typeface.create("sans-serif", Typeface.BOLD));
        title.setGravity(Gravity.CENTER);
        downloadView.addView(title);

        TextView sub = monoText("2B4T  ·  MEDIATEK NPU 990  ·  OFFLINE", 10.5f, DIM, false);
        sub.setLetterSpacing(0.12f);
        sub.setGravity(Gravity.CENTER);
        downloadView.addView(sub, lpMargins(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 8, 0, 0));

        View mid = new View(this);
        downloadView.addView(mid, lp(ViewGroup.LayoutParams.MATCH_PARENT, dp(26)));

        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setBackground(roundBgStroke(PANEL2, LINE, 18, 1));
        card.setPadding(dp(18), dp(18), dp(18), dp(18));

        TextView ct = new TextView(this);
        ct.setText("Microsoft BitNet b1.58 2B-4T");
        ct.setTextColor(TEXT);
        ct.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f);
        ct.setTypeface(Typeface.create("sans-serif", Typeface.BOLD));
        card.addView(ct);

        TextView cs = new TextView(this);
        cs.setText("1.58-bit ternary model · 30 layers · 2.4B parameters\nmodel.safetensors 1.18 GB + tokenizer, from huggingface.co");
        cs.setTextColor(DIM);
        cs.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        cs.setLineSpacing(0, 1.25f);
        card.addView(cs, lpMargins(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 6, 0, 0));

        dlProgress = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        dlProgress.setMax(1000);
        dlProgress.setProgress(0);
        dlProgress.setProgressTintList(android.content.res.ColorStateList.valueOf(TEXT));
        dlProgress.setProgressBackgroundTintList(android.content.res.ColorStateList.valueOf(LINE));
        card.addView(dlProgress, lpMargins(ViewGroup.LayoutParams.MATCH_PARENT, dp(6), 0, 18, 0, 0));

        tvDlStatus = monoText("Preparing…", 11.5f, 0xFFC9CCD1, false);
        tvDlStatus.setLineSpacing(0, 1.25f);
        card.addView(tvDlStatus, lpMargins(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 10, 0, 0));

        btnDownload = monoText("DOWNLOAD MODEL", 12.5f, BG, true);
        btnDownload.setBackground(roundBg(TEXT, 22));
        btnDownload.setPadding(dp(14), dp(13), dp(14), dp(13));
        btnDownload.setGravity(Gravity.CENTER);
        btnDownload.setClickable(true);
        btnDownload.setLetterSpacing(0.06f);
        btnDownload.setOnClickListener(v -> onDownloadButton());
        card.addView(btnDownload, lpMargins(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 14, 0, 0));

        tvTokStatus = monoText("", 10.5f, FAINT, false);
        card.addView(tvTokStatus, lpMargins(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 10, 0, 0));

        downloadView.addView(card, lp(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        TextView foot = new TextView(this);
        foot.setText("Downloads directly from huggingface.co over the network. After this one-time download, BitNet runs fully offline on the NPU.");
        foot.setTextColor(FAINT);
        foot.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
        foot.setGravity(Gravity.CENTER);
        foot.setLineSpacing(0, 1.25f);
        downloadView.addView(foot, lpMargins(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, 6, 16, 6, 0));

        View bottomSpace = new View(this);
        downloadView.addView(bottomSpace, lp(ViewGroup.LayoutParams.MATCH_PARENT, 0, 0.45f));
    }

    private SharedPreferences prefs() { return getSharedPreferences(PREFS, MODE_PRIVATE); }

    private void route() {
        boolean m = ModelStore.modelReady(this);
        boolean t = ModelStore.tokenizerReady(this);
        if (m && t) {
            showChat();
        } else {
            showDownloadView();
            if (m && !t) {
                startTokenizerDownload();
            } else {
                resumeDownloadIfAny();
            }
        }
    }

    private void showDownloadView() {
        downloadView.setVisibility(View.VISIBLE);
        chatView.setVisibility(View.GONE);
    }

    private void showChat() {
        if (started) { downloadView.setVisibility(View.GONE); chatView.setVisibility(View.VISIBLE); return; }
        started = true;
        downloadView.setVisibility(View.GONE);
        chatView.setVisibility(View.VISIBLE);
        initTokenizerAndEngine();
    }

    private void resumeDownloadIfAny() {
        SharedPreferences p = prefs();
        long id = ModelStore.findOngoing(this);
        if (id >= 0) {
            downloadId = id;
            p.edit().putLong(PREF_DL_ID, id).apply();
            if (!downloadPolling) { downloadPolling = true; lastBytes = 0; lastTime = 0; ui.post(downloadTick); }
            return;
        }
        long prefId = p.getLong(PREF_DL_ID, -1);
        if (prefId >= 0) {
            long[] q = ModelStore.queryDownload(this, prefId);
            if (q != null && q[2] == DownloadManager.STATUS_FAILED) {
                tvDlStatus.setText("Download interrupted (" + ModelStore.humanBytes(q[0]) + " of 1.10 GB). Tap retry to start again.");
                btnDownload.setText("RETRY DOWNLOAD");
                btnDownload.setVisibility(View.VISIBLE);
                dlProgress.setProgress((int) Math.min(1000, q[0] * 1000 / ModelStore.MODEL_BYTES));
                return;
            }
        }
        tvDlStatus.setText("Not downloaded yet. 1.18 GB from huggingface.co.");
        btnDownload.setText("DOWNLOAD MODEL");
        btnDownload.setVisibility(View.VISIBLE);
    }

    private void onDownloadButton() {
        if (ModelStore.modelReady(this)) {
            startTokenizerDownload();
            return;
        }
        btnDownload.setVisibility(View.GONE);
        tvDlStatus.setText("Starting download…");
        File f = ModelStore.modelFile(this);
        try { if (f.exists()) f.delete(); } catch (Throwable ignored) {}
        long id = ModelStore.startModelDownload(this);
        if (id < 0) {
            tvDlStatus.setText("Could not start the system downloader.");
            btnDownload.setVisibility(View.VISIBLE);
            return;
        }
        downloadId = id;
        prefs().edit().putLong(PREF_DL_ID, id).apply();
        lastBytes = 0;
        lastTime = 0;
        downloadPolling = true;
        ui.removeCallbacks(downloadTick);
        ui.post(downloadTick);
    }

    private void pollDownloadOnce() {
        if (downloadId < 0) return;
        long[] q = ModelStore.queryDownload(this, downloadId);
        if (q == null) return;
        long bytes = q[0], total = q[1], status = q[2];
        if (total <= 0) total = ModelStore.MODEL_BYTES;
        long now = SystemClock.uptimeMillis();
        if (status == DownloadManager.STATUS_RUNNING || status == DownloadManager.STATUS_PENDING || status == DownloadManager.STATUS_PAUSED) {
            long dt = now - lastTime;
            long speed = dt > 300 ? Math.max(0, (bytes - lastBytes) * 1000 / dt) : 0;
            if (dt > 300) { lastBytes = bytes; lastTime = now; }
            if (lastTime == 0) { lastBytes = bytes; lastTime = now; }
            int prog = (int) Math.min(1000, bytes * 1000 / total);
            dlProgress.setProgress(prog);
            String eta = "";
            if (speed > 8000) {
                long left = (total - bytes) / speed;
                eta = " · " + (left >= 60 ? (left / 60) + "m " + (left % 60) + "s" : left + "s") + " left";
            }
            String s = (status == DownloadManager.STATUS_PAUSED ? "Paused · " : "") + ModelStore.humanBytes(bytes) + " / " + ModelStore.humanBytes(total)
                    + " · " + ModelStore.humanBytes(speed) + "/s" + eta;
            tvDlStatus.setText(s);
            btnDownload.setVisibility(View.GONE);
        } else if (status == DownloadManager.STATUS_SUCCESSFUL) {
            downloadPolling = false;
            dlProgress.setProgress(1000);
            tvDlStatus.setText("Download finished · verifying…");
            ui.postDelayed(this::afterModelDownload, 250);
        } else if (status == DownloadManager.STATUS_FAILED) {
            downloadPolling = false;
            tvDlStatus.setText("Download failed after " + ModelStore.humanBytes(bytes) + ". Tap retry.");
            btnDownload.setText("RETRY DOWNLOAD");
            btnDownload.setVisibility(View.VISIBLE);
        }
    }

    private void afterModelDownload() {
        File mf = ModelStore.modelFile(this);
        if (!ModelStore.modelReady(this)) {
            tvDlStatus.setText("Downloaded file is incomplete (" + ModelStore.humanBytes(mf.length()) + "). Tap retry.");
            btnDownload.setText("RETRY DOWNLOAD");
            btnDownload.setVisibility(View.VISIBLE);
            try { mf.delete(); } catch (Throwable ignored) {}
            return;
        }
        btnDownload.setVisibility(View.GONE);
        startTokenizerDownload();
    }

    private void startTokenizerDownload() {
        if (tokenizerDlRunning) return;
        if (ModelStore.tokenizerReady(this)) { route(); return; }
        tokenizerDlRunning = true;
        btnDownload.setVisibility(View.GONE);
        tvDlStatus.setText("Model ready (" + ModelStore.humanBytes(ModelStore.MODEL_BYTES) + ") · fetching tokenizer…");
        tvTokStatus.setText("tokenizer: downloading…");
        new Thread(() -> {
            String err = null;
            try {
                ModelStore.downloadTokenizerFiles(this);
            } catch (Throwable t) {
                err = t.getMessage() == null ? t.toString() : t.getMessage();
            }
            final String e = err;
            ui.post(() -> {
                tokenizerDlRunning = false;
                if (ModelStore.tokenizerReady(this)) {
                    tvTokStatus.setText("tokenizer: ready");
                    route();
                } else {
                    tvTokStatus.setText("tokenizer: failed");
                    tvDlStatus.setText("Could not download tokenizer files" + (e != null ? " (" + e + ")" : "") + ". Check connection and tap retry.");
                    btnDownload.setText("RETRY TOKENIZER");
                    btnDownload.setVisibility(View.VISIBLE);
                }
            });
        }, "tok-dl").start();
    }

    // ------------------------------------------------------------------ chat view
    private void buildChatView() {
        chatView = new LinearLayout(this);
        chatView.setOrientation(LinearLayout.VERTICAL);
        chatView.setBackgroundColor(BG);

        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        bar.setGravity(Gravity.CENTER_VERTICAL);
        bar.setPadding(dp(16), 0, dp(12), 0);

        TextView title = monoText("BITNET", 15f, TEXT, true);
        title.setLetterSpacing(0.16f);
        bar.addView(title);

        tvNpu = monoText("LOADING", 8.5f, YELLOW, true);
        tvNpu.setBackground(roundBg(YELLOW_BG, 9));
        tvNpu.setPadding(dp(8), dp(4), dp(8), dp(4));
        tvNpu.setLetterSpacing(0.08f);
        bar.addView(tvNpu, lpMargins(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, 10, 0, 0, 0));

        View sp = new View(this);
        bar.addView(sp, lp(0, 1, 1f));

        tvRate = monoText("", 11.5f, ACCENT, false);
        tvRate.setSingleLine(true);
        tvRate.setMaxLines(1);
        tvRate.setEllipsize(TextUtils.TruncateAt.END);
        bar.addView(tvRate, lpMargins(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 0, 8, 0));

        tvSites = pillButton("SITES", 10f);
        tvSites.setOnClickListener(v -> showSites());
        bar.addView(tvSites);

        tvNew = pillButton("NEW", 10f);
        tvNew.setOnClickListener(v -> onNewChat());
        bar.addView(tvNew, lpMargins(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, 6, 0, 0, 0));

        chatView.addView(bar, lp(ViewGroup.LayoutParams.MATCH_PARENT, dp(52)));

        View div = new View(this);
        div.setBackgroundColor(LINE);
        chatView.addView(div, lp(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)));

        chatScroll = new ScrollView(this);
        chatScroll.setFillViewport(true);
        chatScroll.setVerticalScrollBarEnabled(false);
        chatScroll.setClipToPadding(false);
        msgContainer = new LinearLayout(this);
        msgContainer.setOrientation(LinearLayout.VERTICAL);
        msgContainer.setPadding(dp(14), dp(10), dp(14), dp(12));
        chatScroll.addView(msgContainer);
        chatView.addView(chatScroll, lp(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        View div2 = new View(this);
        div2.setBackgroundColor(LINE);
        chatView.addView(div2, lp(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)));

        LinearLayout inputRow = new LinearLayout(this);
        inputRow.setOrientation(LinearLayout.HORIZONTAL);
        inputRow.setGravity(Gravity.CENTER_VERTICAL);
        inputRow.setPadding(dp(10), dp(8), dp(10), dp(8));

        input = new EditText(this);
        input.setHint("Message BitNet…");
        input.setHintTextColor(FAINT);
        input.setTextColor(TEXT);
        input.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        input.setBackground(roundBg(PANEL, 22));
        input.setPadding(dp(16), dp(11), dp(16), dp(11));
        input.setMaxLines(5);
        input.setSingleLine(false);
        input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
        input.setEnabled(false);
        inputRow.addView(input, lp(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        btnSend = monoText("SEND", 12f, BG, true);
        btnSend.setBackground(roundBg(TEXT, 22));
        btnSend.setPadding(dp(18), dp(13), dp(18), dp(13));
        btnSend.setGravity(Gravity.CENTER);
        btnSend.setClickable(true);
        btnSend.setLetterSpacing(0.06f);
        btnSend.setOnClickListener(v -> onSendClicked());
        inputRow.addView(btnSend, lpMargins(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, 8, 0, 0, 0));

        chatView.addView(inputRow, lp(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        showWelcome();
        chatView.setVisibility(View.GONE);
    }

    private void showWelcome() {
        welcomeView = new TextView(this);
        welcomeView.setText("BitNet b1.58 2B4T, running locally on the NPU.\n\nAsk a question, or give it something to search, read or compute.");
        welcomeView.setTextColor(DIM);
        welcomeView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        welcomeView.setLineSpacing(0, 1.35f);
        welcomeView.setGravity(Gravity.CENTER);
        welcomeView.setPadding(dp(12), dp(64), dp(12), dp(12));
        msgContainer.addView(welcomeView);
        refreshWelcomeDiag();
    }

    private void refreshWelcomeDiag() {
        if (welcomeView == null) return;
        String base = "BitNet b1.58 2B4T, running locally on the NPU.\n\nAsk a question, or give it something to search, read or compute.";
        String d = diagText.toString();
        welcomeView.setText(d.isEmpty() ? base : base + "\n\n" + d);
    }

    private void removeWelcome() {
        if (welcomeView != null) {
            msgContainer.removeView(welcomeView);
            welcomeView = null;
        }
    }

    private void scrollToBottom() {
        if (chatScroll == null) return;
        chatScroll.post(() -> chatScroll.fullScroll(View.FOCUS_DOWN));
    }

    private void setSendMode(boolean busy) {
        if (busy) {
            btnSend.setText("STOP");
            btnSend.setTextColor(RED);
            btnSend.setBackground(roundBg(RED_BG, 22));
        } else {
            btnSend.setText("SEND");
            btnSend.setTextColor(BG);
            btnSend.setBackground(roundBg(TEXT, 22));
        }
    }

    private void onSendClicked() {
        if (harness == null) return;
        if (harness.isBusy()) {
            harness.cancel();
            return;
        }
        if (!engineReady) return;
        String text = input.getText().toString().trim();
        if (text.isEmpty()) return;
        input.setText("");
        removeWelcome();
        addUserMessage(text);
        setSendMode(true);
        tokTimes.clear();
        tvRate.setText("");
        turnStartMs = SystemClock.uptimeMillis();
        ttftMs = -1;
        harness.sendUser(text);
        InputMethodManager imm = (InputMethodManager) getSystemService(INPUT_METHOD_SERVICE);
        if (imm != null) imm.hideSoftInputFromWindow(input.getWindowToken(), 0);
    }

    private void addUserMessage(String text) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.END);
        TextView bubble = new TextView(this);
        bubble.setText(text);
        bubble.setTextColor(TEXT);
        bubble.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        bubble.setLineSpacing(0, 1.3f);
        bubble.setBackground(roundBg(0xFF1E2126, 18));
        bubble.setPadding(dp(14), dp(10), dp(14), dp(10));
        bubble.setMaxWidth((int) (getResources().getDisplayMetrics().widthPixels * 0.82f));
        row.addView(bubble);
        msgContainer.addView(row, lpMargins(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 14, 0, 0));
        scrollToBottom();
    }

    private void onNewChat() {
        if (harness == null) return;
        if (harness.isBusy()) return;
        harness.resetState();
        msgContainer.removeAllViews();
        welcomeView = null;
        showWelcome();
        curMsg = null;
        tokTimes.clear();
        tvRate.setText("");
        sitesPanel.setVisibility(View.GONE);
    }

    // ------------------------------------------------------------------ harness UI callbacks (any thread -> main)
    private void updateReasonLabel(boolean expanded) {
        if (tvReasonLabel == null) return;
        tvReasonLabel.setText(expanded ? "REASONING  ▾" : "REASONING  ▸");
    }

    @Override public void onAssistantStart() {
        ui.post(() -> {
            curReasoning = "";
            curAnswer = "";
            reasonTouched = false;
            curMsg = new LinearLayout(this);
            curMsg.setOrientation(LinearLayout.VERTICAL);
            curMsg.setLayoutParams(lpMargins(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 18, 0, 0));

            tvReasonLabel = monoText("REASONING  ▾", 9f, 0xFF7A8088, true);
            tvReasonLabel.setLetterSpacing(0.1f);
            tvReasonLabel.setPadding(dp(2), dp(2), dp(2), dp(4));
            tvReasonLabel.setClickable(true);
            tvReasonLabel.setOnClickListener(v -> {
                if (tvReason == null) return;
                reasonTouched = true;
                boolean vis = tvReason.getVisibility() == View.VISIBLE;
                tvReason.setVisibility(vis ? View.GONE : View.VISIBLE);
                updateReasonLabel(!vis);
            });
            tvReasonLabel.setVisibility(View.GONE);
            curMsg.addView(tvReasonLabel);

            tvReason = monoText("", 11.5f, DIM, false);
            tvReason.setBackground(roundBg(PANEL2, 10));
            tvReason.setPadding(dp(10), dp(9), dp(10), dp(9));
            tvReason.setLineSpacing(0, 1.18f);
            tvReason.setVisibility(View.GONE);
            curMsg.addView(tvReason);

            toolsBox = new LinearLayout(this);
            toolsBox.setOrientation(LinearLayout.VERTICAL);
            curMsg.addView(toolsBox);

            tvAnswer = new TextView(this);
            tvAnswer.setTextColor(TEXT);
            tvAnswer.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
            tvAnswer.setLineSpacing(0, 1.35f);
            curMsg.addView(tvAnswer, lpMargins(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 2, 0, 0));

            tvFooter = monoText("", 9.5f, FAINT, false);
            curMsg.addView(tvFooter, lpMargins(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 6, 0, 0));

            msgContainer.addView(curMsg);
            scrollToBottom();
        });
    }

    private void collapseReasoning() {
        if (tvReason == null) return;
        if (tvReason.getVisibility() == View.VISIBLE) {
            tvReason.setVisibility(View.GONE);
            updateReasonLabel(false);
        }
    }

    @Override public void onReasoning(String reasoning, boolean closed) {
        ui.post(() -> {
            if (tvReason == null) return;
            curReasoning = reasoning == null ? "" : reasoning;
            if (!curReasoning.trim().isEmpty() || closed) {
                tvReasonLabel.setVisibility(View.VISIBLE);
                tvReason.setText(curReasoning.trim());
                if (closed && !curAnswer.trim().isEmpty()) {
                    if (!reasonTouched) collapseReasoning();
                } else if (!reasonTouched) {
                    if (tvReason.getVisibility() != View.VISIBLE) {
                        tvReason.setVisibility(View.VISIBLE);
                        updateReasonLabel(true);
                    }
                }
            }
            scrollToBottom();
        });
    }

    @Override public void onAnswer(String answer) {
        ui.post(() -> {
            if (tvAnswer == null) return;
            curAnswer = answer == null ? "" : answer;
            tvAnswer.setText(curAnswer);
            if (!curReasoning.trim().isEmpty() && !curAnswer.trim().isEmpty() && !reasonTouched) collapseReasoning();
            scrollToBottom();
        });
    }

    @Override public void onTool(String name, String args, String result, boolean running) {
        ui.post(() -> {
            if (toolsBox == null) return;
            if (running) {
                LinearLayout card = new LinearLayout(this);
                card.setOrientation(LinearLayout.VERTICAL);
                card.setBackground(roundBgStroke(PANEL2, LINE, 10, 1));
                card.setPadding(dp(10), dp(8), dp(10), dp(8));
                LinearLayout head = new LinearLayout(this);
                head.setOrientation(LinearLayout.HORIZONTAL);
                head.setGravity(Gravity.CENTER_VERTICAL);
                TextView label = monoText("TOOL · " + name, 9f, ACCENT, true);
                label.setLetterSpacing(0.08f);
                head.addView(label);
                View sp = new View(this);
                head.addView(sp, lp(0, 1, 1f));
                curToolStatus = monoText("running…", 9f, YELLOW, false);
                head.addView(curToolStatus);
                card.addView(head);
                TextView tvArgs = monoText(args == null ? "" : args, 10f, DIM, false);
                tvArgs.setMaxLines(2);
                tvArgs.setEllipsize(TextUtils.TruncateAt.END);
                card.addView(tvArgs, lpMargins(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 4, 0, 0));
                curToolResult = monoText("", 10f, 0xFFC9CCD1, false);
                curToolResult.setLineSpacing(0, 1.15f);
                curToolResult.setVisibility(View.GONE);
                card.addView(curToolResult, lpMargins(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 6, 0, 0));
                toolsBox.addView(card, lpMargins(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 6, 0, 0));
            } else {
                if (curToolStatus != null) {
                    curToolStatus.setText("done");
                    curToolStatus.setTextColor(GREEN);
                }
                if (curToolResult != null && result != null) {
                    String r = result.trim();
                    if (r.length() > 900) r = r.substring(0, 900) + "\n…[truncated in view]";
                    curToolResult.setText(r);
                    curToolResult.setVisibility(View.VISIBLE);
                }
            }
            scrollToBottom();
        });
    }

    @Override public void onTok(int n, double dtMs) {
        ui.post(() -> {
            long now = SystemClock.uptimeMillis();
            if (ttftMs < 0 && turnStartMs > 0) ttftMs = now - turnStartMs;
            tokTimes.addLast(now);
            while (tokTimes.size() > 24) tokTimes.removeFirst();
            double rate = 0;
            if (tokTimes.size() >= 2) {
                long span = now - tokTimes.peekFirst();
                if (span > 0) rate = (tokTimes.size() - 1) * 1000.0 / span;
            }
            if (rate > 0) lastRateText = String.format(Locale.US, "%.1f tok/s", rate);
            tvRate.setText(lastRateText);
            if (curMsg != null && tvFooter != null) {
                tvFooter.setText(n + " tok" + (lastRateText.isEmpty() ? "" : " · " + lastRateText + " generating"));
            }
        });
    }

    @Override public void onTurnDone(int tokens, double tokPerSec, int rounds) {
        ui.post(() -> {
            setSendMode(false);
            lastRateText = String.format(Locale.US, "%.1f tok/s", tokPerSec);
            tvRate.setText(lastRateText);
            if (tvFooter != null) {
                int steps = rounds + 1;
                String dbg = harness != null ? " · " + harness.debugPromptInfo() : "";
                String pf = lastPerf.isEmpty() ? "" : " · " + lastPerf;
                String tt = (ttftMs >= 0 ? " · ttft=" + ttftMs + "ms" : "") + lastPrefill;
                tvFooter.setText(tokens + " tokens · " + lastRateText + " · " + steps + (steps == 1 ? " step" : " steps") + tt + dbg + pf);
            }
            scrollToBottom();
        });
    }

    @Override public void onError(String msg) {
        ui.post(() -> {
            setSendMode(false);
            if (curMsg != null) {
                TextView e = monoText("ERROR · " + msg, 10f, RED, false);
                e.setBackground(roundBg(RED_BG, 8));
                e.setPadding(dp(8), dp(6), dp(8), dp(6));
                e.setLineSpacing(0, 1.15f);
                curMsg.addView(e, lpMargins(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 8, 0, 0));
            } else if (tvFooter != null) {
                tvFooter.setText("ERROR · " + msg);
            }
            scrollToBottom();
        });
    }

    @Override public void onStatus(String status) {
        ui.post(() -> {
            if (status != null && status.startsWith("stopping")) tvRate.setText(status);
        });
    }

    @Override public void onSitesChanged() {
        ui.post(this::updateSitesBadge);
    }

    private void updateSitesBadge() {
        int n = Tools.sites.size();
        tvSites.setText(n > 0 ? "SITES " + n : "SITES");
    }

    // ------------------------------------------------------------------ load overlay
    private void buildLoadOverlay() {
        loadOverlay = new LinearLayout(this);
        loadOverlay.setOrientation(LinearLayout.VERTICAL);
        loadOverlay.setBackgroundColor(BG);
        loadOverlay.setGravity(Gravity.CENTER);
        loadOverlay.setPadding(dp(34), dp(20), dp(34), dp(20));
        loadOverlay.setClickable(true);

        tvLoadTitle = monoText("LOADING ON NPU", 13f, TEXT, true);
        tvLoadTitle.setLetterSpacing(0.14f);
        tvLoadTitle.setGravity(Gravity.CENTER);
        loadOverlay.addView(tvLoadTitle);

        tvLoadDetail = monoText("", 11f, DIM, false);
        tvLoadDetail.setGravity(Gravity.CENTER);
        tvLoadDetail.setLineSpacing(0, 1.25f);
        loadOverlay.addView(tvLoadDetail, lpMargins(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 12, 0, 0));

        loadProgress = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        loadProgress.setMax(1000);
        loadProgress.setProgress(0);
        loadProgress.setProgressTintList(android.content.res.ColorStateList.valueOf(TEXT));
        loadProgress.setProgressBackgroundTintList(android.content.res.ColorStateList.valueOf(LINE));
        loadOverlay.addView(loadProgress, lpMargins(dp(230), dp(4), 0, 20, 0, 0));

        tvLoadPct = monoText("", 10.5f, ACCENT, false);
        tvLoadPct.setGravity(Gravity.CENTER);
        loadOverlay.addView(tvLoadPct, lpMargins(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 10, 0, 0));

        tvLoadLog = monoText("", 8.5f, 0xFF7A8088, false);
        tvLoadLog.setLineSpacing(0, 1.15f);
        tvLoadLog.setGravity(Gravity.START);
        tvLoadLog.setVisibility(View.GONE);
        tvLoadLog.setBackground(roundBg(PANEL2, 10));
        tvLoadLog.setPadding(dp(10), dp(8), dp(10), dp(8));
        loadOverlay.addView(tvLoadLog, lpMargins(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 16, 0, 0));

        btnRetry = monoText("RETRY", 12f, BG, true);
        btnRetry.setBackground(roundBg(TEXT, 20));
        btnRetry.setPadding(dp(22), dp(11), dp(22), dp(11));
        btnRetry.setGravity(Gravity.CENTER);
        btnRetry.setClickable(true);
        btnRetry.setOnClickListener(v -> onRetryEngine());
        loadOverlay.addView(btnRetry, lpMargins(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 20, 0, 0));
        loadOverlay.setVisibility(View.GONE);
    }

    private void showLoadOverlay(String title, String detail) {
        loadFailed = false;
        lastLoadDetail = detail == null ? "" : detail;
        tvLoadTitle.setText(title);
        tvLoadDetail.setText(detail);
        tvLoadPct.setText("");
        tvLoadLog.setVisibility(View.GONE);
        tvLoadLog.setText("");
        loadProgress.setProgress(0);
        btnRetry.setVisibility(View.GONE);
        loadOverlay.setVisibility(View.VISIBLE);
        loadStart = SystemClock.uptimeMillis();
    }

    private void showLoadError(String msg) {
        loadFailed = true;
        tvLoadTitle.setText("ENGINE ERROR");
        String m = msg == null ? "unknown error" : msg;
        tvLoadDetail.setText(m + (lastLoadDetail.isEmpty() ? "" : "\nlast: " + lastLoadDetail));
        String t = engine != null ? engine.logTail(16) : "";
        if (!t.isEmpty()) {
            tvLoadLog.setText(t);
            tvLoadLog.setVisibility(View.VISIBLE);
        }
        btnRetry.setVisibility(View.VISIBLE);
        loadOverlay.setVisibility(View.VISIBLE);
    }

    private void onRetryEngine() {
        engine.stop();
        showLoadOverlay("LOADING ON NPU", "starting engine…");
        startEngine();
    }

    private void updateLoadProgress(String net, int layer, String src, double ms) {
        if (loadFailed) return;
        int count;
        String detail;
        if ("embed".equals(net)) {
            count = 0;
            detail = "preparing embeddings…";
        } else if ("lmhead".equals(net)) {
            count = 121;
            detail = "output head (128256 tokens) · " + ("cache".equals(src) ? "cached" : Math.round(ms) + " ms") + "…";
        } else {
            int idx = "qkv".equals(net) ? 0 : "o".equals(net) ? 1 : "gateup".equals(net) ? 2 : "down".equals(net) ? 3 : 0;
            count = Math.max(1, (layer - 1) * 4 + idx + 1);
            detail = "layer " + Math.min(30, Math.max(1, layer)) + "/30 · " + net + " · " + ("cache".equals(src) ? "restored from cache" : "compiled " + Math.round(ms) + " ms");
        }
        loadProgress.setProgress(Math.min(1000, count * 1000 / 121));
        tvLoadPct.setText(count + " / 121");
        long secs = (SystemClock.uptimeMillis() - loadStart) / 1000;
        lastLoadDetail = detail + " · " + secs + "s";
        tvLoadDetail.setText(detail + "\n" + secs + "s elapsed");
    }

    private void updateNpuPill(String text, int textColor, int bgColor) {
        tvNpu.setText(text);
        tvNpu.setTextColor(textColor);
        tvNpu.setBackground(roundBg(bgColor, 9));
    }

    // ------------------------------------------------------------------ sites panel
    private void buildSitesPanel() {
        sitesPanel = new LinearLayout(this);
        sitesPanel.setOrientation(LinearLayout.VERTICAL);
        sitesPanel.setBackgroundColor(BG);
        sitesPanel.setVisibility(View.GONE);
        sitesPanel.setClickable(true);

        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        bar.setGravity(Gravity.CENTER_VERTICAL);
        bar.setPadding(dp(16), 0, dp(12), 0);
        TextView title = monoText("OPENED SITES", 14f, TEXT, true);
        title.setLetterSpacing(0.12f);
        bar.addView(title);
        tvSitesCount = monoText("", 10.5f, FAINT, false);
        bar.addView(tvSitesCount, lpMargins(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, 10, 0, 0, 0));
        View sp = new View(this);
        bar.addView(sp, lp(0, 1, 1f));
        TextView close = pillButton("CLOSE", 10f);
        close.setOnClickListener(v -> sitesPanel.setVisibility(View.GONE));
        bar.addView(close);
        sitesPanel.addView(bar, lp(ViewGroup.LayoutParams.MATCH_PARENT, dp(52)));

        View div = new View(this);
        div.setBackgroundColor(LINE);
        sitesPanel.addView(div, lp(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)));

        ScrollView sv = new ScrollView(this);
        sv.setVerticalScrollBarEnabled(false);
        sitesList = new LinearLayout(this);
        sitesList.setOrientation(LinearLayout.VERTICAL);
        sitesList.setPadding(dp(14), dp(12), dp(14), dp(16));
        sv.addView(sitesList);
        sitesPanel.addView(sv, lp(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));
    }

    private void showSites() {
        rebuildSitesList();
        sitesPanel.setVisibility(View.VISIBLE);
    }

    private void rebuildSitesList() {
        sitesList.removeAllViews();
        List<Tools.Site> snap;
        synchronized (Tools.sites) { snap = new ArrayList<>(Tools.sites); }
        tvSitesCount.setText(snap.isEmpty() ? "" : snap.size() + (snap.size() == 1 ? " entry" : " entries"));
        if (snap.isEmpty()) {
            TextView empty = new TextView(this);
            empty.setText("Nothing opened yet.\n\nWeb searches and pages fetched by BitNet will be listed here.");
            empty.setTextColor(FAINT);
            empty.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
            empty.setLineSpacing(0, 1.3f);
            empty.setPadding(dp(4), dp(40), dp(4), 0);
            sitesList.addView(empty);
            return;
        }
        for (Tools.Site s : snap) {
            LinearLayout card = new LinearLayout(this);
            card.setOrientation(LinearLayout.VERTICAL);
            card.setBackground(roundBgStroke(PANEL2, LINE, 12, 1));
            card.setPadding(dp(12), dp(10), dp(12), dp(10));
            LinearLayout head = new LinearLayout(this);
            head.setOrientation(LinearLayout.HORIZONTAL);
            head.setGravity(Gravity.CENTER_VERTICAL);
            boolean page = "page".equals(s.type);
            TextView badge = monoText(page ? "PAGE" : "SEARCH", 8.5f, page ? GREEN : YELLOW, true);
            badge.setBackground(roundBg(page ? GREEN_BG : YELLOW_BG, 6));
            badge.setPadding(dp(6), dp(2), dp(6), dp(2));
            badge.setLetterSpacing(0.08f);
            head.addView(badge);
            View sp = new View(this);
            head.addView(sp, lp(0, 1, 1f));
            TextView time = monoText(s.time, 9.5f, FAINT, false);
            head.addView(time);
            card.addView(head);

            TextView t = new TextView(this);
            t.setText(s.title);
            t.setTextColor(TEXT);
            t.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
            t.setTypeface(Typeface.create("sans-serif", Typeface.BOLD));
            t.setMaxLines(2);
            t.setEllipsize(TextUtils.TruncateAt.END);
            card.addView(t, lpMargins(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 7, 0, 0));

            TextView u = monoText(s.url, 9.5f, ACCENT, false);
            u.setMaxLines(2);
            u.setEllipsize(TextUtils.TruncateAt.MIDDLE);
            card.addView(u, lpMargins(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 4, 0, 0));

            if (s.snippet != null && !s.snippet.isEmpty()) {
                TextView sn = new TextView(this);
                sn.setText(s.snippet);
                sn.setTextColor(DIM);
                sn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
                sn.setLineSpacing(0, 1.2f);
                sn.setMaxLines(4);
                sn.setEllipsize(TextUtils.TruncateAt.END);
                card.addView(sn, lpMargins(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 6, 0, 0));
            }
            card.setClickable(true);
            card.setOnClickListener(v -> {
                try {
                    Intent i = new Intent(Intent.ACTION_VIEW, Uri.parse(s.url));
                    startActivity(i);
                } catch (Throwable ignored) {}
            });
            sitesList.addView(card, lpMargins(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, 0, 0, 0, 10));
        }
    }

    // ------------------------------------------------------------------ engine lifecycle
    private void initTokenizerAndEngine() {
        showLoadOverlay("LOADING ON NPU", "loading tokenizer…");
        ui.post(() -> updateNpuPill("LOADING", YELLOW, YELLOW_BG));
        new Thread(() -> {
            try {
                Tokenizer t = Tokenizer.load(ModelStore.tokenizerFile(this));
                tokenizer = t;
                int[] testIds = t.encode("Hello, world!");
                final String tokTest = "tok[Hello, world!]=" + Arrays.toString(testIds) + " dec=" + t.decode(testIds)
                        + " tmpl=" + Arrays.toString(t.encode("<|begin_of_text|>User: hi<|eot_id|>Assistant: "));
                ui.post(() -> {
                    diagText.setLength(0);
                    diagText.append(tokTest);
                    refreshWelcomeDiag();
                    harness = new AgentHarness(engine, tokenizer, this);
                    startEngine();
                });
            } catch (Throwable e) {
                String m = e.getMessage() == null ? e.toString() : e.getMessage();
                ui.post(() -> showLoadError("Could not load tokenizer.json:\n" + m));
            }
        }, "tok-load").start();
    }

    /** Extra engine flags for testing without reinstalling: launch intent extra "engine_args" or args.txt in external files dir. */
    private List<String> extraEngineArgs() {
        List<String> out = new ArrayList<>();
        try {
            String raw = getIntent() != null ? getIntent().getStringExtra("engine_args") : null;
            java.io.File f = new java.io.File(getExternalFilesDir(null), "args.txt");
            if (f.isFile()) {
                java.io.FileInputStream in = new java.io.FileInputStream(f);
                byte[] b = new byte[(int) Math.min(4096, f.length())];
                int n = in.read(b);
                in.close();
                if (n > 0) raw = (raw == null ? "" : raw + " ") + new String(b, 0, n, java.nio.charset.StandardCharsets.UTF_8);
            }
            if (raw != null) {
                for (String p : raw.trim().split("\\s+")) if (!p.isEmpty()) out.add(p);
            }
        } catch (Throwable ignored) {}
        return out;
    }

    private void startEngine() {
        if (destroyed) return;
        engineReady = false;
        input.setEnabled(false);
        try {
            List<String> args = new ArrayList<>();
            args.add("--model");
            args.add(ModelStore.modelFile(this).getAbsolutePath());
            args.add("--cache");
            args.add(ModelStore.cacheDir(this).getAbsolutePath());
            args.add("--ctx");
            args.add("2048");
            args.add("--batch");
            args.add("8");
            args.add("--verify");
            List<String> extra = extraEngineArgs();
            if (!extra.isEmpty()) {
                args.addAll(extra);
                diagText.append("\nargs ").append(android.text.TextUtils.join(" ", extra));
                refreshWelcomeDiag();
            }
            engine.start(this, args.toArray(new String[0]));
        } catch (Throwable e) {
            String m = e.getMessage() == null ? e.toString() : e.getMessage();
            showLoadError("Could not start native engine:\n" + m);
        }
    }

    private void onEngineLoaded(JSONObject o) {
        if (loadFailed) return;
        engineReady = true;
        loadOverlay.setVisibility(View.GONE);
        updateNpuPill("NPU 990", GREEN, GREEN_BG);
        input.setEnabled(true);
        setSendMode(false);
        tvRate.setText("ready");
        lastRateText = "";
    }

    // EngineClient.Listener — called on the engine reader thread
    @Override public void onEvent(String ev, JSONObject o) {
        if ("perf".equals(ev)) {
            lastPerf = "io=" + o.optString("io") + " comp=" + o.optString("comp") + " lm=" + o.optString("lm")
                    + " fwd=" + o.optString("fwd") + " attn=" + o.optString("attn") + " prep=" + o.optString("prep")
                    + " post=" + o.optString("post") + " qkv=" + o.optString("qkv") + " o=" + o.optString("oproj")
                    + " gu=" + o.optString("gu") + " dn=" + o.optString("dn") + " calls=" + o.optInt("calls");
            return;
        }
        if ("tok".equals(ev) || "done".equals(ev)) {
            if (harness != null) harness.onEvent(ev, o);
            return;
        }
        if ("error".equals(ev)) {
            String msg = o.optString("msg", "engine error");
            if (harness != null) harness.onEvent(ev, o);
            if (!engineReady) ui.post(() -> showLoadError(msg));
            return;
        }
        if ("load".equals(ev)) {
            String net = o.optString("net", "");
            int layer = o.optInt("layer", 0);
            String src = o.optString("src", "");
            double ms = o.optDouble("ms", 0);
            ui.post(() -> updateLoadProgress(net, layer, src, ms));
        } else if ("cache".equals(ev)) {
            final String line = "CACHE restored=" + o.optInt("restored") + " compiled=" + o.optInt("compiled")
                    + " store_ok=" + o.optInt("store_ok") + " store_fail=" + o.optInt("store_fail")
                    + " restore_fail=" + o.optInt("restore_fail") + " cc_rc=" + o.optInt("cc_rc", -99)
                    + " opt_rc=" + o.optInt("opt_rc", -99) + " pref_rc=" + o.optInt("pref_rc", -99)
                    + " prio_rc=" + o.optInt("prio_rc", -99) + " boost_rc=" + o.optInt("boost_rc", -99) + " err=" + o.optString("err", "")
                    + " rss=" + o.optLong("rss") + " hwm=" + o.optLong("hwm")
                    + " dir=" + o.optString("dir", "");
            ui.post(() -> {
                diagText.append("\n").append(line);
                refreshWelcomeDiag();
            });
        } else if ("verify".equals(ev)) {
            String extra = o.has("text") ? " cnt=" + o.optInt("count", 0) + " [" + o.optString("text", "") + "]" : "";
            final String line = o.optString("stage", o.optString("after", "?"))
                    + " maxabs=" + o.optString("maxabs", "?") + " cos=" + o.optString("cos", "?")
                    + " rmsN=" + o.optString("rms_npu", "?") + " rmsC=" + o.optString("rms_ref", "?")
                    + " nan/inf=" + o.optString("nan_npu", "?") + "/" + o.optString("inf_npu", "?")
                    + " maxN=" + o.optString("max_npu", "?") + extra;
            ui.post(() -> {
                diagText.append("\n").append(line);
                refreshWelcomeDiag();
            });
        } else if ("loaded".equals(ev)) {
            ui.post(() -> onEngineLoaded(o));
        } else if ("prefill".equals(ev)) {
            final String pf = " prefill=" + o.optString("ms") + "ms/" + o.optInt("tokens") + "t";
            ui.post(() -> {
                lastPrefill = pf;
                if (harness != null && harness.isBusy()) tvRate.setText("reading…");
            });
        }
    }

    @Override public void onLog(String line) {
        // non-JSON stdout from the child (rare); ignore
    }

    @Override public void onExit(int code) {
        ui.post(() -> {
            if (destroyed) return;
            boolean wasReady = engineReady;
            engineReady = false;
            input.setEnabled(false);
            if (!wasReady || !loadFailed) {
                if (!loadFailed) {
                    updateNpuPill("ERROR", RED, RED_BG);
                    showLoadError("Native engine exited (code " + code + ").");
                }
            }
            setSendMode(false);
        });
    }
}
