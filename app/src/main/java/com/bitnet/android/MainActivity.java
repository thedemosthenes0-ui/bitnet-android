package com.bitnet.android;

import android.app.Activity;
import android.app.DownloadManager;
import android.content.ContentResolver;
import android.content.ContentValues;
import android.graphics.Color;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.MediaStore;
import android.util.Log;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;

/** Stage 1 test harness: model download + engine verification UI. */
public class MainActivity extends Activity {
    private static final String TAG = "BitNetNPU";
    private static final String FONT_MONO = "monospace";
    private static MainActivity instance;

    private TextView status;
    private TextView output;
    private final List<Button> buttons = new ArrayList<>();
    private final Handler ui = new Handler(Looper.getMainLooper());
    private ScheduledExecutorService poller;
    private long downloadId = -1;
    private OutputStream liveOut;
    private final StringBuilder uiLog = new StringBuilder();
    private final EngineClient engine = new EngineClient();

    public static android.content.Context getAppContext() {
        return instance.getApplicationContext();
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        instance = this;
        getWindow().setStatusBarColor(Color.parseColor("#0E0F11"));
        getWindow().setNavigationBarColor(Color.parseColor("#0E0F11"));
        openLiveTrace();

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.parseColor("#0E0F11"));
        root.setPadding(dp(12), dp(16), dp(12), dp(10));

        TextView title = new TextView(this);
        title.setText("BITNET NPU ENGINE TEST");
        title.setTextColor(Color.parseColor("#ECEDEF"));
        title.setTypeface(Typeface.create(FONT_MONO, Typeface.BOLD));
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16);
        root.addView(title);

        status = new TextView(this);
        status.setText("checking model ...");
        status.setTextColor(Color.parseColor("#8AB4F8"));
        status.setTypeface(Typeface.create(FONT_MONO, Typeface.NORMAL));
        status.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        status.setPadding(0, dp(4), 0, dp(8));
        root.addView(status);

        root.addView(button("DOWNLOAD MODEL", v -> onDownload()));
        root.addView(buttonRow(
                new String[]{"2L VERIFY", "2L GEN", "2L GEN FAST", "FULL LOAD"},
                new Runnable[]{
                        () -> startEngineTest("verify", new String[]{"--layers", "2", "--batch", "16", "--ctx", "512", "--verify", "--compile-only"}, false),
                        () -> startEngineTest("gen2", new String[]{"--layers", "2", "--batch", "16", "--ctx", "512"}, true),
                        () -> startEngineTest("gen2fast", new String[]{"--layers", "2", "--batch", "16", "--ctx", "512", "--verify"}, true),
                        () -> startEngineTest("fullload", new String[]{"--compile-only"}, false),
                }));
        root.addView(button("CANCEL / STOP ENGINE", v -> {
            engine.stopGen();
            engine.stop();
            log("STOPPED by user");
        }));

        ScrollView scroll = new ScrollView(this);
        LinearLayout.LayoutParams slp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f);
        slp.topMargin = dp(8);
        root.addView(scroll, slp);
        output = new TextView(this);
        output.setTextColor(Color.parseColor("#C9CCD1"));
        output.setTypeface(Typeface.create(FONT_MONO, Typeface.NORMAL));
        output.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
        output.setTextIsSelectable(true);
        scroll.addView(output);
        setContentView(root);

        refreshModelStatus();
        if (ModelStore.tokenizerReady(this) || ModelStore.modelReady(this)) ensureSmallFiles();
    }

    private int dp(int v) { return Math.round(v * getResources().getDisplayMetrics().density); }

    private Button button(String text, android.view.View.OnClickListener l) {
        Button b = new Button(this);
        b.setText(text);
        b.setAllCaps(true);
        b.setTextColor(Color.parseColor("#0E0F11"));
        b.setBackgroundColor(Color.parseColor("#E8EAED"));
        b.setTypeface(Typeface.create(FONT_MONO, Typeface.BOLD));
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        b.setOnClickListener(l);
        buttons.add(b);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(42));
        lp.topMargin = dp(4);
        b.setLayoutParams(lp);
        return b;
    }

    private LinearLayout buttonRow(String[] labels, Runnable[] actions) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        rlp.topMargin = dp(4);
        row.setLayoutParams(rlp);
        for (int i = 0; i < labels.length; i++) {
            Button b = new Button(this);
            b.setText(labels[i]);
            b.setAllCaps(true);
            b.setTextColor(Color.parseColor("#0E0F11"));
            b.setBackgroundColor(Color.parseColor("#D7DADF"));
            b.setTypeface(Typeface.create(FONT_MONO, Typeface.BOLD));
            b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f);
            b.setPadding(dp(1), 0, dp(1), 0);
            final Runnable r = actions[i];
            b.setOnClickListener(v -> r.run());
            buttons.add(b);
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, dp(40), 1f);
            lp.setMargins(dp(2), 0, dp(2), 0);
            row.addView(b, lp);
        }
        // wrap into a holder so it can be added to vertical root
        return row;
    }

    private void openLiveTrace() {
        try {
            ContentResolver cr = getContentResolver();
            ContentValues values = new ContentValues();
            values.put(MediaStore.MediaColumns.DISPLAY_NAME, "engine_live.txt");
            values.put(MediaStore.MediaColumns.MIME_TYPE, "text/plain");
            values.put(MediaStore.MediaColumns.RELATIVE_PATH, "Download/BitNet");
            Uri uri = cr.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values);
            if (uri != null) {
                liveOut = new FileOutputStream(cr.openFileDescriptor(uri, "rw").getFileDescriptor());
            }
        } catch (Throwable t) {
            Log.e(TAG, "openLiveTrace", t);
        }
    }

    private void log(String line) {
        Log.i(TAG, line);
        try { if (liveOut != null) { liveOut.write((line + "\n").getBytes(StandardCharsets.UTF_8)); liveOut.flush(); } } catch (Throwable ignored) {}
        ui.post(() -> {
            uiLog.append(line).append('\n');
            output.setText(uiLog.toString());
        });
    }

    private void setStatus(String s) {
        ui.post(() -> status.setText(s));
    }

    private void refreshModelStatus() {
        StringBuilder sb = new StringBuilder();
        sb.append("model: ").append(ModelStore.modelReady(this) ? "ready" : "missing");
        File mf = ModelStore.modelFile(this);
        if (mf.exists()) sb.append(" (").append(ModelStore.humanBytes(mf.length())).append(")");
        sb.append(" | tokenizer: ").append(ModelStore.tokenizerReady(this) ? "ready" : "missing");
        sb.append(" | free: ").append(ModelStore.humanBytes(getExternalFilesDir(null).getUsableSpace()));
        setStatus(sb.toString());
    }

    private void onDownload() {
        if (ModelStore.modelReady(this)) { log("model already downloaded"); ensureSmallFiles(); refreshModelStatus(); return; }
        downloadId = ModelStore.startModelDownload(this);
        log("DownloadManager enqueued id=" + downloadId);
        ensureSmallFiles();
        if (downloadId < 0) { setStatus("download failed to start"); return; }
        if (poller == null) poller = Executors.newSingleThreadScheduledExecutor();
        final long[] last = {0, System.currentTimeMillis()};
        poller.scheduleAtFixedRate(() -> {
            long[] q = ModelStore.queryDownload(this, downloadId);
            if (q == null) return;
            long now = System.currentTimeMillis();
            long dt = Math.max(1, now - last[1]);
            long speed = (q[0] - last[0]) * 1000 / dt;
            last[0] = q[0]; last[1] = now;
            if (q[2] == DownloadManager.STATUS_RUNNING || q[2] == DownloadManager.STATUS_PENDING) {
                String s = "downloading " + ModelStore.humanBytes(q[0]) + " / " + ModelStore.humanBytes(q[1]) + "  " + ModelStore.humanBytes(speed) + "/s";
                setStatus(s);
            } else if (q[2] == DownloadManager.STATUS_SUCCESSFUL) {
                setStatus("model download finished");
                log("DM success; modelReady=" + ModelStore.modelReady(this) + " len=" + ModelStore.modelFile(this).length());
                ensureSmallFiles();
                refreshModelStatus();
            } else if (q[2] == DownloadManager.STATUS_FAILED) {
                setStatus("download FAILED / paused (status failed)");
            }
        }, 0, 500, TimeUnit.MILLISECONDS);
    }

    private void ensureSmallFiles() {
        new Thread(() -> {
            try {
                if (!ModelStore.tokenizerReady(this)) {
                    log("downloading tokenizer files ...");
                    ModelStore.downloadTokenizerFiles(this);
                    log("tokenizer files downloaded");
                }
                refreshModelStatus();
            } catch (Throwable t) {
                log("small download error: " + t);
            }
        }, "small-dl").start();
    }

    private void startEngineTest(String label, String[] extra, boolean gen) {
        if (!ModelStore.modelReady(this)) { log("model not ready"); return; }
        for (Button b : buttons) b.setEnabled(false);
        log("=== TEST " + label + " args=" + Arrays.toString(extra) + " ===");
        new Thread(() -> {
            try {
                List<String> args = new ArrayList<>();
                args.add("--model"); args.add(ModelStore.modelFile(this).getAbsolutePath());
                args.add("--cache"); args.add(ModelStore.cacheDir(this).getAbsolutePath());
                args.addAll(Arrays.asList(extra));
                final String[] arr = args.toArray(new String[0]);
                final boolean doGen = gen;
                engine.start(new EngineClient.Listener() {
                    @Override public void onEvent(String ev, JSONObject o) {
                        log("EV " + o.toString());
                        if ("loaded".equals(ev) && doGen) {
                            List<Integer> toks = Arrays.asList(128000, 9906, 1917);
                            engine.gen(toks, 40, true, 0.7f, 50, 0.95f, 1.1f, new int[]{128001, 128009}, 12345);
                        }
                        if ("done".equals(ev)) engine.send("{\"cmd\":\"quit\"}");
                        if ("error".equals(ev)) engine.send("{\"cmd\":\"quit\"}");
                    }
                    @Override public void onLog(String line) { log("LOG " + line); }
                    @Override public void onExit(int code) {
                        log("=== ENGINE EXIT " + code + " ===");
                        ui.post(() -> { for (Button b : buttons) b.setEnabled(true); });
                    }
                }, arr);
                if (!gen) {
                    // wait for engine to exit by itself (compile-only) or leave running
                }
            } catch (Throwable t) {
                log("engine start error: " + t);
                ui.post(() -> { for (Button b : buttons) b.setEnabled(true); });
            }
        }, "engine-start").start();
    }
}
