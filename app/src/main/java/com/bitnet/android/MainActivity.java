package com.bitnet.android;

import android.app.Activity;
import android.content.ContentResolver;
import android.content.ContentValues;
import android.graphics.Color;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Bundle;
import android.os.ParcelFileDescriptor;
import android.provider.MediaStore;
import android.util.Log;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final String TAG = "BitNetNPU";
    private static final String FONT_MONO = "monospace";

    private Uri liveUri;
    private ParcelFileDescriptor livePfd;
    private OutputStream liveOut;
    private File traceFile;
    private TextView status;
    private TextView output;
    private Button runButton;
    private final java.util.List<Button> modeButtons = new java.util.ArrayList<>();
    private final ExecutorService executor = Executors.newSingleThreadExecutor();

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        traceFile = new File(getExternalFilesDir(null), "probe_live.txt");
        try { if (traceFile.exists()) traceFile.delete(); } catch (Throwable ignored) {}

        final Thread.UncaughtExceptionHandler prev = Thread.getDefaultUncaughtExceptionHandler();
        Thread.setDefaultUncaughtExceptionHandler((t, e) -> {
            try {
                String text = "JAVA CRASH thread=" + t.getName() + "\n" + Log.getStackTraceString(e);
                trace(text);
                writeDownload("java_crash_" + System.currentTimeMillis() + ".txt", text);
            } catch (Throwable ignored) {}
            if (prev != null) prev.uncaughtException(t, e);
        });

        openLiveTrace();
        trace("onCreate name=" + Thread.currentThread().getName());
        getWindow().setStatusBarColor(Color.parseColor("#0E0F11"));
        getWindow().setNavigationBarColor(Color.parseColor("#0E0F11"));

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.parseColor("#0E0F11"));
        root.setPadding(dp(16), dp(20), dp(16), dp(12));

        TextView title = new TextView(this);
        title.setText("BITNET NPU PROBE");
        title.setTextColor(Color.parseColor("#ECEDEF"));
        title.setTypeface(Typeface.create(FONT_MONO, Typeface.BOLD));
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
        title.setLetterSpacing(0.08f);
        root.addView(title);

        status = new TextView(this);
        status.setText("idle — probe runs in an isolated child process");
        status.setTextColor(Color.parseColor("#8AB4F8"));
        status.setTypeface(Typeface.create(FONT_MONO, Typeface.NORMAL));
        status.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        status.setPadding(0, dp(6), 0, dp(10));
        root.addView(status);

        LinearLayout buttonRow = new LinearLayout(this);
        buttonRow.setOrientation(LinearLayout.HORIZONTAL);
        String[][] modes = {
                {"SHAPES", "--only", "fp16shapes"},
                {"CACHE", "--only", "cache"},
                {"MEM", "--only", "mem"},
                {"ALL", },
        };
        for (String[] m : modes) {
            Button b = new Button(this);
            b.setText(m[0]);
            b.setAllCaps(true);
            b.setTextColor(Color.parseColor("#0E0F11"));
            b.setBackgroundColor(Color.parseColor("#E8EAED"));
            b.setTypeface(Typeface.create(FONT_MONO, Typeface.BOLD));
            b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
            b.setPadding(dp(2), 0, dp(2), 0);
            final String[] extra = java.util.Arrays.copyOfRange(m, 1, m.length);
            b.setOnClickListener(v -> runProbe(extra));
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, dp(46), 1f);
            lp.setMargins(dp(2), 0, dp(2), 0);
            buttonRow.addView(b, lp);
            modeButtons.add(b);
            if (m[0].equals("ALL")) runButton = b;
        }
        root.addView(buttonRow, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        LinearLayout.LayoutParams scrollLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f);
        scrollLp.topMargin = dp(10);
        root.addView(scroll, scrollLp);

        output = new TextView(this);
        output.setTextColor(Color.parseColor("#C9CCD1"));
        output.setTypeface(Typeface.create(FONT_MONO, Typeface.NORMAL));
        output.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
        output.setLineSpacing(0f, 1.15f);
        output.setTextIsSelectable(true);
        output.setGravity(Gravity.START);
        scroll.addView(output, new ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        setContentView(root);

        runButton.setOnClickListener(v -> runProbe());
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    private void append(String line) {
        runOnUiThread(() -> {
            output.append(line);
            output.append("\n");
        });
    }

    private void liveWrite(String line) {
        if (liveOut == null) return;
        try {
            liveOut.write((line + "\n").getBytes(StandardCharsets.UTF_8));
            liveOut.flush();
        } catch (Throwable ignored) {}
    }

    private void openLiveTrace() {
        try {
            ContentResolver cr = getContentResolver();
            // drop old live trace files from previous runs
            try {
                String[] cols = {MediaStore.MediaColumns._ID};
                String sel = "relative_path = ? AND display_name LIKE ?";
                String[] args = {"Download/BitNet/", "probe_live%"};
                android.database.Cursor c = cr.query(MediaStore.Downloads.EXTERNAL_CONTENT_URI, cols, sel, args, null);
                if (c != null) {
                    while (c.moveToNext()) {
                        Uri old = android.content.ContentUris.withAppendedId(
                                MediaStore.Downloads.EXTERNAL_CONTENT_URI, c.getLong(0));
                        try { cr.delete(old, null, null); } catch (Throwable ignored) {}
                    }
                    c.close();
                }
            } catch (Throwable ignored) {}
            ContentValues values = new ContentValues();
            values.put(MediaStore.MediaColumns.DISPLAY_NAME, "probe_live.txt");
            values.put(MediaStore.MediaColumns.MIME_TYPE, "text/plain");
            values.put(MediaStore.MediaColumns.RELATIVE_PATH, "Download/BitNet");
            liveUri = cr.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values);
            if (liveUri != null) {
                livePfd = cr.openFileDescriptor(liveUri, "rw");
                liveOut = new FileOutputStream(livePfd.getFileDescriptor());
            }
        } catch (Throwable t) {
            Log.e(TAG, "openLiveTrace failed", t);
            livePfd = null;
            liveOut = null;
        }
    }

    private void trace(String msg) {
        try {
            if (traceFile == null) return;
            FileOutputStream fos = new FileOutputStream(traceFile, true);
            fos.write((msg + "\n").getBytes(StandardCharsets.UTF_8));
            fos.flush();
            fos.close();
        } catch (Throwable ignored) {}
    }

    private String writeDownload(String name, String text) {
        OutputStream os = null;
        try {
            ContentResolver cr = getContentResolver();
            ContentValues values = new ContentValues();
            values.put(MediaStore.MediaColumns.DISPLAY_NAME, name);
            values.put(MediaStore.MediaColumns.MIME_TYPE, "text/plain");
            values.put(MediaStore.MediaColumns.RELATIVE_PATH, "Download/BitNet");
            Uri uri = cr.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values);
            if (uri == null) return "failed (insert returned null)";
            os = cr.openOutputStream(uri);
            if (os == null) return "failed (no stream)";
            os.write(text.getBytes(StandardCharsets.UTF_8));
            os.flush();
            os.close();
            os = null;
            return "saved to Download/BitNet/" + name;
        } catch (Throwable t) {
            Log.e(TAG, "writeDownload failed", t);
            return "failed: " + t;
        } finally {
            if (os != null) {
                try { os.close(); } catch (Throwable ignored) {}
            }
        }
    }

    private void runProbe(String... extra) {
        for (Button b : modeButtons) b.setEnabled(false);
        status.setText("running NPU probe on mtk-mdla " + java.util.Arrays.toString(extra) + " ...");
        output.setText("");
        final long t0 = System.currentTimeMillis();
        trace("runProbe queued extra=" + java.util.Arrays.toString(extra));
        executor.execute(() -> {
            StringBuilder sb = new StringBuilder();
            String summary;
            try {
                File cli = new File(getApplicationInfo().nativeLibraryDir, "libnpucli.so");
                trace("cli=" + cli.getAbsolutePath() + " exists=" + cli.exists() + " canExec=" + cli.canExecute());
                liveWrite("=== spawn " + cli.getAbsolutePath() + " exists=" + cli.exists() + " ===");
                if (!cli.exists()) {
                    summary = "CLI missing at " + cli.getAbsolutePath();
                    append(summary);
                } else {
                    File cacheDir = new File(getCacheDir(), "npu_cache");
                    cacheDir.mkdirs();
                    java.util.List<String> cmd = new java.util.ArrayList<>();
                    cmd.add(cli.getAbsolutePath());
                    cmd.add("--cachedir"); cmd.add(cacheDir.getAbsolutePath());
                    for (String a : extra) cmd.add(a);
                    ProcessBuilder pb = new ProcessBuilder(cmd);
                    pb.redirectErrorStream(true);
                    Process p = pb.start();
                    BufferedReader br = new BufferedReader(
                            new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8));
                    String line;
                    while ((line = br.readLine()) != null) {
                        sb.append(line).append('\n');
                        liveWrite(line);
                        append(line);
                    }
                    br.close();
                    int exit = p.waitFor();
                    trace("child exit=" + exit);
                    summary = (exit == 0)
                            ? "probe finished cleanly"
                            : "child exited with code " + exit + (exit > 128 ? " (native signal " + (exit - 128) + ")" : "");
                    append("");
                    append("EXIT " + exit + " — " + summary);
                    liveWrite("=== child exit=" + exit + " ===");
                }
            } catch (Throwable t) {
                Log.e(TAG, "probe runner failed", t);
                trace("runner threw: " + Log.getStackTraceString(t));
                summary = "runner error: " + t;
                append(summary);
            }
            String exportResult = writeDownload("bitnet_probe_" + System.currentTimeMillis() + ".txt", sb.toString());
            append("EXPORT: " + exportResult);
            long secs = (System.currentTimeMillis() - t0) / 1000;
            final String fsum = summary;
            runOnUiThread(() -> {
                status.setText("done in " + secs + "s — " + fsum);
                for (Button b : modeButtons) b.setEnabled(true);
            });
        });
    }
}
