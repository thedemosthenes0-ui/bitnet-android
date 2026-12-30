package com.bitnet.android;

import android.app.Activity;
import android.content.ContentResolver;
import android.content.ContentValues;
import android.graphics.Color;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.util.Log;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final String TAG = "BitNetNPU";
    private static final String FONT_MONO = "monospace";

    static {
        System.loadLibrary("npu_probe");
    }

    private native String nativeRunProbe();

    private TextView status;
    private TextView output;
    private Button runButton;
    private final ExecutorService executor = Executors.newSingleThreadExecutor();

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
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
        status.setText("idle");
        status.setTextColor(Color.parseColor("#8AB4F8"));
        status.setTypeface(Typeface.create(FONT_MONO, Typeface.NORMAL));
        status.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        status.setPadding(0, dp(6), 0, dp(10));
        root.addView(status);

        runButton = new Button(this);
        runButton.setText("RUN NPU PROBE");
        runButton.setAllCaps(true);
        runButton.setTextColor(Color.parseColor("#0E0F11"));
        runButton.setBackgroundColor(Color.parseColor("#E8EAED"));
        runButton.setTypeface(Typeface.create(FONT_MONO, Typeface.BOLD));
        root.addView(runButton, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(46)));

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
        runProbe();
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

    private void runProbe() {
        runButton.setEnabled(false);
        status.setText("running NPN probe on mtk-mdla ...");
        output.setText("");
        final long t0 = System.currentTimeMillis();
        executor.execute(() -> {
            String result;
            try {
                result = nativeRunProbe();
            } catch (Throwable t) {
                Log.e(TAG, "native probe crashed", t);
                result = "NATIVE CRASH: " + Log.getStackTraceString(t);
            }
            for (String line : result.split("\n")) {
                Log.i(TAG, line);
                append(line);
            }
            String exportResult = exportToDownloads(result);
            append("");
            append(exportResult);
            long secs = (System.currentTimeMillis() - t0) / 1000;
            runOnUiThread(() -> {
                status.setText("done in " + secs + "s");
                runButton.setEnabled(true);
            });
        });
    }

    private String exportToDownloads(String text) {
        OutputStream os = null;
        Uri uri = null;
        try {
            ContentResolver cr = getContentResolver();
            ContentValues values = new ContentValues();
            values.put(MediaStore.MediaColumns.DISPLAY_NAME, "bitnet_probe_" + System.currentTimeMillis() + ".txt");
            values.put(MediaStore.MediaColumns.MIME_TYPE, "text/plain");
            values.put(MediaStore.MediaColumns.RELATIVE_PATH, "Download/BitNet");
            uri = cr.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values);
            if (uri == null) return "EXPORT: failed (insert returned null)";
            os = cr.openOutputStream(uri);
            if (os == null) return "EXPORT: failed (no stream)";
            os.write(text.getBytes(StandardCharsets.UTF_8));
            os.flush();
            os.close();
            os = null;
            return "EXPORT: saved to Download/BitNet/" + values.getAsString(MediaStore.MediaColumns.DISPLAY_NAME);
        } catch (Throwable t) {
            Log.e(TAG, "export failed", t);
            return "EXPORT: failed " + t;
        } finally {
            if (os != null) {
                try { os.close(); } catch (Throwable ignored) {}
            }
        }
    }
}
