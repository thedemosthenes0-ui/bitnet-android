package com.bitnet.android;

import android.app.DownloadManager;
import android.content.Context;
import android.database.Cursor;
import android.net.Uri;
import android.os.Environment;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;

/** Paths + download helpers for the BitNet b1.58 2B4T files (HuggingFace microsoft/bitnet-b1.58-2B-4T). */
public class ModelStore {
    public static final String HF_BASE = "https://huggingface.co/microsoft/bitnet-b1.58-2B-4T/resolve/main/";
    public static final long MODEL_BYTES = 1178623988L;
    public static final String MODEL_FILE = "model.safetensors";
    public static final String TOKENIZER_FILE = "tokenizer.json";
    public static final String TOKENIZER_CONFIG_FILE = "tokenizer_config.json";
    public static final String CONFIG_FILE = "config.json";
    public static final String UA = "Mozilla/5.0 (Linux; Android 15) BitNetNPU/1.0";
    public static final String DOWNLOAD_TITLE = "BitNet b1.58 2B4T model";

    public static File dir(Context c) {
        File ext = c.getExternalFilesDir(null);
        File d = new File(ext, "model");
        if (!d.exists()) d.mkdirs();
        return d;
    }

    public static File modelFile(Context c) { return new File(dir(c), MODEL_FILE); }
    public static File tokenizerFile(Context c) { return new File(dir(c), TOKENIZER_FILE); }
    public static File tokenizerConfigFile(Context c) { return new File(dir(c), TOKENIZER_CONFIG_FILE); }
    public static File configFile(Context c) { return new File(dir(c), CONFIG_FILE); }

    private static final String CACHE = "v2"; // change together with the graphs in bitnet_engine.cpp

    /** Networks compiled for this phone's NPU. */
    public static File cacheDir(Context c) {
        File d = new File(c.getExternalFilesDir(null), "npu_cache/" + CACHE);
        d.mkdirs();
        return d;
    }

    /** Removes compiled networks of older app versions (about 2 GB); called once the current ones work. */
    public static void deleteOldCaches(Context c) {
        File[] fs = new File(c.getExternalFilesDir(null), "npu_cache").listFiles();
        if (fs != null) for (File f : fs) if (!f.getName().equals(CACHE)) deleteTree(f);
    }

    private static void deleteTree(File f) {
        File[] fs = f.listFiles();
        if (fs != null) for (File x : fs) deleteTree(x);
        f.delete();
    }

    public static boolean modelReady(Context c) {
        File f = modelFile(c);
        return f.isFile() && f.length() == MODEL_BYTES;
    }

    public static boolean tokenizerReady(Context c) {
        File t = tokenizerFile(c);
        return t.isFile() && t.length() > 1000000 && tokenizerConfigFile(c).isFile() && configFile(c).isFile();
    }

    /** Download the big model with the system DownloadManager (resumes/retries, survives backgrounding). Returns -1 if a request is already running for this file. */
    public static long startModelDownload(Context c) {
        File dst = modelFile(c);
        try { if (dst.exists()) dst.delete(); } catch (Throwable ignored) {}
        DownloadManager dm = (DownloadManager) c.getSystemService(Context.DOWNLOAD_SERVICE);
        DownloadManager.Request r = new DownloadManager.Request(Uri.parse(HF_BASE + MODEL_FILE));
        r.setTitle(DOWNLOAD_TITLE);
        r.setDescription("model.safetensors (1.18 GB)");
        r.setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED);
        r.addRequestHeader("User-Agent", UA);
        r.setAllowedOverMetered(true);
        r.setMimeType("application/octet-stream");
        r.setDestinationInExternalFilesDir(c, null, "model/" + MODEL_FILE);
        try { return dm.enqueue(r); } catch (Throwable t) { return -1; }
    }

    /** Finds an in-progress (running/pending/paused) download started by this app, or -1. */
    public static long findOngoing(Context c) {
        DownloadManager dm = (DownloadManager) c.getSystemService(Context.DOWNLOAD_SERVICE);
        Cursor cur = null;
        try {
            DownloadManager.Query q = new DownloadManager.Query();
            q.setFilterByStatus(DownloadManager.STATUS_RUNNING | DownloadManager.STATUS_PENDING | DownloadManager.STATUS_PAUSED);
            cur = dm.query(q);
            while (cur != null && cur.moveToNext()) {
                int ti = cur.getColumnIndex(DownloadManager.COLUMN_TITLE);
                String title = ti >= 0 ? cur.getString(ti) : "";
                if (DOWNLOAD_TITLE.equals(title)) {
                    int ii = cur.getColumnIndex(DownloadManager.COLUMN_ID);
                    return cur.getLong(ii);
                }
            }
        } catch (Throwable ignored) {
        } finally {
            if (cur != null) try { cur.close(); } catch (Throwable ignored) {}
        }
        return -1;
    }

    /** [bytesDownloaded, totalBytes, status] (DownloadManager status codes). */
    public static long[] queryDownload(Context c, long id) {
        DownloadManager dm = (DownloadManager) c.getSystemService(Context.DOWNLOAD_SERVICE);
        Cursor cur = null;
        try {
            cur = dm.query(new DownloadManager.Query().setFilterById(id));
            if (cur != null && cur.moveToFirst()) {
                int si = cur.getColumnIndex(DownloadManager.COLUMN_STATUS);
                int bi = cur.getColumnIndex(DownloadManager.COLUMN_BYTES_DOWNLOADED_SO_FAR);
                int ti = cur.getColumnIndex(DownloadManager.COLUMN_TOTAL_SIZE_BYTES);
                return new long[]{cur.getLong(bi), cur.getLong(ti), cur.getLong(si)};
            }
        } catch (Throwable ignored) {
        } finally {
            if (cur != null) try { cur.close(); } catch (Throwable ignored) {}
        }
        return null;
    }

    /** Foreground small-file download with manual redirect following. */
    public static void downloadSmall(Context c, String name, File dest) throws IOException {
        URL url = new URL(HF_BASE + name);
        HttpURLConnection conn = null;
        for (int hop = 0; hop < 6; hop++) {
            conn = (HttpURLConnection) url.openConnection();
            conn.setInstanceFollowRedirects(false);
            conn.setConnectTimeout(20000);
            conn.setReadTimeout(60000);
            conn.setRequestProperty("User-Agent", UA);
            int code = conn.getResponseCode();
            if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                String loc = conn.getHeaderField("Location");
                conn.disconnect();
                if (loc == null) throw new IOException("redirect without location");
                if (loc.startsWith("/")) loc = "https://huggingface.co" + loc;
                url = new URL(loc);
                continue;
            }
            if (code != 200) throw new IOException("HTTP " + code + " for " + name);
            break;
        }
        if (conn == null) throw new IOException("no connection");
        File tmp = new File(dest.getAbsolutePath() + ".tmp");
        try (InputStream in = conn.getInputStream(); FileOutputStream out = new FileOutputStream(tmp)) {
            byte[] buf = new byte[65536];
            int n;
            long total = 0;
            while ((n = in.read(buf)) > 0) { out.write(buf, 0, n); total += n; }
            out.getFD().sync();
            if (total < 100) throw new IOException("short download " + total);
        } finally {
            conn.disconnect();
        }
        if (dest.exists()) dest.delete();
        if (!tmp.renameTo(dest)) throw new IOException("rename failed");
    }

    public static void downloadTokenizerFiles(Context c) throws IOException {
        for (String n : new String[]{CONFIG_FILE, TOKENIZER_CONFIG_FILE, TOKENIZER_FILE}) {
            File f = new File(dir(c), n);
            if (n.equals(TOKENIZER_FILE) ? (f.isFile() && f.length() > 1000000) : (f.isFile() && f.length() > 50)) continue;
            downloadSmall(c, n, f);
        }
    }

    public static String humanBytes(long b) {
        if (b < 0) return "?";
        if (b < 1024) return b + " B";
        if (b < 1024 * 1024) return String.format("%.1f KB", b / 1024.0);
        if (b < 1024L * 1024 * 1024) return String.format("%.1f MB", b / 1048576.0);
        return String.format("%.2f GB", b / 1073741824.0);
    }
}
