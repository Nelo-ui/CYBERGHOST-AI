// ============================================================================
//  CYBERGHOST AI -- platform_android/java/com/cybergost/ai/CgBridge.java
//  Minimal Java bridge for the native engine (loaded from classes.dex):
//    - httpGet: TLS-capable GET via the platform stack (java.net).
//    - downloadFile: streaming download with progress callbacks to native.
//    - askText: single-line text input dialog (the only practical way to get
//      keyboard input into a NativeActivity).
//  Zero third-party dependencies: only android.net/java.io platform APIs.
// ============================================================================
package com.cybergost.ai;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.DialogInterface;
import android.widget.EditText;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;

public class CgBridge {
    static {
        System.loadLibrary("cybergost");
    }

    // Implemented natively in libcybergost.so (cg_android_main.cpp).
    public static native void nativeOnText(int id, String text);
    public static native void nativeOnProgress(int id, long doneBytes, long totalBytes);

    // Blocking GET; returns the body or a string starting with "ERR ".
    public static String httpGet(String url, int timeoutMs) {
        HttpURLConnection c = null;
        try {
            URL u = new URL(url);
            c = (HttpURLConnection) u.openConnection();
            c.setConnectTimeout(timeoutMs);
            c.setReadTimeout(timeoutMs);
            c.setInstanceFollowRedirects(true);
            c.setRequestProperty("User-Agent", "CYBERGHOST-AI/0.1");
            int status = c.getResponseCode();
            InputStream in = status >= 400 ? c.getErrorStream() : c.getInputStream();
            StringBuilder sb = new StringBuilder();
            byte[] buf = new byte[8192];
            if (in != null) {
                int n;
                while ((n = in.read(buf)) > 0) sb.append(new String(buf, 0, n, "UTF-8"));
                in.close();
            }
            if (status >= 400) return "ERR HTTP " + status + ": " + sb;
            return sb.toString();
        } catch (Exception e) {
            return "ERR " + e.getClass().getSimpleName() + ": " + e.getMessage();
        } finally {
            if (c != null) c.disconnect();
        }
    }

    // Streaming download; reports progress via nativeOnProgress. Returns
    // "OK <bytes>" or "ERR ...".
    public static String downloadFile(String url, String destPath, int id, int timeoutMs) {
        HttpURLConnection c = null;
        FileOutputStream out = null;
        try {
            URL u = new URL(url);
            c = (HttpURLConnection) u.openConnection();
            c.setConnectTimeout(timeoutMs);
            c.setReadTimeout(timeoutMs * 4);
            c.setInstanceFollowRedirects(true);
            c.setRequestProperty("User-Agent", "CYBERGHOST-AI/0.1");
            int status = c.getResponseCode();
            if (status >= 400) return "ERR HTTP " + status;
            long total = c.getContentLengthLong();
            InputStream in = c.getInputStream();
            File dst = new File(destPath);
            File tmp = new File(destPath + ".part");
            out = new FileOutputStream(tmp);
            byte[] buf = new byte[1 << 16];
            long done = 0;
            int n;
            long lastReport = 0;
            while ((n = in.read(buf)) > 0) {
                out.write(buf, 0, n);
                done += n;
                if (done - lastReport > (8 << 20)) {
                    nativeOnProgress(id, done, total);
                    lastReport = done;
                }
            }
            out.flush();
            out.close();
            out = null;
            nativeOnProgress(id, done, total > 0 ? total : done);
            if (!tmp.renameTo(dst)) return "ERR rename failed";
            return "OK " + done;
        } catch (Exception e) {
            return "ERR " + e.getClass().getSimpleName() + ": " + e.getMessage();
        } finally {
            if (out != null) { try { out.close(); } catch (Exception ignored) {} }
            if (c != null) c.disconnect();
        }
    }

    // Single-line input dialog on the UI thread. Result goes to
    // nativeOnText(id, text) (empty string when cancelled).
    public static void askText(final Activity act, final String title,
                               final int id, final String preset) {
        act.runOnUiThread(new Runnable() {
            @Override
            public void run() {
                final EditText input = new EditText(act);
                input.setSingleLine(true);
                if (preset != null && preset.length() > 0) input.setText(preset);
                new AlertDialog.Builder(act)
                        .setTitle(title)
                        .setView(input)
                        .setPositiveButton("OK", new DialogInterface.OnClickListener() {
                            @Override
                            public void onClick(DialogInterface d, int w) {
                                nativeOnText(id, input.getText().toString());
                            }
                        })
                        .setNegativeButton("Cancel", new DialogInterface.OnClickListener() {
                            @Override
                            public void onClick(DialogInterface d, int w) {
                                nativeOnText(id, "");
                            }
                        })
                        .show();
            }
        });
    }
}
