// ============================================================================
//  CYBERGHOST AI -- platform_android/java/com/cybergost/ai/MainActivity.java
//  Professional native Android UI (plain android.* Views, zero frameworks):
//    - CHAT: real keyboard input, streaming replies, stop/clear,
//    - MODEL: one-tap in-app download (SmolLM2-135M or Qwen2.5-0.5B GGUF)
//      with live progress, or load any GGUF already on the device,
//    - WEB: fetch a page (HTTPS) and inject it into the chat context,
//    - EVOLVE: Gatekeeper-gated on-device self-evolution with auto-rollback.
//  The native engine (libcybergost.so) does all inference; this activity only
//  renders and drives it through the Engine JNI facade.
// ============================================================================
package com.cybergost.ai;

import android.app.Activity;
import android.app.AlertDialog;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Bundle;
import android.os.Environment;
import android.os.Handler;
import android.os.Looper;
import android.text.InputType;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.view.inputmethod.EditorInfo;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.ArrayList;

public class MainActivity extends Activity {

    private static final String MODEL_SMALL_URL =
            "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf";
    private static final String MODEL_SMALL_URL_FALLBACK =
            "https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf";
    private static final String MODEL_SMALL_URL_FALLBACK2 =
            "https://huggingface.co/lmstudio-community/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf";
    private static final String MODEL_LARGE_URL =
            "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf";
    private static final String MODEL_LARGE_URL_FALLBACK =
            "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q8_0.gguf";

    private static final int COL_BG     = 0xff101014;
    private static final int COL_TEXT   = 0xffe6e6f0;
    private static final int COL_DIM    = 0xff8a8aa8;
    private static final int COL_ACCENT = 0xff00d0a0;
    private static final int COL_ERROR  = 0xffe05050;
    private static final int COL_BTN    = 0xff252540;

    private final Handler ui = new Handler(Looper.getMainLooper());

    private TextView header;
    private TextView evoLine;
    private TextView chatLog;
    private ScrollView scroller;
    private EditText input;

    private final StringBuilder transcript = new StringBuilder();
    private String phase = "boot";
    private String pendingReply = "";
    private boolean wasGenerating = false;
    private boolean booted = false;
    private File modelsDir;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().setSoftInputMode(
                WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE);
        setContentView(buildUi());
        modelsDir = getExternalFilesDir(null);
        if (modelsDir == null) modelsDir = getFilesDir();
        bootEngine();
        ui.post(pollLoop);
    }

    // ------------------------------------------------------------------ UI
    private View buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(COL_BG);
        root.setPadding(px(10), px(10), px(10), px(10));

        header = new TextView(this);
        header.setTextColor(COL_ACCENT);
        header.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        header.setTextSize(12f);
        header.setPadding(0, px(2), 0, px(6));
        header.setText("CYBERGOST AI · booting…");
        root.addView(header);

        evoLine = new TextView(this);
        evoLine.setTextColor(COL_DIM);
        evoLine.setTypeface(Typeface.MONOSPACE);
        evoLine.setTextSize(10f);
        evoLine.setPadding(0, 0, 0, px(6));
        root.addView(evoLine);

        chatLog = new TextView(this);
        chatLog.setTextColor(COL_TEXT);
        chatLog.setTextSize(14f);
        chatLog.setLineSpacing(px(2), 1f);
        chatLog.setTextIsSelectable(true);
        chatLog.setPadding(px(6), px(6), px(6), px(6));
        GradientDrawable logBg = new GradientDrawable();
        logBg.setColor(0xff16161e);
        logBg.setCornerRadius(px(8));
        chatLog.setBackground(logBg);
        chatLog.setText("Hi! I'm CYBERGHOST AI \u2014 I run entirely on this phone, "
                + "no cloud, no tokens, no limits.\n\n"
                + "First time? Tap \u2261 \u2192 \ud83e\udde0 AI model and pick a brain "
                + "(SmolLM2 is a 145 MB quick start; Qwen2.5 is 630 MB and smarter). "
                + "Then just talk to me.\n");

        scroller = new ScrollView(this);
        scroller.addView(chatLog, new ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT));
        root.addView(scroller, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 1, 1f));

        LinearLayout inputRow = new LinearLayout(this);
        inputRow.setOrientation(LinearLayout.HORIZONTAL);
        inputRow.setPadding(0, px(8), 0, 0);
        input = new EditText(this);
        input.setHint("Message CYBERGOST AI…");
        input.setTextColor(COL_TEXT);
        input.setHintTextColor(COL_DIM);
        input.setTextSize(14f);
        input.setMaxLines(4);
        input.setImeOptions(EditorInfo.IME_ACTION_SEND);
        input.setInputType(InputType.TYPE_CLASS_TEXT
                | InputType.TYPE_TEXT_FLAG_MULTI_LINE
                | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
        GradientDrawable inBg = new GradientDrawable();
        inBg.setColor(0xff1c1c28);
        inBg.setCornerRadius(px(8));
        inBg.setStroke(px(1), 0xff3d3d58);
        input.setBackground(inBg);
        input.setPadding(px(8), px(8), px(8), px(8));
        input.setOnEditorActionListener((v, actionId, event) -> {
            if (actionId == EditorInfo.IME_ACTION_SEND) { doSend(); return true; }
            return false;
        });
        inputRow.addView(input, new LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        // Chat-first layout: the conversation owns the screen; everything the
        // assistant needs lives behind one small menu (like any chat app).
        inputRow.addView(button("\u2261", v -> showMenuDialog()), rowMenu());
        inputRow.addView(button("SEND", v -> doSend()), rowBtn());
        root.addView(inputRow);
        return root;
    }

    private LinearLayout.LayoutParams rowMenu() {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.setMargins(px(4), 0, 0, 0);
        return lp;
    }

    private void showMenuDialog() {
        String[] items = {
                "\ud83e\udde0  AI model (download / load / switch)",
                "\ud83c\udf10  Read a web page into my memory",
                "\u23f9  Stop generating",
                "\ud83d\udd01  Clear conversation",
                "\ud83e\udd16  Evolution core (advanced)",
        };
        new AlertDialog.Builder(this)
                .setTitle("Menu")
                .setItems(items, (d, which) -> {
                    if (which == 0) showModelDialog();
                    else if (which == 1) showWebDialog();
                    else if (which == 2) Engine.stop();
                    else if (which == 3) doClear();
                    else showEvolveDialog();
                })
                .setNegativeButton("Close", null)
                .show();
    }

    private LinearLayout.LayoutParams rowBtn() {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        lp.setMargins(px(2), 0, px(2), 0);
        return lp;
    }

    private Button button(String label, View.OnClickListener onClick) {
        Button b = new Button(this);
        b.setText(label);
        b.setTextSize(11f);
        b.setAllCaps(false);
        b.setTextColor(COL_TEXT);
        // Compact phone-sized buttons: strip the framework's oversized
        // minWidth/minHeight/font padding that made controls huge on phones.
        b.setMinWidth(0);
        b.setMinimumWidth(0);
        b.setMinHeight(0);
        b.setMinimumHeight(0);
        b.setIncludeFontPadding(false);
        b.setPadding(px(8), px(7), px(8), px(7));
        b.setSingleLine(true);
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(COL_BTN);
        bg.setCornerRadius(px(6));
        bg.setStroke(px(1), 0xff3d3d58);
        b.setBackground(bg);
        b.setOnClickListener(onClick);
        return b;
    }

    private int px(int dp) {
        return (int) (dp * getResources().getDisplayMetrics().density);
    }

    // ------------------------------------------------------------- lifecycle
    private void bootEngine() {
        new Thread(() -> {
            File st = new File(getFilesDir(), "cg_state");
            if (!st.exists()) st.mkdirs();
            final String report = Engine.boot(st.getAbsolutePath());
            final String tel = Engine.telemetry(modelsDir.getAbsolutePath());
            ui.post(() -> {
                booted = true;
                appendLine("ENGINE " + report);
                appendLine("PHONE " + tel);
                if (!hasModelOnDisk()) {
                    appendLine("No AI model on the device yet. Tap \u2261 \u2192 "
                            + "\ud83e\udde0 AI model \u2192 download SmolLM2-135M "
                            + "(145 MB, fast) to start.");
                } else {
                    autoLoadBestModel();
                }
            });
        }, "cg-boot").start();
    }

    // Plug-and-play: when the app starts and a brain is already on the
    // device, load it immediately \u2014 no menus needed.
    private void autoLoadBestModel() {
        String[] found = Engine.scanModels(modelDirs());
        if (found == null || found.length == 0) return;
        String best = found[0];
        for (String p : found) {
            String n = p.toLowerCase();
            if (n.contains("qwen")) { best = p; break; }
            if (n.contains("smollm") && !best.toLowerCase().contains("qwen")) best = p;
        }
        appendLine("Loading your AI (" + new File(best).getName() + ")\u2026");
        Engine.loadModel(best);
    }

    private boolean hasModelOnDisk() {
        String[] found = Engine.scanModels(modelDirs());
        return found != null && found.length > 0;
    }

    private String[] modelDirs() {
        ArrayList<String> dirs = new ArrayList<>();
        dirs.add(modelsDir.getAbsolutePath());
        File dl = Environment.getExternalStoragePublicDirectory(
                Environment.DIRECTORY_DOWNLOADS);
        if (dl != null) dirs.add(dl.getAbsolutePath());
        return dirs.toArray(new String[0]);
    }

    // ------------------------------------------------------------------ chat
    private final Runnable pollLoop = new Runnable() {
        @Override public void run() {
            try {
                String snap = Engine.poll();
                if (snap != null) applySnapshot(snap);
            } catch (Throwable t) {
                header.setText("engine error: " + t);
                header.setTextColor(COL_ERROR);
            }
            ui.postDelayed(this, 180);
        }
    };

    private void applySnapshot(String snap) {
        String[] f = snap.split("\t", 5);
        if (f.length < 5) return;
        String newPhase = f[0], modelField = f[1], reply = f[4];
        int tps = 0, hist = 0;
        try { tps = Integer.parseInt(f[2]); } catch (NumberFormatException ignored) {}
        try { hist = Integer.parseInt(f[3]); } catch (NumberFormatException ignored) {}

        boolean generating = "generating".equals(newPhase);
        if (generating) {
            pendingReply = reply;
            header.setText("AI is thinking… " + tps + " tok/s (STOP interrupts)");
            header.setTextColor(COL_ACCENT);
            refreshLog();
        } else if (wasGenerating) {
            if (reply != null && reply.length() > 0 && !reply.equals("...")) {
                appendLine("AI: " + reply.trim());
            }
            pendingReply = "";
            refreshLog();
        }

        if ("error".equals(newPhase)) {
            header.setText("ERROR: " + modelField);
            header.setTextColor(COL_ERROR);
            showErrorOnce("ERROR: " + modelField
                    + "\n-> If this happened while loading a model, tap ≡ → "
                    + "🧠 AI model and pick it again (or re-download it).");
        } else if (!generating) {
            if ("ready".equals(newPhase)) {
                header.setText("READY · " + modelField + " · "
                        + hist + " turns · ask anything");
                header.setTextColor(COL_ACCENT);
            } else if ("loading".equals(newPhase)) {
                header.setText("Loading AI model… first load can take a while");
                header.setTextColor(0xffe0b030);
            } else if (booted) {
                header.setText("NO MODEL LOADED · tap ≡ → AI model");
                header.setTextColor(0xffe0b030);
            }
        }
        phase = newPhase;
        wasGenerating = generating;
    }

    private void refreshLog() {
        StringBuilder sb = new StringBuilder(transcript);
        if (pendingReply.length() > 0) {
            sb.append("AI: ").append(pendingReply);
        }
        chatLog.setText(sb.toString());
        scroller.post(() -> scroller.fullScroll(View.FOCUS_DOWN));
    }

    private String lastErrorShown = null;

    private void showErrorOnce(String msg) {
        if (msg.equals(lastErrorShown)) return;
        lastErrorShown = msg;
        appendLine("\u26a0 " + msg);
    }

    private void appendLine(String s) {
        if (transcript.length() > 60000) transcript.delete(0, 30000);
        transcript.append(s).append("\n\n");
        refreshLog();
    }

    private void doSend() {
        String msg = input.getText().toString().trim();
        if (msg.length() == 0) return;
        if ("generating".equals(phase)) { toast("Wait — still generating (or tap STOP)"); return; }
        if ("loading".equals(phase)) { toast("Model still loading…"); return; }
        if ("boot".equals(phase)) { toast("Engine still booting…"); return; }
        if ("empty".equals(phase) || "error".equals(phase)) {
            toast("Load a model first: tap ≡ → 🧠 AI model");
            showModelDialog();
            return;
        }
        appendLine("You: " + msg);
        input.setText("");
        Engine.send(msg);
    }

    private void doClear() {
        Engine.clear();
        transcript.setLength(0);
        pendingReply = "";
        refreshLog();
        toast("Conversation cleared");
    }

    private void toast(String s) {
        Toast.makeText(this, s, Toast.LENGTH_SHORT).show();
    }

    // ----------------------------------------------------------------- model
    private void showModelDialog() {
        String[] found = Engine.scanModels(modelDirs());
        ArrayList<String> items = new ArrayList<>();
        final ArrayList<String> actions = new ArrayList<>();
        items.add("⬇  Download SmolLM2-135M-Instruct (145 MB · fast)");
        actions.add("dl_small");
        items.add("⬇  Download Qwen2.5-0.5B-Instruct (630 MB · smarter)");
        actions.add("dl_large");
        if (found != null) {
            for (String p : found) {
                File f = new File(p);
                items.add("▶  " + f.getName()
                        + " (" + (f.length() / (1024 * 1024)) + " MB)");
                actions.add(p);
            }
        }
        new AlertDialog.Builder(this)
                .setTitle("AI model")
                .setItems(items.toArray(new String[0]), (d, which) -> {
                    String a = actions.get(which);
                    if ("dl_small".equals(a)) downloadModel(
                            new String[]{MODEL_SMALL_URL, MODEL_SMALL_URL_FALLBACK,
                                         MODEL_SMALL_URL_FALLBACK2},
                            "smollm2-135m-instruct-q8_0.gguf", 300);
                    else if ("dl_large".equals(a)) downloadModel(
                            new String[]{MODEL_LARGE_URL, MODEL_LARGE_URL_FALLBACK},
                            "qwen2.5-0.5b-instruct-q8_0.gguf", 750);
                    else Engine.loadModel(a);
                })
                .setNegativeButton("Cancel", null)
                .show();
    }

    private static String friendlyError(String raw) {
        if (raw == null) return "unknown error";
        if (raw.contains("UnknownHostException"))
            return "the phone has no internet right now.\n"
                 + "Check Wi-Fi / mobile data. If you use Private DNS,\n"
                 + "set it to Automatic (Settings › Network › Private DNS).";
        if (raw.contains("SocketTimeoutException") || raw.contains("timed out"))
            return "the connection timed out (network too slow or blocking).\n"
                 + "Try another Wi-Fi or mobile data.";
        if (raw.contains("ConnectException"))
            return "connection refused by the network.";
        if (raw.contains("SSLException") || raw.contains("SSL"))
            return "secure connection problem (check date/time of the phone).";
        return raw;
    }

    private static boolean looksLikeGguf(File f) {
        java.io.RandomAccessFile r = null;
        try {
            r = new java.io.RandomAccessFile(f, "r");
            byte[] magic = new byte[4];
            if (r.read(magic) != 4) return false;
            return magic[0] == 'G' && magic[1] == 'G' && magic[2] == 'U' && magic[3] == 'F';
        } catch (Exception e) {
            return false;
        } finally {
            if (r != null) try { r.close(); } catch (Exception ignored) {}
        }
    }

    private static HttpURLConnection openFollowing(String url, String range)
            throws Exception {
        for (int hop = 0; hop < 6; ++hop) {
            HttpURLConnection c = (HttpURLConnection) new URL(url).openConnection();
            c.setInstanceFollowRedirects(false);
            c.setConnectTimeout(30000);
            c.setReadTimeout(60000);
            c.setRequestProperty("User-Agent", "CYBERGOST-AI/0.1.0");
            if (range != null) c.setRequestProperty("Range", range);
            c.connect();
            int code = c.getResponseCode();
            if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                String loc = c.getHeaderField("Location");
                c.disconnect();
                if (loc == null || loc.length() == 0)
                    throw new java.io.IOException("HTTP " + code + " without Location");
                url = new URL(new URL(url), loc).toString();
                continue;
            }
            return c;
        }
        throw new java.io.IOException("too many redirects");
    }

    private static String hostOf(String u) {
        try { return new URL(u).getHost(); } catch (Exception e) { return u; }
    }

    private static String headHex(byte[] b, int n) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < n; ++i) {
            if (i > 0) sb.append(' ');
            sb.append(String.format("%02x", b[i]));
        }
        return sb.toString();
    }

    private void downloadModel(String[] urls, String name, long minFreeMb) {
        File dest = new File(modelsDir, name);
        if (dest.exists() && dest.length() > 1024 * 1024) {
            if (looksLikeGguf(dest)) {
                Engine.loadModel(dest.getAbsolutePath());
                toast("Model already downloaded — loading");
                return;
            }
            appendLine("⚠ Corrupt model file on disk (" + name
                    + ") — re-downloading…");
            dest.delete();
        }
        long free = modelsDir.getUsableSpace();
        if (free < minFreeMb * 1024L * 1024L) {
            String msg = "Not enough storage: " + (free / 1048576)
                    + " MB free, need ~" + minFreeMb + " MB. Free up space first.";
            appendLine("⚠ " + msg);
            toast(msg);
            return;
        }

        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(px(16), px(8), px(16), 0);
        TextView status = new TextView(this);
        status.setTextColor(COL_TEXT);
        status.setTextSize(13f);
        status.setText("Starting download…");
        ProgressBar bar = new ProgressBar(this, null,
                android.R.attr.progressBarStyleHorizontal);
        bar.setMax(100);
        box.addView(status);
        box.addView(bar);

        final AlertDialog dlg = new AlertDialog.Builder(this)
                .setTitle("Downloading " + name)
                .setView(box)
                .setNegativeButton("Background", null)
                .create();
        dlg.setButton(AlertDialog.BUTTON_POSITIVE, "Retry", (d, w) -> {
            try { dlg.dismiss(); } catch (Throwable ignored) {}
            downloadModel(urls, name, minFreeMb);
        });
        dlg.show();

        new Thread(() -> {
            File tmp = new File(modelsDir, name + ".part");
            boolean ok = false;
            String err = null;
            for (int u = 0; u < urls.length && !ok; ++u) {
                // attempt 0 resumes an existing partial file, attempt 1
                // restarts clean; then we move to the next mirror.
                for (int attempt = 0; attempt < 2 && !ok; ++attempt) {
                    err = null;
                    try {
                        final long already = (attempt == 0 && tmp.exists()
                                && tmp.length() > 4096 && looksLikeGguf(tmp))
                                ? tmp.length() : 0;
                        if (already == 0 && tmp.exists()) tmp.delete();
                        HttpURLConnection c = openFollowing(urls[u],
                                already > 0 ? ("bytes=" + already + "-") : null);
                        int code = c.getResponseCode();
                        if (code < 200 || code >= 300) {
                            err = "HTTP " + code + " from " + hostOf(urls[u]);
                            c.disconnect();
                            tmp.delete();
                            break;
                        }
                        final boolean resuming = (code == 206 && already > 0);
                        final long startAt = resuming ? already : 0;
                        final long remaining = c.getContentLength();
                        final long fileTotal = remaining > 0
                                ? remaining + startAt : -1;
                        InputStream in = c.getInputStream();
                        FileOutputStream out;
                        byte[] head = new byte[4];
                        long done = startAt;
                        if (resuming) {
                            out = new FileOutputStream(tmp, true);
                        } else {
                            // Validate the payload in-flight: an HTML block/
                            // auth page (network interception) fails right
                            // here with a self-explaining error, not after
                            // saving megabytes of junk.
                            int got = 0;
                            while (got < 4) {
                                int r = in.read(head, got, 4 - got);
                                if (r < 0) break;
                                got += r;
                            }
                            if (got < 4 || head[0] != 'G' || head[1] != 'G'
                                    || head[2] != 'U' || head[3] != 'F') {
                                String ct = c.getContentType();
                                err = "the network returned "
                                        + (ct != null ? ct : "unknown data")
                                        + " instead of the model (first bytes: "
                                        + headHex(head, got)
                                        + "). Your Wi-Fi or mobile data provider "
                                        + "is intercepting the download — try "
                                        + "another network.";
                                in.close();
                                c.disconnect();
                                tmp.delete();
                                break;
                            }
                            out = new FileOutputStream(tmp, false);
                            out.write(head);
                            done += 4;
                        }
                        byte[] buf = new byte[1 << 16];
                        int n;
                        while ((n = in.read(buf)) > 0) {
                            out.write(buf, 0, n);
                            done += n;
                            if (fileTotal > 0) {
                                final int pct = (int) (done * 100 / fileTotal);
                                final long d = done, t = fileTotal;
                                ui.post(() -> {
                                    bar.setProgress(pct);
                                    status.setText(String.format("%.0f / %.0f MB",
                                            d / 1048576.0, t / 1048576.0));
                                });
                            }
                        }
                        out.getFD().sync();
                        out.close();
                        in.close();
                        c.disconnect();
                        if (fileTotal > 0 && done < fileTotal) {
                            err = "connection closed at " + (done / 1048576)
                                    + " of " + (fileTotal / 1048576)
                                    + " MB — resuming…";
                            continue;
                        }
                        if (done > 1024 * 1024) {
                            ok = true;
                        } else {
                            err = "download too small";
                            tmp.delete();
                        }
                    } catch (Exception e) {
                        err = e.toString();
                    }
                }
            }
            if (ok && !looksLikeGguf(tmp)) {
                err = "file is not a valid GGUF model";
                ok = false;
                tmp.delete();
            }
            if (ok) {
                if (!tmp.renameTo(dest) && !dest.exists()) {
                    err = "could not finalize the downloaded file";
                    ok = false;
                } else {
                    Engine.loadModel(dest.getAbsolutePath());
                }
            }
            final boolean fok = ok;
            final String ferr = err;
            ui.post(() -> {
                if (fok) {
                    status.setText("Downloaded — loading model…");
                    try { dlg.dismiss(); } catch (Throwable ignored) {}
                } else {
                    String friendly = friendlyError(ferr);
                    String msg = "Download failed — " + friendly
                            + "\n\nTip: tap Retry (it resumes where it stopped), "
                            + "or download the file with your browser and tap "
                            + "≡ → 🧠 AI model to load it from Downloads.";
                    status.setText(msg);
                    showErrorOnce("⚠ " + msg + "\n(raw: " + ferr + ")");
                }
            });
        }, "cg-dl").start();
    }

    // ------------------------------------------------------------------- web
    private void showWebDialog() {
        final EditText urlBox = new EditText(this);
        urlBox.setSingleLine(true);
        urlBox.setText("https://");
        urlBox.setTextColor(COL_TEXT);
        new AlertDialog.Builder(this)
                .setTitle("Fetch web page into AI context")
                .setMessage("The page text is added to what the AI knows. "
                        + "Then just ask about it in CHAT.")
                .setView(urlBox)
                .setPositiveButton("FETCH", (d, w) -> {
                    String u = urlBox.getText().toString().trim();
                    if (u.length() > 8) fetchWeb(u);
                })
                .setNegativeButton("Cancel", null)
                .show();
    }

    private void fetchWeb(String url) {
        toast("Fetching " + url + "…");
        new Thread(() -> {
            String text = null;
            try {
                HttpURLConnection c = (HttpURLConnection) new URL(url).openConnection();
                c.setInstanceFollowRedirects(true);
                c.setConnectTimeout(15000);
                c.setReadTimeout(20000);
                c.setRequestProperty("User-Agent", "CYBERGOST-AI/0.1.0");
                c.connect();
                if (c.getResponseCode() >= 200 && c.getResponseCode() < 300) {
                    // Character-stream reader: decodes UTF-8 across chunk
                    // boundaries (byte-chunk decoding corrupts accented text).
                    java.io.Reader r = new java.io.InputStreamReader(
                            c.getInputStream(), "UTF-8");
                    StringBuilder sb = new StringBuilder();
                    char[] buf = new char[8192];
                    int n;
                    while ((n = r.read(buf)) > 0 && sb.length() < 1000000) {
                        sb.append(buf, 0, n);
                    }
                    r.close();
                    text = stripHtml(sb.toString());
                }
                c.disconnect();
            } catch (Exception e) {
                text = null;
            }
            final String t = text;
            ui.post(() -> {
                if (t == null || t.length() < 32) {
                    toast("Fetch failed — check the URL / internet");
                } else {
                    Engine.injectContext(t);
                    toast("Web context injected (" + t.length() + " chars) — ask about it");
                }
            });
        }, "cg-web").start();
    }

    private static String stripHtml(String html) {
        String s = html.replaceAll("(?is)<(script|style).*?</\\1>", " ");
        s = s.replaceAll("(?s)<[^>]+>", " ");
        s = s.replace("&nbsp;", " ").replace("&amp;", "&")
             .replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"");
        s = s.replaceAll("[ \\t\\r\\f]+", " ");
        s = s.replaceAll("\n\\s*\n+", "\n");
        String t = s.trim();
        return t.length() > 6000 ? t.substring(0, 6000) : t;
    }

    // ---------------------------------------------------------------- evolve
    private void showEvolveDialog() {
        final String[] items = {
                "Status of the evolving core",
                "Train on-device model (2000 steps)",
                "Propose a mutation (Evolution Proposal)",
                "Sign as CYBERGHOST (dev owner sim)",
                "Apply via Gatekeeper (auto-rollback on degradation)",
        };
        new AlertDialog.Builder(this)
                .setTitle("Self-evolution (Gatekeeper-gated)")
                .setItems(items, (d, which) -> {
                    final String line = Engine.evolve(which);
                    evoLine.setText(line);
                    toast(line);
                })
                .setNegativeButton("Close", null)
                .show();
    }
}
