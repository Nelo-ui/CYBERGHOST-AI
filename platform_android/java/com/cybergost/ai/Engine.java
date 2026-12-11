// ============================================================================
//  CYBERGHOST AI -- platform_android/java/com/cybergost/ai/Engine.java
//  Thin JNI facade over the native zero-dependency engine (libcybergost.so).
//  All heavy work (GGUF inference, tokenization, Gatekeeper, evolution) is
//  native C++; Java only drives the UI and TLS networking.
// ============================================================================
package com.cybergost.ai;

public final class Engine {
    static {
        System.loadLibrary("cybergost");
    }

    private Engine() {}

    /** Boot the sovereign core in `stateDir`. Returns a one-line boot report. */
    public static native String boot(String stateDir);

    /** Scan the given directories for .gguf models. Returns absolute paths. */
    public static native String[] scanModels(String[] dirs);

    /** Start async model load. Poll() reports progress. False if busy. */
    public static native boolean loadModel(String path);

    /**
     * UI snapshot: "phase\tmodel\ttps\thistory\treply".
     * phase: boot|empty|loading|ready|generating|error (error message in model).
     */
    public static native String poll();

    /** Queue a user message; generation runs on a native worker thread. */
    public static native boolean send(String msg);

    /** Request cooperative stop of the current generation. */
    public static native void stop();

    /** Clear conversation history. */
    public static native void clear();

    /** Inject free-form context (e.g. a fetched web page) into the prompt. */
    public static native void injectContext(String text);

    /**
     * Gated on-device evolution (XOR MLP, every mutation is a signed
     * Evolution Proposal verified by the Gatekeeper, auto-rollback on loss).
     * action: 0=status, 1=train 2000 steps, 2=propose, 3=sign, 4=apply.
     * Returns a one-line human-readable result.
     */
    public static native String evolve(int action);

    /** Battery/RAM/storage/thermal telemetry line. */
    public static native String telemetry(String storageRoot);
}
