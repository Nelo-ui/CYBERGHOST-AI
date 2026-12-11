#!/usr/bin/env bash
# ============================================================================
#  CYBERGHOST AI -- scripts/build_android.sh
#  Plug-and-play APK build: ndk-build + aapt2 + zipalign + apksigner.
#
#  Requirements (auto-detected, can be overridden by env):
#    ANDROID_NDK_HOME  NDK r25+              (e.g. /opt/android-ndk-r26d)
#    ANDROID_SDK_HOME  SDK with:
#                        platforms;android-28      (android.jar)
#                        build-tools;34.0.0        (aapt2, zipalign, apksigner)
#
#  Usage:  bash scripts/build_android.sh [output_dir]
#  Output: <output_dir>/CYBERGHOST-AI-<version>-universal.apk (signed,
#          installable; contains armeabi-v7a + arm64-v8a + x86_64)
#
#  NOTA (pt-PT): o keystore de assinatura e gerado on-the-fly (chave de
#  desenvolvimento). Para producao, assinar com a chave do Owner.
# ============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
OUT_DIR="${1:-$ROOT/build-apk}"
VERSION="0.1.0"
VERSION_CODE="1"

fail() { echo "FATAL: $*" >&2; exit 1; }

# --- Toolchain discovery ----------------------------------------------------
NDK="${ANDROID_NDK_HOME:-${ANDROID_NDK:-}}"
if [ -z "$NDK" ]; then
    for d in "$ANDROID_HOME/ndk/"* "$ANDROID_SDK_ROOT/ndk/"* /opt/android-ndk* /usr/local/lib/android/sdk/ndk/*; do
        [ -d "$d" ] && NDK="$d" && break
    done
fi
[ -n "${NDK:-}" ] || fail "Android NDK not found; set ANDROID_NDK_HOME"
[ -x "$NDK/ndk-build" ] || fail "ndk-build not found in $NDK"

SDK="${ANDROID_SDK_HOME:-${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}}"
if [ -z "${SDK:-}" ]; then
    for d in /opt/android-sdk /usr/local/lib/android/sdk; do
        [ -d "$d" ] && SDK="$d" && break
    done
fi
[ -n "${SDK:-}" ] || fail "Android SDK not found; set ANDROID_SDK_HOME"

BT_DIR="$(ls -d "$SDK"/build-tools/* 2>/dev/null | sort -V | tail -1)"
[ -n "$BT_DIR" ] || fail "build-tools not found under $SDK"
JAR="$(ls "$SDK"/platforms/android-*/android.jar 2>/dev/null | sort -V | tail -1)"
[ -n "$JAR" ] || fail "android.jar not found (install platforms;android-28)"

AAPT2="$BT_DIR/aapt2"
ZIPALIGN="$BT_DIR/zipalign"
APKSIGNER="$BT_DIR/apksigner"
[ -x "$AAPT2" ] && [ -x "$ZIPALIGN" ] || fail "aapt2/zipalign missing in $BT_DIR"
[ -f "$APKSIGNER" ] || fail "apksigner missing in $BT_DIR"

echo "== CYBERGHOST AI Android build"
echo "   NDK: $NDK"
echo "   SDK: $SDK (build-tools: $(basename "$BT_DIR"))"

mkdir -p "$OUT_DIR"

# --- 1. Native libraries (armeabi-v7a + arm64-v8a + x86_64) -----------------
echo "== [1/4] ndk-build"
(cd "$ROOT/platform_android" && "$NDK/ndk-build" -j"$(nproc)" \
    NDK_PROJECT_PATH="$ROOT/platform_android" \
    APP_BUILD_SCRIPT="$ROOT/platform_android/jni/Android.mk" \
    NDK_APPLICATION_MK="$ROOT/platform_android/jni/Application.mk" \
    NDK_OUT="$OUT_DIR/obj" NDK_LIBS_OUT="$OUT_DIR/libs" clean >/dev/null 2>&1 || true)
(cd "$ROOT/platform_android" && "$NDK/ndk-build" -j"$(nproc)" \
    NDK_PROJECT_PATH="$ROOT/platform_android" \
    APP_BUILD_SCRIPT="$ROOT/platform_android/jni/Android.mk" \
    NDK_APPLICATION_MK="$ROOT/platform_android/jni/Application.mk" \
    NDK_OUT="$OUT_DIR/obj" NDK_LIBS_OUT="$OUT_DIR/libs")

# --- 2. Package resources + manifest + Java bridge ---------------------------
echo "== [2/4] aapt2 link + dex bridge"
BASE="$OUT_DIR/base.apk"
"$AAPT2" link -o "$BASE" \
    --manifest "$ROOT/platform_android/AndroidManifest.xml" \
    -I "$JAR" \
    --min-sdk-version 21 \
    --target-sdk-version 28 \
    --version-code "$VERSION_CODE" \
    --version-name "$VERSION" \
    --auto-add-overlay

# Compile the Java bridge (TLS networking + text input) into classes.dex.
JAVAC="$(command -v javac || true)"
D8="$(ls "$BT_DIR"/d8 2>/dev/null || true)"
if [ -n "$JAVAC" ] && [ -n "$D8" ]; then
    mkdir -p "$OUT_DIR/classes" "$OUT_DIR/dex"
    find "$ROOT/platform_android/java" -name "*.java" > "$OUT_DIR/sources.txt"
    "$JAVAC" --release 8 -classpath "$JAR" -d "$OUT_DIR/classes" \
        @"$OUT_DIR/sources.txt"
    "$D8" --release --lib "$JAR" --output "$OUT_DIR/dex" \
        $(find "$OUT_DIR/classes" -name "*.class")
    zip -q -j "$BASE" "$OUT_DIR/dex/classes.dex"
else
    echo "WARN: javac/d8 not found; building without the Java bridge (no TLS/input)"
fi

# --- 3. Add native libraries -------------------------------------------------
echo "== [3/4] package native libs"
(cd "$OUT_DIR" && mv libs lib && zip -q -r "$BASE" lib && mv lib libs)

# --- 4. Align + sign ----------------------------------------------------------
echo "== [4/4] zipalign + apksigner"
KS="$OUT_DIR/cybergost-dev.keystore"
if [ ! -f "$KS" ]; then
    keytool -genkeypair -keystore "$KS" -alias cybergost \
        -keyalg RSA -keysize 2048 -validity 10950 \
        -storepass cybergost -keypass cybergost \
        -dname "CN=CYBERGHOST AI, OU=Engine, O=CYBERGHOST, C=PT" >/dev/null 2>&1
fi

APK_UNI="$OUT_DIR/CYBERGHOST-AI-$VERSION-universal.apk"
"$ZIPALIGN" -f 4 "$BASE" "$OUT_DIR/aligned.apk"
"$APKSIGNER" sign --ks "$KS" --ks-pass pass:cybergost --key-pass pass:cybergost \
    --out "$APK_UNI" "$OUT_DIR/aligned.apk"

rm -f "$BASE" "$OUT_DIR/aligned.apk"
rm -rf "$OUT_DIR/obj"

echo "== DONE"
ls -la "$OUT_DIR"/*.apk
echo ""
echo "Install (sideload): adb install -r $APK_UNI"
echo "NOTA (pt-PT): APK assinado com keystore de desenvolvimento local."
