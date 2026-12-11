# CYBERGHOST AI

Sovereign, self-evolving AI engine. Zero external dependencies: pure C++20/C11,
no package managers, no frameworks. **Hybrid Windows/Linux core**: the exact
same sources run on Linux (x86_64/ARM64), Windows (x86_64 via mingw or cl.exe)
and Android (NDK); only the thin platform shell differs
(`platform_linux/`, `platform_win32/`, `platform_android/`).

## Downloads (plug and play)

Every push to CI publishes ready-to-run binaries:

| Platform | Download |
|---|---|
| Android (APK) | **[Direct install: CYBERGHOST-AI-0.1.0-universal.apk](https://github.com/Nelo-ui/CYBERGHOST-AI/releases/download/apk-v17/CYBERGHOST-AI-0.1.0-universal.apk)** — transfer to device and open, or `adb install -r` (universal: arm64-v8a, armeabi-v7a, x86_64; Android 5.0+) |
| Windows (x86_64, static exe) | **[Windows releases](https://github.com/Nelo-ui/CYBERGHOST-AI/releases)** — pick the newest `win-v<N>` tag, download `cybergost-ai-windows-x86_64.zip`, extract, run `cybergost-ai.exe` |
| Linux (tarball) | Build artifacts on each run under **Actions > linux-build**, or `bash scripts/build.sh` |

NOTA (pt-PT): cada build novo publica um pre-release novo (`apk-v<N>` /
`win-v<N>`); o link acima aponta para a versao atual e a lista completa vive
em [Releases](https://github.com/Nelo-ui/CYBERGHOST-AI/releases).

Sovereign Owner: **CYBERGHOST**. No code change, tool creation, or weight
mutation is ever executed without a valid Ed25519 signature issued by the
Owner and verified by the immutable Gatekeeper.

## Architecture

```
kernel/                Fixed-width types, allocator, Str/Vec/HashMap, JSON,
                       SHA-256 (FIPS 180-4), mmap file store, logging, time.
security_cybergost/    IMMUTABLE SOVEREIGNTY CORE:
                         cybergost_gatekeeper.{hpp,cpp}  Ed25519-sealed owner
                           key, Evolution Proposal verification, replay/token
                           window, immutable-core policy, SAFE MODE.
                         ed25519.{hpp,cpp}               RFC 8032 from scratch.
                         cg_watchdog.{hpp,cpp}           SIGSEGV/SEH-aware
                           watchdog, journal with signed tail, probation,
                           automatic rollback, heartbeat degradation checks.
tensor_engine/         Native inference: f16/Q8_0 tensors, SIMD matmul
                       (AVX2/AVX-512 on x86_64, NEON/DotProd on ARM64),
                       multi-head attention (MHA + GQA), GGUF reader/writer,
                       transformer forward pass.
memory_engine/         Persistent native memory: mmap-backed MemoryStore,
                       self-implemented HNSW vector index, binary knowledge
                       graph.
evolution_compiler/    The self-rewriting loop:
                         ev_proposal   canonical, signable proposal bundles.
                         ev_patchgen   embedded source registry, patch
                                       generation with old/new hash audit trail.
                         ev_toolchain  compiles mutated modules to
                                       <module>_<nonce>.so/.dll (no build
                                       systems, direct compiler spawn).
                         ev_sandbox   validates candidates in a throwaway
                                      child process (crash/ABI/timeout safe).
                         ev_hotswap   dlopen/LoadLibrary function-pointer swap
                                      with grace list and ABI epoch check.
platform_linux/        Linux service shell: double-fork daemonization, clean
                       SIGTERM/SIGINT handling.
platform_win32/        Win32 service shell (same core sources).
platform_android/      NDK native activity shell (same core sources).
ui/                    imgui_lite: immediate-mode draw lists, 8x8 bitmap font,
                       framebuffer + ASCII rasterizers (zero font/GUI deps).
apps/                  cg_main: the sovereign host CLI + supervisor.
tests/                 Nine self-contained test suites (kernel, security,
                       tensor, memory, LLM, BPE, chat, evolution, UI -- no
                       test framework).
```

## Evolution pipeline (all steps gated)

```
propose -> (Owner signs OFFLINE) -> Gatekeeper (signature, replay, epoch,
policy) -> compile to versioned .so -> sandbox validation in a child process
-> hot-swap function pointers -> Watchdog journal (probation) -> promote to
Good, or automatic rollback on crash/degradation.
```

Every applied mutation is a distinct artifact (`<module>_<nonce>.so`), so the
rollback target always holds the exact previous binary.

## Build & run (Linux) -- plug and play

One command (builds and runs the full test suite):

```sh
bash scripts/build.sh
CG_STATE_DIR=./cg_state ./build/cg_main status
CG_STATE_DIR=./cg_state ./build/cg_main          # interactive REPL
CG_STATE_DIR=./cg_state ./build/cg_main --daemon # detached supervision
```

Or the classic path: `make` / `make test`.

CI also builds and publishes:
- a Linux tarball (`CYBERGHOST-AI-linux`) as a workflow artifact;
- a signed, installable **Android APK** as a GitHub pre-release on every
  build (latest: [apk-v17](https://github.com/Nelo-ui/CYBERGHOST-AI/releases/tag/apk-v17));
- a **Windows x86_64 exe** as a `win-v<N>` pre-release on every build
  (see the [Releases page](https://github.com/Nelo-ui/CYBERGHOST-AI/releases)).

## Android (APK plug and play)

```sh
# With ANDROID_SDK_HOME (platforms;android-28, build-tools) and
# ANDROID_NDK_HOME (r25+) installed:
bash scripts/build_android.sh
adb install -r build-apk/CYBERGHOST-AI-0.1.0-universal.apk
```

No Gradle, no build-system dependencies: a `NativeActivity` booting the engine
(Gatekeeper self-test, Watchdog journal in the app data dir) with imgui_lite
drawing the UI into a raw RGBA framebuffer. A tiny Java bridge
(`com.cybergost.ai.CgBridge`) adds TLS web access, streaming model download
with progress, and a text-input dialog (the only practical keyboard input for
a NativeActivity). Universal APK: `arm64-v8a` (phones), `armeabi-v7a`
(32-bit phones), `x86_64` (emulator); minSdk 21 (Android 5.0+).

APK install link (latest CI build):
newest `apk-v<N>` pre-release (universal: arm64-v8a + armeabi-v7a + x86_64,
Android 5.0+), e.g.
[apk-v17](https://github.com/Nelo-ui/CYBERGHOST-AI/releases/tag/apk-v17),
direct: [download the APK](https://github.com/Nelo-ui/CYBERGHOST-AI/releases/download/apk-v17/CYBERGHOST-AI-0.1.0-universal.apk).
Sideload: transferir para o dispositivo e abrir, ou `adb install -r`.

### Using the assistant on the phone

1. **STATUS** — boot diagnostics, battery/RAM/storage/thermal telemetry.
   If the screen appears mirrored/rotated, tap anywhere once: the view
   cycles through rotation fixes.
2. **CHAT** — the conversational AI. Tap `SAY`, type a message, send. The
   assistant streams the reply token by token. `STOP` interrupts generation,
   `CLEAR` resets the conversation.
3. **MODEL** — the APK ships without model weights (they are ~400 MB).
   Tap `DOWNLOAD MODEL`: the prefilled URL is
   `Qwen2.5-0.5B-Instruct-Q8_0.gguf` (Hugging Face); download shows live
   progress into `/sdcard/Download`. Or load any GGUF already on the device
   (llama / Qwen architecture, F32/F16/Q8_0, SPM or byte-level BPE
   tokenizer auto-detected). Loading runs off the UI thread; STATUS shows
   the active model and tokens/s.
4. **WEB** — `FETCH PAGE` downloads a URL (HTTPS via the Java bridge,
   cleartext via the native HTTP client) and injects the page text into the
   chat context, so the assistant can answer about live web content.
5. **TRAIN / EVOLVE** — the on-device self-evolution loop: analyze, generate
   a patch, compile to `.so`, sandbox-validate, Gatekeeper-verify, hot-swap.
   Every mutation requires a valid Ed25519 signature from CYBERGHOST;
   the Watchdog rolls back automatically on crash or degradation.

**NOTA CRITICA (pt-PT):** `targetSdkVersion 28` e intencional — permite
`dlopen` de bibliotecas mutadas no diretorio de dados da app (instalacao por
sideload). Em `targetSdk >= 29` o Android bloqueia execucao de codigo em
diretorias gravaveis. O keystore do APK e gerado on-the-fly (desenvolvimento);
em producao, assinar com a chave do Owner.

**NOTA (pt-PT):** as permissoes `INTERNET` e `ACCESS_NETWORK_STATE` servem o
download de modelos e o acesso web pedido pelo Owner; nada e enviado para
servidores proprios — o modelo corre 100% no dispositivo.

Host usage:

```sh
export CG_STATE_DIR=./cg_state
./build/cg_main status
./build/cg_main modules
./build/cg_main propose core.xor new_source.cpp "impact analysis text"
./build/cg_main owner-sign <proposal>.payload        # DEV ONLY (CG_OWNER_SIM=1)
./build/cg_main apply <proposal>.payload <payload>.sig
./build/cg_main run input.bin
./build/cg_main bench 500000
./build/cg_main promote      # end probation: Candidate -> Good
./build/cg_main rollback     # restore the last Good module
./build/cg_main --daemon     # detached supervision loop, SIGTERM = clean stop
```

Interactive mode: run `./build/cg_main` with no arguments (REPL, same
commands, `quit` to exit).

## Windows (hybrid plug and play)

The same core sources compile to a native Windows binary — no POSIX emulation,
no WSL, no dependencies:

```sh
# Cross-build from Linux (CI does this automatically):
sudo apt-get install g++-mingw-w64-x86-64
bash scripts/build_windows.sh     # -> build/cybergost-ai.exe (fully static)

# On native Windows: open a Developer Command Prompt and run
#   cl /std:c++20 /O2 /I. kernel\*.cpp security_cybergost\*.cpp ...
# or use MinGW with scripts/build_windows.sh (set CG_WIN_CXX=g++).
```

What is hybrid:
- `apps/cg_main.cpp`, the entire kernel, tensor engine, memory engine and
  evolution compiler are shared verbatim between Windows and Linux.
- `platform_win32/cg_win_service.cpp` mirrors the Linux daemon shell with pure
  Win32: `FreeConsole` daemonization, `SetConsoleCtrlHandler` stop handling,
  `SetErrorMode` crash hygiene.
- Mutations compile to `.dll` artifacts loaded with `LoadLibrary`
  (`ev_hotswap.cpp`); the sandbox spawns candidates through `CreateProcess`.
- The Watchdog uses `AddVectoredExceptionHandler` (SEH) instead of POSIX
  signals; the state journal format is identical on both platforms.

Download: see the newest `win-v<N>` pre-release on the
[Releases page](https://github.com/Nelo-ui/CYBERGHOST-AI/releases).

## Security notes (pt-PT)

- **NOTA CRITICA**: a chave publica Ed25519 do Owner (CYBERGHOST) esta selada
  em `cybergost_gatekeeper.cpp` e no manifesto do nucleo imutavel. Nao alterar
  sem recompilar o bootloader e re-selar o estado persistente.
- O comando `owner-sign` e uma simulacao de desenvolvimento, inativa por
  omissao (`CG_OWNER_SIM=1`) e removivel em compilacao com `-DCG_NO_OWNER_SIM`.
  Em producao, assinar offline com a chave privada do Owner.
- Um bundle assinado so pode ser aplicado uma vez: o consumo do token queima o
  nonce; reavaliacoes posteriores devolvem `Denied_ReplayAttack`.
- Nao correr o daemon como root: o historico de evolucao vive em ficheiros
  0600/0700 no state dir e depende de permissoes de ficheiro, nao de
  privilegios.
- Em SAFE MODE (falha de integridade no boot), todos os pontos de mutacao sao
  short-circuit e o motor corre apenas com o nucleo imutavel.

## State directory layout

```
$CG_STATE_DIR/
  watchdog.journal              2 records (previous, active) + SHA-256 tail
  proposal_<nonce>.payload      canonical Evolution Proposal bundles
  proposal_<nonce>.payload.sig  Owner signatures (64 bytes, raw Ed25519)
  work/                         compiled artifacts (<module>_<nonce>.so)
```

## Porting

- Android: compile the same sources with the NDK against
  `platform_android/`; `dlopen` restrictions on API 24+ require the mutated
  libraries to live in the app's writable directory.
- Windows: `bash scripts/build_windows.sh` (mingw-w64 cross-build from Linux)
  or `cl /std:c++20` on native Windows; `platform_win32/` provides the service
  shell; the Watchdog uses SEH/vectored exception handlers instead of POSIX
  signals.
