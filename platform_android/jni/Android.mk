# CYBERGHOST AI -- Android build (ndk-build, zero external deps).
LOCAL_PATH := $(call my-dir)

include $(CLEAR_VARS)
LOCAL_MODULE := cybergost

LOCAL_CPPFLAGS := -std=c++20 -O2 -Wall -Wextra -fno-rtti -fexceptions
LOCAL_CFLAGS   := -O2 -Wall
LOCAL_C_INCLUDES := $(LOCAL_PATH)/../..

LOCAL_SRC_FILES := \
    ../../kernel/cg_base.cpp \
    ../../kernel/cg_json.cpp \
    ../../kernel/cg_log.cpp \
    ../../kernel/cg_mmap.cpp \
    ../../kernel/cg_sha256.cpp \
    ../../security_cybergost/cg_watchdog.cpp \
    ../../security_cybergost/cybergost_gatekeeper.cpp \
    ../../security_cybergost/ed25519.cpp \
    ../../tensor_engine/te_attention.cpp \
    ../../tensor_engine/te_gguf.cpp \
    ../../tensor_engine/te_matmul.cpp \
    ../../tensor_engine/te_simd.cpp \
    ../../tensor_engine/te_tensor.cpp \
    ../../tensor_engine/te_transformer.cpp \
    ../../memory_engine/me_hnsw.cpp \
    ../../memory_engine/me_kgraph.cpp \
    ../../memory_engine/me_store.cpp \
    ../../evolution_compiler/ev_abi.cpp \
    ../../evolution_compiler/ev_hotswap.cpp \
    ../../evolution_compiler/ev_patchgen.cpp \
    ../../evolution_compiler/ev_proposal.cpp \
    ../../evolution_compiler/ev_sandbox.cpp \
    ../../evolution_compiler/ev_toolchain.cpp \
    ../../ui/imgui_lite.cpp \
    ../cg_android_main.cpp

LOCAL_LDLIBS    := -llog -landroid -ldl
LOCAL_STATIC_LIBRARIES := android_native_app_glue

include $(BUILD_SHARED_LIBRARY)

$(call import-module,android/native_app_glue)
