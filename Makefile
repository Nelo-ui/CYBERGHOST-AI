# ============================================================================
#  CYBERGHOST AI -- Makefile (Linux / POSIX host)
#  Zero external dependencies: only a C++20 compiler and libc/libstdc++.
#
#    make          - build the sovereign host (build/cg_main)
#    make test     - build + run all test suites
#    make clean
#
#  NOTA (pt-PT): no Android usar o NDK toolchain com os mesmos fontes
#  (platform_android/); no Windows usar cl.exe ou mingw (platform_win32/).
# ============================================================================
CXX      ?= g++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -I.
LDFLAGS  := -ldl -lpthread

KERNEL_SRCS   := $(wildcard kernel/*.cpp)
SECURITY_SRCS := $(wildcard security_cybergost/*.cpp)
TENSOR_SRCS   := $(wildcard tensor_engine/*.cpp)
MEMORY_SRCS   := $(wildcard memory_engine/*.cpp)
EVOLUTION_SRCS:= $(wildcard evolution_compiler/*.cpp)
PLATFORM_SRCS := $(wildcard platform_linux/*.cpp)
UI_SRCS       := ui/imgui_lite.cpp

LIB_OBJS := $(KERNEL_SRCS:%.cpp=build/%.o) \
            $(SECURITY_SRCS:%.cpp=build/%.o) \
            $(TENSOR_SRCS:%.cpp=build/%.o) \
            $(MEMORY_SRCS:%.cpp=build/%.o) \
            $(EVOLUTION_SRCS:%.cpp=build/%.o) \
            $(PLATFORM_SRCS:%.cpp=build/%.o) \
            $(UI_SRCS:%.cpp=build/%.o)

.PHONY: all test clean
all: build/cg_main

build/cg_main: apps/cg_main.cpp $(LIB_OBJS)
	$(CXX) $(CXXFLAGS) $< $(LIB_OBJS) -o $@ $(LDFLAGS)

build/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# --- Test suites ------------------------------------------------------------
build/t_kernel: tests/t_kernel.cpp build/kernel/cg_base.o build/kernel/cg_sha256.o \
                build/kernel/cg_json.o build/kernel/cg_log.o build/kernel/cg_mmap.o
	$(CXX) $(CXXFLAGS) $< $(filter %.o,$^) -o $@

build/t_security: tests/t_security.cpp build/kernel/cg_sha256.o build/kernel/cg_base.o \
                  build/kernel/cg_log.o build/kernel/cg_json.o
	$(CXX) $(CXXFLAGS) $< $(filter %.o,$^) -o $@

build/t_tensor: tests/t_tensor.cpp $(LIB_OBJS)
	$(CXX) $(CXXFLAGS) $< $(LIB_OBJS) -o $@ $(LDFLAGS)

build/t_memory: tests/t_memory.cpp $(LIB_OBJS)
	$(CXX) $(CXXFLAGS) $< $(LIB_OBJS) -o $@ $(LDFLAGS)

build/t_llm: tests/t_llm.cpp $(LIB_OBJS)
	$(CXX) $(CXXFLAGS) $< $(LIB_OBJS) -o $@ $(LDFLAGS)

build/t_bpe: tests/t_bpe.cpp $(LIB_OBJS)
	$(CXX) $(CXXFLAGS) $< $(LIB_OBJS) -o $@ $(LDFLAGS)

build/t_chat: tests/t_chat.cpp $(LIB_OBJS)
	$(CXX) $(CXXFLAGS) $< $(LIB_OBJS) -o $@ $(LDFLAGS) -lpthread

# t_evolution embeds the Gatekeeper + Ed25519 sources directly, so the
# corresponding objects must be excluded from the link.
EVOLUTION_OBJS := $(filter-out build/security_cybergost/cybergost_gatekeeper.o,$(LIB_OBJS))
build/t_evolution: tests/t_evolution.cpp $(EVOLUTION_OBJS)
	$(CXX) $(CXXFLAGS) $< $(EVOLUTION_OBJS) -o $@ $(LDFLAGS)

build/t_ui: tests/t_ui.cpp build/ui/imgui_lite.o build/kernel/cg_log.o build/kernel/cg_base.o
	$(CXX) $(CXXFLAGS) $< $(filter %.o,$^) -o $@

TESTS := t_kernel t_security t_tensor t_memory t_llm t_bpe t_chat t_evolution t_ui

test: $(TESTS:%=build/%)
	@for t in $(TESTS); do \
	    echo "=== $$t ==="; \
	    ./build/$$t || exit 1; \
	done
	@echo "ALL SUITES PASSED"

clean:
	rm -rf build
