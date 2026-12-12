// ============================================================================
//  CYBERGHOST AI -- kernel/cg_abi_epoch.hpp
//  Single source of truth for the module ABI epoch. Bumped ONLY via signed
//  bootloader mutations. Every hot-swappable artifact (module .so/.dll,
//  sandbox runner, host engine) checks against this value at load time.
// ============================================================================
#pragma once
#include <stdint.h>

constexpr uint32_t CG_ABI_EPOCH = 1;
