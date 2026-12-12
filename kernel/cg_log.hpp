// ============================================================================
//  CYBERGHOST AI -- kernel/cg_log.hpp
//  Locked, leveled logging to stderr + rotating on-disk journal.
// ============================================================================
#pragma once
#include "cg_stl.hpp"

namespace cg {

enum class LogLevel : u32 { Debug = 0, Info = 1, Warn = 2, Error = 3, Fatal = 4 };

void log_init(const char* journal_path);
void log_set_level(LogLevel lvl);
LogLevel log_get_level();

// fmt supports %s %d %u %x %llu %lld %f %zu %p only (own vsnprintf wrapper
// dispatches straight to C snprintf semantics; no external formatting lib).
void log_write(LogLevel lvl, const char* tag, const char* fmt, ...);

} // namespace cg

#define CG_LOG_DEBUG(tag, ...) ::cg::log_write(::cg::LogLevel::Debug, tag, __VA_ARGS__)
#define CG_LOG_INFO(tag, ...)  ::cg::log_write(::cg::LogLevel::Info,  tag, __VA_ARGS__)
#define CG_LOG_WARN(tag, ...)  ::cg::log_write(::cg::LogLevel::Warn,  tag, __VA_ARGS__)
#define CG_LOG_ERROR(tag, ...) ::cg::log_write(::cg::LogLevel::Error, tag, __VA_ARGS__)
