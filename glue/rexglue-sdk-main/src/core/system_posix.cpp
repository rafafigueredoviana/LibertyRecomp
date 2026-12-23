/**
 * @file        core/system_posix.cpp
 * @brief       POSIX implementations of rex/system.h platform helpers.
 *
 * @copyright   Copyright (c) 2026 Tom Clay
 * @license     BSD 3-Clause License
 */

#include <cstdio>
#include <string>

#include <rex/system.h>

#if REX_PLATFORM_GNU_LINUX
#include <SDL3/SDL_messagebox.h>
#endif

namespace rex {

// TODO: show a native message box on macOS as well
void ShowSimpleMessageBox(SimpleMessageBoxType type, std::string_view message) {
  const char* level = "INFO";
  switch (type) {
    case SimpleMessageBoxType::Help:
      level = "INFO";
      break;
    case SimpleMessageBoxType::Warning:
      level = "WARNING";
      break;
    case SimpleMessageBoxType::Error:
      level = "ERROR";
      break;
  }
  // Always print, so the message reaches the terminal even when the dialog
  // cannot be shown (no display server, or no zenity on Wayland).
  std::fprintf(stderr, "[%s] %.*s\n", level, static_cast<int>(message.size()), message.data());
  std::fflush(stderr);

#if REX_PLATFORM_GNU_LINUX
  // SDL allows this before SDL_Init, so it also covers failures that happen
  // before the window exists. It blocks until the user closes the dialog.
  SDL_MessageBoxFlags flags = SDL_MESSAGEBOX_INFORMATION;
  const char* title = "Information";
  switch (type) {
    case SimpleMessageBoxType::Help:
      break;
    case SimpleMessageBoxType::Warning:
      flags = SDL_MESSAGEBOX_WARNING;
      title = "Warning";
      break;
    case SimpleMessageBoxType::Error:
      flags = SDL_MESSAGEBOX_ERROR;
      title = "Error";
      break;
  }
  const std::string text(message);
  if (!SDL_ShowSimpleMessageBox(flags, title, text.c_str(), nullptr)) {
    std::fprintf(stderr, "[WARNING] Could not show a message box: %s\n", SDL_GetError());
    std::fflush(stderr);
  }
#endif
}

}  // namespace rex
