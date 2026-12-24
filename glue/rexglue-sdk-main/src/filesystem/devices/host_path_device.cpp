/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <rex/filesystem/devices/host_path_entry.h>

#include <algorithm>

#include <rex/filesystem.h>
#include <rex/filesystem/devices/host_path_device.h>
#include <rex/logging.h>
#include <rex/math.h>
#include <rex/string/utf8.h>

namespace rex::filesystem {

HostPathDevice::HostPathDevice(const std::string_view mount_path,
                               const std::filesystem::path& host_path, bool read_only,
                               bool allow_share_delete, bool trace_io)
    : Device(mount_path),
      name_("STFS"),
      host_path_(host_path),
      read_only_(read_only),
      allow_share_delete_(allow_share_delete),
      trace_io_(trace_io) {}

HostPathDevice::~HostPathDevice() = default;

bool HostPathDevice::Initialize() {
  if (!std::filesystem::exists(host_path_)) {
    if (!read_only_) {
      // Create the path.
      std::filesystem::create_directories(host_path_);
    } else {
      REXFS_ERROR("Host path does not exist");
      return false;
    }
  }

  auto root_entry = new HostPathEntry(this, nullptr, "", host_path_);
  root_entry->attributes_ = kFileAttributeDirectory;
  root_entry_ = std::unique_ptr<Entry>(root_entry);
  PopulateEntry(root_entry);

  return true;
}

void HostPathDevice::Dump(string::StringBuffer* string_buffer) {
  auto global_lock = global_critical_region_.Acquire();
  root_entry_->Dump(string_buffer, 0);
}

Entry* HostPathDevice::ResolvePath(const std::string_view path) {
  // The filesystem will have stripped our prefix off already, so the path will
  // be in the form:
  // some\PATH.foo
  //
  // Guest paths are case-insensitive. On a case-sensitive host, one guest
  // directory can exist as several host directories that differ only in case
  // (GTA IV's interiors have "Generic" holding archives and "generic" holding
  // their definitions). Entry::ResolvePath follows only the first match, which
  // made every file in the other directory unreachable. Search every match,
  // exact case first, and fall back to a lazy host listing for entries missing
  // from the in-memory tree.
  std::vector<std::string_view> parts;
  for (const auto& part : rex::string::utf8_split_path(path)) {
    if (!part.empty()) {
      parts.push_back(part);
    }
  }
  return ResolveParts(static_cast<HostPathEntry*>(root_entry_.get()), parts, 0);
}

Entry* HostPathDevice::ResolveParts(HostPathEntry* entry,
                                    const std::vector<std::string_view>& parts, size_t index) {
  if (index == parts.size()) {
    return entry;
  }
  const std::string_view part = parts[index];

  std::vector<HostPathEntry*> candidates;
  {
    auto global_lock = global_critical_region_.Acquire();
    for (const auto& child : entry->children_) {
      if (child->name() == part) {
        candidates.insert(candidates.begin(), static_cast<HostPathEntry*>(child.get()));
      } else if (rex::string::utf8_equal_case(child->name(), part)) {
        candidates.push_back(static_cast<HostPathEntry*>(child.get()));
      }
    }
  }
  for (auto* candidate : candidates) {
    if (auto* found = ResolveParts(candidate, parts, index + 1)) {
      return found;
    }
  }

  // Not in the in-memory tree at all: look on the host for names created
  // after the tree was built. Only here, so a missing file costs one listing.
  if (!candidates.empty()) {
    return nullptr;
  }
  for (const auto& info : rex::filesystem::ListFiles(entry->host_path())) {
    if (!rex::string::utf8_equal_case(rex::path_to_utf8(info.name), part)) {
      continue;
    }
    auto* child = HostPathEntry::Create(this, entry, entry->host_path() / info.name, info);
    if (!child) {
      continue;
    }
    {
      auto global_lock = global_critical_region_.Acquire();
      entry->children_.push_back(std::unique_ptr<Entry>(child));
    }
    if (auto* found = ResolveParts(child, parts, index + 1)) {
      return found;
    }
  }
  return nullptr;
}

void HostPathDevice::PopulateEntry(HostPathEntry* parent_entry) {
  auto child_infos = rex::filesystem::ListFiles(parent_entry->host_path());
  for (auto& child_info : child_infos) {
    auto child = HostPathEntry::Create(this, parent_entry,
                                       parent_entry->host_path() / child_info.name, child_info);
    parent_entry->children_.push_back(std::unique_ptr<Entry>(child));

    if (child_info.type == rex::filesystem::FileInfo::Type::kDirectory) {
      PopulateEntry(child);
    }
  }
}

}  // namespace rex::filesystem
