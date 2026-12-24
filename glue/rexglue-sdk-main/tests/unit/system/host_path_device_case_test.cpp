#include <filesystem>
#include <fstream>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include <rex/filesystem/devices/host_path_device.h>
#include <rex/filesystem/devices/host_path_entry.h>

namespace {

namespace fs = std::filesystem;

class TempTree {
 public:
  TempTree() : root_(fs::temp_directory_path() / "rex_host_path_case_test") {
    fs::remove_all(root_);
    fs::create_directories(root_);
  }
  ~TempTree() {
    std::error_code ignored;
    fs::remove_all(root_, ignored);
  }
  const fs::path& root() const { return root_; }
  void Write(const fs::path& relative, const std::string& text) const {
    fs::create_directories((root_ / relative).parent_path());
    std::ofstream(root_ / relative) << text;
  }

 private:
  fs::path root_;
};

fs::path HostPath(rex::filesystem::Entry* entry) {
  auto* host = dynamic_cast<rex::filesystem::HostPathEntry*>(entry);
  return host ? host->host_path() : fs::path();
}

}  // namespace

// GTA IV's install has data/maps/interiors/Generic (archives) and
// data/maps/interiors/generic (definitions). On the console they are one
// directory; on a case-sensitive host they are two, and a lookup must reach
// files in either of them.
TEST_CASE("host paths reach files in sibling directories that differ only in case",
          "[filesystem][host_path]") {
  TempTree tree;
  tree.Write("interiors/generic/homes_1.ide", "definition");
  tree.Write("interiors/Generic/homes_1.img", "archive");
  if (fs::equivalent(tree.root() / "interiors/generic", tree.root() / "interiors/Generic")) {
    SKIP("host filesystem is case-insensitive");
  }

  rex::filesystem::HostPathDevice device("\\Device\\CaseTest", tree.root(), true);
  REQUIRE(device.Initialize());

  auto* archive = device.ResolvePath("interiors\\Generic\\homes_1.img");
  REQUIRE(archive != nullptr);
  CHECK(HostPath(archive) == tree.root() / "interiors/Generic/homes_1.img");

  auto* definition = device.ResolvePath("INTERIORS\\GENERIC\\HOMES_1.IDE");
  REQUIRE(definition != nullptr);
  CHECK(HostPath(definition) == tree.root() / "interiors/generic/homes_1.ide");

  // The guest's spelling of the directory does not matter.
  CHECK(device.ResolvePath("interiors\\generic\\homes_1.img") != nullptr);
  CHECK(device.ResolvePath("interiors\\Generic\\missing.img") == nullptr);
}

TEST_CASE("host paths prefer the exactly matching directory when both hold a file",
          "[filesystem][host_path]") {
  TempTree tree;
  tree.Write("Data/same.txt", "upper");
  tree.Write("data/same.txt", "lower");
  if (fs::equivalent(tree.root() / "Data", tree.root() / "data")) {
    SKIP("host filesystem is case-insensitive");
  }

  rex::filesystem::HostPathDevice device("\\Device\\CaseTest", tree.root(), true);
  REQUIRE(device.Initialize());
  CHECK(HostPath(device.ResolvePath("Data\\same.txt")) == tree.root() / "Data/same.txt");
  CHECK(HostPath(device.ResolvePath("data\\same.txt")) == tree.root() / "data/same.txt");
}

TEST_CASE("host paths find files created after the device was initialized",
          "[filesystem][host_path]") {
  TempTree tree;
  tree.Write("saves/first.bin", "1");

  rex::filesystem::HostPathDevice device("\\Device\\CaseTest", tree.root(), true);
  REQUIRE(device.Initialize());
  tree.Write("saves/Later.bin", "2");
  auto* later = device.ResolvePath("SAVES\\later.BIN");
  REQUIRE(later != nullptr);
  CHECK(HostPath(later) == tree.root() / "saves/Later.bin");
}
