// Opt-in collision probe for one area of the map (gta4_trace_collision).
//
// Prints [collision] lines on stdout for the box around the focus point
// (gta4_trace_collision_x/y/z/radius; the default is Roman's apartment in
// Hove Beach):
// - static collision slots (XBN) published and unpublished, and the slot table;
// - bodies inserted into the AxisSweep3 broadphase, with float and quantized
//   boxes, shape type and collision flags;
// - what each moving body overlaps, a few times a second;
// - for triangle-mesh shapes: a check that every tree leaf contains its own
//   polygons, a brute-force ray test through the shape's polygons, and a walk
//   of the quantized tree, at the focus point.
//
// Hook addresses and structure offsets come from the earlier physics probe
// described in docs/GTA4_COLLISION_VPKUWUS_ALIASING_FIX.md. Every hook calls
// the original and changes no game state. The probe found that a floor was
// missing because its archive was never opened (case-only directory names on
// a case-sensitive host), not because of a physics fault.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <pthread.h>
#include <string>
#include <vector>

#include <fmt/format.h>

#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/runtime.h>
#include "gta4_init.h"

REXCVAR_DEFINE_BOOL(gta4_trace_collision, false, "GTA IV/Diagnostics",
                    "Trace static map collision near a focus point (stdout, [collision])");
REXCVAR_DEFINE_DOUBLE(gta4_trace_collision_x, 892.0, "GTA IV/Diagnostics",
                      "Focus point X for gta4_trace_collision");
REXCVAR_DEFINE_DOUBLE(gta4_trace_collision_y, -499.0, "GTA IV/Diagnostics",
                      "Focus point Y for gta4_trace_collision");
REXCVAR_DEFINE_DOUBLE(gta4_trace_collision_z, 19.0, "GTA IV/Diagnostics",
                      "Focus point Z for gta4_trace_collision");
REXCVAR_DEFINE_DOUBLE(gta4_trace_collision_radius, 30.0, "GTA IV/Diagnostics",
                      "Half-size of the focus box for gta4_trace_collision, in metres");

namespace {

constexpr uint32_t kBoundsStoreGlobal = 0x830960C0;
constexpr uint32_t kBoundsStoreCapacity = 500;
constexpr uint32_t kStoreEntriesOffset = 0;
constexpr uint32_t kStoreFlagsOffset = 4;
constexpr uint32_t kStoreStrideOffset = 12;
constexpr uint32_t kBoundsAssetOffset = 0;
constexpr uint32_t kBoundsMinimumOffset = 16;
constexpr uint32_t kBoundsMaximumOffset = 32;
constexpr uint32_t kBoundsBodyOffset = 48;
constexpr uint32_t kBoundTypeOffset = 4;

constexpr uint32_t kAabbStride = 16;
constexpr uint32_t kIdStride = 4;
constexpr uint32_t kInvalidId = 0xFFFF;
constexpr uint32_t kNoXbn = std::numeric_limits<uint32_t>::max();

constexpr uint32_t kAxisSweep3WorldMinimumOffset = 16;
constexpr uint32_t kAxisSweep3QuantizationOffset = 48;
constexpr uint32_t kAxisSweep3HandlesOffset = 68;
constexpr uint32_t kAxisSweep3HandleStride = 12;
constexpr uint32_t kAxisSweep3EndpointStride = 4;
constexpr uint32_t kAxisSweep3FilterOwnerOffset = 84;
constexpr uint32_t kAxisSweep3FilterFlagsOffset = 52;
constexpr uint32_t kAxisSweep3FilterTypesOffset = 112;
constexpr uint32_t kAxisSweep3FilterTypeStride = 8;

using Vec3 = std::array<float, 3>;

struct Body {
  uint32_t body = 0;
  uint32_t xbn = kNoXbn;
  uint32_t category = 0;
  uint32_t options = 0;
  Vec3 minimum{};
  Vec3 maximum{};
  uint32_t updates = 0;
  bool active = false;
  bool has_aabb = false;
  bool announced = false;  // non-sector body already reported in the focus box
};

// Physics runs on one guest thread; the records are only touched from hooks.
std::array<Body, 1u << 16> g_bodies{};
thread_local uint32_t g_current_xbn = kNoXbn;
uint64_t g_pair_batches = 0;
uint64_t g_level_pair_batches = 0;

bool Enabled() { return REXCVAR_GET(gta4_trace_collision); }

uint32_t U32(uint8_t* base, uint32_t address) {
  uint32_t value;
  std::memcpy(&value, rex::memory::GuestPtr(base, address), sizeof(value));
  return __builtin_bswap32(value);
}

uint16_t U16(uint8_t* base, uint32_t address) {
  uint16_t value;
  std::memcpy(&value, rex::memory::GuestPtr(base, address), sizeof(value));
  return __builtin_bswap16(value);
}

uint8_t U8(uint8_t* base, uint32_t address) {
  return *static_cast<uint8_t*>(rex::memory::GuestPtr(base, address));
}

float F32(uint8_t* base, uint32_t address) { return std::bit_cast<float>(U32(base, address)); }

Vec3 ReadVec3(uint8_t* base, uint32_t address) {
  if (!address) return {NAN, NAN, NAN};
  return {F32(base, address), F32(base, address + 4), F32(base, address + 8)};
}

bool Ordered(const Vec3& a, const Vec3& b) {
  return std::isfinite(a[0]) && std::isfinite(a[1]) && std::isfinite(a[2]) &&
         std::isfinite(b[0]) && std::isfinite(b[1]) && std::isfinite(b[2]) && a[0] <= b[0] &&
         a[1] <= b[1] && a[2] <= b[2];
}

bool Overlaps(const Vec3& a_min, const Vec3& a_max, const Vec3& b_min, const Vec3& b_max) {
  return Ordered(a_min, a_max) && Ordered(b_min, b_max) && a_min[0] <= b_max[0] &&
         a_max[0] >= b_min[0] && a_min[1] <= b_max[1] && a_max[1] >= b_min[1] &&
         a_min[2] <= b_max[2] && a_max[2] >= b_min[2];
}

Vec3 FocusPoint() {
  return {float(REXCVAR_GET(gta4_trace_collision_x)), float(REXCVAR_GET(gta4_trace_collision_y)),
          float(REXCVAR_GET(gta4_trace_collision_z))};
}

bool InFocus(const Vec3& minimum, const Vec3& maximum) {
  const float r = float(REXCVAR_GET(gta4_trace_collision_radius));
  const Vec3 centre = FocusPoint();
  const Vec3 focus_min = {centre[0] - r, centre[1] - r, centre[2] - r};
  const Vec3 focus_max = {centre[0] + r, centre[1] + r, centre[2] + r};
  return Overlaps(minimum, maximum, focus_min, focus_max);
}

// Static map bodies cover large areas; "in focus" means their box overlaps the
// focus box.
bool StaticInFocus(const Body& b) {
  return b.active && b.xbn != kNoXbn && b.has_aabb && InFocus(b.minimum, b.maximum);
}

void Print(const std::string& line) {
  // Guest threads can be cancelled at shutdown; stdio calls are cancellation
  // points, and a forced unwind through the guest code aborts the process.
  int previous = 0;
  pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &previous);
  std::fprintf(stdout, "[collision] %s\n", line.c_str());
  std::fflush(stdout);
  pthread_setcancelstate(previous, &previous);
}

std::string Box(const Vec3& a, const Vec3& b) {
  return fmt::format("({:.2f},{:.2f},{:.2f})..({:.2f},{:.2f},{:.2f})", a[0], a[1], a[2], b[0],
                     b[1], b[2]);
}

struct StoreEntry {
  uint32_t entry = 0;
  uint32_t asset = 0;
  uint32_t body = 0;
  uint8_t flags = 0;
  Vec3 minimum{NAN, NAN, NAN};
  Vec3 maximum{NAN, NAN, NAN};
};

StoreEntry ReadStore(uint8_t* base, uint32_t index) {
  StoreEntry out;
  const uint32_t store = U32(base, kBoundsStoreGlobal);
  if (!store || index >= kBoundsStoreCapacity) return out;
  const uint32_t entries = U32(base, store + kStoreEntriesOffset);
  const uint32_t flags = U32(base, store + kStoreFlagsOffset);
  const uint32_t stride = U32(base, store + kStoreStrideOffset);
  if (!entries || !flags || !stride) return out;
  out.flags = U8(base, flags + index);
  if (out.flags & 0x80) return out;
  out.entry = entries + stride * index;
  out.asset = U32(base, out.entry + kBoundsAssetOffset);
  out.body = U32(base, out.entry + kBoundsBodyOffset);
  out.minimum = ReadVec3(base, out.entry + kBoundsMinimumOffset);
  out.maximum = ReadVec3(base, out.entry + kBoundsMaximumOffset);
  return out;
}

struct Quantized {
  std::array<uint16_t, 3> minimum{};
  std::array<uint16_t, 3> maximum{};
  uint8_t filter_flag = 0;
  uint32_t filter_type = 0;
};

Quantized ReadQuantized(uint8_t* base, uint32_t broadphase, uint16_t id) {
  Quantized q;
  if (!broadphase) return q;
  const uint32_t handles = U32(base, broadphase + kAxisSweep3HandlesOffset);
  if (!handles) return q;
  const uint32_t handle = handles + uint32_t(id) * kAxisSweep3HandleStride;
  for (uint32_t axis = 0; axis < 3; ++axis) {
    const uint32_t endpoints = U32(base, broadphase + 72 + axis * 4);
    if (!endpoints) continue;
    const uint16_t min_index = U16(base, handle + axis * 2);
    const uint16_t max_index = U16(base, handle + 6 + axis * 2);
    q.minimum[axis] = U16(base, endpoints + uint32_t(min_index) * kAxisSweep3EndpointStride);
    q.maximum[axis] = U16(base, endpoints + uint32_t(max_index) * kAxisSweep3EndpointStride);
  }
  const uint32_t owner = U32(base, broadphase + kAxisSweep3FilterOwnerOffset);
  if (owner) {
    const uint32_t flags = U32(base, owner + kAxisSweep3FilterFlagsOffset);
    const uint32_t types = U32(base, owner + kAxisSweep3FilterTypesOffset);
    if (flags) q.filter_flag = U8(base, flags + id);
    if (types) q.filter_type = U32(base, types + uint32_t(id) * kAxisSweep3FilterTypeStride + 4);
  }
  return q;
}

std::string QuantizedText(const Quantized& q) {
  return fmt::format("q=({},{},{})..({},{},{}) filterFlag={:02X} filterType={:08X}",
                     q.minimum[0], q.minimum[1], q.minimum[2], q.maximum[0], q.maximum[1],
                     q.maximum[2], q.filter_flag, q.filter_type);
}

// phInst +4 -> phArchetype, archetype +12 -> phBound, bound +4 -> type
// (sub_8293B390 and sub_82960578, called from the XBN body creation).
std::string ShapeText(uint8_t* base, uint32_t inst) {
  if (!inst) return "inst=0";
  const uint32_t archetype = U32(base, inst + 4);
  if (!archetype) return "archetype=0";
  const uint32_t bound = U32(base, archetype + 12);
  std::string out = fmt::format("archetype={:08X} arch=[", archetype);
  for (uint32_t i = 0; i < 12; ++i) out += fmt::format("{}{:08X}", i ? " " : "", U32(base, archetype + i * 4));
  out += fmt::format("] bound={:08X}", bound);
  if (bound) {
    out += fmt::format(" type={} boundWords=[", U8(base, bound + kBoundTypeOffset));
    for (uint32_t i = 0; i < 8; ++i) out += fmt::format("{}{:08X}", i ? " " : "", U32(base, bound + i * 4));
    out += "]";
  }
  return out;
}

uint8_t* g_base = nullptr;

// Watched shape headers: big interior bodies, to see whether their shape data
// changes after insertion (freed or reused memory).
struct Watch {
  uint16_t id = 0;
  uint32_t inst = 0;
  uint32_t archetype = 0;
  uint32_t bound = 0;
  std::array<uint32_t, 64> words{};
};
std::vector<Watch> g_watches;

std::string HeaderText(uint8_t* base, uint32_t bound) {
  std::string out;
  for (uint32_t i = 0; i < 64; ++i) out += fmt::format("{}{:08X}", i ? " " : "", U32(base, bound + i * 4));
  return out;
}

// Independent check of a placed triangle-mesh shape (type 10): cast a ray
// straight down through the shape's own polygons at a world point, using the
// instance matrix (inst +16: right, forward, up, position rows of 16 bytes),
// vertices as 3 x s16 scaled by bound +90 and offset by bound +A0, and
// 32-byte polygons (normal, area|material, 4 x u16 vertex indices).
void SelfRayTest(uint8_t* base, uint16_t id, uint32_t inst, uint32_t bound, float wx, float wy,
                 float wz) {
  Vec3 axis[4];
  for (uint32_t r = 0; r < 4; ++r) axis[r] = ReadVec3(base, inst + 16 + r * 16);
  const Vec3 rel = {wx - axis[3][0], wy - axis[3][1], wz - axis[3][2]};
  auto dot = [](const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
  const Vec3 origin = {dot(rel, axis[0]), dot(rel, axis[1]), dot(rel, axis[2])};
  const Vec3 dir = {-axis[0][2], -axis[1][2], -axis[2][2]};
  const Vec3 scale = ReadVec3(base, bound + 0x90);
  const Vec3 offset = ReadVec3(base, bound + 0xA0);
  const uint32_t polys = U32(base, bound + 0x8C);
  const uint32_t verts = U32(base, bound + 0xB0);
  const uint32_t vert_count = U32(base, bound + 0xC8);
  const uint32_t poly_count = U32(base, bound + 0xCC);
  auto vertex = [&](uint32_t index) -> Vec3 {
    const uint32_t a = verts + index * 6;
    return {float(int16_t(U16(base, a))) * scale[0] + offset[0],
            float(int16_t(U16(base, a + 2))) * scale[1] + offset[1],
            float(int16_t(U16(base, a + 4))) * scale[2] + offset[2]};
  };
  auto sub = [](const Vec3& a, const Vec3& b) { return Vec3{a[0] - b[0], a[1] - b[1], a[2] - b[2]}; };
  auto cross = [](const Vec3& a, const Vec3& b) {
    return Vec3{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
  };
  auto tri = [&](const Vec3& v0, const Vec3& v1, const Vec3& v2, float& t) {
    const Vec3 e1 = sub(v1, v0), e2 = sub(v2, v0);
    const Vec3 p = cross(dir, e2);
    const float det = dot(e1, p);
    if (std::fabs(det) < 1e-9f) return false;
    const float inv = 1.0f / det;
    const Vec3 tv = sub(origin, v0);
    const float u = dot(tv, p) * inv;
    if (u < 0 || u > 1) return false;
    const Vec3 q = cross(tv, e1);
    const float v = dot(dir, q) * inv;
    if (v < 0 || u + v > 1) return false;
    t = dot(e2, q) * inv;
    return t >= 0;
  };
  std::string hits;
  uint32_t hit_count = 0, bad_index = 0;
  for (uint32_t i = 0; i < poly_count && i < 20000; ++i) {
    const uint32_t poly = polys + i * 32;
    uint16_t idx[4];
    for (uint32_t k = 0; k < 4; ++k) idx[k] = U16(base, poly + 16 + k * 2);
    bool ok = true;
    for (uint32_t k = 0; k < 3; ++k) ok = ok && (idx[k] & 0x7FFF) < vert_count;
    if (!ok) { ++bad_index; continue; }
    const Vec3 v0 = vertex(idx[0] & 0x7FFF), v1 = vertex(idx[1] & 0x7FFF), v2 = vertex(idx[2] & 0x7FFF);
    float t = 0;
    bool hit = tri(v0, v1, v2, t);
    // A zero fourth index marks a triangle in the map sectors.
    if (!hit && idx[3] != 0 && (idx[3] & 0x7FFF) < vert_count && idx[3] != idx[0] && idx[3] != idx[2])
      hit = tri(v0, v2, vertex(idx[3] & 0x7FFF), t);
    if (!hit) continue;
    ++hit_count;
    if (hit_count <= 8) {
      const Vec3 n = ReadVec3(base, poly);
      hits += fmt::format(" [poly={} worldZ={:.2f} n=({:.2f},{:.2f},{:.2f}) mat={} idx={:04X},{:04X},{:04X},{:04X}]",
                          i, wz - t, n[0], n[1], n[2], U32(base, poly + 12) & 0xFF, idx[0], idx[1], idx[2], idx[3]);
    }
  }
  Print(fmt::format("self-ray id={:04X} at=({:.2f},{:.2f},{:.2f}) matrix=[({:.3f},{:.3f},{:.3f}) ({:.3f},{:.3f},{:.3f}) "
                    "({:.3f},{:.3f},{:.3f}) pos({:.2f},{:.2f},{:.2f})] local=({:.2f},{:.2f},{:.2f}) verts={} polys={} "
                    "badIndex={} hits={}{}",
                    id, wx, wy, wz, axis[0][0], axis[0][1], axis[0][2], axis[1][0], axis[1][1], axis[1][2],
                    axis[2][0], axis[2][1], axis[2][2], axis[3][0], axis[3][1], axis[3][2], origin[0], origin[1],
                    origin[2], vert_count, poly_count, bad_index, hit_count, hits));
}

// Quantized tree (bound +E0): nodes (u16 min[3], u16 max[3], u16 index,
// u8 count, u8 pad), node count at +4; subtree headers pointer at +0x50 with
// u16 count at +0x54.
void TreeCheck(uint8_t* base, uint16_t id, uint32_t bound) {
  const uint32_t tree = U32(base, bound + 0xE0);
  if (!tree) return;
  const uint32_t nodes = U32(base, tree);
  const uint32_t node_count = U32(base, tree + 4);
  const uint32_t poly_count = U32(base, bound + 0xCC);
  uint32_t inverted = 0, bad_escape = 0, bad_leaf = 0, leaves = 0, leaf_polys = 0;
  for (uint32_t i = 0; i < node_count && i < 100000; ++i) {
    const uint32_t n = nodes + i * 16;
    for (uint32_t k = 0; k < 3; ++k) inverted += U16(base, n + k * 2) > U16(base, n + 6 + k * 2);
    const uint16_t index = U16(base, n + 12);
    const uint8_t count = U8(base, n + 14);
    if (count) {
      ++leaves;
      leaf_polys += count;
      bad_leaf += uint32_t(index) + count > poly_count;
    } else {
      bad_escape += index == 0 || i + index > node_count;
    }
  }
  const uint32_t subtrees = U32(base, tree + 0x50);
  const uint16_t subtree_count = U16(base, tree + 0x54);
  std::string subtree_text;
  for (uint32_t i = 0; i < subtree_count && i < 4 && subtrees; ++i) {
    const uint32_t h = subtrees + i * 16;
    subtree_text += fmt::format(" [({},{},{})..({},{},{}) root={} size={}]", U16(base, h), U16(base, h + 2),
                                U16(base, h + 4), U16(base, h + 6), U16(base, h + 8), U16(base, h + 10),
                                U16(base, h + 12), U16(base, h + 14));
  }
  const uint32_t root = nodes;
  Print(fmt::format("tree id={:04X} tree={:08X} nodes={:08X} count={} leaves={} leafPolys={} polys={} inverted={} "
                    "badEscape={} badLeaf={} root=({},{},{})..({},{},{}) subtrees={}{}",
                    id, tree, nodes, node_count, leaves, leaf_polys, poly_count, inverted, bad_escape, bad_leaf,
                    U16(base, root), U16(base, root + 2), U16(base, root + 4), U16(base, root + 6),
                    U16(base, root + 8), U16(base, root + 10), subtree_count, subtree_text));
}

// Walk the quantized tree the way Bullet's stackless traversal does, for a
// vertical segment at a world point, and report which leaves (and which
// polygons) it reaches. Compare with the brute-force SelfRayTest.
void TreeQuery(uint8_t* base, uint16_t id, uint32_t inst, uint32_t bound, float wx, float wy,
               float z_top, float z_bottom) {
  const uint32_t tree = U32(base, bound + 0xE0);
  if (!tree) return;
  Vec3 axis[4];
  for (uint32_t r = 0; r < 4; ++r) axis[r] = ReadVec3(base, inst + 16 + r * 16);
  auto local = [&](float x, float y, float z) {
    const Vec3 rel = {x - axis[3][0], y - axis[3][1], z - axis[3][2]};
    return Vec3{rel[0] * axis[0][0] + rel[1] * axis[0][1] + rel[2] * axis[0][2],
                rel[0] * axis[1][0] + rel[1] * axis[1][1] + rel[2] * axis[1][2],
                rel[0] * axis[2][0] + rel[1] * axis[2][1] + rel[2] * axis[2][2]};
  };
  const Vec3 a = local(wx, wy, z_top), b = local(wx, wy, z_bottom);
  const Vec3 tree_min = ReadVec3(base, tree + 0x10);
  const Vec3 tree_max = ReadVec3(base, tree + 0x20);
  const Vec3 quant = ReadVec3(base, tree + 0x30);
  uint16_t qmin[3], qmax[3];
  for (int k = 0; k < 3; ++k) {
    auto q = [&](float v) {
      const float c = std::clamp(v, tree_min[k], tree_max[k]);
      return uint32_t((c - tree_min[k]) * quant[k]);
    };
    const uint32_t lo = q(std::min(a[k], b[k])), hi = q(std::max(a[k], b[k]));
    qmin[k] = uint16_t(lo & 0xFFFE);
    qmax[k] = uint16_t(std::min<uint32_t>(hi | 1, 0xFFFF));
  }
  const uint32_t nodes = U32(base, tree);
  const uint32_t node_count = U32(base, tree + 4);
  auto overlap = [&](uint32_t n) {
    for (int k = 0; k < 3; ++k)
      if (qmin[k] > U16(base, n + 6 + k * 2) || qmax[k] < U16(base, n + k * 2)) return false;
    return true;
  };
  // Whole-node-array traversal (escape indices), ignoring subtree headers.
  std::string leaves;
  uint32_t leaf_hits = 0, visited = 0;
  for (uint32_t i = 0; i < node_count && visited < 200000; ++visited) {
    const uint32_t n = nodes + i * 16;
    const bool hit = overlap(n);
    const uint8_t count = U8(base, n + 14);
    const uint16_t index = U16(base, n + 12);
    if (count && hit) {
      ++leaf_hits;
      if (leaf_hits <= 12) leaves += fmt::format(" {}:{}+{}", i, index, count);
    }
    if (hit || count) ++i; else i += index ? index : 1;
  }
  // Brute force over all leaves, to catch traversal-structure problems.
  uint32_t brute = 0;
  for (uint32_t i = 0; i < node_count; ++i) {
    const uint32_t n = nodes + i * 16;
    if (U8(base, n + 14) && overlap(n)) ++brute;
  }
  // Subtree headers that overlap.
  const uint32_t subtrees = U32(base, tree + 0x50);
  const uint16_t subtree_count = U16(base, tree + 0x54);
  std::string sub;
  for (uint32_t i = 0; i < subtree_count && subtrees; ++i) {
    const uint32_t h = subtrees + i * 16;
    bool hit = true;
    for (int k = 0; k < 3; ++k)
      if (qmin[k] > U16(base, h + 6 + k * 2) || qmax[k] < U16(base, h + k * 2)) hit = false;
    if (hit) sub += fmt::format(" {}(root={} size={})", i, U16(base, h + 12), U16(base, h + 14));
  }
  Print(fmt::format("tree-query id={:04X} at=({:.2f},{:.2f}) z={:.1f}..{:.1f} local=({:.2f},{:.2f},{:.2f})..({:.2f},{:.2f},{:.2f}) "
                    "treeMin=({:.2f},{:.2f},{:.2f}) quant=({:.3f},{:.3f},{:.3f}) q=({},{},{})..({},{},{}) "
                    "traversalLeaves={}{} bruteLeaves={} subtreesHit={}",
                    id, wx, wy, z_top, z_bottom, a[0], a[1], a[2], b[0], b[1], b[2], tree_min[0], tree_min[1],
                    tree_min[2], quant[0], quant[1], quant[2], qmin[0], qmin[1], qmin[2], qmax[0], qmax[1], qmax[2],
                    leaf_hits, leaves, brute, sub));
}

// For every leaf: quantize its polygons' vertices with the tree's own
// quantization and check they fall inside the leaf box (Bullet rounds the
// min down and the max up, so allow a margin of a few units).
void LeafConsistency(uint8_t* base, uint16_t id, uint32_t bound) {
  const uint32_t tree = U32(base, bound + 0xE0);
  if (!tree) return;
  const Vec3 scale = ReadVec3(base, bound + 0x90);
  const Vec3 offset = ReadVec3(base, bound + 0xA0);
  const uint32_t polys = U32(base, bound + 0x8C);
  const uint32_t verts = U32(base, bound + 0xB0);
  const uint32_t vert_count = U32(base, bound + 0xC8);
  const uint32_t poly_count = U32(base, bound + 0xCC);
  const Vec3 tree_min = ReadVec3(base, tree + 0x10);
  const Vec3 quant = ReadVec3(base, tree + 0x30);
  const uint32_t nodes = U32(base, tree);
  const uint32_t node_count = U32(base, tree + 4);
  uint32_t leaves = 0, bad_leaves = 0;
  int32_t worst = 0;
  std::string examples;
  std::vector<uint8_t> covered(poly_count, 0);
  for (uint32_t i = 0; i < node_count; ++i) {
    const uint32_t n = nodes + i * 16;
    const uint8_t count = U8(base, n + 14);
    if (!count) continue;
    ++leaves;
    const uint16_t first = U16(base, n + 12);
    int32_t lo[3] = {INT32_MAX, INT32_MAX, INT32_MAX}, hi[3] = {INT32_MIN, INT32_MIN, INT32_MIN};
    for (uint32_t p = first; p < uint32_t(first) + count && p < poly_count; ++p) {
      covered[p] = 1;
      for (uint32_t k = 0; k < 3; ++k) {
        const uint16_t vi = U16(base, polys + p * 32 + 16 + k * 2) & 0x7FFF;
        if (vi >= vert_count) continue;
        for (int c = 0; c < 3; ++c) {
          const float v = float(int16_t(U16(base, verts + vi * 6 + c * 2))) * scale[c] + offset[c];
          const int32_t q = int32_t(std::floor((v - tree_min[c]) * quant[c]));
          lo[c] = std::min(lo[c], q);
          hi[c] = std::max(hi[c], q);
        }
      }
    }
    int32_t excess = 0;
    for (int c = 0; c < 3; ++c) {
      excess = std::max(excess, int32_t(U16(base, n + c * 2)) - lo[c]);
      excess = std::max(excess, hi[c] - int32_t(U16(base, n + 6 + c * 2)));
    }
    if (excess > 4) {
      ++bad_leaves;
      worst = std::max(worst, excess);
      if (bad_leaves <= 4) {
        examples += fmt::format(" [node={} polys={}+{} box=({},{},{})..({},{},{}) vertsQ=({},{},{})..({},{},{})]", i,
                                first, count, U16(base, n), U16(base, n + 2), U16(base, n + 4), U16(base, n + 6),
                                U16(base, n + 8), U16(base, n + 10), lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]);
      }
    }
  }
  uint32_t uncovered = 0;
  for (uint8_t c : covered) uncovered += c ? 0 : 1;
  Print(fmt::format("leaf-check id={:04X} leaves={} badLeaves={} worstExcess={} polysNotInAnyLeaf={}{}", id, leaves,
                    bad_leaves, worst, uncovered, examples));
}

void AddWatch(uint8_t* base, uint16_t id, uint32_t inst, const char* why) {
  const uint32_t archetype = U32(base, inst + 4);
  const uint32_t bound = archetype ? U32(base, archetype + 12) : 0;
  if (!bound) return;
  Watch w{id, inst, archetype, bound, {}};
  for (uint32_t i = 0; i < 64; ++i) w.words[i] = U32(base, bound + i * 4);
  g_watches.push_back(w);
  if (U8(base, bound + kBoundTypeOffset) == 10) {
    const Vec3 focus = FocusPoint();
    TreeCheck(base, id, bound);
    LeafConsistency(base, id, bound);
    SelfRayTest(base, id, inst, bound, focus[0], focus[1], focus[2] + 1.5f);
  }
  // Data the shape points to (+8C, +B0, +D0, +E0), and one level further for
  // pointers that stay inside the same 16 MB resource region.
  for (const uint32_t field : {0x8Cu, 0xB0u, 0xD0u, 0xE0u}) {
    const uint32_t target = U32(base, bound + field);
    if (!target || (target >> 24) != (bound >> 24)) continue;
    std::string words;
    for (uint32_t i = 0; i < 32; ++i) words += fmt::format("{}{:08X}", i ? " " : "", U32(base, target + i * 4));
    Print(fmt::format("watch-data id={:04X} field=+{:02X} at={:08X} words=[{}]", id, field, target, words));
    if (field != 0xE0u) continue;
    for (uint32_t i = 0; i < 16; ++i) {
      const uint32_t inner = U32(base, target + i * 4);
      if (!inner || (inner >> 24) != (bound >> 24) || (inner & 3)) continue;
      std::string inner_words;
      for (uint32_t k = 0; k < 32; ++k) inner_words += fmt::format("{}{:08X}", k ? " " : "", U32(base, inner + k * 4));
      Print(fmt::format("watch-data id={:04X} field=+E0/+{:02X} at={:08X} words=[{}]", id, i * 4, inner, inner_words));
    }
  }
  Print(fmt::format("watch id={:04X} why={} inst={:08X} archetype={:08X} bound={:08X} header=[{}]",
                    id, why, inst, archetype, bound, HeaderText(base, bound)));
}

// Every static-collision slot whose index AABB overlaps the focus box, loaded
// or not: flags byte, asset, body and box. Printed when anything changes.
std::string g_last_store_text;
void DumpStore(uint8_t* base) {
  const uint32_t store = U32(base, kBoundsStoreGlobal);
  if (!store) return;
  const uint32_t entries = U32(base, store + kStoreEntriesOffset);
  const uint32_t flags = U32(base, store + kStoreFlagsOffset);
  const uint32_t stride = U32(base, store + kStoreStrideOffset);
  if (!entries || !flags || !stride) return;
  std::string text;
  for (uint32_t i = 0; i < kBoundsStoreCapacity; ++i) {
    const uint32_t entry = entries + stride * i;
    const Vec3 mn = ReadVec3(base, entry + kBoundsMinimumOffset);
    const Vec3 mx = ReadVec3(base, entry + kBoundsMaximumOffset);
    if (!InFocus(mn, mx)) continue;
    text += fmt::format(" [{} f={:02X} asset={:08X} body={:08X} w0={:08X} w1={:08X} w2={:08X} {}]", i,
                        U8(base, flags + i), U32(base, entry), U32(base, entry + kBoundsBodyOffset),
                        U32(base, entry + 4), U32(base, entry + 8), U32(base, entry + 12), Box(mn, mx));
  }
  if (text != g_last_store_text) {
    g_last_store_text = text;
    Print(fmt::format("store stride={} slots:{}", stride, text));
  }
}

void CheckWatches(uint8_t* base) {
  DumpStore(base);
  for (Watch& w : g_watches) {
    const uint32_t archetype = U32(base, w.inst + 4);
    const uint32_t bound = archetype ? U32(base, archetype + 12) : 0;
    std::string changes;
    if (archetype != w.archetype) changes += fmt::format(" archetype {:08X}->{:08X}", w.archetype, archetype);
    if (bound != w.bound) changes += fmt::format(" bound {:08X}->{:08X}", w.bound, bound);
    for (uint32_t i = 0; i < 64; ++i) {
      const uint32_t now = U32(base, w.bound + i * 4);
      if (now != w.words[i]) {
        changes += fmt::format(" +{:02X}:{:08X}->{:08X}", i * 4, w.words[i], now);
        w.words[i] = now;
      }
    }
    w.archetype = archetype;
    w.bound = bound ? bound : w.bound;
    if (!changes.empty()) Print(fmt::format("watch-changed id={:04X}{}", w.id, changes));
  }
}

void StoreAabb(uint16_t id, const Vec3& minimum, const Vec3& maximum) {
  Body& b = g_bodies[id];
  b.minimum = minimum;
  b.maximum = maximum;
  b.has_aabb = true;
  ++b.updates;
  if (b.xbn == kNoXbn && !b.announced && b.active && InFocus(minimum, maximum)) {
    b.announced = true;
    if (g_base && b.category == 2 &&
        (maximum[0] - minimum[0] > 10.0f || maximum[1] - minimum[1] > 10.0f) && g_watches.size() < 8)
      AddWatch(g_base, id, b.body, "large-interior-body");
    else if (g_base && b.category == 2 && maximum[0] - minimum[0] > 1.5f && g_watches.size() < 10)
      AddWatch(g_base, id, b.body, "furniture");
    Print(fmt::format("body-enter id={:04X} body={:08X} category={} options={:08X} aabb={} {}",
                      id, b.body, b.category, b.options, Box(minimum, maximum),
                      g_base ? ShapeText(g_base, b.body) : std::string()));
  }
}

std::string BodyText(uint16_t id) {
  const Body& b = g_bodies[id];
  return fmt::format("{:04X}(cat{} xbn{} {})", id, b.category,
                     b.xbn == kNoXbn ? -1 : int(b.xbn), Box(b.minimum, b.maximum));
}

}  // namespace

// --- XBN static sector publication -----------------------------------------

extern "C" void sub_825FCD68(PPCContext& ctx, uint8_t* base) {
  if (!Enabled()) return __imp__sub_825FCD68(ctx, base);
  const uint32_t index = ctx.r3.u32;
  const uint32_t asset = ctx.r4.u32;
  __imp__sub_825FCD68(ctx, base);
  const StoreEntry after = ReadStore(base, index);
  const bool focus = InFocus(after.minimum, after.maximum);
  if (true) {
    Print(fmt::format("xbn-publish index={} asset={:08X} stored={:08X} body={:08X} flags={:02X} "
                      "result={:08X} aabb={} focus={}",
                      index, asset, after.asset, after.body, after.flags, ctx.r3.u32,
                      Box(after.minimum, after.maximum), focus));
  }
}

extern "C" void sub_825FC448(PPCContext& ctx, uint8_t* base) {
  if (!Enabled()) return __imp__sub_825FC448(ctx, base);
  const uint32_t index = ctx.r3.u32;
  const StoreEntry before = ReadStore(base, index);
  const uint32_t previous = g_current_xbn;
  g_current_xbn = index;
  __imp__sub_825FC448(ctx, base);
  g_current_xbn = previous;
  if (true) {
    Print(fmt::format("xbn-unpublish index={} asset={:08X} body={:08X} aabb={} result={:08X}",
                      index, before.asset, before.body, Box(before.minimum, before.maximum),
                      ctx.r3.u32));
  }
}

extern "C" void sub_825FC4F0(PPCContext& ctx, uint8_t* base) {
  if (!Enabled()) return __imp__sub_825FC4F0(ctx, base);
  const uint32_t bound = ctx.r3.u32;
  const uint32_t index = ctx.r4.u32;
  const uint8_t type = bound ? U8(base, bound + kBoundTypeOffset) : 0;
  const uint32_t previous = g_current_xbn;
  g_current_xbn = index;
  __imp__sub_825FC4F0(ctx, base);
  g_current_xbn = previous;
  const StoreEntry entry = ReadStore(base, index);
  if (InFocus(entry.minimum, entry.maximum) || !ctx.r3.u32) {
    Print(fmt::format("xbn-body-create index={} bound={:08X} type={} body={:08X}", index, bound,
                      type, ctx.r3.u32));
  }
}

// --- Physics level membership -----------------------------------------------

extern "C" void sub_82951980(PPCContext& ctx, uint8_t* base) {
  if (!Enabled()) return __imp__sub_82951980(ctx, base);
  const uint32_t body = ctx.r4.u32;
  const uint32_t category = ctx.r5.u32;
  const uint32_t options = ctx.r6.u32;
  __imp__sub_82951980(ctx, base);
  const uint16_t id = ctx.r3.u16;
  if (id == kInvalidId) return;
  Body& b = g_bodies[id];
  b = Body{};
  b.body = body;
  b.xbn = g_current_xbn;
  b.category = category;
  b.options = options;
  b.active = true;
}

extern "C" void sub_82956510(PPCContext& ctx, uint8_t* base) {
  if (!Enabled()) return __imp__sub_82956510(ctx, base);
  const uint16_t id = ctx.r4.u16;
  const Body b = g_bodies[id & kInvalidId];
  __imp__sub_82956510(ctx, base);
  if (id == kInvalidId) return;
  if (StaticInFocus(b) || b.announced) {
    Print(fmt::format("remove id={:04X} body={:08X} category={} xbn={} aabb={}", id, b.body,
                      b.category, b.xbn == kNoXbn ? -1 : int(b.xbn), Box(b.minimum, b.maximum)));
  }
  g_bodies[id].active = false;
}

// --- AxisSweep3 (live world broadphase) ---------------------------------------

// Batch insertion: float AABBs in, quantized endpoints after the call.
namespace {
template <void (*Original)(PPCContext&, uint8_t*)>
void TraceBatch(PPCContext& ctx, uint8_t* base, const char* source) {
  g_base = base;
  const uint32_t broadphase = ctx.r3.u32;
  const uint32_t minimums = ctx.r4.u32;
  const uint32_t maximums = ctx.r5.u32;
  const uint32_t ids = ctx.r6.u32;
  const uint16_t count = ctx.r7.u16;
  std::vector<uint16_t> focus_ids;
  for (uint32_t i = 0; i < count; ++i) {
    const uint16_t id = U32(base, ids + i * kIdStride) & kInvalidId;
    StoreAabb(id, ReadVec3(base, minimums + i * kAabbStride),
              ReadVec3(base, maximums + i * kAabbStride));
    if (StaticInFocus(g_bodies[id])) focus_ids.push_back(id);
  }
  Original(ctx, base);
  if (focus_ids.empty()) return;
  const Vec3 world_min = ReadVec3(base, broadphase + kAxisSweep3WorldMinimumOffset);
  const Vec3 quantization = ReadVec3(base, broadphase + kAxisSweep3QuantizationOffset);
  Print(fmt::format("static-insert-batch source={} object={:08X} count={} focus={} worldMin=({:.1f},{:.1f},"
                    "{:.1f}) quant=({:.4f},{:.4f},{:.4f})",
                    source, broadphase, count, focus_ids.size(), world_min[0], world_min[1],
                    world_min[2], quantization[0], quantization[1], quantization[2]));
  bool watched_static = false;
  for (const uint16_t id : focus_ids) {
    const Body& b = g_bodies[id];
    LeafConsistency(base, id, U32(base, U32(base, b.body + 4) + 12));
    const uint32_t bound = U32(base, U32(base, b.body + 4) + 12);
    const Vec3 focus = FocusPoint();
    SelfRayTest(base, id, b.body, bound, focus[0], focus[1], focus[2] + 1.5f);
    TreeQuery(base, id, b.body, bound, focus[0], focus[1], focus[2] + 1.5f, focus[2] - 20.0f);
    if (!watched_static && id == focus_ids.back()) {
      watched_static = true;
      AddWatch(base, id, b.body, "map-sector");
    }
    Print(fmt::format("static-insert id={:04X} body={:08X} xbn={} category={} options={:08X} "
                      "aabb={} {} {}",
                      id, b.body, b.xbn, b.category, b.options, Box(b.minimum, b.maximum),
                      QuantizedText(ReadQuantized(base, broadphase, id)), ShapeText(base, b.body)));
  }
}

}  // namespace

extern "C" void sub_829CA148(PPCContext& ctx, uint8_t* base) {
  if (!Enabled()) return __imp__sub_829CA148(ctx, base);
  TraceBatch<__imp__sub_829CA148>(ctx, base, "829CA148");
}

extern "C" void sub_829C9EB0(PPCContext& ctx, uint8_t* base) {
  if (!Enabled()) return __imp__sub_829C9EB0(ctx, base);
  TraceBatch<__imp__sub_829C9EB0>(ctx, base, "829C9EB0");
}

// Single AABB update (moving bodies). For dynamic bodies inside the focus box,
// list every static body whose float AABB overlaps it, with both sides'
// quantized endpoints, about four times a second.
extern "C" void sub_829C96E0(PPCContext& ctx, uint8_t* base) {
  if (!Enabled()) return __imp__sub_829C96E0(ctx, base);
  const uint32_t broadphase = ctx.r3.u32;
  const uint16_t id = ctx.r4.u16;
  g_base = base;
  const Vec3 minimum = ReadVec3(base, ctx.r5.u32);
  const Vec3 maximum = ReadVec3(base, ctx.r6.u32);
  StoreAabb(id, minimum, maximum);
  __imp__sub_829C96E0(ctx, base);
  const Body& d = g_bodies[id];
  if (d.xbn != kNoXbn || !InFocus(minimum, maximum) || d.updates % 15 != 1) return;
  CheckWatches(base);
  std::string overlaps;
  uint32_t count = 0;
  for (uint32_t candidate = 0; candidate < g_bodies.size(); ++candidate) {
    const Body& s = g_bodies[candidate];
    if (candidate == id || !s.active || !s.has_aabb ||
        !Overlaps(minimum, maximum, s.minimum, s.maximum))
      continue;
    ++count;
    if (s.xbn == kNoXbn && count <= 16) overlaps += " " + BodyText(uint16_t(candidate));
  }
  Print(fmt::format("dynamic id={:04X} body={:08X} category={} active={} aabb={} {} "
                    "overlaps={} nonSector:{}",
                    id, d.body, d.category, d.active, Box(minimum, maximum),
                    QuantizedText(ReadQuantized(base, broadphase, id)), count, overlaps));
}

// Overlap pair output: pairs that involve a static body in the focus box.
extern "C" void sub_829D9128(PPCContext& ctx, uint8_t* base) {
  if (!Enabled()) return __imp__sub_829D9128(ctx, base);
  const uint32_t broadphase = ctx.r3.u32;
  if (++g_pair_batches % 15 == 1 && broadphase) {
    const uint32_t pairs = U32(base, broadphase + 16);
    const uint16_t pair_count = U16(base, broadphase + 20);
    std::string listed;
    uint32_t focus_pairs = 0;
    for (uint32_t i = 0; i < pair_count && pairs; ++i) {
      const uint32_t pair = pairs + i * 8;
      const uint16_t first = U16(base, pair);
      const uint16_t second = U16(base, pair + 2);
      const bool first_focus = StaticInFocus(g_bodies[first]);
      const bool second_focus = StaticInFocus(g_bodies[second]);
      if (!first_focus && !second_focus) continue;
      ++focus_pairs;
      if (focus_pairs <= 12) {
        const uint16_t other = first_focus ? second : first;
        listed += fmt::format(" {:04X}-{:04X}(cat{} xbn{})", first, second,
                              g_bodies[other].category,
                              g_bodies[other].xbn == kNoXbn ? -1 : int(g_bodies[other].xbn));
      }
    }
    Print(fmt::format("pairs object={:08X} total={} withFocusStatic={}{}", broadphase, pair_count,
                      focus_pairs, listed));
  }
  __imp__sub_829D9128(ctx, base);
}

// Pair list handed to the physics level (sub_829C5530: r4 pairs, r5 count).
// Lists pairs where either body is currently inside the focus box.
extern "C" void sub_829C5530(PPCContext& ctx, uint8_t* base) {
  if (!Enabled()) return __imp__sub_829C5530(ctx, base);
  const uint32_t pairs = ctx.r4.u32;
  const uint32_t count = std::min<uint32_t>(ctx.r5.u32, 1u << 16);
  if (++g_level_pair_batches % 15 == 1 && pairs) {
    std::string listed;
    uint32_t focus_pairs = 0;
    for (uint32_t i = 0; i < count; ++i) {
      const uint16_t first = U16(base, pairs + i * 8);
      const uint16_t second = U16(base, pairs + i * 8 + 2);
      const Body& a = g_bodies[first];
      const Body& b = g_bodies[second];
      const bool a_focus = a.has_aabb && a.xbn == kNoXbn && InFocus(a.minimum, a.maximum);
      const bool b_focus = b.has_aabb && b.xbn == kNoXbn && InFocus(b.minimum, b.maximum);
      if (!a_focus && !b_focus) continue;
      ++focus_pairs;
      if (focus_pairs <= 16) listed += fmt::format(" {}-{}", BodyText(first), BodyText(second));
    }
    Print(fmt::format("level-pairs total={} inFocus={}{}", count, focus_pairs, listed));
  }
  __imp__sub_829C5530(ctx, base);
}
