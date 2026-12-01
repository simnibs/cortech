#pragma once
// Detection of non-manifold ("pinched") vertices in a polygon/triangle soup,
// together with the connected components ("umbrellas") of faces around them.
//
// A vertex v is pinched if the faces incident to v do not form a single fan,
// i.e. if the graph "two faces around v are adjacent iff they share an edge
// (v, w)" has more than one connected component. Each component is a disk
// (closed umbrella) or a half-disk (open fan, v on the boundary).
//
// Works directly on the soup (no halfedge structure required), so it also
// handles inputs that CGAL::Polygon_mesh_processing::polygon_soup_to_polygon_mesh
// would refuse. Faces may be any polygons (triangles are just the common case).

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <utility>
#include <vector>

struct Umbrella
{
  std::vector<std::size_t> faces; // indices into the face range, belonging to this component
  bool closed = true;             // true: full disk around v; false: open fan (v on a boundary)
};

struct PinchedVertex
{
  std::size_t vertex;                 // index into the point range
  std::vector<Umbrella> umbrellas;    // always >= 2 entries
  bool has_non_manifold_edge = false; // some edge (v,w) is shared by > 2 faces
};

namespace pinched_detail {

struct Union_find
{
  std::vector<std::size_t> parent;
  explicit Union_find(std::size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }
  std::size_t find(std::size_t x)
  {
    while(parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
    return x;
  }
  void unite(std::size_t a, std::size_t b) { parent[find(a)] = find(b); }
};

struct Corner
{
  std::size_t face, prev, next; // face index and the two neighbours of v in that face
};

} // namespace pinched_detail

// PolygonRange: e.g. std::vector<std::array<std::size_t,3>> or
//               std::vector<std::vector<std::size_t>> (CGAL soup convention).
// num_vertices: points.size()
//
// If `report_all` is true, every vertex with incident faces is reported
// (useful if you want the umbrella of every vertex); otherwise only pinched ones.
std::vector<PinchedVertex>
find_pinched_vertices(
  const std::vector<std::vector<std::size_t>>& faces, std::size_t num_vertices,
  bool report_all = false)
{
  using namespace pinched_detail;

  // 1) vertex -> incident corners
  std::vector<std::vector<Corner>> corners(num_vertices);
  std::size_t f = 0;
  for(const auto& face : faces)
  {
    const std::size_t n = face.size();
    for(std::size_t i = 0; i < n; ++i)
    {
      const std::size_t v    = face[i];
      const std::size_t prev = face[(i + n - 1) % n];
      const std::size_t next = face[(i + 1) % n];
      corners[v].push_back({f, prev, next});
    }
    ++f;
  }

  std::vector<PinchedVertex> result;
  std::vector<std::pair<std::size_t, std::size_t>> spokes; // (other vertex w, local corner id)

  for(std::size_t v = 0; v < num_vertices; ++v)
  {
    const auto& cs = corners[v];
    if(cs.empty())
      continue;

    // 2) every corner contributes two "spokes" (v,prev) and (v,next)
    spokes.clear();
    for(std::size_t c = 0; c < cs.size(); ++c)
    {
      spokes.emplace_back(cs[c].prev, c);
      spokes.emplace_back(cs[c].next, c);
    }
    std::sort(spokes.begin(), spokes.end());

    // 3) corners sharing a spoke (= sharing edge (v,w)) are in the same umbrella
    Union_find uf(cs.size());
    for(std::size_t i = 0; i < spokes.size();)
    {
      std::size_t j = i + 1;
      while(j < spokes.size() && spokes[j].first == spokes[i].first) { uf.unite(spokes[i].second, spokes[j].second); ++j; }
      i = j;
    }

    // 4) gather components
    std::vector<std::size_t> comp_of_root(cs.size(), std::size_t(-1));
    std::vector<Umbrella> umbrellas;
    for(std::size_t c = 0; c < cs.size(); ++c)
    {
      const std::size_t r = uf.find(c);
      if(comp_of_root[r] == std::size_t(-1)) { comp_of_root[r] = umbrellas.size(); umbrellas.emplace_back(); }
      umbrellas[comp_of_root[r]].faces.push_back(cs[c].face);
    }

    if(umbrellas.size() < 2 && !report_all)
      continue;

    // 5) open/closed classification: an edge (v,w) used once is a border edge,
    //    used more than twice is a non-manifold edge
    bool nm_edge = false;
    for(std::size_t i = 0; i < spokes.size();)
    {
      std::size_t j = i + 1;
      while(j < spokes.size() && spokes[j].first == spokes[i].first) ++j;
      const std::size_t count = j - i;
      if(count != 2)
        umbrellas[comp_of_root[uf.find(spokes[i].second)]].closed = false;
      if(count > 2)
        nm_edge = true;
      i = j;
    }

    result.push_back({v, std::move(umbrellas), nm_edge});
  }
  return result;
}