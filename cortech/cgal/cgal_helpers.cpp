#include <iostream>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <vector>

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Polygon_mesh_processing/polygon_soup_to_polygon_mesh.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/boost/graph/Euler_operations.h>

#include <cgal_helpers.h>

using K = CGAL::Exact_predicates_inexact_constructions_kernel;
using Point_3 = K::Point_3;
using Surface_mesh = CGAL::Surface_mesh<Point_3>;
using Face_index = Surface_mesh::Face_index;
using Halfedge_index = Surface_mesh::Halfedge_index;
using Vertex_index = Surface_mesh::Vertex_index;

using std::vector;

using v_int = vector<int>;
using v_double = vector<double>;

using vv_int = vector<v_int>;
using vv_double = vector<v_double>;

namespace cortech {

void check_triangle_soup_for_add_faces(const vv_int& faces, int n_vertices)
{
    auto key = [](int a, int b) { return (uint64_t(uint32_t(a)) << 32) | uint32_t(b); };
    std::unordered_set<uint64_t> directed;
    directed.reserve(faces.size() * 3);
    for (const auto& f : faces)
    {
        for (int k = 0; k < 3; ++k)
            if (f[k] < 0 || f[k] >= n_vertices){
                throw std::runtime_error(
                    // std::format("Bad face index {} (number of vertices is {})!", f[k], n_vertices)
                    "Bad face index " + std::to_string(f[k]) + " (number of vertices is " + std::to_string(n_vertices) + ")"
                );
            }

        if (f[0] == f[1] || f[1] == f[2] || f[0] == f[2]){
            throw std::runtime_error(
                // std::format("Degenerate face [{}, {}, {}]!", f[0], f[1], f[2])
                "Degenerate face [" + std::to_string(f[0]) + ", " + std::to_string(f[1]) + ", " + std::to_string(f[2]) + "]"
            );
        }
        for (int k = 0; k < 3; ++k){
            if (!directed.insert(key(f[k], f[(k + 1) % 3])).second)
            throw std::runtime_error("Duplicate halfedge [" + std::to_string(f[k]) + " -> " + std::to_string(f[(k+1) % 3]) + "]");
        }
    }
}

// Build Surface_mesh manually and force adding faces which will create a
// non-manifold topology!
Surface_mesh force_from_polygon_soup(const vv_double &vertices, const vv_int &faces)
{
    Surface_mesh mesh;
    int n_vertices = vertices.size();
    int n_faces = faces.size();

    check_triangle_soup_for_add_faces(faces, n_vertices);

    vector<Vertex_index> v2v(n_vertices); // index to Vertex_index
    for (int i = 0; i < n_vertices; ++i)
    {
        auto &v = vertices[i];
        v2v[i] = mesh.add_vertex(Point_3(v[0], v[1], v[2]));
    }
    v_int f(3);
    vector<std::array<Vertex_index,3>> faces_as_vertex_handles;
    faces_as_vertex_handles.reserve(n_faces);
    for (int i = 0; i < n_faces; ++i)
    {
        auto &f = faces[i];
        faces_as_vertex_handles.push_back({v2v[f[0]], v2v[f[1]], v2v[f[2]]});
    }
    /*
    mesh.add_face calls CGAL::Euler::add_face internally. If adding a face
    breaks manifoldness (e.g., creates a pinched vertex), it will simply not
    add the face (returns null_face pointer).
    CGAL::Euler::add_faces on the other hand, will add all faces regardless.
    It doesn't seem to be an official function though.
    */
    CGAL::Euler::add_faces(faces_as_vertex_handles, mesh);

    return mesh;
}

// Build Surface_mesh manually and return the index to Vertex_index mapping
std::pair<Surface_mesh, vector<Vertex_index>> from_polygon_soup_with_vertex_map(
    const vv_double &vertices, const vv_int &faces, bool check_polygon_soup
)
{
    Surface_mesh mesh;
    if (check_polygon_soup){
        bool is_valid_mesh = CGAL::Polygon_mesh_processing::is_polygon_soup_a_polygon_mesh(faces);
        if (!is_valid_mesh)
            throw std::runtime_error("Triangulation does not define a valid polygon mesh.");
    }
    int n_vertices = vertices.size();
    int n_faces = faces.size();

    vector<Vertex_index> v2v(n_vertices); // index to Vertex_index
    for (int i = 0; i < n_vertices; ++i)
    {
        auto &v = vertices[i];
        v2v[i] = mesh.add_vertex(Point_3(v[0], v[1], v[2]));
    }
    v_int f(3);
    for (int i = 0; i < n_faces; ++i)
    {
        auto &f = faces[i];
        mesh.add_face(v2v[f[0]], v2v[f[1]], v2v[f[2]]);
    }
    if (mesh.number_of_faces() < faces.size())
        throw std::runtime_error("Some faces could not be added to the mesh!");
    return std::make_pair(mesh, v2v);
}

std::tuple<Surface_mesh, vector<Vertex_index>, vector<Face_index>> from_polygon_soup_with_vertex_and_face_map(
    const vv_double &vertices, const vv_int &faces, bool check_polygon_soup
)
{
    Surface_mesh mesh;
    if (check_polygon_soup){
        bool is_valid_mesh = CGAL::Polygon_mesh_processing::is_polygon_soup_a_polygon_mesh(faces);
        if (!is_valid_mesh)
            throw std::runtime_error("Triangulation does not define a valid polygon mesh.");
    }
    vector<Vertex_index> v2v; // index to Vertex_index
    v2v.reserve(vertices.size());
    for (auto v : vertices)
        v2v.push_back(mesh.add_vertex(Point_3(v[0], v[1], v[2])));

    vector<Face_index> f2f;
    f2f.reserve(faces.size());
    for (auto f : faces)
    {
        // f2f.push_back(mesh.add_face(v2v[f[0]], v2v[f[1]], v2v[f[2]]));
        auto fi = mesh.add_face(v2v[f[0]], v2v[f[1]], v2v[f[2]]);
        if (fi == Surface_mesh::null_face())
            throw std::runtime_error("Failed to add face");
        f2f.push_back(fi);
    }
    if (mesh.number_of_faces() < faces.size())
        throw std::runtime_error("Some faces could not be added to the mesh!");
    return std::make_tuple(mesh, v2v, f2f);
}

Surface_mesh from_polygon_soup(
    const vv_double &vertices, const vv_int &faces, bool check_polygon_soup
)
{
    Surface_mesh mesh;
    if (check_polygon_soup){
        bool is_valid_mesh = CGAL::Polygon_mesh_processing::is_polygon_soup_a_polygon_mesh(faces);
        if (!is_valid_mesh)
            throw std::runtime_error("Triangulation does not define a valid polygon mesh.");
    }
    auto points = vertices_to_point3(vertices);
    CGAL::Polygon_mesh_processing::polygon_soup_to_polygon_mesh(points, faces, mesh);
    if (mesh.number_of_faces() < faces.size())
        throw std::runtime_error("Some faces could not be added to the mesh!");
    return mesh;
}

Surface_mesh from_polygon_soup(
    const vector<Point_3> &points,
    const vv_int &faces,
    bool check_polygon_soup)
{
    Surface_mesh mesh;
    if (check_polygon_soup){
        bool is_valid_mesh = CGAL::Polygon_mesh_processing::is_polygon_soup_a_polygon_mesh(faces);
        if (!is_valid_mesh)
            throw std::runtime_error("Triangulation does not define a valid polygon mesh.");
    }
    CGAL::Polygon_mesh_processing::polygon_soup_to_polygon_mesh(points, faces, mesh);
    return mesh;
}

vector<Point_3> vertices_to_point3(const vv_double &vertices)
{
    vector<Point_3> points;
    points.reserve(vertices.size());
    for (auto v : vertices)
        points.push_back(Point_3(v[0], v[1], v[2]));
    return points;
}

vv_double point3_to_vertices(const vector<Point_3> &points)
{
    vv_double vertices(points.size(), v_double(3));
    int i = 0;
    for (Point_3 p : points)
    {
        auto &v = vertices[i++];
        v[0] = (double)p.x();
        v[1] = (double)p.y();
        v[2] = (double)p.z();
    }
    return vertices;
}

vv_double extract_vertices(const Surface_mesh &mesh)
{
    // Extract vertices from a Surface_mesh into a vector of vectors.
    int n_vertices = mesh.number_of_vertices();
    vv_double vertices(n_vertices, v_double(3));

    for (Vertex_index vi : mesh.vertices())
    {
        Point_3 p = mesh.point(vi);
        auto &v = vertices[vi];
        v[0] = (double)p.x();
        v[1] = (double)p.y();
        v[2] = (double)p.z();
    }
    return vertices;
};

vv_int extract_faces(const Surface_mesh &mesh)
{
    // Extract faces from a Surface_mesh into a vector of vectors.
    int n_faces = mesh.number_of_faces();
    vv_int faces(n_faces, v_int(3));

    // for each face index, iterate over its halfedges and return all `target` vertices
    int i = 0;
    int j;
    for (Face_index fi : mesh.faces())
    {
        Halfedge_index h = mesh.halfedge(fi);
        auto &f = faces[i++];
        j = 0;
        for (Halfedge_index hi : mesh.halfedges_around_face(h))
            f[j++] = (int)mesh.target(hi); // Vertex_index to int
    }
    return faces;
}

SurfaceMesh extract_vertices_and_faces(const Surface_mesh &mesh)
{
    return {extract_vertices(mesh), extract_faces(mesh)};
}

} // end cortech

// namespace CGAL_tr
// {
//     // Get vertices
//     template <typename TR>
//     std::pair<vv_double, std::unordered_map<Tr::Vertex_handle, int>> get_vertices(Tr &tr)
//     {
//         int i;

//         std::unordered_map<Tr::Vertex_handle, int> vertex_to_index;
//         vv_double vertices(tr.number_of_vertices(), v_double(3));
//         i = 0;
//         for (auto v : tr.finite_vertex_handles())
//         {
//             vertex_to_index[v] = i;
//             auto p = tr.point(v);
//             vertices[i][0] = (float)p.x();
//             vertices[i][1] = (float)p.y();
//             vertices[i][2] = (float)p.z();
//             ++i;
//         }
//         return std::make_pair(vertices, vertex_to_index);
//     }

//     template <typename TR>
//     vv_int get_cells(
//         Tr &tr,
//         std::unordered_map<Tr::Vertex_handle, int> vertex_to_index)
//     {
//         // Get cells (tetrahedra)
//         int i, j;

//         // tr.number_of_cells()                 domain cells, infinite cells, facets
//         // tr.number_of_finite_cells()          domain cells, infinite cells
//         int n_cells = tr.number_of_cells();
//         vv_int cells(n_cells, v_int(4));
//         i = 0;
//         for (auto c : tr.finite_cell_handles()) // iterator over cell *handles*
//         {
//             j = 0;
//             for (auto v : tr.vertices(c))
//                 cells[i][j++] = vertex_to_index[v];
//             ++i;
//         }
//         return cells;
//     }
// }