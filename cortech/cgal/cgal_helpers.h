#include <vector>
#include <tuple>

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Surface_mesh.h>

using std::vector;

using K = CGAL::Exact_predicates_inexact_constructions_kernel;
using Surface_mesh = CGAL::Surface_mesh<K::Point_3>;

using v_int = vector<int>;
using v_double = vector<double>;

using vv_int = vector<v_int>;
using vv_double = vector<v_double>;

#pragma once

namespace cortech
{
    template <typename T>
    using vecvec = vector<vector<T>>;

    struct SurfaceMesh
    {
        vv_double vertices;
        vv_int faces;
    };

    struct SurfaceMeshWithFaceid
    {
        vv_double vertices;
        vv_int faces;
        v_int face_id;
    };

    struct SurfaceMeshWithPMaps
    {
        vv_double vertices;
        vv_int faces;
        v_int vertices_pmap;
        v_int faces_pmap;
    };
    struct SurfaceMeshWithFaceidAndPMaps
    {
        vv_double vertices;
        vv_int faces;
        v_int face_id;
        v_int vertices_pmap;
        v_int faces_pmap;
    };
    struct VolumeMesh
    {
        vv_double vertices;
        vv_int faces;
        vv_int cells;
    };

    struct VolumeMeshWithPMaps
    {
        vv_double vertices;
        vv_int faces;
        vv_int cells;
        v_int faces_pmap;
        v_int cells_pmap;
    };
    struct VolumeMeshWithPMapsAndID
    {
        vv_double vertices;
        vv_int faces;
        vv_int cells;
        v_int faces_pmap;
        v_int cells_pmap;
        v_int original_vertex_id;
        // v_int original_face_id;
        // v_int original_cell_id;
    };

    Surface_mesh force_from_polygon_soup(
        const vv_double &vertices,
        const vv_int &faces);
    std::pair<Surface_mesh, vector<Surface_mesh::Vertex_index>> from_polygon_soup_with_vertex_map(
        const vv_double &vertices,
        const vv_int &faces,
        bool check_polygon_soup = true);
    std::tuple<Surface_mesh, vector<Surface_mesh::Vertex_index>, vector<Surface_mesh::Face_index>> from_polygon_soup_with_vertex_and_face_map(
        const vv_double &vertices,
        const vv_int &faces,
        bool check_polygon_soup = true);
    Surface_mesh from_polygon_soup(
        const vv_double &vertices, const vv_int &faces, bool check_polygon_soup = true
    );
    Surface_mesh from_polygon_soup(
        const vector<K::Point_3> &points, const vv_int &faces, bool check_polygon_soup = true
    );

    vector<K::Point_3> vertices_to_point3(const vv_double &vertices);
    vv_double point3_to_vertices(const vector<K::Point_3> &points);
    vv_double extract_vertices(const Surface_mesh &mesh);

    vv_int extract_faces(const Surface_mesh &mesh);
    SurfaceMesh extract_vertices_and_faces(const Surface_mesh &mesh);
}

// namespace CGAL_tr
// {
//     std::pair<vv_double, std::unordered_map<Tr::Vertex_handle, int>> get_vertices<Tr>(Tr &tr);
//     vv_int get_cells(Tr &tr, std::unordered_map<Tr::Vertex_handle, int> vertex_to_index);
// }