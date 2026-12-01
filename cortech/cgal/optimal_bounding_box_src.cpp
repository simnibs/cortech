#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/optimal_bounding_box.h>
#include <CGAL/Polygon_mesh_processing/triangulate_faces.h>

#include <cgal_helpers.h>

using K = CGAL::Exact_predicates_inexact_constructions_kernel;
using Surface_mesh = CGAL::Surface_mesh<K::Point_3>;

namespace PMP = CGAL::Polygon_mesh_processing;

cortech::SurfaceMesh obb_oriented_bounding_box(vector<vector<double>> vertices)
{
    std::vector<K::Point_3> points = cortech::vertices_to_point3(vertices);
    // Compute the extreme points of the mesh, and then a tightly fitted oriented bounding box
    std::array<K::Point_3, 8> obb_points;
    CGAL::oriented_bounding_box(
        points, obb_points, CGAL::parameters::use_convex_hull(true)
    );
    // Make a mesh out of the oriented bounding box
    Surface_mesh obb_sm;
    CGAL::make_hexahedron(
        obb_points[0], obb_points[1], obb_points[2], obb_points[3],
        obb_points[4], obb_points[5], obb_points[6], obb_points[7],
        obb_sm
    );
    PMP::triangulate_faces(obb_sm);
    return cortech::extract_vertices_and_faces(obb_sm);
}