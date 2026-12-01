#include <cmath>

#include <CGAL/Simple_cartesian.h>
#include <CGAL/AABB_tree.h>
#include <CGAL/AABB_traits_3.h>
#include <CGAL/AABB_triangle_primitive_3.h>
#include <CGAL/AABB_face_graph_triangle_primitive.h>
#include <CGAL/boost/graph/helpers.h>

#include <CGAL/Polygon_mesh_processing/compute_normal.h>
#include <CGAL/Polygon_mesh_processing/shape_predicates.h>

#include <cgal_helpers.h>

using std::vector;

using KS = CGAL::Simple_cartesian<double>;

using Point = KS::Point_3;
using Ray = KS::Ray_3;
using Triangle = KS::Triangle_3;
using Tetrahedron = KS::Tetrahedron_3;
using Iterator = vector<Triangle>::iterator;
using Primitive = CGAL::AABB_triangle_primitive_3<KS, Iterator>;
using Tree = CGAL::AABB_tree<CGAL::AABB_traits_3<KS, Primitive>>;
// using Point_and_primitive_id = Tree::Point_and_primitive_id;

using v_int = vector<int>;
using v_double = vector<double>;

using vv_int = vector<v_int>;
using vv_double = vector<v_double>;

namespace PMP = CGAL::Polygon_mesh_processing;

vector<KS::Point_3> build_points(const vv_double& vertices)
{
    int n_vertices = vertices.size();
    vector<KS::Point_3> vp;
    vp.reserve(n_vertices);
    for (auto v : vertices)
        vp.push_back(Point(v[0], v[1], v[2]));
    return vp;
}

// vector<KS::Ray_3> build_rays(
//     const vv_double& vertices, const vv_double& vectors
// ){
//     auto points = build_points(vertices);
//     vector<KS::Ray_3> rays;
//     rays.reserve(points.size());
//     for (std::size_t i=0; i<points.size(); i++){
//         auto &v = vertices[i];
//         auto &vec = vectors[i];
//         rays.push_back(
//             KS::Ray_3(Point(v[0],v[1],v[2]), KS::Vector_3(vec[0],vec[1],vec[2]))
//         );
//     }
//     return rays;
// }

vector<KS::Triangle_3> build_triangles(
    const vector<Point>& points, const vv_int& faces
) {
    vector<KS::Triangle_3> triangles;
    triangles.reserve(faces.size());
    for (auto f : faces)
        triangles.push_back(KS::Triangle_3(points[f[0]], points[f[1]], points[f[2]]));
    return triangles;
}

v_double aabb_distance(
    vv_double vertices,
    vv_int faces,
    vv_double query_points,
    vv_double query_hints = {},
    bool accelerate_distance_queries = true)
{
    std::size_t n_qp = query_points.size();

    // check hints
    bool use_hints;
    if (query_hints.size() == n_qp)
    {
        accelerate_distance_queries = false; // force this
        use_hints = true;
    }
    else if (query_hints.size() == 1 && query_hints[0].empty())
        use_hints = false; // input like this: [[]]
    else
        throw std::invalid_argument("`query_hints` should either be empty or contain one hint per query point.");

    auto vp = build_points(vertices);
    auto qp = build_points(query_points);
    auto triangles = build_triangles(vp, faces);

    Tree tree(triangles.begin(), triangles.end());
    tree.build();
    if (accelerate_distance_queries)
        tree.accelerate_distance_queries();
    else
        tree.do_not_accelerate_distance_queries();

    v_double distance(n_qp);
    if (use_hints)
    {
        for (std::size_t i = 0; i < n_qp; i++)
        {
            auto qh = query_hints[i];
            KS::Point_3 query_hint = KS::Point_3(qh[0], qh[1], qh[2]);
            KS::FT squared_distance = tree.squared_distance(qp[i], query_hint);
            distance[i] = sqrt((double)squared_distance);
        }
    }
    else
    {
        for (std::size_t i = 0; i < n_qp; i++)
        {
            KS::FT squared_distance = tree.squared_distance(qp[i]);
            distance[i] = sqrt((double)squared_distance);
        }
    }

    return distance;
}

// std::pair<> aabb_all_intersections(
//     vv_double vertices,
//     vv_int faces,
//     vv_double query_points,
//     vv_double query_vector,
// ) {
//     std::size_t n_qp = query_points.size();

//     auto vp = build_points(vertices);
//     auto triangles = build_triangles(vp, faces);
//     auto qr = build_rays(query_points, query_vector)

//     Tree tree(triangles.begin(), triangles.end());
//     tree.build();
//     if (accelerate_distance_queries)
//         tree.accelerate_distance_queries();
//     else
//         tree.do_not_accelerate_distance_queries();

//     using Ray_intersection = std::optional<Tree::Intersection_and_primitive_id<Ray>::Type>
//     vector<Ray_intersection> result;
//     vv_double out_intersect;
//     vector<vector<std::size_t>> out_primitive_id;
//     out_intersect.reserve(qr.size());
//     out_primitive_id.reserve(qr.size());
//     for (Ray q : qr)
//     {
//         tree.all_intersections(q, result);
//         out_intersect.push_back();
//         out_primitive.push_back();
//     }

//     return {out_intersect, out_primitive_id};
// }

v_double aabb_point_enclosed_by_mesh(
    const vv_double& vertices,
    const vv_int& faces,
    double eps = 1e-3
){
    using K = CGAL::Exact_predicates_inexact_constructions_kernel;
    using Point = K::Point_3;
    using Surface_mesh = CGAL::Surface_mesh<Point>;
    using Face_index = Surface_mesh::Face_index;
    using Halfedge_index = Surface_mesh::Halfedge_index;
    using Line = K::Line_3;
    using Primitive = CGAL::AABB_face_graph_triangle_primitive<Surface_mesh>;
    using Tree = CGAL::AABB_tree<CGAL::AABB_traits_3<K, Primitive>>;

    Surface_mesh mesh = cortech::from_polygon_soup(vertices, faces);
    if (!CGAL::is_closed(mesh))
        throw std::invalid_argument("mesh is not closed (it has border edges)");

    // Degenerate faces are undefined behaviour for the AABB traits, so leave them out of the tree
    std::vector<Face_index> fs;
    fs.reserve(num_faces(mesh));
    for (Face_index f : mesh.faces())
        if (!PMP::is_degenerate_triangle_face(f, mesh))
            fs.push_back(f);
    if (fs.empty())
        throw std::invalid_argument("Mesh only contains degenerate faces");

    Tree tree(fs.begin(), fs.end(), mesh);
    tree.build();
    tree.accelerate_distance_queries();

    using LineHit = Tree::Intersection_and_primitive_id<Line>::Type;
    std::vector<LineHit> hits;
    v_double ts; // intersection points for hits

    for (std::size_t k = 0; k < fs.size(); ++k) {
        const Face_index f = fs[k];
        const Halfedge_index h = halfedge(f, mesh);
        const Point c = CGAL::centroid(
            mesh.point(source(h, mesh)),
            mesh.point(target(h, mesh)),
            mesh.point(target(next(h, mesh), mesh))
        );

        K::Vector_3 d = PMP::compute_face_normal(f, mesh);   // unit length
        // if (opt.normal_noise > 0)
        //     d = d + opt.normal_noise * Vector(gauss(rng), gauss(rng), gauss(rng));
        const double len = std::sqrt(CGAL::to_double(d.squared_length()));
        if (!(len > 0))
            continue;
        // d = d / len; // unit direction => t is a distance

        // Intersections along the full line (both directions) which starts
        // and ends outside
        hits.clear();
        ts.clear();
        tree.all_intersections(Line(c, d), std::back_inserter(hits));

        bool degenerate = false;
        for (const LineHit& hit : hits) {
            // pointer is empty in case of no hits
            const Point* p = std::get_if<Point>(&hit.first);
            if (!p) { // Segment_3 => line lies in a face's plane
                degenerate = true;
                break;
            }
            ts.push_back(CGAL::to_double((*p - c) * d));
        };
        if (degenerate || ts.size() < 2 || ts.size() % 2 != 0)
            continue;

        // check segment lengths: if any are degenerate (too short), then
        // discard this test
        std::sort(ts.begin(), ts.end());
        for (std::size_t i = 0; i + 1 < ts.size(); ++i)
            if (ts[i + 1] - ts[i] < eps) { // edge/vertex hit or tangency
                degenerate = true;
                break;
            };
        if (degenerate)
            continue;

        // find the longest segment that is inside. [t0,t1], [t2,t3], ... are
        // the inside intervals since t0 is the "first" hit
        std::size_t best = 0;
        for (std::size_t i = 2; i + 1 < ts.size(); i += 2)
            if (ts[i + 1] - ts[i] > ts[best + 1] - ts[best])
                best = i;
        const double seg_len = ts[best + 1] - ts[best];
        if (seg_len <= eps) // ignore small segments
            continue;

        const double t_mid = 0.5 * (ts[best] + ts[best + 1]);
        Point p_inside = c + t_mid * d;
        return {p_inside.x(), p_inside.y(), p_inside.z()};
        // return {c + t_mid * d, f, seg_len, k + 1};
    }

    throw std::runtime_error(
        "no valid line found through any face centroid "
        "(mesh may be open, self-intersecting or badly degenerate)");
}


// std::pair<vv_double,v_int> aabb_closest_point_and_primitive(
//     vv_double vertices,
//     vv_int faces,
//     vv_double query_points,
//     vv_double query_hints_point,
//     // vv_int query_hints_primitive,
//     bool accelerate_distance_queries = true
// ){
//     int n_vertices = vertices.size();
//     int n_faces = faces.size();
//     int n_qp = query_points.size();

//     // check hints
//     bool use_hints;
//     if (query_hints_point.size() == n_qp ){ //&& query_hints_primitive.size() == n_qp
//         accelerate_distance_queries = false; // force this
//         use_hints = true;
//     }
//     else if (query_hints_point.size() == 1 && query_hints_point[0].empty()) {
//         // input like this: [[]]
//         use_hints = false;
//     }
//     else {
//         throw std::invalid_argument("`query_hints_point` should either be empty or contain one hint per query point.");
//     }

//     vector<Point> vp(n_vertices);
//     vector<Point> qp(n_qp);
//     vector<Triangle> triangles(n_faces);
//     vv_double closest_point(n_qp);
//     v_int closest_primitive(n_qp);

//     auto vp = build_points(vertices);
//     auto qp = build_points(query_points);
//     auto triangles = build_triangles(vp, faces);

//     Tree tree(triangles.begin(), triangles.end());
//     tree.build();
//     if (accelerate_distance_queries)
//         tree.accelerate_distance_queries();
//     else
//         tree.do_not_accelerate_distance_queries();

//     // // build tree
//     // // Tree tree(triangles.begin(), triangles.end());
//     // Surface_mesh mesh = cortech::build(vertices, faces);
//     // Tree tree(faces(mesh).first, faces(mesh).second(), mesh);
//     // tree.build();
//     // // std::cout << "Elapsed time (build tree): " << timer.time() << std::endl;
//     // if (accelerate_distance_queries){
//     //     tree.accelerate_distance_queries();
//     // }
//     // else {
//     //     tree.do_not_accelerate_distance_queries();
//     // }

//     if (use_hints){
//         for (int i = 0; i < n_qp; i++)
//         {
//             // Point_and_primitive_id query_hint =

//             // Point(query_hints[i][0], query_hints[i][1], query_hints[i][2]);
//             // Primitive(triangles[query_hints_primitive[i]]);

//             // Point_and_primitive_id pp = tree.closest_point_and_primitive(qp[i], query_hint);
//             // Point cp = pp.first;
//             // closest_point[i][0] = (double)cp.x();
//             // closest_point[i][1] = (double)cp.y();
//             // closest_point[i][2] = (double)cp.z();
//             // // Polyhedron::Face_handle primitive_id = pp.second; // closest primitive id
//             // closest_primitive[i] = (int)id(pp.second); // closest primitive id
//         }
//     }
//     else {
//         for (int i = 0; i < n_qp; i++)
//         {
//             Point_and_primitive_id pp = tree.closest_point_and_primitive(qp[i]);
//             Point cp = pp.first;
//             closest_point[i] = {cp.x(), cp.y(), cp.z()};
//             // Surface_mesh::Face_handle primitive_id = pp.second; // closest primitive id
//             // Triangle p = triangles[pp.second];
//             // std::cout << "primi: " << p.vertex(0) << std::endl;
//             closest_primitive[i] = (int)(p); // closest primitive id
//         }
//     }
//     // std::cout << "Elapsed time (query): " << timer.time() << std::endl;

//     return std::pair(closest_point, closest_primitive);
// }

// std::tuple<v_int, v_int, vector<v_double>> aabb_all_segment_intersections(
//     vector<v_double> vertices,
//     vv_int faces,
//     vector<v_double> segment_start,
//     vector<v_double> segment_end
// ){

//     int n_segments = segment_start.size()
//     v_double intersect_point(3);

//     // output
//     v_int intersection_ind;   // segment index of intersection
//     v_int intersection_prim;  // primitive (face) index of intersection
//     vector<v_double> intersection_pos; // position of intersection

//     for (int i = 0; i < n_segments; i++){
//         a = Point(segment_start[i][0], segment_start[i][1], segment_start[i][2])
//         b = Point(segment_end[i][0], segment_end[i][1], segment_end[i][2])
//         Segment segment_query(a,b);
//         // computes all intersections with segment query (as pairs object - primitive_id)
//         std::list<Segment_intersection> intersections;
//         tree.all_intersections(segment_query, std::back_inserter(intersections));

//         int n_intersections = intersections.size()
//         // for (std::list<Segment_intersection>::iterator it=intersections.begin(); it != intersections.end(); ++it){
//         for (j = 0; j < n_intersections; j++){
//             intersection = intersections[j]

//             intersection_ind.push_back(i);

//             // first is the position of the intersection (point or segment)
//             if (Point p = std::get<Point>(&(intersection->first))){
//                 std::cout << "intersection object is a point" << std::endl;
//             }
//             else if (Segment s = std::get<Segment>(&(intersection->first))){
//                 std::cout << "intersection object is a segment" << std::endl;
//                 // for (int k=0; k<3; k++){
//                 // we use the source point (starting point of segment) as point
//                 // of intersection
//                 Point p = s->source();
//             }
//             else {
//                 return EXIT_FAILURE;
//             }

//             for (k = 0; k<3; k++){
//                 intersect_point[k] = (double) *v;
//             }
//             intersection_pos.push_back(pp)

//             // second is the primitive in which the intersection occurred
//             int prim = (int) *(intersection->second);
//             intersection_prim.push_back(prim);
//         }

//     }
//     return std::make_tuple(intersection_ind, intersection_prim, intersection_pos);
// }
