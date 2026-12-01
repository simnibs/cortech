#include <array>
#include <iostream>
#include <vector>
#include <unordered_set>
#include <unordered_map>

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/property_map.h>
#include <CGAL/tags.h>

#include <CGAL/Adaptive_remeshing_sizing_field.h>
#include <CGAL/Mesh_complex_3_in_triangulation_3.h>
#include <CGAL/Simplicial_mesh_vertex_base_3.h>
#include <CGAL/tetrahedral_remeshing.h>
#include <CGAL/Tetrahedral_remeshing/Remeshing_triangulation_3.h>
#include <CGAL/tetrahedron_soup_to_triangulation_3.h>
#include <CGAL/Triangulation_vertex_base_with_info_3.h>

#include <cgal_helpers.h>
#include <tet_remesh_custom_sizing_field.h>

using std::vector;

using v_int = vector<int>;
using vv_int = vector<v_int>;
using v_double = vector<double>;
using vv_double = vector<v_double>;

// Default member initializer => every newly created vertex gets -1

using K = CGAL::Exact_predicates_inexact_constructions_kernel;

// This is what adds the ability to track vertex indices >>>

// If not wrapped in a namespace, VInfo is in the global namespace and since it
// is a template argument of Tr, so the global namespace becomes an associated
// namespace of Tr. This can lead to conflicting function naming
namespace cortech { struct VInfo { int original_id = -1; }; }

using Vb_info = CGAL::Triangulation_vertex_base_with_info_3<cortech::VInfo, K>;
// in case the following template types change, they should be locatable here
// CGAL/Tetrahedral_remeshing/Remeshing_vertex_base_3.h
using Vb_mesh = CGAL::Simplicial_mesh_vertex_base_3<
                    K,
                    int,   // Subdomain_index
                    int,   // Surface_patch_index
                    int,   // Curve_index
                    int,   // Corner_index
                    Vb_info>;
using Cb = CGAL::Tetrahedral_remeshing::Remeshing_cell_base_3<K>;
using Tr = CGAL::Tetrahedral_remeshing::Remeshing_triangulation_3<
            K, CGAL::Parallel_if_available_tag, Vb_mesh, Cb>;
// <<<

// using Tr = CGAL::Tetrahedral_remeshing::Remeshing_triangulation_3<K>;
using Vertex_handle = Tr::Vertex_handle;


template <class Tr, typename PointRange>
void build_vertices(Tr &tr,
                    const PointRange &points,
                    vector<typename Tr::Vertex_handle> &vertex_handle_vector)
{
    typedef typename Tr::Vertex_handle Vertex_handle;
    typedef typename Tr::Point Point;

    vertex_handle_vector[0] = tr.tds().create_vertex(); // creates the infinite vertex
    tr.set_infinite_vertex(vertex_handle_vector[0]);

    // build vertices
    int i = 1;
    // for (std::size_t i = 1; i < points.size() + 1; ++i)
    for (auto p : points)
    {
        Vertex_handle vh = tr.tds().create_vertex();
        vertex_handle_vector[i] = vh;
        // std::cout << i << std::endl;
        vh->set_point(Point(p[0], p[1], p[2]));
        ++i;
    }
}

// Get vertices
template <typename C3T3>
std::pair<vv_double, boost::unordered_map<typename C3T3::Vertex_handle, int>> c3t3_get_vertices(
    const C3T3 &c3t3)
{
    int i;
    const auto &tr = c3t3.triangulation();

    boost::unordered_map<typename C3T3::Vertex_handle, int> vertex_to_index;
    vv_double vertices(tr.number_of_vertices(), v_double(3));
    i = 0;
    for (auto v : tr.finite_vertex_handles())
    // for (auto v : c3t3.vertices_in_complex())
    {
        vertex_to_index[v] = i;
        auto p = tr.point(v);
        vertices[i][0] = (double)p.x();
        vertices[i][1] = (double)p.y();
        vertices[i][2] = (double)p.z();
        ++i;
    }
    return std::make_pair(vertices, vertex_to_index);
}

template <typename C3T3>
std::pair<vv_int, v_int> c3t3_get_facets(
    const C3T3& c3t3,
    const boost::unordered_map<typename C3T3::Vertex_handle, int>& vertex_to_index,
    const std::map<std::tuple<int,int,int>, int>& normal_points_into)
{
    const auto& tr = c3t3.triangulation();

    vv_int facets;
    facets.reserve(c3t3.number_of_facets_in_complex());
    v_int facets_id;
    facets_id.reserve(c3t3.number_of_facets_in_complex());

    auto orient = tr.geom_traits().orientation_3_object();
    for (auto f : tr.finite_facets())
    {
        if (!c3t3.is_in_complex(f))
            continue;

        // 1. view the facet from its finite cell
        Tr::Facet facet = tr.is_infinite(f.first) ? tr.mirror_facet(f) : f;
        Tr::Cell_handle ci = facet.first;
        Tr::Cell_handle co = ci->neighbor(facet.second);
        int ci_label = ci->subdomain_index();
        int co_label = tr.is_infinite(co) ? 0 : co->subdomain_index();
        int facet_label = c3t3.surface_patch_index(f);

        // a,b,c are from the original facet and define the normal
        // d is from the cell of that facet, or, if that cell is infinite, from
        // the cell of the mirrored facet


        // Check which side the normal is *supposed* to point to
        bool into_ci;
        auto [cmin,cmax] = std::minmax(ci_label, co_label);
        auto it = normal_points_into.find(
            {facet_label, cmin, cmax}
        );
        if (it != normal_points_into.end())
            into_ci = (it->second == ci_label);
        else {
            // fallback: if the (facet_label, ci_label, co_label) combination
            // was not found, e.g., because facet_label was not present in the
            // input, then have the facet point into whichever cell has the
            // larger label
            // into_ci = ci_label > co_label;
            throw std::runtime_error(
                "No rule to orient face. Got combination of (facet_label, c_min, c_max): ("
                + std::to_string(facet_label) + ", "
                + std::to_string(cmin) + ", "
                + std::to_string(cmax) + ")"
            );
        }

        // Now check if the normal actually points where it is supposed to
        // using orient: the right-hand-rule normal of (p,q,r) points toward d  <=>  POSITIVE
        auto [p,q,r] = tr.vertices(facet);
        // auto p = vs[0], q = vs[1], r = vs[2];
        auto d = ci->vertex(facet.second); // vertex on side of finite cell
        bool normal_into_cin = orient(p->point(), q->point(), r->point(), d->point()) == CGAL::POSITIVE;
        if (normal_into_cin != into_ci)
            std::swap(q, r);

        facets.push_back(
            {vertex_to_index.at(p), vertex_to_index.at(q), vertex_to_index.at(r)}
        );
        facets_id.push_back(facet_label);
    }
    return {facets, facets_id};
}

// // Get facets (triangles)
// template <typename C3T3>
// std::pair<vv_int, v_int> c3t3_get_facets(
//     const C3T3 &c3t3,
//     boost::unordered_map<typename C3T3::Vertex_handle, int> vertex_to_index,
//     std::map<std::tuple<int,int,int>, int> normal_points_into)
// {
//     // int i, j;

//     const auto &tr = c3t3.triangulation();
//     auto orient = tr.geom_traits().orientation_3_object();

//     int n_facets = c3t3.number_of_facets_in_complex();
//     vv_int facets(n_facets, v_int(3));
//     v_int facets_id(n_facets);
//     int k = 0;
//     for (auto f : tr.finite_facets())
//     {
//         if (c3t3.is_in_complex(f))
//         {
//             Tr::Cell_handle c = f.first;
//             int i = f.second;
//             Tr::Cell_handle n = c->neighbor(i);
//             int s_c = tr.is_infinite(c) ? 0 : c->subdomain_index();
//             int s_n = tr.is_infinite(n) ? 0 : n->subdomain_index();
//             int patch = c3t3.surface_patch_index(f);

//             auto it = normal_points_into.find(
//                 {patch, std::min(s_c, s_n), std::max(s_c, s_n)}
//             );
//             // pick the facet representation whose cell is the "target" cell
//             Tr::Facet g = (it != normal_points_into.end() && it->second == s_n) ? tr.mirror_facet(f) : f;

//             if (tr.is_infinite(g.first))
//                 g = tr.mirror_facet(g); // only if you use the default rule

//             auto [p, q, r] = tr.vertices(g); // the three vertices of g
//             Vertex_handle d = g.first->vertex(g.second); // opposite vertex, inside target cell
//             if (orient(p->point(), q->point(), r->point(), d->point()) != CGAL::POSITIVE)
//                 std::swap(q, r);                                           // now the normal points toward d

//             facets[k] = {vertex_to_index[p], vertex_to_index[q], vertex_to_index[r]};
//             facets_id[k] = patch;
//             k++;
//         }
//     }
//     return std::make_pair(facets, facets_id);
// }

template <typename C3T3>
std::pair<vv_int, v_int> c3t3_get_cells(
    const C3T3 &c3t3,
    boost::unordered_map<typename C3T3::Vertex_handle, int> vertex_to_index)
{
    // Get cells (tetrahedra)
    int i, j;
    const auto &tr = c3t3.triangulation();

    // tr.number_of_cells()                 domain cells, infinite cells, facets
    // tr.number_of_finite_cells()          domain cells, infinite cells
    // c3t3.number_of_cells_in_complex()    domain cells
    int n_cells = c3t3.number_of_cells_in_complex();
    vv_int cells(n_cells, v_int(4));
    v_int cells_id(n_cells);
    i = 0;
    for (auto c : tr.finite_cell_handles()) // iterator over cell *handles*
    {
        if (c3t3.is_in_complex(c)) // only save cells in the domain
        {
            cells_id[i] = c3t3.subdomain_index(c);
            j = 0;
            for (auto v : tr.vertices(c))
                cells[i][j++] = vertex_to_index[v];
            ++i;
        }
    }
    return std::make_pair(cells, cells_id);
}



// // Get facets (triangles)
// template <typename C3T3>
// std::pair<vv_int, v_int> c3t3_get_facets(
//     const C3T3 &c3t3,
//     boost::unordered_map<typename C3T3::Vertex_handle, int> vertex_to_index)
// {
//     int i, j;

//     const auto &tr = c3t3.triangulation();

//     bool print_each_facet_twice = false;

//     int n_facets = c3t3.number_of_facets_in_complex();
//     if (print_each_facet_twice)
//         n_facets += n_facets;
//     vv_int facets;
//     v_int facet_vertex_id(3);
//     v_int facets_id;
//     for (auto f : tr.finite_facets())
//     {
//         facets_id.push_back(c3t3.surface_patch_index(f));
//         // Apply priority among subdomains, to get consistent facet orientation per subdomain-pair interface.
//         if (print_each_facet_twice)
//         {
//             auto mirror_facet = tr.mirror_facet(f);
//             [[maybe_unused]] auto [c2, _] = mirror_facet;
//         }

//         // Get facet vertices in CCW order.
//         j = 0;
//         for (auto v : tr.vertices(f))
//             facet_vertex_id[j] = vertex_to_index[v];
//         facets.pushback(facet_vertex_id);

//         // Print triangle again if needed, with opposite orientation
//         if (print_each_facet_twice)
//         {
//             for (auto v : tr.vertices(f))
//                 facet_vertex_id[j--] = vertex_to_index[v];
//             facets.pushback(facet_vertex_id);
//         }
//     }
//     return std::make_pair(facets, facets_id);
// }


// template <typename C3T3>
// std::pair<vv_int, v_int> c3t3_get_all_cells(
//     const C3T3 &c3t3,
//     boost::unordered_map<typename C3T3::Vertex_handle, int> vertex_to_index)
// {
//     // Get cells (tetrahedra)
//     const auto &tr = c3t3.triangulation();

//     // tr.number_of_cells()                 domain cells, infinite cells, facets
//     // tr.number_of_finite_cells()          domain cells, infinite cells
//     // c3t3.number_of_cells_in_complex()    domain cells
//     int n_cells = tr.number_of_finite_cells();
//     vv_int cells;
//     v_int cells_id;
//     v_int cell_vertex_id(4);
//     // cells.reverse(n_cells);
//     int j;
//     for (auto c : tr.all_cell_handles()) // iterator over cell *handles*
//     {
//         j = 0;
//         for (auto v : tr.vertices(c))
//             cell_vertex_id[j++] = vertex_to_index[v];
//         cells.push_back(cell_vertex_id);
//         cells_id.push_back(c3t3.subdomain_index(c));
//     }
//     return std::make_pair(cells, cells_id);
// }


template <typename C3T3>
cortech::VolumeMeshWithPMapsAndID c3t3_get_all(
    const C3T3 &c3t3,
    std::map<std::tuple<int,int,int>, int> normal_points_into
)
{
    auto [v,v2i] = c3t3_get_vertices(c3t3);
    auto [f, fid] = c3t3_get_facets(c3t3, v2i, normal_points_into);
    auto [c, cid] = c3t3_get_cells(c3t3, v2i);
    // for (int i = 0; i < c.size(); i++){
    //     if (cid[i] >= cell_max_id)
    //         cid[i] -= cell_max_id
    // }
    // original_id = -1 : vertex created by remesher
    // otherwise this vertex survived the remeshing (possibly moved by
    // smoothing)
    const auto &tr = c3t3.triangulation();
    v_int original_id;
    original_id.reserve(tr.number_of_vertices());
    for (auto vh : tr.finite_vertex_handles())
        original_id.push_back(vh->info().original_id);

    return {v, f, c, fid, cid, original_id};
}

template <typename C3T3>
cortech::VolumeMeshWithPMaps c3t3_get_all_in_triangulation_3(const C3T3 &c3t3, std::map<std::tuple<int,int,int>, int> normal_points_into)
{
    auto vp = c3t3_get_vertices(c3t3);
    auto vertices = vp.first;
    auto vertex_to_index = vp.second;

    auto fp = c3t3_get_all_facets(c3t3, vertex_to_index, normal_points_into);
    auto facets = fp.first;
    auto facets_id = fp.second;

    auto cp = c3t3_get_all_cells(c3t3, vertex_to_index);
    auto cells = cp.first;
    auto cells_id = cp.second;

    return {vertices, facets, cells, facets_id, cells_id};
}

// template <typename Tr>
// struct Facets_pmap
// {
//     const int entry_map;

// public:
//     using key_type = typename std::array<int, 3>;
//     using value_type = bool;
//     using reference = bool;
//     using category = boost::read_write_property_map_tag;

//     friend value_type get(const Facets_pmap &map,
//                           const key_type &f)
//     {
//         return (map.entry_map.count(f) == 1);
//     }
//   friend void put(Cells_of_subdomain_pmap&,
//                   const key_type&,
//                   const value_type)
//   {
//     ; //nothing to do : subdomain indices are updated in remeshing
//   }
// };


void validate_triangulation(const Tr& tr)   // const ref: passing by value copies the whole triangulation
{
    if (tr.is_valid())
        return;

    std::cerr << "--- triangulation invalid, diagnostics ---\n";
    std::cerr << "dimension: " << tr.dimension() << "\n";

    // 1. Combinatorial validity, with CGAL's own messages
    const bool tds_ok = tr.tds().is_valid(/*verbose=*/true);
    std::cerr << "TDS (combinatorial) valid: " << std::boolalpha << tds_ok << "\n";

    // 2. Euler relation: V - E + F - C should be 0 (counts include infinite elements)
    const auto& tds = tr.tds();
    long V = tds.number_of_vertices(), E = tds.number_of_edges(),
         F = tds.number_of_facets(),   C = tds.number_of_cells();
    std::cerr << "V=" << V << " E=" << E << " F=" << F << " C=" << C
              << "  V-E+F-C=" << (V - E + F - C) << "\n";

    // 3. Vertex -> cell links (orphan or inconsistent vertices)
    std::size_t n_orphan = 0, n_badlink = 0;
    for (auto v : tr.finite_vertex_handles()) {
        auto c = v->cell();
        if (c == Tr::Cell_handle()) {
            if (n_orphan++ < 10) std::cerr << "  orphan vertex at " << tr.point(v) << "\n";
        } else if (!c->has_vertex(v)) {
            if (n_badlink++ < 10) std::cerr << "  vertex not in its own cell at " << tr.point(v) << "\n";
        }
    }
    std::cerr << "orphan vertices: " << n_orphan << ", bad vertex->cell links: " << n_badlink << "\n";

    // 4. Orientation of finite cells (exact predicate)
    auto orient = tr.geom_traits().orientation_3_object();
    std::size_t n_neg = 0, n_flat = 0;
    for (auto c : tr.finite_cell_handles()) {
        auto o = orient(tr.point(c, 0), tr.point(c, 1), tr.point(c, 2), tr.point(c, 3));
        if (o == CGAL::POSITIVE) continue;
        std::size_t& n = (o == CGAL::NEGATIVE) ? n_neg : n_flat;
        if (n++ < 10) {
            std::cerr << "  " << (o == CGAL::NEGATIVE ? "inverted" : "flat") << " cell:\n";
            for (int j = 0; j < 4; ++j)
                std::cerr << "\t[" << tr.point(c, j) << "]\n";
        }
    }
    std::cerr << "inverted cells: " << n_neg << ", flat cells: " << n_flat << "\n";

    throw std::runtime_error("Triangulation is invalid!");
}

// void validate_triangulation(const Tr& tr)
// {
//     // I think is_valid is also called as part of c3t3.set_triangulation()
//     if (!tr.is_valid(true)) // is_valid(true) for verbose
//     {
//         for (auto c : tr.all_cell_handles())
//         {
//             if (!tr.tds().is_valid(c))
//             {
//                 std::cerr << "invalid cell " << CGAL::IO::oformat(c) << std::endl;
//                 for (int j = 0; j < 4; j++)
//                 {
//                     Tr::Cell_handle n = c->neighbor(j);
//                     if (n == Tr::Cell_handle() || tr.tds().cells().is_used(n) == false)
//                         std::cerr << "\tneighbor " << j << " == nullptr " << std::endl;
//                 }
//                 std::cerr << "with vertices" << std::endl;
//                 for (int j = 0; j < 4; j++)
//                 {
//                     Tr::Vertex_handle vh = c->vertex(j);
//                     Tr::Point p = vh->point();
//                     std::cerr << "\t[" << p.x() << ", " << p.y() << ", " << p.z() << "]," << std::endl;
//                 }
//             }
//         }
//         throw std::runtime_error("Triangulation is invalid!");
//     }
// }

std::map<std::tuple<int,int,int>, int> build_facet_labeling_map(
    const Tr& tr,
    const vv_int& faces,
    const v_int& faces_pmap,
    const vector<Vertex_handle>& index_to_vertex)
{
    // Tetrahedral remeshing does not preserve the orientation of the input
    // facets. Thus, from the input Triangulation and facets, learn the rule
    // to correctly orient facets in the complex after remeshing
    using Key = std::tuple<int,int,int>;   // (patch, min label, max label)
    std::map<Key, int> normal_points_into; // -> subdomain label

    // orient(a,b,c,d) returns POSITIVE if d is on the positive side of the
    // plane defined by (a,b,c)
    auto orient = tr.geom_traits().orientation_3_object();
    for (std::size_t i = 0; i < faces.size(); ++i) {
        const v_int& f = faces[i];
        Vertex_handle a = index_to_vertex[f[0]];
        Vertex_handle b = index_to_vertex[f[1]];
        Vertex_handle c = index_to_vertex[f[2]];

        // get a cell that has this facet
        Tr::Cell_handle ch;
        int ia, ib, ic;
        if (!tr.is_facet(a, b, c, ch, ia, ib, ic))
            continue; // should not happen

        // since the orientation test below is nonsensical when d is the
        // infinite vertex (uninitialized memory giving coordinate ~ (0,0,0))
        // we want to ensure that the facet is always viewed from a finite cell
        Tr::Facet facet(ch, 6 - ia - ib - ic);
        if (tr.is_infinite(facet.first))
            facet = tr.mirror_facet(facet);
        if (tr.is_infinite(facet.first))
            throw std::runtime_error("facet with infinite cells on both sides");

        // ci is always finite, co may be an infinite cell
        // facet.second = index of vertex opposite to the facet
        Tr::Cell_handle ci = facet.first; // cell of this facet
        Tr::Cell_handle co = ci->neighbor(facet.second);
        Vertex_handle d = ci->vertex(facet.second); // opposite vertex to facet

        int ci_label = ci->subdomain_index();
        int co_label = tr.is_infinite(co) ? 0 : co->subdomain_index();

        // a,b,c are from the original facet and define the normal
        // d is from the cell of that facet, or, if that cell is infinite, from
        // the cell of the mirrored facet
        bool into_ci = orient(a->point(), b->point(), c->point(), d->point()) == CGAL::POSITIVE;
        int target = into_ci ? ci_label : co_label;;

        auto [cmin,cmax] = std::minmax(ci_label, co_label);
        Key k{faces_pmap[i], cmin, cmax};
        auto [it, inserted] = normal_points_into.emplace(k, target);
        // if (inserted){
        //     std::cout << "RULE: ("
        //     << std::get<0>(k) << ", "
        //     << std::get<1>(k) << ", "
        //     << std::get<2>(k) << ") -> "
        //     << target << std::endl;
        // }
        if (!inserted && it->second != target){
            Tr::Point p;
            p = a->point();
            std::cout << "a: " << p.x() << " " << p.y()  << " " << p.z() << std::endl;
            p = b->point();
            std::cout << "b: " << p.x() << " " << p.y()  << " " << p.z() << std::endl;
            p = c->point();
            std::cout << "c: " << p.x() << " " << p.y()  << " " << p.z() << std::endl;
            p = d->point();
            std::cout << "d: " << p.x() << " " << p.y()  << " " << p.z() << std::endl;

            throw std::runtime_error(
                "Inconsistent winding of face " + std::to_string(i) + " with vertices ["
                + std::to_string(f[0]) + ", "
                + std::to_string(f[1]) + ", "
                + std::to_string(f[2]) + "] and patch ID "
                + std::to_string(faces_pmap[i])
                + " (got cell labels ["
                + std::to_string(std::get<1>(k)) + ", "
                + std::to_string(std::get<2>(k)) + "]"
                + " where the normal points towards " + std::to_string(target)
                + " but expected it to point towards " + std::to_string(it->second)
                + ")"
            );
        }
    }
    return normal_points_into;
}


// Build triangulation using tetrahedron_soup_to_triangulation_3
std::map<std::tuple<int,int,int>, int> build_triangulation(
    const vv_double& vertices,
    const vv_int& faces,
    const vv_int& cells,
    const v_int& faces_pmap,
    const v_int& cells_pmap,
    Tr& tr)
{
    vector<Tr::Point> points;
    points.reserve(vertices.size());
    for (auto v : vertices){
        points.push_back(Tr::Point(v[0], v[1], v[2]));
    }

    if (faces.empty())
    {
        tr = CGAL::tetrahedron_soup_to_triangulation_3<Tr>(
            points,
            cells,
            CGAL::parameters::subdomain_indices(std::cref(cells_pmap))
        );
    }
    else
    {
        using Surface_patch_index = typename Tr::Cell::Surface_patch_index;
        using Facet = std::array<int, 3>; // 3 = id
        Facet f;
        boost::unordered_map<Facet, Surface_patch_index> facets(faces.size());
        for (std::size_t i = 0; i < faces.size(); i++)
        {
            auto &tmp = faces[i];
            f[0] = tmp[0];
            f[1] = tmp[1];
            f[2] = tmp[2];
            // orientation is lost by sort. In order to recover this, we need
            //
            std::sort(f.begin(), f.end());
            facets.emplace(f, static_cast<Surface_patch_index>(faces_pmap[i]));
        }
        tr = CGAL::tetrahedron_soup_to_triangulation_3<Tr>(
            points,
            cells,
            CGAL::parameters::subdomain_indices(std::cref(cells_pmap))
            .surface_facets(std::cref(facets))
        );
    }

    // set original_id for vertices
    std::vector<Vertex_handle> index_to_vertex;
    index_to_vertex.reserve(tr.number_of_vertices());
    int i = 0;
    for (auto v : tr.finite_vertex_handles()){
        v->info().original_id = i++;
        index_to_vertex.push_back(v);
    }

    return build_facet_labeling_map(tr, faces, faces_pmap, index_to_vertex);
}

cortech::VolumeMeshWithPMapsAndID tetrahedral_remeshing_remesh_uniform(
    vv_double vertices,
    vv_int cells,
    v_int cells_pmap,
    vv_int faces = {},
    v_int faces_pmap = {},
    // std::string sizing_field_type = "uniform",
    float target_edge_length = 1.0,
    bool remesh_boundaries = true,
    int n_iterations = 1,
    bool do_collapse = true,
    bool do_flip = true,
    bool do_split = true,
    std::size_t nb_smoothing_iterations = 1,
    std::size_t nb_flip_smooth_iterations = 3,
    bool check_triangulation = true)
{
    Tr tr;
    auto normal_points_into = build_triangulation(vertices, faces, cells, faces_pmap, cells_pmap, tr);
    if (check_triangulation)
        validate_triangulation(tr);

    CGAL::tetrahedral_isotropic_remeshing(
        tr,
        target_edge_length,
        CGAL::parameters::remesh_boundaries(remesh_boundaries)
            .number_of_iterations(n_iterations)
            .do_collapse(do_collapse)
            .do_flip(do_flip)
            .do_split(do_split)
            // .nb_smoothing_iterations(nb_smoothing_iterations)
            .nb_flip_smooth_iterations(nb_flip_smooth_iterations)
        /*.edge_is_constrained_map(Constraints_pmap(constraints))*/
    );
    using C3t3 = CGAL::Mesh_complex_3_in_triangulation_3<Tr, int, int>;
    C3t3 c3t3;
    c3t3.set_triangulation(tr);
    return c3t3_get_all<C3t3>(c3t3, normal_points_into);
}

cortech::VolumeMeshWithPMapsAndID tetrahedral_remeshing_remesh_adaptive(
    vv_double vertices,
    vv_int cells,
    v_int cells_pmap,
    vv_int faces = {},
    v_int faces_pmap = {},
    bool remesh_boundaries = true,
    int n_iterations = 1,
    bool check_triangulation = true)
{
    Tr tr;
    auto normal_points_into = build_triangulation(vertices, faces, cells, faces_pmap, cells_pmap, tr);
    if (check_triangulation)
        validate_triangulation(tr);

    CGAL::tetrahedral_isotropic_remeshing(
        tr,
        CGAL::create_adaptive_remeshing_sizing_field(tr),
        CGAL::parameters::remesh_boundaries(remesh_boundaries)
            .number_of_iterations(n_iterations)
        /*.facet_is_constrained_map(facets_pmap)*/);

    // CGAL::parameters::cell_is_selected_map(cell_is_selected)
    //     .remesh_boundaries(remesh_boundaries)
    //     .number_of_iterations(n_iterations)
    //     .smooth_constrained_edges(smooth_constrained_edges)
    using C3t3 = CGAL::Mesh_complex_3_in_triangulation_3<Tr, int, int>;
    C3t3 c3t3;
    c3t3.set_triangulation(tr);
    return c3t3_get_all<C3t3>(c3t3, normal_points_into);
}

bool cell_has_outer_edge(
    Tr::Cell_handle c,
    const std::set<std::pair<Tr::Vertex_handle, Tr::Vertex_handle>>& outer_edges)
{
    using EdgePair = std::pair<Tr::Vertex_handle, Tr::Vertex_handle>;
    for (int a = 0; a < 4; ++a)
    {
        for (int b = a + 1; b < 4; ++b)
        {
            Tr::Vertex_handle va = c->vertex(a), vb = c->vertex(b);
            EdgePair e = (va < vb) ? EdgePair(va, vb) : EdgePair(vb, va);
            if (outer_edges.count(e))
                return true;
        }
    }
return false;
}


bool is_outer_boundary_facet(const Tr::Facet& f, const Tr& tr)
{
    Tr::Cell_handle c = f.first;
    int i = f.second;
    Tr::Cell_handle n = c->neighbor(i);
    auto s1 = c->subdomain_index();
    auto s2 = n->subdomain_index();
    // exterior is subdomain index 0 (or an infinite cell, depending on how tr was built)
    return (s1 == 0) != (s2 == 0);   // exactly one side is "outside"
}


cortech::VolumeMeshWithPMapsAndID tetrahedral_remeshing_remesh_protect_boundaries(
    vv_double vertices,
    vv_int cells,
    v_int cells_pmap,
    vv_int faces,
    v_int faces_pmap,
    v_double sizing,
    vv_int edge_is_constrained = {},
    int n_iterations = 1,
    int nb_neighbors_dim3 = 30,
    int nb_neighbors_dim2 = 6,
    bool check_triangulation = true)
{
    Tr tr;
    auto normal_points_into = build_triangulation(vertices, faces, cells, faces_pmap, cells_pmap, tr);

    if (check_triangulation)
        validate_triangulation(tr);

    using EdgePair = std::pair<Tr::Vertex_handle, Tr::Vertex_handle>;
    using EdgeSet = std::set<EdgePair>;
    using FacetSet = std::set<Tr::Facet>;
    using VertexSet = std::set<Tr::Vertex_handle>;

    EdgeSet outer_edges;
    FacetSet outer_facets; // careful with facet canonicalization
    VertexSet outer_vertices;
    Tr::Vertex_handle vh;
    for (auto f : tr.finite_facets())
    {
        if (!is_outer_boundary_facet(f, tr))
            continue;

        outer_facets.insert(f);

        Tr::Cell_handle c = f.first;
        int i = f.second;
        for (int k = 0; k < 4; ++k)
        {
            if (k == i)
                continue;
            vh = c->vertex(k);
            outer_vertices.insert(vh);
        }

        // the 3 edges of this facet
        for (int a = 0; a < 4; ++a)
            for (int b = a+1; b < 4; ++b)
            {
                if (a == i || b == i)
                    continue;
                Tr::Vertex_handle va = c->vertex(a), vb = c->vertex(b);
                outer_edges.insert(va < vb ? EdgePair(va, vb) : EdgePair(vb, va));
            }
    }

    EdgeSet ecs;
    if (!edge_is_constrained.empty() && !edge_is_constrained[0].empty()){
        std::unordered_map<int, Tr::Vertex_handle> v2v;
        int i = 0;
        for (Tr::Vertex_handle v : tr.finite_vertex_handles()){
            v2v[i++] = v;
        }
        for (auto e : edge_is_constrained){
            ecs.insert(EdgePair(v2v[e[0]], v2v[e[1]]));
        }
    }
    outer_edges.merge(ecs); // ecs is emptied!

    CGAL::Boolean_property_map<EdgeSet> edge_pmap(outer_edges);
    CGAL::Boolean_property_map<FacetSet> facet_pmap(outer_facets);
    CGAL::Boolean_property_map<VertexSet> vertex_pmap(outer_vertices);

    // General sizing map used for
    using FT = Tr::Geom_traits::FT;
    std::unordered_map<Tr::Vertex_handle, FT> size_map;
    int i = 0;
    for (Tr::Vertex_handle v : tr.finite_vertex_handles())
        size_map[v] = static_cast<FT>(sizing[i++]);

    // sizing map used for vertices and edges on the outer boundary
    // since the vertices are constrained, their dimension property will be set
    // to 0 by init_c3t3 in Remesher

    auto cp = tr.geom_traits().construct_point_3_object();
    auto midpt = tr.geom_traits().construct_midpoint_3_object();
    std::unordered_set<Tr::Geom_traits::Point_3> size_map_dim_0;
    for (Tr::Vertex_handle v : outer_vertices)
        size_map_dim_0.insert(cp(tr.point(v)));
    for (EdgePair e : outer_edges)
        size_map_dim_0.insert(midpt(tr.point(e.first), tr.point(e.second)));

    CGAL::Precomputed_sizing_field<Tr> sizing_field(
        tr, size_map, size_map_dim_0, nb_neighbors_dim3, nb_neighbors_dim2
    );

    CGAL::tetrahedral_isotropic_remeshing(
        tr,
        sizing_field,
        CGAL::parameters::remesh_boundaries(true)
            .number_of_iterations(n_iterations)
            .vertex_is_constrained_map(vertex_pmap)
            .facet_is_constrained_map(facet_pmap)
            .edge_is_constrained_map(edge_pmap));

    using C3t3 = CGAL::Mesh_complex_3_in_triangulation_3<Tr, int, int>;
    C3t3 c3t3;
    c3t3.set_triangulation(tr);

    return c3t3_get_all<C3t3>(c3t3, normal_points_into);
    // return c3t3_get_all_in_triangulation_3<C3t3>(c3t3, normal_points_into);
}


cortech::VolumeMeshWithPMapsAndID tetrahedral_remeshing_remesh_protect_edges(
    vv_double vertices,
    vv_int cells,
    v_int cells_pmap,
    vv_int faces,
    v_int faces_pmap,
    v_double sizing,
    vv_int edge_is_constrained = {},
    vv_int edge_is_protected = {},
    // bool constrain_all_facets = false,
    int n_iterations = 1,
    int nb_neighbors_dim3 = 30,
    int nb_neighbors_dim2 = 6,
    bool check_triangulation = true)
{
    Tr tr;
    auto normal_points_into = build_triangulation(vertices, faces, cells, faces_pmap, cells_pmap, tr);

    if (check_triangulation)
        validate_triangulation(tr);

    using EdgePair = std::pair<Tr::Vertex_handle, Tr::Vertex_handle>;
    using EdgeSet = std::set<EdgePair>;
    using VertexSet = std::set<Tr::Vertex_handle>;


    const bool has_protected_edges = !edge_is_protected.empty();
    const bool has_constrained_edges = !edge_is_constrained.empty();

    // // index -> vertex handle (assumes build_triangulation preserves input order)
    // std::vector<Tr::Vertex_handle> v2v;
    // if (has_protected_edges || has_constrained_edges) {
    //     v2v.reserve(tr.number_of_vertices());
    //     for (Tr::Vertex_handle v : tr.finite_vertex_handles())
    //     v2v.push_back(v);
    // }

    // build vertex indices to Tr vertices map by hashing the actual coordinates to
    // make sure that the v2v is a valid mapping
    std::unordered_map<Tr::Point, int> p2i;
    p2i.reserve(vertices.size());
    for (std::size_t i = 0; i < vertices.size(); ++i)
        p2i.emplace(Tr::Point(vertices[i][0], vertices[i][1], vertices[i][2]), int(i));

    std::vector<Tr::Vertex_handle> v2v(vertices.size());
    for (Tr::Vertex_handle v : tr.finite_vertex_handles())
        v2v[p2i.at(tr.point(v))] = v;

    auto make_edge = [&](const v_int& e) -> EdgePair {
        if (e.size() != 2)
            throw std::invalid_argument("each edge must have exactly 2 vertex indices");
        Tr::Vertex_handle a = v2v.at(e[0]);   // throws std::out_of_range -> IndexError in Python
        Tr::Vertex_handle b = v2v.at(e[1]);
        return (b < a) ? EdgePair(b, a) : EdgePair(a, b);  // CGAL expects sorted pairs
    };

    // protected edges and vertices
    EdgeSet els;
    VertexSet vls;
    if (has_protected_edges) {
        for (const auto& e : edge_is_protected) {
            EdgePair ep = make_edge(e);
            els.insert(ep);
            vls.insert(ep.first);
            vls.insert(ep.second);
        }
    }
    // constrained edges
    EdgeSet ecs;
    if (has_constrained_edges) {
        for (const auto& e : edge_is_constrained)
            ecs.insert(make_edge(e));
    }
    ecs.insert(els.begin(), els.end());   // copy, don't merge (merge empties els)

    // using FacetSet = std::set<Tr::Facet>;
    // FacetSet fcs; // careful with facet canonicalization
    // if (constrain_all_facets){
    //     for (auto f : tr.finite_facets())
    //         fcs.insert(f);
    // }

    CGAL::Boolean_property_map<EdgeSet> edge_pmap(ecs);
    CGAL::Boolean_property_map<VertexSet> vertex_pmap(vls);
    // CGAL::Boolean_property_map<FacetSet> facet_pmap(fcs);

    // General sizing map used for
    using FT = Tr::Geom_traits::FT;
    std::unordered_map<Tr::Vertex_handle, FT> size_map;
    int i = 0;
    for (Tr::Vertex_handle v : tr.finite_vertex_handles())
        size_map[v] = static_cast<FT>(sizing[i++]);

    // sizing map used for vertices and edges on the outer boundary
    // since the vertices are constrained, their dimension property will be set
    // to 0 by init_c3t3 in Remesher

    // auto cp = tr.geom_traits().construct_point_3_object();
    auto midpt = tr.geom_traits().construct_midpoint_3_object();
    std::unordered_set<Tr::Geom_traits::Point_3> size_map_dim_0;
    // for (Tr::Vertex_handle v : vls)
    //     size_map_dim_0.insert(cp(tr.point(v)));
    for (EdgePair e : els)
        size_map_dim_0.insert(midpt(tr.point(e.first), tr.point(e.second)));

    CGAL::Precomputed_sizing_field<Tr> sizing_field(
        tr, size_map, size_map_dim_0, nb_neighbors_dim3, nb_neighbors_dim2
    );

    // ------------
    auto touches_surface = [&](Tr::Vertex_handle u, Tr::Vertex_handle w) {
        Tr::Cell_handle c; int i, j;
        if (!tr.is_edge(u, w, c, i, j)) return false;
        auto fc = tr.incident_facets(Tr::Edge(c, i, j)), done = fc;
        do {
            const Tr::Facet f = *fc, mf = tr.mirror_facet(f);
            if (f.first->is_facet_on_surface(f.second) || mf.first->is_facet_on_surface(mf.second)
                || f.first->subdomain_index() != mf.first->subdomain_index())
                return true;
        } while (++fc != done);
        return false;
    };
    std::size_t n_at_risk = 0;
    for (const EdgePair& ep : els)
        if (!touches_surface(ep.first, ep.second)) ++n_at_risk;
    std::cerr << n_at_risk << " protected edges touch no surface facet (flippable)\n";
    for (std::size_t i = 0; i < v2v.size(); ++i)
        if (v2v[i] == Tr::Vertex_handle()) std::cerr << "vertex " << i << " unmapped (duplicate coords?)\n";
    // ------------

    CGAL::tetrahedral_isotropic_remeshing(
        tr,
        sizing_field,
        CGAL::parameters::remesh_boundaries(true)
            .number_of_iterations(n_iterations)
            .vertex_is_constrained_map(vertex_pmap)
            // .facet_is_constrained_map(facet_pmap)
            .edge_is_constrained_map(edge_pmap)
    );

    // ------------
    std::set<std::pair<int,int>> prot;
    for (const auto& e : edge_is_protected) prot.insert(std::minmax(e[0], e[1]));
    std::vector<Tr::Vertex_handle> by_orig(vertices.size());
    for (auto v : tr.finite_vertex_handles())
        if (v->info().original_id >= 0) by_orig[v->info().original_id] = v;

    for (std::size_t k = 0; k < faces.size(); ++k) {
        const auto& f = faces[k];
        if (!prot.count(std::minmax(f[0], f[1])) || !prot.count(std::minmax(f[1], f[2]))
            || !prot.count(std::minmax(f[0], f[2])))
            continue;
        std::array<Tr::Vertex_handle, 3> vh{by_orig[f[0]], by_orig[f[1]], by_orig[f[2]]};
        std::string problem;
        for (int j = 0; j < 3 && problem.empty(); ++j) {
            if (vh[j] == Tr::Vertex_handle()) { problem = "vertex removed"; break; }
            const auto& p = tr.point(vh[j]);
            if (p.x() != vertices[f[j]][0] || p.y() != vertices[f[j]][1] || p.z() != vertices[f[j]][2])
                problem = "vertex moved / id mapping wrong";
        }
        Tr::Cell_handle ch; int ia, ib, ic;
        if (problem.empty() && !tr.is_facet(vh[0], vh[1], vh[2], ch, ia, ib, ic))
            problem = "facet no longer exists";
        else if (problem.empty() && ch->surface_patch_index(6 - ia - ib - ic) != faces_pmap[k])
            problem = "patch id changed to " + std::to_string(ch->surface_patch_index(6 - ia - ib - ic));
        if (!problem.empty()) std::cerr << "protected face " << k << ": " << problem << "\n";
    }
    // ------------

    using C3t3 = CGAL::Mesh_complex_3_in_triangulation_3<Tr, int, int>;
    C3t3 c3t3;
    c3t3.set_triangulation(tr);

    return c3t3_get_all<C3t3>(c3t3, normal_points_into);
    // return c3t3_get_all_in_triangulation_3<C3t3>(c3t3, normal_points_into);
}


struct Cells_of_subdomain_pmap {
    using key_type = Tr::Cell_handle;
    using Subdomain_index = Tr::Triangulation_data_structure::Cell::Subdomain_index;
    using value_type = bool;
    using reference = bool;
    using category = boost::read_write_property_map_tag;

    const Subdomain_index m_subdomain_index_max;

    friend bool get(const Cells_of_subdomain_pmap& pmap, const key_type& c) {
        const Subdomain_index s = c->subdomain_index();
        return s > 0 && s <= pmap.m_subdomain_index_max;
    }
    friend void put(Cells_of_subdomain_pmap&, const key_type&, const value_type) {
        // nothing to do; subdomain indices are updated in remeshing
    }
};

cortech::VolumeMeshWithPMapsAndID tetrahedral_remeshing_remesh_select_cells(
    vv_double vertices,
    vv_int cells,
    v_int cells_pmap,
    vv_int faces,
    v_int faces_pmap,
    v_double sizing,
    v_int cell_is_not_selected = {},
    vv_int edge_is_constrained = {},
    v_int vertex_is_constrained = {},
    int n_iterations = 1,
    int nb_neighbors_dim3 = 30,
    int nb_neighbors_dim2 = 6,
    bool check_triangulation = true)
{

    // we remove this after remeshing
    int max_cell_id = *std::max_element(cells_pmap.begin(), cells_pmap.end());
    // std::cout << "max cell id " << max_cell_id << std::endl;

    // cgal forms facet tags by s1 * 1000 + s2
    if (max_cell_id > 999)
        throw std::runtime_error("Maximum allowed cell ID is 999 (got " + std::to_string(max_cell_id) + ")");

    for (int i : cell_is_not_selected){
        int &cid = cells_pmap[i];
        if (cid > 0 && cid <= max_cell_id) // do not modify cell id 0
            cid += max_cell_id;
    }

    Tr tr;
    auto normal_points_into = build_triangulation(vertices, faces, cells, faces_pmap, cells_pmap, tr);
    if (check_triangulation)
        validate_triangulation(tr);

    // build vertex indices to Tr vertices map by hashing the actual coordinates to
    // make sure that the v2v is a valid mapping
    std::unordered_map<Tr::Point, int> p2i;
    p2i.reserve(vertices.size());
    for (std::size_t i = 0; i < vertices.size(); ++i)
        p2i.emplace(Tr::Point(vertices[i][0], vertices[i][1], vertices[i][2]), int(i));

    std::vector<Tr::Vertex_handle> v2v(vertices.size());
    for (Tr::Vertex_handle v : tr.finite_vertex_handles())
        v2v[p2i.at(tr.point(v))] = v;


    // construct edge_is_constrained_map
    using EdgePair = std::pair<Tr::Vertex_handle, Tr::Vertex_handle>;

    auto make_edge = [&](const v_int& e) -> EdgePair {
        if (e.size() != 2)
            throw std::invalid_argument("each edge must have exactly 2 vertex indices");
        Tr::Vertex_handle a = v2v.at(e[0]);   // throws std::out_of_range -> IndexError in Python
        Tr::Vertex_handle b = v2v.at(e[1]);
        return (b < a) ? EdgePair(b, a) : EdgePair(a, b);  // CGAL expects sorted pairs
    };


    // after build_triangulation, before building ecm/vcm
    // constrain all vertices and edges
    // const Cells_of_subdomain_pmap cell_selector{max_cell_id};
    // auto is_frozen = [&](Tr::Cell_handle c) { return c->subdomain_index() > max_cell_id; };
    // for (const Tr::Facet& f : tr.finite_facets()) {
    //     const Tr::Cell_handle c0 = f.first;
    //     const Tr::Cell_handle c1 = c0->neighbor(f.second);
    //     if (!((get(cell_selector, c0) && is_frozen(c1)) ||
    //           (get(cell_selector, c1) && is_frozen(c0)))
    //         )
    //         continue;
    //     const auto [a, b, c] = tr.vertices(f);
    //     vcs.insert({a, b, c});
    //     for (auto [u, w] : {std::pair{a, b}, std::pair{b, c}, std::pair{c, a}})
    //         ecs.insert(u < w ? EdgePair(u, w) : EdgePair(w, u));
    // }

    using EdgeSet = std::set<EdgePair>;
    EdgeSet ecs;
    if (!edge_is_constrained.empty()) {
        for (const auto& e : edge_is_constrained)
            ecs.insert(make_edge(e));
    }
    CGAL::Boolean_property_map<EdgeSet> ecm(ecs);

    // construct vertex_is_constrained_map
    using VertexSet = std::set<Tr::Vertex_handle>;
    VertexSet vcs;
    if (!vertex_is_constrained.empty()) {
        for (const auto& v : vertex_is_constrained)
            vcs.insert(v2v.at(v));
    }
    CGAL::Boolean_property_map<VertexSet> vcm(vcs);

    using FT = Tr::Geom_traits::FT;
    std::unordered_map<Tr::Vertex_handle, FT> size_map;
    for (Tr::Vertex_handle v : tr.finite_vertex_handles())
        size_map[v] = static_cast<FT>(sizing[v->info().original_id]);

    // for (int i = 0; i < tr.number_of_vertices(); i++)
    //     size_map[v2v[i]] = static_cast<FT>(sizing[i]);
    // if (size_map.size() != sizing.size())
    //     throw std::runtime_error("Duplicate points");

    std::unordered_set<Tr::Geom_traits::Point_3> size_map_dim_0;
    // auto midpt = tr.geom_traits().construct_midpoint_3_object();
    // for (EdgePair e : els)
    //     size_map_dim_0.insert(midpt(tr.point(e.first), tr.point(e.second)));

    CGAL::Precomputed_sizing_field<Tr> sizing_field(
        tr, size_map, size_map_dim_0, nb_neighbors_dim3, nb_neighbors_dim2
    );

    CGAL::tetrahedral_isotropic_remeshing(
        tr,
        sizing_field,
        CGAL::parameters::remesh_boundaries(true)
            .number_of_iterations(n_iterations)
            .vertex_is_constrained_map(vcm)
            // .facet_is_constrained_map(facet_pmap)
            .edge_is_constrained_map(ecm)
            .cell_is_selected_map(Cells_of_subdomain_pmap{max_cell_id})
    );

    using C3t3 = CGAL::Mesh_complex_3_in_triangulation_3<Tr, int, int>;
    C3t3 c3t3;
    // c3t3.set_triangulation(tr); // copies tr
    c3t3.triangulation().swap(tr);
    c3t3.rescan_after_load_of_triangulation();

    // undo the addition of `max_cell_id`
    for (Tr::Cell_handle c : c3t3.triangulation().finite_cell_handles()){
        int si = c->subdomain_index();
        if (si > max_cell_id)
            c->set_subdomain_index(si - max_cell_id);
    }
    // now some facets will be part of two cells with the same subdomain_index
    // These are facets that were added by CGAL because of the initial
    // relabeling of cells so remove them here
    for (Tr::Facet f : c3t3.triangulation().finite_facets())
    {
        if (!c3t3.is_in_complex(f))
            continue;
        Tr::Cell_handle c0 = f.first;
        Tr::Cell_handle c1 = c0->neighbor(f.second);
        if (c0->subdomain_index() == c1->subdomain_index())
            c3t3.remove_from_complex(f);
    }

    std::map<std::tuple<int,int,int>,int> updated_normal_map;
    for (auto kv : normal_points_into){
        auto k = kv.first;
        int v = kv.second; // normal points towards cell id
        int sid = get<0>(k); // patch
        int cmin = get<1>(k); // cell id
        int cmax = get<2>(k); // cell id

        // std::cout << "ENTRY: (" << sid << ", " << cmin << ", " << cmax << ") : " << v << std::endl;

        // subtract max_cell_id from any cell ids in the map
        int n_cmin = cmin > max_cell_id ? cmin - max_cell_id : cmin;
        int n_cmax = cmax > max_cell_id ? cmax - max_cell_id : cmax;
        int new_v = v > max_cell_id ? v - max_cell_id : v;
        // min/max could have changed
        auto [nmin,nmax] = std::minmax(n_cmin, n_cmax);

        std::tuple<int,int,int> new_key{sid, nmin, nmax};
        auto it = updated_normal_map.find(new_key);
        if (it != updated_normal_map.end()){ // key already inserted
            if (it->second != new_v)
                throw std::runtime_error("Tried to insert an existing key with a different value!");
            // std::cout << "  ---- key already in map ---- " << std::endl;
        }
        else {
            // std::cout << " >> inserting key (" << sid << ", " << nmin << ", " << nmax << ") : " << new_v << std::endl;
            updated_normal_map[new_key] = new_v;
        }
    }

    return c3t3_get_all<C3t3>(c3t3, updated_normal_map);
}
