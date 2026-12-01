from libcpp cimport bool as cppbool
from libcpp.pair cimport pair
from libcpp.string cimport string
from libcpp.vector cimport vector
import numpy as np
import numpy.typing as npt
cimport numpy as np

cdef extern from "tetrahedral_remeshing_src.cpp" namespace "cortech":
    cdef cppclass VolumeMesh:
        vector[vector[float]] vertices
        vector[vector[int]] faces
        vector[vector[int]] cells

    # cdef cppclass VolumeMeshWithPMaps:
    #     vector[vector[float]] vertices
    #     vector[vector[int]] faces
    #     vector[vector[int]] cells
    #     vector[int] faces_pmap
    #     vector[int] cells_pmap

    cdef cppclass VolumeMeshWithPMapsAndID:
        vector[vector[double]] vertices
        vector[vector[int]] faces
        vector[vector[int]] cells
        vector[int] faces_pmap
        vector[int] cells_pmap
        vector[int] original_vertex_id

cdef extern from "tetrahedral_remeshing_src.cpp" nogil:
    VolumeMeshWithPMapsAndID tetrahedral_remeshing_remesh_uniform(
        vector[vector[double]] vertices,
        vector[vector[int]] cells,
        vector[int] cells_pmap,
        vector[vector[int]] faces,
        vector[int] faces_pmap,
        # string sizing_field_type,
        float target_edge_length,
        cppbool remesh_boundaries,
        int n_iterations,
        cppbool do_collapse,
        cppbool do_flip,
        cppbool do_split,
        unsigned long nb_smoothing_iterations,
        unsigned long nb_flip_smooth_iterations,
        cppbool check_triangulation,
    ) except +

    VolumeMeshWithPMapsAndID tetrahedral_remeshing_remesh_adaptive(
        vector[vector[double]] vertices,
        vector[vector[int]] cells,
        vector[int] cells_pmap,
        vector[vector[int]] faces,
        vector[int] faces_pmap,
        cppbool remesh_boundaries,
        int n_iterations,
        cppbool check_triangulation,
    ) except +

    VolumeMeshWithPMapsAndID tetrahedral_remeshing_remesh_protect_boundaries(
        vector[vector[double]] vertices,
        vector[vector[int]] cells,
        vector[int] cells_pmap,
        vector[vector[int]] faces,
        vector[int] faces_pmap,
        vector[double] sizing,
        vector[vector[int]] edge_is_constrained,
        int n_iterations,
        int nb_neighbors_dim3,
        int nb_neighbors_dim2,
        cppbool check_triangulation,
    ) except +

    VolumeMeshWithPMapsAndID tetrahedral_remeshing_remesh_protect_edges(
        vector[vector[double]] vertices,
        vector[vector[int]] cells,
        vector[int] cells_pmap,
        vector[vector[int]] faces,
        vector[int] faces_pmap,
        vector[double] sizing,
        vector[vector[int]] edge_is_constrained,
        vector[vector[int]] edge_is_protected,
        int n_iterations,
        int nb_neighbors_dim3,
        int nb_neighbors_dim2,
        cppbool check_triangulation,
    ) except +

    VolumeMeshWithPMapsAndID tetrahedral_remeshing_remesh_select_cells(
        vector[vector[double]] vertices,
        vector[vector[int]] cells,
        vector[int] cells_pmap,
        vector[vector[int]] faces,
        vector[int] faces_pmap,
        vector[double] sizing,
        vector[int] cell_is_not_selected,
        vector[vector[int]] edge_is_constrained,
        vector[int] vertex_is_constrained,
        int n_iterations,
        int nb_neighbors_dim3,
        int nb_neighbors_dim2,
        cppbool check_triangulation,
    ) except +

# cdef _from_VolumeMeshWithPMaps(VolumeMeshWithPMaps out):
#     v = np.array(out.vertices, dtype=float)
#     f = np.array(out.faces, dtype=int)
#     t = np.array(out.cells, dtype=int)
#     f_pmap = np.array(out.faces_pmap, dtype=int)
#     t_pmap = np.array(out.cells_pmap, dtype=int)
#     return v, f, t, f_pmap, t_pmap

cdef _from_VolumeMeshWithPMapsAndID(VolumeMeshWithPMapsAndID out):
    v = np.array(out.vertices, dtype=float)
    f = np.array(out.faces, dtype=int)
    t = np.array(out.cells, dtype=int)
    f_pmap = np.array(out.faces_pmap, dtype=int)
    c_pmap = np.array(out.cells_pmap, dtype=int)
    original_vertex_id = np.array(out.original_vertex_id, dtype=int)
    return v, f, t, f_pmap, c_pmap, original_vertex_id

cdef _to_c_arrays(vertices, cells, cells_pmap, faces=None, faces_pmap=None):
    # float64 is required; otherwise numerical problems arise and boundary
    # remeshing tends to fail!
    cdef np.ndarray[double, ndim=2] c_v = np.ascontiguousarray(vertices, dtype=np.float64)
    cdef np.ndarray[int, ndim=2] c_c = np.ascontiguousarray(cells, dtype=np.int32)
    cdef np.ndarray[int] c_cpmap = np.ascontiguousarray(cells_pmap, dtype=np.int32)
    cdef vector[vector[int]] c_f # empty, like {} in C++
    cdef vector[int] c_fpmap
    if faces is not None:
        c_f = np.asarray(faces, dtype=np.int32)
    if faces_pmap is not None:
        c_fpmap = np.asarray(faces_pmap, dtype=np.int32)
    return c_v, c_c, c_cpmap, c_f, c_fpmap

def remesh_uniform(
    vertices: npt.ArrayLike,
    cells: npt.ArrayLike,
    cells_pmap: npt.ArrayLike,
    faces: npt.ArrayLike | None = None,
    faces_pmap: npt.ArrayLike | None = None,
    # sizing_field_type: str = "uniform",
    target_edge_length: float = 1.0,
    remesh_boundaries: bool = True,
    n_iterations: int = 1,
    bool do_collapse = True,
    bool do_flip = True,
    bool do_split = True,
    int nb_smoothing_iterations = 1,
    int nb_flip_smooth_iterations = 3,
    check_triangulation: bool = True,
):
    c_v, c_c, c_cpmap, c_f, c_fpmap = _to_c_arrays(
        vertices, cells, cells_pmap, faces, faces_pmap
    )

    cdef VolumeMeshWithPMapsAndID out
    # cdef string cpp_sizing_field_type = sizing_field_type.encode() # to bytes

    out = tetrahedral_remeshing_remesh_uniform(
        c_v,
        c_c,
        c_cpmap,
        c_f,
        c_fpmap,
        # cpp_sizing_field_type,
        target_edge_length,
        remesh_boundaries,
        n_iterations,
        do_collapse,
        do_flip,
        do_split,
        nb_smoothing_iterations,
        nb_flip_smooth_iterations,
        check_triangulation,
    )
    return _from_VolumeMeshWithPMapsAndID(out)

def remesh_adaptive(
    vertices: npt.ArrayLike,
    cells: npt.ArrayLike,
    cells_pmap: npt.ArrayLike,
    faces: npt.ArrayLike | None = None,
    faces_pmap: npt.ArrayLike | None = None,
    remesh_boundaries: bool = True,
    n_iterations: int = 1,
    check_triangulation: bool = True,
):
    # float64 is required; otherwise numerical problems arise and boundary
    # remeshing tends to fail!
    cdef np.ndarray[double, ndim=2] cpp_v = np.ascontiguousarray(vertices, dtype=np.float64)
    cdef np.ndarray[int, ndim=2] cpp_c = np.ascontiguousarray(cells, dtype=np.int32)
    cdef np.ndarray[int] cpp_c_pmap = np.ascontiguousarray(cells_pmap, dtype=np.int32)
    cdef vector[vector[int]] cpp_f # empty, like {} in C++
    cdef vector[int] cpp_f_pmap
    if faces is not None:
        cpp_f = np.asarray(faces, dtype=np.int32)
    if faces_pmap is not None:
        cpp_f_pmap = np.asarray(faces_pmap, dtype=np.int32)
    cdef VolumeMeshWithPMapsAndID out

    out = tetrahedral_remeshing_remesh_adaptive(
        cpp_v,
        cpp_c,
        cpp_c_pmap,
        cpp_f,
        cpp_f_pmap,
        remesh_boundaries,
        n_iterations,
        check_triangulation,
    )
    return _from_VolumeMeshWithPMapsAndID(out)

def remesh_protect_boundaries(
    sizing: npt.ArrayLike,
    vertices: npt.ArrayLike,
    cells: npt.ArrayLike,
    cells_pmap: npt.ArrayLike | None = None,
    faces: npt.ArrayLike | None = None,
    faces_pmap: npt.ArrayLike | None = None,
    edge_is_constrained: npt.ArrayLike | None = None,
    n_iterations: int = 1,
    int nb_neighbors_dim3 = 30,
    int nb_neighbors_dim2 = 6,
    check_triangulation: bool = True,
):
    """Tetrahedral remeshing of interior cells and faces while protecting the
    boundary elements (i.e., they are not modified). The size criterion is
    specified as an array with one value per vertex giving the target edge
    length at that position.

    Outer boundary vertices, edges, and faces are constrained meaning that

        1. edges and faces cannot be flipped
        2. vertices cannot removed by collapse or relocated by smoothing

    Furthermore, the sizing field class will prevent vertices and midpoints of
    edges on the outer boundary from being split, thus effectively preventing
    the outer boundary from being modified.

    Parameters
    ----------
    sizing
        Array specifying a target edge length for each vertex.
    vertices
    cells
    cells_pmap
        Property map (subdomain index) of each cell (default is a map of all
        ones).
    nb_neighbors_dim3
        Number of nearest neighbors to search for and interpolate sizing field
        from for points in cells (and on faces which are not specified in
        `faces`).
    nb_neighbors_dim2
        Number of nearest neighbors to search for and interpolate sizing field
        from for points on explicitly specified faces.

    References
    ----------
    https://doc.cgal.org/latest/Tetrahedral_remeshing/group__PkgTetrahedralRemeshingRef.html#ga263775c52eeb483a86a16aeb9eb31af0


    """
    assert len(vertices) == len(sizing)
    cells_pmap = np.ones(len(cells), int) if cells_pmap is None else cells_pmap
    assert len(cells) == len(cells_pmap)
    assert n_iterations > 0
    assert nb_neighbors_dim3 > 0
    assert nb_neighbors_dim2 > 0

    # float64 is required; otherwise numerical problems arise and boundary
    # remeshing tends to fail!
    cdef np.ndarray[double, ndim=2] cpp_v = np.ascontiguousarray(vertices, dtype=np.float64)
    cdef np.ndarray[double] cpp_sizing = np.ascontiguousarray(sizing, dtype=np.float64)
    cdef np.ndarray[int, ndim=2] cpp_c = np.ascontiguousarray(cells, dtype=np.int32)
    cdef np.ndarray[int] cpp_c_pmap = np.ascontiguousarray(cells_pmap, dtype=np.int32)
    cdef vector[vector[int]] cpp_f # empty, like {} in C++
    cdef vector[int] cpp_f_pmap
    if faces is not None:
        cpp_f = np.asarray(faces, dtype=np.int32)
    if faces_pmap is not None:
        cpp_f_pmap = np.asarray(faces_pmap, dtype=np.int32)
    cdef vector[vector[int]] cpp_ecs # empty, like {} in C++
    if edge_is_constrained is not None:
        cpp_ecs = np.asarray(edge_is_constrained, dtype=np.int32)
    cdef VolumeMeshWithPMapsAndID out

    out = tetrahedral_remeshing_remesh_protect_boundaries(
        cpp_v,
        cpp_c,
        cpp_c_pmap,
        cpp_f,
        cpp_f_pmap,
        cpp_sizing,
        cpp_ecs,
        n_iterations,
        nb_neighbors_dim3,
        nb_neighbors_dim2,
        check_triangulation,
    )
    return _from_VolumeMeshWithPMapsAndID(out)

def remesh_protect_edges(
    sizing: npt.ArrayLike,
    vertices: npt.ArrayLike,
    cells: npt.ArrayLike,
    cells_pmap: npt.ArrayLike | None = None,
    faces: npt.ArrayLike | None = None,
    faces_pmap: npt.ArrayLike | None = None,
    edge_is_constrained: npt.ArrayLike | None = None,
    edge_is_protected: npt.ArrayLike | None = None,
    n_iterations: int = 1,
    int nb_neighbors_dim3 = 30,
    int nb_neighbors_dim2 = 6,
    check_triangulation: bool = True,
):
    """TTetrahedral remeshing of interior cells and faces while protecting the
    specified edges (i.e., preventing them from being modified). The size
    criterion is specified as an array with one value per vertex giving the
    target edge length at that position.

    Outer boundary vertices, edges, and faces are constrained meaning that

        1. edges and faces cannot be flipped
        2. vertices cannot removed by collapse or relocated by smoothing

    Furthermore, the sizing field class will prevent vertices and midpoints of
    edges on the outer boundary from being split, thus effectively preventing
    the outer boundary from being modified.

    Parameters
    ----------
    sizing
        Array specifying a target edge length for each vertex.
    vertices
    cells
    cells_pmap
        Property map (subdomain index) of each cell (default is a map of all
        ones).
    nb_neighbors_dim3
        Number of nearest neighbors to search for and interpolate sizing field
        from for points in cells (and on faces which are not specified in
        `faces`).
    nb_neighbors_dim2
        Number of nearest neighbors to search for and interpolate sizing field
        from for points on explicitly specified faces.

    References
    ----------
    https://doc.cgal.org/latest/Tetrahedral_remeshing/group__PkgTetrahedralRemeshingRef.html#ga263775c52eeb483a86a16aeb9eb31af0


    """
    assert len(vertices) == len(sizing)
    cells_pmap = np.ones(len(cells), int) if cells_pmap is None else cells_pmap
    assert len(cells) == len(cells_pmap)
    assert n_iterations > 0
    assert nb_neighbors_dim3 > 0
    assert nb_neighbors_dim2 > 0
    # faces = np.empty((0, 3), dtype=np.int32) if faces is None else faces
    # faces_pmap = np.empty(0, dtype=np.int32) if faces_pmap is None else faces_pmap
    # assert (len(faces) == len(faces_pmap)) or (faces.size == faces_pmap.size)
    # ecs = np.empty((0, 2), dtype=np.int32) if edge_is_constrained is None else edge_is_constrained
    # assert ecs.ndim == 2
    # els = np.empty((0, 2), dtype=np.int32) if edge_is_protected is None else edge_is_protected
    # assert els.ndim == 2

    # float64 is required; otherwise numerical problems arise and boundary
    # remeshing tends to fail!
    cdef np.ndarray[double, ndim=2] cpp_v = np.ascontiguousarray(vertices, dtype=np.float64)
    cdef np.ndarray[double] cpp_sizing = np.ascontiguousarray(sizing, dtype=np.float64)
    cdef np.ndarray[int, ndim=2] cpp_c = np.ascontiguousarray(cells, dtype=np.int32)
    cdef np.ndarray[int] cpp_c_pmap = np.ascontiguousarray(cells_pmap, dtype=np.int32)

    cdef vector[vector[int]] cpp_f # empty, like {} in C++
    cdef vector[int] cpp_f_pmap
    if faces is not None:
        cpp_f = np.asarray(faces, dtype=np.int32)
    if faces_pmap is not None:
        cpp_f_pmap = np.asarray(faces_pmap, dtype=np.int32)

    cdef vector[vector[int]] cpp_ecs # empty, like {} in C++
    cdef vector[vector[int]] cpp_els
    if edge_is_constrained is not None:
        cpp_ecs = np.asarray(edge_is_constrained, dtype=np.int32)
    if edge_is_protected is not None:
        cpp_els = np.asarray(edge_is_protected, dtype=np.int32)

    cdef VolumeMeshWithPMapsAndID out

    out = tetrahedral_remeshing_remesh_protect_edges(
        cpp_v,
        cpp_c,
        cpp_c_pmap,
        cpp_f,
        cpp_f_pmap,
        cpp_sizing,
        cpp_ecs,
        cpp_els,
        n_iterations,
        nb_neighbors_dim3,
        nb_neighbors_dim2,
        check_triangulation,
    )
    return _from_VolumeMeshWithPMapsAndID(out)


def remesh_select_cells(
    sizing: npt.ArrayLike,
    vertices: npt.ArrayLike,
    cells: npt.ArrayLike,
    cells_pmap: npt.ArrayLike | None = None,
    faces: npt.ArrayLike | None = None,
    faces_pmap: npt.ArrayLike | None = None,
    cell_is_not_selected: npt.ArrayLike | None = None,
    edge_is_constrained: npt.ArrayLike | None = None,
    vertex_is_constrained: npt.ArrayLike | None = None,
    n_iterations: int = 1,
    int nb_neighbors_dim3 = 30,
    int nb_neighbors_dim2 = 6,
    check_triangulation: bool = True,
):
    """TTetrahedral remeshing of interior cells and faces while protecting the
    specified edges (i.e., preventing them from being modified). The size
    criterion is specified as an array with one value per vertex giving the
    target edge length at that position.

    Outer boundary vertices, edges, and faces are constrained meaning that

        1. edges and faces cannot be flipped
        2. vertices cannot removed by collapse or relocated by smoothing

    Furthermore, the sizing field class will prevent vertices and midpoints of
    edges on the outer boundary from being split, thus effectively preventing
    the outer boundary from being modified.

    Parameters
    ----------
    sizing
        Array specifying a target edge length for each vertex.
    vertices
    cells
    cells_pmap
        Property map (subdomain index) of each cell (default is a map of all
        ones).
    nb_neighbors_dim3
        Number of nearest neighbors to search for and interpolate sizing field
        from for points in cells (and on faces which are not specified in
        `faces`).
    nb_neighbors_dim2
        Number of nearest neighbors to search for and interpolate sizing field
        from for points on explicitly specified faces.

    References
    ----------
    https://doc.cgal.org/latest/Tetrahedral_remeshing/group__PkgTetrahedralRemeshingRef.html#ga263775c52eeb483a86a16aeb9eb31af0


    """
    assert len(vertices) == len(sizing)
    cells_pmap = np.ones(len(cells), int) if cells_pmap is None else cells_pmap
    assert len(cells) == len(cells_pmap)
    assert n_iterations > 0
    assert nb_neighbors_dim3 > 0
    assert nb_neighbors_dim2 > 0

    # float64 is required; otherwise numerical problems arise and boundary
    # remeshing tends to fail!
    cdef np.ndarray[double, ndim=2] cpp_v = np.ascontiguousarray(vertices, dtype=np.float64)
    cdef np.ndarray[double] cpp_sizing = np.ascontiguousarray(sizing, dtype=np.float64)
    cdef np.ndarray[int, ndim=2] cpp_c = np.ascontiguousarray(cells, dtype=np.int32)
    cdef np.ndarray[int] cpp_c_pmap = np.ascontiguousarray(cells_pmap, dtype=np.int32)

    cdef vector[vector[int]] cpp_f # empty, like {} in C++
    if faces is not None:
        cpp_f = np.asarray(faces, dtype=np.int32)

    cdef vector[int] cpp_f_pmap
    if faces_pmap is not None:
        cpp_f_pmap = np.asarray(faces_pmap, dtype=np.int32)


    cdef vector[int] cpp_cns # empty, like {} in C++
    if cell_is_not_selected is not None:
        cpp_cns = np.asarray(cell_is_not_selected, dtype=np.int32)

    cdef vector[vector[int]] cpp_ecs # empty, like {} in C++
    if edge_is_constrained is not None:
        cpp_ecs = np.asarray(edge_is_constrained, dtype=np.int32)

    cdef vector[int] cpp_vcs # empty, like {} in C++
    if vertex_is_constrained is not None:
        cpp_vcs = np.asarray(vertex_is_constrained, dtype=np.int32)

    cdef VolumeMeshWithPMapsAndID out

    out = tetrahedral_remeshing_remesh_select_cells(
        cpp_v,
        cpp_c,
        cpp_c_pmap,
        cpp_f,
        cpp_f_pmap,
        cpp_sizing,
        cpp_cns,
        cpp_ecs,
        cpp_vcs,
        n_iterations,
        nb_neighbors_dim3,
        nb_neighbors_dim2,
        check_triangulation,
    )

    return _from_VolumeMeshWithPMapsAndID(out)
