from libcpp cimport bool as cppbool
from libcpp.vector cimport vector
import numpy as np
import numpy.typing as npt
cimport numpy as np

cdef extern from "graph_aux_non_manifold_vertices.cpp":
    cdef cppclass Umbrella:
        vector[size_t] faces # indices into the face range, belonging to this component
        cppbool closed

    cdef cppclass PinchedVertex:
        size_t vertex
        vector[Umbrella] umbrellas
        cppbool has_non_manifold_edge

cdef extern from "graph_aux_non_manifold_vertices.cpp" nogil:
    vector[PinchedVertex] find_pinched_vertices(
        vector[vector[size_t]] faces, size_t n_vertices, cppbool return_all
    ) except +


from collections import namedtuple

VertexUmbrella = namedtuple("Umbrella", ["faces", "is_closed"])
VertexWithUmbrella = namedtuple("VertexWithUmbrella", ["vertex", "umbrellas", "has_non_manifold_edge"])

cdef _from_PinchedVertex(PinchedVertex out):
    return VertexWithUmbrella(
        int(out.vertex),
        tuple(VertexUmbrella(np.array(i.faces,int), i.closed) for i in out.umbrellas),
        out.has_non_manifold_edge
    )

def non_manifold_vertices(faces: npt.ArrayLike, n_vertices: int, return_all: bool = False):
    cdef np.ndarray[size_t, ndim=2] cpp_f = np.ascontiguousarray(faces, dtype=np.uint64)
    cdef vector[PinchedVertex] out
    out = find_pinched_vertices(cpp_f, n_vertices, return_all)
    return [_from_PinchedVertex(i) for i in out]
