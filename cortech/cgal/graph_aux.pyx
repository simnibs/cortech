from libcpp cimport bool as cppbool
from libcpp.pair cimport pair
from libcpp.vector cimport vector
import numpy as np
import numpy.typing as npt
cimport numpy as np

cdef extern from "graph_aux_non_manifold_vertices.cpp":
    cdef cppclass Umbrella:
        vector[long unsigned int] faces # indices into the face range, belonging to this component
        cppbool closed

    cdef cppclass PinchedVertex:
        long unsigned int vertex
        vector[Umbrella] umbrellas
        cppbool has_non_manifold_edge

cdef extern from "graph_aux_non_manifold_vertices.cpp" nogil:
    vector[PinchedVertex] find_pinched_vertices(
        vector[vector[long unsigned int]] faces, long unsigned int n_vertices, cppbool return_all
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


def non_manifold_vertices(faces, n_vertices: int, return_all: bool = False):
    cdef np.ndarray[long unsigned int, ndim=2] cpp_f = np.ascontiguousarray(faces, dtype=np.uint64)
    cdef vector[PinchedVertex] out
    out = find_pinched_vertices(cpp_f, n_vertices, return_all)
    return [_from_PinchedVertex(i) for i in out]
