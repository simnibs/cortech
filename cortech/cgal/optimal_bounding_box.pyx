from libcpp.vector cimport vector
import numpy as np
import numpy.typing as npt
cimport numpy as np

cdef extern from "optimal_bounding_box_src.cpp" namespace "cortech":
    cdef cppclass SurfaceMesh:
        vector[vector[double]] vertices
        vector[vector[int]] faces

cdef extern from "optimal_bounding_box_src.cpp" nogil:
    SurfaceMesh obb_oriented_bounding_box(vector[vector[double]] vertices) except +

cdef _from_SurfaceMesh(SurfaceMesh out):
    return np.array(out.vertices, float), np.array(out.faces, int)

def oriented_bounding_box(vertices: npt.ArrayLike):
    cdef np.ndarray[double, ndim=2] cpp_v = np.asarray(vertices, dtype=np.float64)
    cdef SurfaceMesh out
    out = obb_oriented_bounding_box(cpp_v)
    return _from_SurfaceMesh(out)