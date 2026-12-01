from libcpp.vector cimport vector
import numpy as np
import numpy.typing as npt
cimport numpy as np

cdef extern from "utils_cpp_src.cpp":
    vector[int] map_values_from_source_to_target(vector[int],vector[int],vector[int]) except +
    vector[float] field_gradation(
        vector[vector[float]], vector[vector[unsigned int]], vector[float], float
    ) except +

def map_values(source: npt.ArrayLike, target: npt.ArrayLike, values: npt.ArrayLike):
    """Construct a `source` -> `target` map and apply to `values`, e.g.,

        source = [25,62,39]
        target = [0, 1, 2]
        values = [[25,62], [62,39]]

    will map `values` to [[0, 1], [1, 2]].
    """
    cdef np.ndarray[int] source_ = np.ascontiguousarray(source, dtype=np.int32)
    cdef np.ndarray[int] target_ = np.ascontiguousarray(target, dtype=np.int32)
    cdef np.ndarray[int] values_ = np.ascontiguousarray(values.ravel(), dtype=np.int32)
    out = map_values_from_source_to_target(source_, target_, values_)
    return np.array(out, dtype=int).reshape(values.shape)

def limit_gradient(vertices, cells, h, g):
    """

    Parameters
    ----------
    vertices
        Array of shape (n, 3) defining the vertex coordinates.
    cells
        Array of shape (m, 3) or (m, 4) defining triangles or tetrahedra, respectively.
    h :
        The array on which to apply gradient limiting.
    g :
        Gradation factor.

    Returns
    -------
    h with gradient limiting applied.
    """
    assert vertices.shape[1] == 3
    assert cells.shape[1] == 3 or cells.shape[1] == 4
    assert len(vertices) == len(h)
    assert g > 0.0

    cdef np.ndarray[float, ndim=2] cpp_v = np.ascontiguousarray(vertices, dtype=np.float32)
    cdef np.ndarray[unsigned int, ndim=2] cpp_c = np.ascontiguousarray(cells, dtype=np.uint32)
    cdef np.ndarray[float] cpp_h = np.ascontiguousarray(h, dtype=np.float32)
    cdef vector[float] out

    out = field_gradation(cpp_v, cpp_c, cpp_h, g)

    return np.array(out, dtype=float)
