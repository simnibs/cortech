import itertools
import operator
from pathlib import Path
import warnings

import numpy as np
import numpy.typing as npt
import scipy.sparse
from scipy.spatial import KDTree

from cortech.cgal import aabb_tree, alpha_wrap_3, boost_graph
import cortech.cgal.polygon_mesh_processing as pmp
import cortech.cgal.surface_mesh_segmentation as ss
import cortech.cgal.surface_mesh_simplification as sms
import cortech.cgal.surface_mesh_skeletonization as smskel
import cortech.cgal.convex_hull_3
from cortech.cgal.optimal_bounding_box import oriented_bounding_box

from cortech.constants import Curvature
from cortech.data import ElementData
import cortech.freesurfer
import cortech.graph
import cortech.utils
from cortech.utils import _ensure_array_is_index


def _roll_min_to_first_position_along_axis_1(f: npt.ArrayLike):
    """Roll the array over axis 1 so that the minimum index in each row
    appears first. Thus, the winding of each face is unchanged.

    """
    f = np.asarray(f)
    n,m = f.shape
    shift = (np.arange(m)[None] + f.argmin(1)[:, None]) % m
    return f[np.arange(n)[:, None], shift]

def _merge_two_surfaces(s0, s1):
    """

    """
    vertices = np.concat((s0.vertices, s1.vertices))
    faces = np.concat((s0.faces, s0.n_vertices + s1.faces))

    # Merge data
    face_id = np.concat((s0.face_id, s1.face_id))

    vd = {}
    keys = set(s0.data.vertex.keys()).union(set(s1.data.vertex.keys()))
    for k in keys:
        in_s0 = k in s0.data.vertex
        in_s1 = k in s1.data.vertex
        if in_s0 and in_s1:
            vd[k] = np.concat((s0.data.vertex[k], s1.data.vertex[k]))
        elif in_s0:
            v = s0.data.vertex[k]
            if v.ndim > 1:
                nans = np.full((s1.n_vertices, *v.shape[1:]), np.nan)
            else:
                nans = np.full(s1.n_vertices, np.nan)
            vd[k] = np.concat((v, nans))
        elif in_s1:
            v = s1.data.vertex[k]
            if v.ndim > 1:
                nans = np.full((s0.n_vertices, *v.shape[1:]), np.nan)
            else:
                nans = np.full(s0.n_vertices, np.nan)
            vd[k] = np.concat((nans, v))

    fd = {}
    keys = set(s0.data.face.keys()).union(set(s1.data.face.keys()))
    for k in keys:
        in_s0 = k in s0.data.face
        in_s1 = k in s1.data.face
        if in_s0 and in_s1:
            fd[k] = np.concat((s0.data.face[k], s1.data.face[k]))
        elif in_s0:
            v = s0.data.face[k]
            if v.ndim > 1:
                nans = np.full((s1.n_faces, *v.shape[1:]), np.nan)
            else:
                nans = np.full(s1.n_faces, np.nan)
            fd[k] = np.concat((v, nans))
        elif in_s1:
            v = s1.data.face[k]
            if v.ndim > 1:
                nans = np.full((s0.n_faces, *v.shape[1:]), np.nan)
            else:
                nans = np.full(s0.n_faces, np.nan)
            fd[k] = np.concat((nans, v))

    return s0.new(vertices, faces, face_id=face_id, vertex_data=vd, face_data=fd)

def merge(*surfaces):
    """Merge a number of surfaces by concatenating their vertices and faces and
    updating the latter accordingly. Vertex and face data are concatenated as
    well.

    NOTE
    If two surfaces contain vertices with identical coordinates, then these are
    currently *not* merged! However, `merge_duplicate_points` can be used for
    this purpose on the output.

    Parameters
    ----------

    """
    if len(surfaces) == 1:
        return surfaces[0]
    out = _merge_two_surfaces(surfaces[0], surfaces[1])
    for s in surfaces[2:]:
        out = _merge_two_surfaces(out, s)
    return out

class InvalidTopologyError(ValueError):
    pass

def make_manifold_surface_if_possible(vertices, faces, **kwargs):
    """Try to construct a ManifoldSurface from `vertices` and `faces`. If the
    topology of `faces` is not manifold, a NonManifoldSurface will be returned.
    """
    try:
        return ManifoldSurface(vertices, faces, **kwargs)
    except InvalidTopologyError:
        return NonManifoldSurface(vertices, faces, **kwargs)

class TriangulationData:
    def __init__(
        self,
        vertex: dict | ElementData | None = None,
        face: dict | ElementData | None = None,
    ):
        match vertex:
            case None:
                self.vertex = ElementData()
            case ElementData():
                self.vertex = vertex
            case dict():
                self.vertex = ElementData(vertex)
            case _:
                raise ValueError()

        match face:
            case None:
                self.face = ElementData()
            case ElementData():
                self.face = face
            case dict():
                self.face = ElementData(face)
            case _:
                raise ValueError()
        self.fields = ["vertex", "face"]

    def __str__(self):
        s = "\033[1mVertex data\033[0m\n" + str(self.vertex) + "\n\n"
        s += "\033[1mFace data\033[0m\n" + str(self.face)
        return s

    def __repr__(self):
        s = "\033[1mVertex data\033[0m\n" + repr(self.vertex) + "\n\n"
        s += "\033[1mFace data\033[0m\n" + repr(self.face)
        return s


# class Vertices(np.ndarray):
#     def __init__(self, coords, data = None):
#         super().__init__()
#         self.coords = coords
#         self.data = data

#     @property
#     def coords(self):
#         return self._coords

#     @coords.setter
#     def coords(self, value):
#         value = np.atleast_2d(value)
#         assert value.ndim == 2
#         self._coords = value
#         self.n, self.dim = value.shape

#     def __array__(self):
#         return self.coords


# class Vertices:
#     def __init__(self, coords, data = None, ):
#         self.coords = coords

#     @property
#     def coords(self):
#         return self._coords

#     @coords.setter
#     def coords(self, value):
#         value = np.atleast_2d(value)
#         assert value.ndim == 2
#         self._coords = value
#         self.n, self.dim = value.shape

#     def __array__(self):
#         return self.coords


# class Faces:


class NonManifoldSurface:
    def __init__(
        self,
        vertices: npt.NDArray,
        faces: npt.NDArray,
        *,

        edge_pairs: npt.NDArray | None = None,
        face_id: npt.ArrayLike | int | None = None,
        vertex_data: ElementData | dict | None = None,
        face_data: ElementData | dict | None = None,
    ):
        """Class for representing a triangulated, possibly non-manifold
        (in a topological sense) surface.
        """
        self.vertices = vertices
        self.faces = faces

        self.edge_pairs = (
            np.array([[1, 2], [2, 0], [0, 1]], dtype=self.faces.dtype)
            if edge_pairs is None
            else edge_pairs
        )
        # because we know that the vertices are(0,1,2)
        self.opposing_vertex = 3 - self.edge_pairs.sum(1)

        self.face_id = face_id

        vertex_data = ElementData(vertex_data, self.n_vertices)
        face_data = ElementData(face_data, self.n_faces)
        self.data = TriangulationData(vertex_data, face_data)

        self._edge_dtype = np.dtype([(f"v{i}", self.faces.dtype) for i in range(2)])
        self._face_dtype = np.dtype([(f"v{i}", self.faces.dtype) for i in range(3)])

    # Properties

    @property
    def face_id(self):
        return self._face_id

    @face_id.setter
    def face_id(self, value):
        value = np.asarray(value) if isinstance(value, (list, tuple)) else value
        if value is None:
            self._face_id = np.full(self.n_faces, 0)
        elif isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.integer):
            assert len(value) == self.n_faces and value.ndim == 1
            self._face_id = np.asarray(value)
        elif np.issubdtype(type(value), np.integer):
            self._face_id = np.full(self.n_faces, value)
        else:
            raise ValueError(f"Invalid face_id ({value})")

    @property
    def faces(self):
        return self._faces

    @faces.setter
    def faces(self, value):
        value = np.atleast_2d(np.asarray(value)).astype(int)
        assert value.ndim == 2
        self._faces = value
        self.n_faces, self.vertices_per_face = value.shape
        self.nf = self.n_faces

        self._edge_dtype = np.dtype([(f"v{i}", value.dtype) for i in range(2)])
        self._face_dtype = np.dtype([(f"v{i}", value.dtype) for i in range(3)])

    @property
    def vertices(self):
        return self._vertices

    @vertices.setter
    def vertices(self, value):
        value = np.atleast_2d(np.asarray(value))
        assert value.ndim == 2
        self._vertices = value
        self.n_vertices, self.n_dim = value.shape
        self.nv = self.n_vertices

    # Methods

    def __repr__(self):
        out = f"{str(type(self))}\n"
        out += f"\033[1m# vertices\033[0m     {self.n_vertices:12d}\n"
        out += f"\033[1m# faces\033[0m        {self.n_faces:12d}\n\n"
        out += repr(self.data)
        return out

    def _check_face_id(self, face_id: npt.ArrayLike | None):
        """Check validity of `face_id`."""
        face_id = self.face_id if face_id is None else np.asarray(face_id)
        assert len(face_id) == self.n_faces and face_id.ndim == 1
        return face_id

    def mesh(self, faces: npt.NDArray | None = None):
        """For each face, index into `self.vertices` and return an array with
        vertex coordinates for each face, i.e., (n_faces, n_vertices_per_face, 3).
        """
        f = self.faces if faces is None else self.faces[faces]
        return self.vertices[f]

    def adjacency_matrix(self, connectivity="vertex", include_self: bool = False):
        """Assemble the adjacency matrix for vertices or faces."""

        match connectivity:
            case "vertex":
                row_ind = np.concat(
                    [self.faces[:, i] for p in self.edge_pairs for i in p]
                )
                col_ind = np.concat(
                    [self.faces[:, i] for p in self.edge_pairs for i in p[::-1]]
                )
                data = np.ones_like(row_ind)
                shape = (self.n_vertices, self.n_vertices)
            case "face":
                # uc: number of occurrences of each edge
                # uc == 1 is a border edge
                # uc == 2 is a manifold edge
                # uc > 2 is a non-manifold edge (part of more than two faces)
                # ui : provides an index for each unique edge
                edges = self.edges(sort_axis_1=True)  # e.g., (1,0) and (0,1) -> (0,1)
                _, ui, uc = np.unique(
                    edges, axis=0, return_inverse=True, return_counts=True
                )
                faces_enum = np.broadcast_to(
                    np.arange(self.n_faces)[:, None], self.faces.shape
                ).ravel()
                shape = (self.n_faces, self.n_faces)
                row_ind = []
                col_ind = []
                for count in np.unique(uc):
                    if count == 1:
                        # we can ignore border edges as these do not connect any faces
                        continue
                    # we can ignore border edges as these do not connect any faces
                    selected = np.flatnonzero(uc[ui] == count)

                    # sort edges so that when applying to faces_enum, faces that
                    # shared a particular edge will be next to each other.
                    s = ui[selected].argsort()

                    pairs = list(itertools.combinations(range(count), 2))
                    face_edges = faces_enum[selected][s].reshape(-1, count)
                    face_pairs = face_edges[:,pairs]
                    row_ind.append(face_pairs.ravel())
                    col_ind.append(face_pairs[..., ::-1].ravel())

                row_ind = np.concat(row_ind)
                col_ind = np.concat(col_ind)
                data = np.ones(row_ind.size)
            case _:
                raise ValueError(f"Invalid `connectivity` (got {connectivity})")

        A = scipy.sparse.csr_array((data, (row_ind, col_ind)), shape)
        if include_self:
            A = A.tolil()
            A.setdiag(1)
            A = A.tocsr()
        A.sum_duplicates()  # ensure canonical format
        A.data[:] = 1

        return A

    def face_adjacency_matrix(self, include_self=False):
        return self.adjacency_matrix("face", include_self)

    def vertex_adjacency_matrix(self, include_self=False):
        return self.adjacency_matrix("vertex", include_self)

    def autorefine(self, apply_iterative_snap_rounding: bool = True, n_iter: int = 5):
        (v, f), _, _ = pmp.autorefine_triangle_soup(
            self.vertices, self.faces, apply_iterative_snap_rounding, n_iter
        )
        return self.new(v, f)

    def corefine(
        self,
        other: "NonManifoldSurface",
        apply_iterative_snap_rounding: bool = True,
        n_iter: int = 5
    ):
        co_self, co_other, e_self, e_other = pmp.corefine_triangle_soup(
            self.vertices,
            self.faces,
            other.vertices,
            other.faces,
            self.face_id,
            other.face_id,
            apply_iterative_snap_rounding,
            n_iter
        )
        out = (
            self.new(
                co_self[0],
                co_self[1],
                face_id=co_self[2],
                vertex_data=dict(original_id=co_self[3]),
                face_data=dict(original_id=co_self[4]),
            ),
            other.new(
                co_other[0],
                co_other[1],
                face_id=co_other[2],
                vertex_data=dict(original_id=co_other[3]),
                face_data=dict(original_id=co_other[4]),
            ),
        )
        return out + (e_self, e_other)

    def bounding_box(self):
        return np.stack((self.vertices.min(0), self.vertices.max(0)))

    def canonicalize_winding(self, inplace: bool = False):
        """Canonicalize the winding of the faces by circular shifting the
        indices so that the smallest index is in the first position. For
        example a face with indices [1,0,2] becomes [0,2,1] whereas sorting
        would (generally might) change the winding and make it [0,1,2].
        """
        f = _roll_min_to_first_position_along_axis_1(self.faces)
        if inplace:
            self.faces = f
            return self
        else:
            self.new(faces=f, keep_face_data=True, keep_face_id=True, keep_vertex_data=True)

    def circumsphere(self, indices=None, return_radius: bool = True):
        """Implements the following formulae from [1]

                |                                                           |
                | |c-a|^2 [(b-a)x(c-a)]x(b-a) + |b-a|^2 (c-a)x[(b-a)x(c-a)] |
                |                                                           |
            r = -------------------------------------------------------------
                                    2 | (b-a)x(c-a) |^2

                    |c-a|^2 [(b-a)x(c-a)]x(b-a) + |b-a|^2 (c-a)x[(b-a)x(c-a)]
            c = a + ---------------------------------------------------------
                                    2 | (b-a)x(c-a) |^2

        Returns
        -------
        center
            Center of the circumsphere.
        radius
            Radius of the circumsphere.

        References
        ----------
        [1] https://ics.uci.edu/~eppstein/junkyard/circumcenter.html
        """
        m = self.mesh()
        if indices is None:
            indices = slice(None, None)
        a = m[indices, 0]
        ba = m[indices, 1] - a
        ca = m[indices, 2] - a

        ba_ca = np.linalg.cross(ba, ca)
        num1 = np.vecdot(ca, ca, keepdims=True) * np.linalg.cross(ba_ca, ba)
        num2 = np.vecdot(ba, ba, keepdims=True) * np.linalg.cross(ca, ba_ca)
        num = num1 + num2
        denom = 2 * np.vecdot(ba_ca, ba_ca, keepdims=True)

        center = a + (num1 + num2) / denom
        if return_radius:
            radius = np.linalg.norm(num, axis=-1) / denom.squeeze()

        return (center, radius) if return_radius else center

    def clear_data(self):
        """Clear all face and vertex data."""
        self.clear_face_data()
        self.clear_vertex_data()

    def clear_face_data(self):
        """Clear all face data."""
        self.data.face = ElementData(n=self.n_faces)

    def clear_vertex_data(self):
        """Clear all vertex data."""
        self.data.vertex = ElementData(n=self.n_vertices)

    def convex_hull(self):
        """Return a triangulation of the convex hull."""
        v, f = cortech.cgal.convex_hull_3.convex_hull(self.vertices)
        return self.new(v, f)

    def copy(self):
        return self.new()

    def degenerate_edges(self, return_index: bool = False):
        """Return edges that are topologically degenerate, i.e., which have
        less than two unique vertex indices.

        """
        edges = self.edges()
        is_degenerate = edges[:, 0] == edges[:, 1]
        if return_index:
            return np.flatnonzero(is_degenerate)
        else:
            return is_degenerate

    def degenerate_faces(self, return_index: bool = False):
        """Return faces that are topologically degenerate, i.e., which have
        less than three unique vertex indices.

        """
        is_degenerate = np.diff(np.sort(self.faces, 1), axis=1).min(1) == 0
        if return_index:
            return np.flatnonzero(is_degenerate)
        else:
            return is_degenerate

    def detect_sharp_edges(
        self, angle: float = 60.0, return_unique_edges: bool = True,
    ):
        """Return edges whose face pairs form a dihedral angle larger than
        `angle`, i.e., where the normals deviate by more than `angle`.

        Note that, different from the `detect_sharp_edges` method of
        ManifoldSurface, this method does not consider border edges as sharp
        edges.

        Parameters
        ----------
        angle : float
            The dihedral angle (formed by the two faces of an edge) above which
            an edge is considered sharp.

        Returns
        -------
        edges
            Array of shape (n, 2) containing the


        """
        plc = cortech.merge(
            *[self.select_faces(self.face_id == i) for i in np.unique(self.face_id)]
        )
        dh_angles, edges = plc.dihedral_angles(return_edges=True)
        sharp_edges = plc.data.vertex["original_id"][edges[dh_angles > angle]]
        if return_unique_edges:
            sharp_edges = np.unique(np.sort(sharp_edges, 1),axis=0)
        return sharp_edges

    def diagonal_length(self):
        """Length of the diagonal of the bounding box."""
        return np.linalg.norm(np.diff(self.bounding_box(), axis=0))

    def dihedral_angles(self, *, return_edges: bool = False, return_faces: bool = False):
        A = self.face_adjacency_matrix().tocoo()
        n = self.face_normals()
        angles = np.acos(np.clip(np.sum(n[A.row] * n[A.col], 1), -1.0, 1.0))
        angles = np.rad2deg(angles)
        if return_edges or return_faces:
            out = (angles,)
            fp = np.stack((A.row, A.col), axis=-1)
            if return_edges:
                f2e = self.faces_to_edges()
                e_per_f = np.sort(f2e[fp].reshape(-1,6),1) # 3 edges per face
                is_shared = np.diff(e_per_f, axis=1) == 0
                assert np.all(is_shared.sum(1) == 1)
                e = self.edges(unique=True)[e_per_f[:,:-1][is_shared]]
                out += (e,)
            if return_faces:
                out += (fp,)
            return out
        else:
            return angles

    def do_intersect(self, other: "NonManifoldSurface") -> bool:
        """Return True if there exists a face in `self` and a face in `other`
        which interesects. Otherwise, return False.

        Parameters
        ----------
        other : cortech.Surface

        Returns
        -------
        True if any intersections exist, else False.
        """
        return pmp.do_intersect(self.vertices, self.faces, other.vertices, other.faces)

    def does_not_self_intersect(self):
        """Check whether the surface does *not* contain self-intersections."""
        return not self.does_self_intersect()

    def does_self_intersect(self):
        """Check whether the surface contains self-intersections."""
        return pmp.does_triangle_soup_self_intersect(self.vertices, self.faces)

    def duplicate_non_manifold_edges(self, pass_original_id: bool = False):
        """Duplicate non-manifold edges, e.g., edges which is shared by more
        than two faces.

        disconnect
            If True, all the surface will be split at all non-manifold edges,
            e.g., if an edge occurs three times, then it will be duplicated
            such that the three faces that share this edge will be fully
            disconnected. If False, an edge an will only be duplicated enough
            to make it manifold (of degree two).

        """
        v, f = pmp.duplicate_non_manifold_edges_in_polygon_soup(
            self.vertices, self.faces
        )

        # new vertices are pushed back to the input array
        vid = np.arange(len(v))
        distance, index = KDTree(v[:self.nv]).query(v[self.nv:])
        assert np.allclose(distance, 0.0)
        vid[self.n_vertices:] = index
        vid = self.data.vertex["original_id"][vid] if pass_original_id else vid
        vd = dict(original_id=vid)

        return self.new(
            v, f, make_manifold=True, vertex_data=vd, keep_face_id=True, keep_face_data=True
        )

    # def split_at_non_manifold_edges(self, duplicate_non_manifold_vertices: bool = False):

    #     """Duplicate non-manifold edges (i.e., those with degree > 2).

    #     Returns
    #     -------
    #     ManifoldSurface with the non-manifold vertices duplicated.
    #     """
    #     # vertex indices are 0, ..., n_vertices-1 so self.edges == inverse indices
    #     edges = self.edges(sort_axis_1=True).view(self._edge_dtype)
    #     face_idx = np.repeat(self.face_range(), 3)
    #     ue, ui, uc = np.unique(edges, return_inverse=True, return_counts=True)

    #     nm_edge_idx = np.flatnonzero(uc>2)
    #     # number of new edges is the total number of duplicates minus the unique
    #     # number of edges with a duplicate since we keep the first occurrence
    #     n_new_e = uc[nm_edge_idx].sum() - nm_edge_idx.size
    #     n_new_v = 2 * n_new_e # two vertices per edge

    #     nmei_in_edges1d = np.flatnonzero(np.isin(edges, ue[nm_edge_idx]))
    #     # ui is the index of the *first* occurrence of each non-manifold edge. We
    #     # keep this and duplicate the remaining
    #     _, ui = np.unique(edges[nmei_in_edges1d], return_index=True)

    #     e2dup_idx = np.setdiff1d(np.arange(nmei_in_edges1d.size), ui)
    #     idx2dup_in_edges1d = nmei_in_edges1d[e2dup_idx]
    #     idx2dup_in_faces = face_idx[idx2dup_in_edges1d]
    #     # e.g., from (flattened) [[90,92], [77,78], [77,78], ...]
    #     vi2dup_old = edges[idx2dup_in_edges1d].view(self.faces.dtype)
    #     vi2dup_old_flat = vi2dup_old.ravel()
    #     # to [7475, 7476, 7477, 7478, 7479, 7480, ...]
    #     vi2dup_new = np.arange(self.n_vertices, self.n_vertices + n_new_v)

    #     new_v = np.concat(
    #         (self.vertices, np.atleast_2d(self.vertices[vi2dup_old_flat])),
    #         axis=0)

    #     new_f = self.faces.copy()
    #     x = new_f[idx2dup_in_faces]
    #     arr = -np.ones_like(vi2dup_old)
    #     col = np.zeros(len(edges),int)
    #     rows = []
    #     cols = []
    #     for j in range(2):
    #         for i in range(3):
    #             m = np.flatnonzero(x[:, i] == vi2dup_old[:,j])
    #             rows.append(m)
    #             cols.append(np.full(m.size, i))
    #             arr[m, col[m]] = x[m,i]
    #             col[m] += 1
    #     rows = np.concat(rows)
    #     cols = np.concat(cols)
    #     s = np.argsort(rows)
    #     rows = rows[s]
    #     cols = cols[s]
    #     assert -1 not in arr # exactly one edge per face
    #     x[rows,cols] = vi2dup_new
    #     new_f[idx2dup_in_faces] = x

    #     vd = {k: np.concat((v, v[vi2dup_old_flat])) for k,v in self.data.vertex.items()}
    #     vd["original_id"] = np.concat((np.arange(self.n_vertices), vi2dup_old_flat))


    #     return self.new(
    #         new_v, new_f, vertex_data=vd, keep_face_id=True, keep_face_data=True
    #     )

    def duplicate_non_manifold_vertices(self, pass_original_id: bool = False):
        """Duplicate non-manifold vertices, i.e., vertices that are "pinched".

        Parameters
        ----------
        mark_non_manifold: bool
            If True, add a vertex data field `non_manifold` that is True, if
            the vertex was duplicated or is a duplicate.


        """
        v, f, vid, _ = pmp.duplicate_non_manifold_vertices(self.vertices, self.faces)

        # new vertices are pushed back to the input array
        vid = np.arange(len(v))
        distance, index = KDTree(v[:self.nv]).query(v[self.nv:])
        assert np.allclose(distance, 0.0)
        vid[self.n_vertices:] = index
        vid = self.data.vertex["original_id"][vid] if pass_original_id else vid
        vd = dict(original_id=vid)

        return self.new(v, f, vertex_data=vd, keep_face_id=True, keep_face_data=True)

    def edges(
        self,
        select: npt.ArrayLike | None = None,
        unique: bool = False,
        sort_axis_0: bool = False,
        sort_axis_1: bool = False,
        retain_edge_order: bool = True,
    ):
        """Return the indices of vertex pairs making up the edges of the faces.

        Parameters
        ----------
        select :
            Indices of the faces for which to return the edges (by default, all
            faces).
        unique : bool
            Return only unique edges. Implies `sort_axis_1=True`.
        sort_axis_0 : bool
            If True, sort edges along this axis. Implies `sort_axis_1=True`.
        sort_axis_1 : bool
            If True, sort edges along this axis.
        retain_edge_order : bool
            If True, unique edges are not sorted (which they would be by
            default when using np.unique). Only applies if `unique=True`.

        Returns
        -------
        edges
            An array of shape (n_edges, 2). This can be reshaped into
            (-1, 3, 2) where the ith row corresponds to the edges for the ith
            face.
        """
        # force sorting of axis 1
        sort_axis_1 = unique or sort_axis_0 or sort_axis_1

        faces = self.faces if select is None else self.faces[np.asarray(select)]
        edges = faces[:, self.edge_pairs]
        edges = edges.reshape((-1, 2))
        edges = np.sort(edges, axis=1) if sort_axis_1 else edges
        if unique:
            u, uidx, uinv = np.unique(edges, True, True, axis=0)
            if retain_edge_order:
                enumerated_edges = uidx.argsort().argsort()[uinv]
                edges = edges[np.unique(enumerated_edges, True)[1]]
            else:
                edges = u
        else:
            if sort_axis_0:
                s0 = edges[:, 1].argsort()
                s1 = edges[s0, 0].argsort(stable=True)
                edges = edges[s0[s1]]
        return edges

    def edge_vectors(self, edges: npt.ArrayLike | None = None):
        """Return the edge vectors for `edges` which is an (n, 2) array of
        vertex indices. The edge vectors point from edges[:, 0] to edges[:, 1].

        Parameters
        ----------
        edges :
            Array of shape (..., 2) where the last dimension contains vertex
            indices forming an edge (by default, all edges).

        Returns
        -------
        """
        e = self.edges() if edges is None else np.asarray(edges)
        edge_mesh = self.vertices[e]  # (n_edges, coords)
        return np.diff(edge_mesh, axis=-2).squeeze()

    def edges_norm(self, edges: npt.NDArray | None = None):  # , unique: bool = False
        """Returns the norm (length) of the vectors formed by `edges`.

        Parameters
        ----------
        edges
            Array of shape (..., 2) where the last dimension contains vertex
            indices forming an edge (by default, all edges).

        Returns
        -------
        edge norms
        """
        ev = self.edge_vectors(edges)  # ([n_edges,] 2)
        return np.linalg.norm(ev, axis=-1)

    def expand_face_selection(self, select: npt.ArrayLike, k: int = 1):
        """Expand a selection of faces by the kth ring neighborhood."""
        return self.expand_selection(select, k, "face")

    def expand_selection(
        self, select: npt.ArrayLike, k: int = 1, connectivity: str = "vertex"
    ):
        select = np.asarray(select)
        if input_is_bool := select.dtype == bool:
            select = np.flatnonzero(select)
        select = np.atleast_2d(select)

        expand = self.k_ring_neighbors(select, k, connectivity=connectivity)[0][0]

        if input_is_bool:
            match connectivity:
                case "vertex":
                    n = self.n_vertices
                case "face":
                    n = self.n_faces
            expand_as_bool = np.zeros(n, bool)
            expand_as_bool[expand] = True
            return expand_as_bool
        else:
            return expand

    def expand_vertex_selection(self, select: npt.ArrayLike, k: int = 1):
        """Expand a selection of vertices by the kth ring neighborhood."""
        return self.expand_selection(select, k, "vertex")

    def face_centers(self, select=None):
        """Return the center of each face.

        Parameters
        ----------
        select :
            Indices or boolean mask of faces for which to calculate centers (by
            default, all faces).

        """
        return self.mesh(select).mean(-2)

    def face_areas(self, select: npt.ArrayLike | None = None):
        """Return the area of each face.

        Parameters
        ----------
        select :
            Indices or boolean mask of faces for which to calculate area (by
            default, all faces).

        """
        return 0.5 * np.linalg.norm(self._face_normals_unnormalized(select), axis=1)

    def _face_normals_unnormalized(self, select: npt.ArrayLike | None = None):
        m = self.mesh(select)
        return np.cross(m[:, 1] - m[:, 0], m[:, 2] - m[:, 0]).astype(float)

    def face_normals(self, select: npt.NDArray | None = None):
        """Compute normal vectors for each face in the mesh.

        PARAMETERS
        ----------
        select : ndarray
            A subset of the faces for which to calculate the normals (default
            is all faces).

        RETURNS
        ----------
        face_normals : ndarray
            Normal vectors of each face.
        """
        tnormals = self._face_normals_unnormalized(select)
        tnormals /= np.linalg.norm(tnormals, axis=1, keepdims=True)
        return tnormals

    def face_range(self):
        """Return an array [0, 1, ..., self.n_faces -1]."""
        return np.arange(self.n_faces)

    def face_selection_to_vertex_selection(self, select: npt.ArrayLike):
        """Get the (unique) vertex indices corresponding to the faces in
        `select`.

        Parameters
        ----------
        select
            Indices or boolean mask of selected faces.

        """
        return np.unique(self.faces[select])

    def faces_to_edges(self, retain_edge_order: bool = True):
        """Compute a mapping of faces to unique edges."""
        # if not unique:
        #     return np.arange(3*self.n_faces).reshape(-1, 3)

        e = self.edges(sort_axis_1=True)
        _, uidx, uinv = np.unique(e, axis=0, return_index=True, return_inverse=True)
        uinv = uinv.reshape(-1, 3)
        if retain_edge_order:
            # double argsort remaps uidx to (0, ..., len(uidx)), e.g.,
            #             argsort           argsort
            #   5 7 0 2 1  ---->  2 4 3 0 1  ---->  3 4 0 2 1
            uidx_remap = uidx.argsort().argsort()
            return uidx_remap[uinv]
        else:
            return uinv

    def find_border_edges(self):
        return self.find_edges_with_degree(1)

    def find_edges_with_degree(self, degree: int, condition = operator.eq):
        """Find unique edges with the desired degree.

        Parameters
        ----------
        degree

        condition
            Uses condition(counts, degree) to identify which edges to return.

        """
        edges = self.edges()
        _, ui, uc = np.unique(np.sort(edges, -1), return_index=True, return_counts=True, axis=0)
        return edges[ui[condition(uc, degree)]]

    def find_patch_edges(
        self,
        patches: npt.ArrayLike | None = None,
        face_id: npt.ArrayLike | None = None,
    ):
        """Find the edges separating different patches. By default, patches are
        defined by `self.face_id`

        Parameters
        ----------
        patches:
            Only consider these patches.
        face_id
            The ID of each face. If None, then the internal `face_id` map is
            used.

        """
        has_patch = patches is not None
        face_id = self._check_face_id(face_id)

        A = self.adjacency_matrix("face")
        if has_patch:
            patch_faces = np.flatnonzero(np.isin(face_id, patches))
            A = A[patch_faces][:, patch_faces]
        A = A.tocoo()

        row = patch_faces[A.row] if has_patch else A.row
        col = patch_faces[A.col] if has_patch else A.col

        polyline_edges = face_id[row] != face_id[col]
        face_pairs = np.stack((row[polyline_edges], col[polyline_edges]), -1)
        face_pair_vertices = np.sort(self.faces[face_pairs].reshape(-1, 6), 1)
        does_occur_twice = np.diff(face_pair_vertices, axis=1) == 0
        assert np.all(does_occur_twice.sum(1) == 2)  # sanity

        return np.unique(
            face_pair_vertices[:, 1:][does_occur_twice].reshape(-1, 2), axis=0
        )

    def limit_gradient(self, h: npt.ArrayLike, g: float = 0.5):
        """Gradient limiting (or gradation) of a field, h, enforces

            h(u) <= h(v) + g * |u-v|,

        i.e., that the gradient of h does not change by more that `g` going
        from one element to the next on the graph. A common use case is to
        limit changes in sizing fields: If a sizing field defines edge lengths
        per vertex, then `g` encodes how much edge lengths can change per unit
        distance.

        Note that this is *not* smoothing!

        Parameters
        ----------
        h :
            The field, defined on vertices, on which to apply the gradient
            limiting.
        g :
            The gradient limiting factor (smaller values apply more aggressive
            limiting).

        Returns
        -------
        The gradient limited version of h satisfying the equation above.
        """
        assert h.ndim == 1 and h.size == self.n_vertices
        return cortech.utils.limit_gradient(self.vertices, self.faces, h, g)

    def intersections_with(
        self, other: "NonManifoldSurface", return_unique: bool = False
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """Compute intersecting pairs of triangles between `self` and `other`.

        Parameters
        ----------
        other : cortech.Surface
        return_unique : bool
            Return unique indices of intersecting faces for self and other.

        Returns
        -------
        intersect_pairs: tuple[npt.NDArray, npt.NDArray]
            Tuple of length two. `intersect_pairs[0]` contains the intersecting
            faces of self, `intersect_pairs[1]` contains the intersecting
            faces of other.
            If `return_unique = False`, then
            `len(intersect_pairs[0]) == len(intersect_pairs[1])` and each
            position correspond to a pair of intersecting faces.
            If `return_unique = True`, then each array corresponds to the
            *unique* intersecting faces of each surface.

        Notes
        -----
        CGAL/Polygon_mesh_processing/intersection.h
        PMP::internal::compute_face_face_intersection
        """
        intersect_pairs = pmp.intersecting_meshes(
            self.vertices, self.faces, other.vertices, other.faces
        ).T
        if intersect_pairs.size == 0:
            return np.array([], dtype=int), np.array([], dtype=int)
        else:
            if return_unique:
                return np.unique(intersect_pairs[0]), np.unique(intersect_pairs[1])
            else:
                return intersect_pairs[0], intersect_pairs[1]

    def is_closed(self):
        """Check if the surface is closed, i.e., if all edges are shared by
        exactly two faces.
        """
        _, c = np.unique(self.edges(sort_axis_1=True), return_counts=True, axis=0)
        return np.all(c == 2)

    def is_manifold(self, select: npt.ArrayLike | None = None):
        """Check if the surface is *topologically* manifold. The check is
        performed using

            CGAL::Polygon_mesh_processing::is_polygon_soup_a_polygon_mesh

        which checks that
            1. each edge has at most two incident faces and such an edge is
                visited in opposite direction along the two face boundaries,
            2. no polygon has twice the same vertex, and
            3. the polygon soup describes a manifold surface.

        Parameters
        ----------
        select
            Indices or boolean mask of a subset of the faces. The topology of
            this selection of faces is checked.

        Returns
        -------


        Notes
        -----

        """
        faces = self.faces if select is None else self.faces[np.asarray(select)]
        return pmp.is_polygon_soup_a_polygon_mesh(faces)


    def k_ring_neighbors(
        self,
        select: None | npt.NDArray = None,
        k: int = 1,
        adj: None | scipy.sparse.csr_array = None,
        connectivity: str = "vertex",
    ):
        """Compute the k-ring neighborhood(s) of the selection.

        Parameters
        ----------
        k : int
            Find the kth ring neighbors.
        select : None | npt.NDArray
            The indices of the element (e.g., vertices) for which to do the
            neighbor search. Default is for all elements.
        adj : None | scipy.sparse.csr_array
            scipy.sparse adjacency matrix of the vertices. If None, then it is
            computed.
        connectivity : str
            The

        Returns
        -------
        knn : list[npt.NDArray]
            List of numpy arrays such that knn[i] contains the neighbors of
            vertex i (including i, the 0-ring).
        kr : np.NDArray
            Array of indices (into `knn`) of each ring of neighbors such
            that

                knn[i][kr[i,0]:kr[i,1]] gives the 0-ring (starting) vertices of i,
                knn[i][kr[i,1]:kr[i,2]] gives the 1-ring neighboring vertices of i
                ...

            The array has length k+2 and a similar interpretation as
            `scipy.sparse.csr_array.indptr`.

        """
        assert k > 0, "`k` must be a positive integer."

        match connectivity:
            case "vertex":
                adj = self.adjacency_matrix("vertex") if adj is None else adj
                n = self.n_vertices
            case "face":
                adj = self.adjacency_matrix("face") if adj is None else adj
                n = self.n_faces
            case _:
                raise ValueError

        select = np.arange(n) if select is None else select
        select = select[:, None] if select.ndim == 1 else select
        assert select.ndim == 2, "`indices` must be (n, n_start_indices)"

        knn, kr = cortech.utils.k_ring_neighbors(k, select, n, adj.indices, adj.indptr)

        return knn, kr

    def merge_duplicate_faces(self, keep_face_data: bool = False):
        """Merge duplicate faces. Two faces are duplicate if they share the
        same vertices in the same order.

        Parameters
        ----------
        keep_vertex_data : bool
            If true, this will find, for each point in the merged vertex pool,
            the corresponding point in the original vertex pool. For the merged
            vertices, the vertex data that is kept is arbitrary.

        """
        v, f = pmp.merge_duplicate_polygons_in_polygon_soup(self.vertices, self.faces)
        if keep_face_data:
            tree = KDTree(self.face_centers)
            _, index = tree.query(v[f].mean(-2))
            fd = self.data.face.new_from_subset(index)
        else:
            fd = None
        return self.new(
            v,
            f,
            make_manifold_if_possible=True,
            keep_face_id=True,
            keep_vertex_data=True,
            face_data=fd
        )

    def merge_duplicate_points(self, keep_vertex_data: bool = False):
        """Merge duplicate points.

        keep_vertex_data : bool
            If true, this will find, for each point in the merged vertex pool,
            the corresponding point in the original vertex pool. For the merged
            vertices, the vertex data that is kept is arbitrary.

        """
        v, f = pmp.merge_duplicate_points_in_polygon_soup(self.vertices, self.faces)
        if keep_vertex_data:
            tree = KDTree(self.vertices)
            _, index = tree.query(v)
            vd = self.data.vertex.new_from_subset(index)
        else:
            vd = None
        return self.new(
            v,
            f,
            # make_manifold_if_possible=True,
            keep_face_id=True,
            keep_face_data=True,
            vertex_data=vd
        )

    def non_manifold_edges(self):
        """Return non-manifold edges, i.e., edges that occur more than once.
        """
        edges = self.edges()
        u, uc = np.unique(edges, return_counts=True, axis=0)
        return u[uc > 1]

    def non_manifold_vertices(self):
        """Return an array vertex indices with non-manifold topology."""
        return pmp.non_manifold_vertices(self.vertices, self.faces)

    def orient_faces(
        self,
        *,
        allow_duplication: bool = False,
        pass_original_id: bool = False,
    ):
        """If the operation succeeded without duplicating any points, then
        vertex data is always kept. If the operation only succeeded by
        duplicating point (thus producing a combinatorically manifold but
        self-intersecting mesh), then vertex is *not* kept by default, unless
        `keep_vertex_data` is true, in which case the data from the closest
        original vertex is retained.

        Parameters
        ----------
        raise_on_duplicates
            If True, raise a RuntimeError if the operation resulted in any
            points being duplicated (default = True).

        """
        kw = dict(make_manifold_if_possible=True, keep_face_id=True, keep_face_data=True)
        success, (v, f) = pmp.orient_polygon_soup(self.vertices, self.faces)
        if success:
            return self.new(v, f, keep_vertex_data=True, **kw)
        elif allow_duplication:
            # new vertices are pushed back to the input array
            vid = np.arange(len(v))
            distance, index = KDTree(v[:self.nv]).query(v[self.nv:])
            assert np.allclose(distance, 0.0)
            vid[self.n_vertices:] = index
            vid = self.data.vertex["original_id"][vid] if pass_original_id else vid
            vd = dict(original_id=vid)
            return self.new(v, f, vertex_data=vd, **kw)
        else:
            raise RuntimeError("Some points were duplicated in order to produce a manifold surface")

    def oriented_bounding_box(self):
        v, f = oriented_bounding_box(self.vertices)
        return ManifoldSurface(v, f)

    # def astype(self, cls):
    #     """Return self as another surface class."""
    #     return self.new(
    #         cls=cls, keep_face_id=True, keep_vertex_data=True, keep_face_data=True
    #     )

    def as_manifold_surface(self):
        """Try to convert `self` to a ManifoldSurface."""
        return self.new(make_manifold=True)

    def new(
        self,
        vertices: npt.NDArray | None = None,
        faces: npt.NDArray | None = None,
        *,
        make_manifold_if_possible: bool = False,
        make_manifold: bool = False,
        keep_face_id: bool = False,
        keep_vertex_data: bool = False,
        keep_face_data: bool = False,
        **kwargs,
    ):
        """Return a new instance of this object which inherits certain
        properties of `self`.

        Note that vertex and face data are not automatically carried over!

        Parameters
        ----------
        keep_face_id
            If true, face_id will be kept in the new instance.
            If `faces = None`, face ID is kept regardless.

        keep_face_data
            If `faces = None`, face data is kept regardless.

        keep_vertex_data
            If `vertices = None`, vertex data is kept regardless.


        """
        v_is_unchanged = vertices is None
        f_is_unchanged = faces is None
        vertices = self.vertices.copy() if v_is_unchanged else vertices
        faces = self.faces.copy() if f_is_unchanged else faces
        if v_is_unchanged or keep_vertex_data:
            assert "vertex_data" not in kwargs
            kwargs["vertex_data"] = self.data.vertex.copy()
        if f_is_unchanged or keep_face_id:
            kwargs["face_id"] = self.face_id.copy()
        if f_is_unchanged or keep_face_data:
            assert "face_data" not in kwargs
            kwargs["face_data"] = self.data.face.copy()

        if make_manifold:
            return ManifoldSurface(vertices, faces, **kwargs)
        if make_manifold_if_possible:
            return make_manifold_surface_if_possible(vertices, faces, **kwargs)
        else:
            return type(self)(vertices, faces, **kwargs)

    def plot(
        self,
        scalars: npt.ArrayLike | str | None = None,
        plotter=None,
        show: bool = False,
        **kwargs,
    ):
        """


        Parameters
        ----------
        scalars:
            If None, then `self.face_id` will be used as scalars.
        """
        # only works when pyvista is installed
        from cortech.visualization import plot_surface

        plotter = plot_surface(self, scalars, plotter, **kwargs)
        if show:
            plotter.show()
        return plotter

    def remove_unused_vertices(
        self, pass_original_id: bool = False, inplace: bool = False
    ):
        """Remove unused vertices and reindex the faces accordingly."""
        vertices_used = np.unique(self.faces)
        reindexer = np.zeros(self.n_vertices, dtype=self.faces.dtype)
        reindexer[vertices_used] = np.arange(vertices_used.size, dtype=self.faces.dtype)

        v = self.vertices[vertices_used]
        f = reindexer[self.faces]

        vertex_data = self.data.vertex.new_from_subset(vertices_used)
        if not pass_original_id or ("original_id" not in vertex_data):
            vertex_data["original_id"] = vertices_used

        if inplace:
            self.vertices = v
            self.faces = f
            self.data.vertex = vertex_data
            return self
        else:
            return self.new(
                v, f, keep_face_id=True, keep_face_data=True, vertex_data=vertex_data
            )

    def remove_faces(
        self,
        select: npt.ArrayLike,
        pass_original_id: bool = False,
        inplace: bool = False,
    ):
        """Remove the specified faces. The surface will be remove_unused_vertices afterwards,
        removing any unused vertices.

        Parameters
        ----------
        select
            Indices or boolean mask indicating the faces to remove.
        """
        # invert selection
        select = _ensure_array_is_index(select, self.n_faces, invert=True)
        return self.select_faces(select, pass_original_id, inplace)

    def remove_vertices(
        self,
        select: npt.ArrayLike,
        pass_original_id: bool = False,
        inplace: bool = False,
    ):
        """Remove the specified vertices along with any faces that reference
        these vertices.

        Paramters
        ---------
        select :
            Indices or boolean mask indicating the vertices to remove.

        Returns
        -------

        """
        # invert selection
        select = _ensure_array_is_index(select, self.n_vertices, invert=True)
        return self.select_vertices(select, pass_original_id, inplace)

    def reverse_face_orientation(self, inplace: bool = False):
        """Reverse the face orientation by reversing the rows of `self.faces`."""
        if inplace:
            self.faces = self.faces[:, ::-1]
            return self
        else:
            return self.new(
                faces=self.faces[:, ::-1].copy(),
                keep_face_id=True,
                keep_face_data=True,
            )

    def save(self, filename: Path | str, scalars: dict | None = None):
        filename = Path(filename)
        _warn_msg = "`scalars` were provided but {ext} format does not support data fields (ignoring them)"
        if scalars is not None and filename.suffix in {".gii", ".off", ".stl"}:
            warnings.warn(_warn_msg.format(ext=filename.suffix))

        match filename.suffix:
            case ".obj" | ".stl" | ".vtk":
                import pyvista as pv

                m = pv.make_tri_mesh(self.vertices, self.faces)
                m["face_id"] = self.face_id
                for k, v in self.data.vertex.items():
                    m[k] = v
                for k, v in self.data.face.items():
                    m[k] = v
                if scalars is not None:
                    for k, v in scalars.items():
                        m[k] = v
                m.save(filename)
            case ".off":
                self.save_off(filename)
            case _:
                raise ValueError(f"Unknown file type with extension {filename.suffix}")

    def select_faces(
        self,
        select: npt.ArrayLike,
        pass_original_id: bool = False,
        inplace: bool = False,
    ):
        """Return a new instance of `self` constrained to the faces in
        `select`.

        Parameters
        ----------
        select : npt.ArrayLike
            Selection specified as indices or boolean array.
        pass_point_id : bool
            If False, the indices in `original_id` will point to the surface
            from which the selection was made. If True and `original_id`
            exists (e.g., from a previous selection), the values will be kept
            thus referring back to the surface where the initial selection was
            made (default = False).
        inplace : bool
            Modify this instance in-place. Otherwise, return a new instance
            (default = False)

        Returns
        -------
            A new instance of `self` constrained to the selection.

        """
        select = _ensure_array_is_index(select, self.n_faces)

        selected_faces = self.faces[select]
        face_id = self.face_id[select]
        face_data = self.data.face.new_from_subset(select)
        if not pass_original_id or ("original_id" not in face_data):
            face_data["original_id"] = select
        if inplace:
            self.faces = selected_faces
            self.face_id = face_id
            self.data.face = face_data
            out = self
        else:
            out = self.new(
                faces=selected_faces,
                # make_manifold_if_possible=True,
                face_id=face_id,
                face_data=face_data,
            )
        out = out.remove_unused_vertices(pass_original_id, inplace)
        return out

    def select_vertices(
        self,
        select: npt.ArrayLike,
        pass_original_id: bool = False,
        inplace: bool = False,
    ):
        """Return a new instance of `self` constrained to the faces which
        reference the vertices in `select`.

        Parameters
        ----------
        select : npt.ArrayLike
            Selection specified as indices or boolean array.
        pass_original_id
            If False, the indices in `original_id` will point to the surface
            from which the selection was made. If True and `original_id`
            exists (e.g., from a previous selection), the values will be kept
            thus referring back to the surface where the initial selection was
            made (default = False).
        inplace : bool
            Modify this instance in-place. Otherwise, return a new instance
            (default = False)

        Returns
        -------
            A new instance of `self` constrained to the selection.
        """
        faces_selected = self.vertex_selection_to_face_selection(select)
        return self.select_faces(faces_selected, pass_original_id, inplace)

    def self_intersections(self):
        """Compute intersecting pairs of faces."""
        return pmp.triangle_soup_self_intersections(self.vertices, self.faces)

    def save_off(self, filename):
        """Writes mesh surfaces as an .off file

        Parameters
        -----------
        msh: Mesh
            Mesh object
        fn: str
            Name of file
        """
        with open(filename, "wb") as f:
            f.write("OFF\n".encode())
            f.write("# File created by CORTECH \n\n".encode())
            np.savetxt(
                f, np.array([self.n_vertices, self.n_faces, 0])[None, :], fmt="%u"
            )
            np.savetxt(f, self.vertices, fmt="%0.6f")
            np.savetxt(
                f,
                np.concatenate(
                    (np.repeat(self.faces.shape[1], self.n_faces)[:, None], self.faces),
                    axis=1,
                ).astype(np.uint),
                fmt="%u",
            )

    def get_triangle_neighbors(self):
        """For each point get its neighboring triangles (i.e., the triangles to
        which it belongs).

        PARAMETERS
        ----------
        tris : ndarray
            Array describing a triangulation with size (n, 3) where n is the number
            of triangles.
        nr : int
            Number of points. If None, it is inferred from `tris` as tris.max()+1
            (default = None).

        RETURNS
        -------
        pttris : ndarray
            Array of arrays where pttris[i] are the neighboring triangles of the
            ith point.
        """
        rows = self.faces.ravel()
        cols = np.repeat(np.arange(self.n_faces), self.vertices_per_face)
        data = np.ones_like(rows)
        csr = scipy.sparse.coo_matrix(
            (data, (rows, cols)), shape=(self.n_vertices, self.n_faces)
        ).tocsr()
        return np.array(np.split(csr.indices, csr.indptr[1:-1]), dtype=object)

    def get_closest_triangles(
        self, points: npt.NDArray, n: int = 1, subset=None, return_index: bool = False
    ):
        """For each point in `points` get the `n` nearest nodes on `surf` and
        return the triangles to which these nodes belong.

        points : ndarray
            Points for which we want to find the candidate triangles. Shape (n, d)
            where n is the number of points and d is the dimension.
        surf : dict
            Dictionary with keys points and tris corresponding to the nodes and
            triangulation of the surface, respectively.
        n : int
            Number of nearest vertices in `self` to consider for each point in
            `points`.
        subset : array-like
            Use only a subset of the vertices in `surf`. Should be indices *not* a
            boolean mask!
        return_index : bool
            Return the index (or indices if n > 1) of the nearest vertex in `surf`
            for each point in `points`.

        RETURNS
        -------
        pttris : list
            Point to triangle mapping.
        """
        assert isinstance(n, int) and n >= 1

        surf_points = self.vertices if subset is None else self.vertices[subset]
        tree = KDTree(surf_points)
        _, ix = tree.query(points, n)
        if subset is not None:
            ix = subset[ix]  # ensure ix indexes into surf['points']
        pttris = self.get_triangle_neighbors()[ix]
        if n > 1:
            pttris = list(map(lambda x: np.unique(np.concatenate(x)), pttris))
        return (pttris, ix) if return_index else pttris

    def project_points(
        self,
        points: npt.NDArray,
        pttris: int | list | np.ndarray = 5,
        subset=None,
        return_all_projections: bool = False,
    ):
        """Project each point in `points` to the closest point on the surface.
        `pttris` is used to restrict possible triangles (on self) to which each
        point can be projected. This is used to speed up computations.

        PARAMETERS
        ----------
        points : ndarray
            Array with shape (n, d) where n is the number of points and d is the
            dimension.
        pttris : int | list | ndarray
            If an integer, specifies the number of closest triangles on self
            against which each point is tested. If a ragged/nested array, the
            ith entry contains the triangles against which the ith point will
            be tested.
        return_all_projections : bool
            Whether to return all projection results (i.e., the projection of a
            point on each of the triangles which it was tested against) or only the
            projection on the closest triangle.

        RETURNS
        -------
        tris : ndarray
            The index of the triangle onto which a point was projected.
        weights : ndarray
            The linear interpolation weights resulting in the projection of a point
            onto a particular triangle.
        projs :
            The coordinates of the projection of a point on a triangle.
        dists :
            The distance of a point to its projection on a triangle.

        NOTES
        -----
        The cost function to be minimized is the squared distance between a point
        P and a triangle T

            Q(s,t) = |P - T(s,t)|**2 =
                = a*s**2 + 2*b*s*t + c*t**2 + 2*d*s + 2*e*t + f

        The gradient

            Q'(s,t) = 2(a*s + b*t + d, b*s + c*t + e)

        is set equal to (0,0) to find (s,t).

        REFERENCES
        ----------
        https://www.geometrictools.com/Documentation/DistancePoint3Triangle3.pdf

        """
        if isinstance(pttris, int):
            pttris = self.get_closest_triangles(points, pttris, subset)
        npttris = list(map(len, pttris))
        pttris = np.concatenate(pttris)

        m = self.mesh()
        v0 = m[:, 0]  # Origin of the triangle
        e0 = m[:, 1] - v0  # s coordinate axis
        e1 = m[:, 2] - v0  # t coordinate axis

        # Vector from point to triangle origin (if reverse, the negative
        # determinant must be used)
        rep_points = np.repeat(points, npttris, axis=0)
        w = v0[pttris] - rep_points

        a = np.sum(e0**2, 1)[pttris]
        b = np.sum(e0 * e1, 1)[pttris]
        c = np.sum(e1**2, 1)[pttris]
        d = np.sum(e0[pttris] * w, 1)
        e = np.sum(e1[pttris] * w, 1)
        # f = np.sum(w**2, 1)

        # s,t are so far unnormalized!
        s = b * e - c * d
        t = b * d - a * e
        det = a * c - b**2

        # Project points (s,t) to the closest points on the triangle (s',t')
        sp, tp = np.zeros_like(s), np.zeros_like(t)

        # We do not need to check a point against all edges/interior of a triangle.
        #
        #          t
        #     \ R2|
        #      \  |
        #       \ |
        #        \|
        #         \
        #         |\
        #         | \
        #     R3  |  \  R1
        #         |R0 \
        #    _____|____\______ s
        #         |     \
        #     R4  | R5   \  R6
        #
        # The code below is equivalent to the following if/else structure
        #
        # if s + t <= 1:
        #     if s < 0:
        #         if t < 0:
        #             region 4
        #         else:
        #             region 3
        #     elif t < 0:
        #         region 5
        #     else:
        #         region 0
        # else:
        #     if s < 0:
        #         region 2
        #     elif t < 0
        #         region 6
        #     else:
        #         region 1

        # Conditions
        st_l1 = s + t <= det
        s_l0 = s < 0
        t_l0 = t < 0

        # Region 0 (inside triangle)
        i = np.flatnonzero(st_l1 & ~s_l0 & ~t_l0)
        deti = det[i]
        sp[i] = s[i] / deti
        tp[i] = t[i] / deti

        # Region 1
        # The idea is to substitute the constraints on s and t into F(s,t) and
        # solve, e.g., here we are in region 1 and have Q(s,t) = Q(s,1-s) = F(s)
        # since in this case, for a point to be on the triangle, s+t must be 1
        # meaning that t = 1-s.
        i = np.flatnonzero(~st_l1 & ~s_l0 & ~t_l0)
        aa, bb, cc, dd, ee = a[i], b[i], c[i], d[i], e[i]
        numer = cc + ee - (bb + dd)
        denom = aa - 2 * bb + cc
        sp[i] = np.clip(numer / denom, 0, 1)
        tp[i] = 1 - sp[i]

        # Region 2
        i = np.flatnonzero(~st_l1 & s_l0)  # ~t_l0
        aa, bb, cc, dd, ee = a[i], b[i], c[i], d[i], e[i]
        tmp0 = bb + dd
        tmp1 = cc + ee
        j = tmp1 > tmp0
        j_ = ~j
        k, k_ = i[j], i[j_]
        numer = tmp1[j] - tmp0[j]
        denom = aa[j] - 2 * bb[j] + cc[j]
        sp[k] = np.clip(numer / denom, 0, 1)
        tp[k] = 1 - sp[k]
        sp[k_] = 0
        tp[k_] = np.clip(-ee[j_] / cc[j_], 0, 1)

        # Region 3
        i = np.flatnonzero(st_l1 & s_l0 & ~t_l0)
        cc, ee = c[i], e[i]
        sp[i] = 0
        tp[i] = np.clip(-ee / cc, 0, 1)

        # Region 4
        i = np.flatnonzero(st_l1 & s_l0 & t_l0)
        aa, cc, dd, ee = a[i], c[i], d[i], e[i]
        j = dd < 0
        j_ = ~j
        k, k_ = i[j], i[j_]
        sp[k] = np.clip(-dd[j] / aa[j], 0, 1)
        tp[k] = 0
        sp[k_] = 0
        tp[k_] = np.clip(-ee[j_] / cc[j_], 0, 1)

        # Region 5
        i = np.flatnonzero(st_l1 & ~s_l0 & t_l0)
        aa, dd = a[i], d[i]
        tp[i] = 0
        sp[i] = np.clip(-dd / aa, 0, 1)

        # Region 6
        i = np.flatnonzero(~st_l1 & t_l0)  # ~s_l0
        aa, bb, cc, dd, ee = a[i], b[i], c[i], d[i], e[i]
        tmp0 = bb + ee
        tmp1 = aa + dd
        j = tmp1 > tmp0
        j_ = ~j
        k, k_ = i[j], i[j_]
        numer = tmp1[j] - tmp0[j]
        denom = aa[j] - 2 * bb[j] + cc[j]
        tp[k] = np.clip(numer / denom, 0, 1)
        sp[k] = 1 - tp[k]
        tp[k_] = 0
        sp[k_] = np.clip(-dd[j_] / aa[j_], 0, 1)

        # Distance from original point to its projection on the triangle
        projs = v0[pttris] + sp[:, None] * e0[pttris] + tp[:, None] * e1[pttris]
        dists = np.linalg.norm(rep_points - projs, axis=1)
        weights = np.column_stack((1 - sp - tp, sp, tp))

        if return_all_projections:
            tris = pttris
        else:
            # Find the closest projection
            indptr = [0] + np.cumsum(npttris).tolist()
            i = cortech.utils.sliced_argmin(dists, indptr)
            tris = pttris[i]
            weights = weights[i]
            projs = projs[i]
            dists = dists[i]

        return tris, weights, projs, dists

    def smooth_laplacian(
        self,
        a: float = 0.33,
        n_iter: int = 1,
        select: npt.NDArray | None = None,
        array: npt.NDArray | None = None,
        protect_border_edges: bool = True,
        inplace: bool = False,
    ):
        """Perform a number of explicit Laplacian smoothing steps.

        Parameters
        ----------
        a
        n_iter
        select
            Apply smoothing only to this subset.
        array
            Apply smoothing to this data. If None, smoothing is applied to the
            vertices of `self`.
        protect_border_edges
            Do not modify border edges.

        """
        if array is None:
            apply_to_vertices = True
            array = self.vertices if inplace else self.vertices.copy()
        else:
            apply_to_vertices = False
            assert array.shape[0] == self.n_vertices
            array = array if inplace else array.copy()

        if select is not None:
            select = _ensure_array_is_index(select, self.n_vertices)

        if protect_border_edges:
            be = self.find_border_edges().ravel()
            select = np.arange(self.n_vertices) if select is None else select
            select = np.setdiff1d(select, be)

        A = self.adjacency_matrix()
        array = cortech.graph.smooth_laplacian(array, A, a, n_iter, select)

        if apply_to_vertices:
            if inplace:
                self.vertices = array
                return self
            else:
                return self.new(
                    array, keep_face_id=True, keep_vertex_data=True, keep_face_data=True
                )
        else:
            return array

    # def smooth_laplace(
    #     self,
    #     arr: npt.NDArray | None = None,
    #     dt: float = 1.0,
    #     n_iter: int = 1,
    #     inplace: bool = False,
    #     L=None,
    # ):
    #     """Laplacian smoothing using implicit integration.

    #     Parameters
    #     ----------
    #     arr : npt.NDArray | None, optional
    #         _description_, by default None
    #     dt : float, optional
    #         _description_, by default 1.0
    #     n_iter : int, optional
    #         _description_, by default 1
    #     inplace : bool, optional
    #         _description_, by default False
    #     L : _type_, optional
    #         _description_, by default None

    #     Returns
    #     -------
    #     _type_
    #         _description_
    #     """
    #     L = self.compute_laplacian_matrix() if L is None else L
    #     # matA = scipy.sparse.eye_array(L.shape[0]) - lmdb * dt * L
    #     mat_A = scipy.sparse.eye_array(L.shape[0]) + dt * L

    #     mat_A.data = mat_A.data.astype(np.float32)
    #     mat_A.indices = mat_A.indices.astype(np.int32)
    #     mat_A.indptr = mat_A.indptr.astype(np.int32)

    #     solver = KSPSolver(mat_A, "cg", "hypre")

    #     arr = self.vertices if arr is None else arr

    #     for _ in range(n_iter):
    #         arr = solver.solve(arr)

    #     if inplace:
    #         self.vertices = arr
    #         return self
    #     else:
    #         return self.new(arr, self.faces)

    def smooth_taubin(
        self,
        a: float = 0.33,
        b: float = -0.34,
        n_iter: int = 1,
        select: npt.NDArray | None = None,
        array: npt.NDArray | None = None,
        inplace: bool = False,
    ):
        """Perform Taubin smoothing, i.e., Laplacian smoothing step with
        positive weight (`a`) followed by a Laplacian step with negative weight
        (`b`).

        References
        ----------
        https://graphics.stanford.edu/courses/cs468-01-fall/Papers/taubin-smoothing.pdf
        """
        assert 0 < a < -b, "a should be between 0 and -b."
        if array is None:
            apply_to_vertices = True
            array = self.vertices if inplace else self.vertices.copy()
        else:
            apply_to_vertices = False
            assert array.shape[0] == self.n_vertices
            array = array if inplace else array.copy()

        A = self.adjacency_matrix()
        array = cortech.graph.smooth_taubin(array, A, a, b, n_iter, select)

        if apply_to_vertices:
            if inplace:
                self.vertices = array
                return self
            else:
                return self.new(array, keep_vertex_data=True, keep_face_data=True)
        else:
            return array

    def vertex_range(self):
        """Return an array [0, 1, ..., self.n_vertices -1]."""
        return np.arange(self.n_vertices)

    def vertex_selection_to_face_selection(self, select: npt.ArrayLike, n: int = 3):
        """Convert a vertex selection to a face selection.

        Parameters
        ----------
        select : npt.ArrayLike
            Selection specified as indices or boolean array.
        n : int
            The number of selected vertices that a face must contain in order
            to be included in the selection (default = 3).

        Returns
        -------
        face selection
            The selection will be indices or boolean array depending on dtype
            of `selection` (e.g., boolean vertex selection will return a
            boolean face selection).
        """
        assert 0 < n <= 3
        select = np.asarray(select)
        if select.dtype == bool:
            assert len(select) == self.n_vertices
            valid_vertices = select[self.faces]
            return valid_vertices.sum(1) >= n
        else:
            valid_vertices = np.isin(self.faces, select)
            return np.flatnonzero(valid_vertices.sum(1) >= n)

    # constructors

    @classmethod
    def from_file(cls, filename: Path | str, **kwargs):
        filename = Path(filename)

        match filename.suffix:
            # case ".gii":
            #     return cls.from_gifti(filename, **kwargs)
            case ".obj" | ".stl" | ".vtk" | ".vtp":
                return cls.from_vtk(filename, **kwargs)
            case _:
                raise ValueError(f"Unknown file type with extension {filename.suffix}")
                # if it doesn't match any of the above extensions, assume
                # FreeSurfer format
                # return cls.from_freesurfer(filename, **kwargs)

    @classmethod
    def from_vtk(cls, filename: Path | str, **kwargs):
        """

        Parameters
        ----------
        filename : Path | str
            File to read.

        Returns
        -------
        Surface :
            Instance of self.
        """
        import pyvista as pv

        m = pv.read(filename)
        kwargs["vertex_data"] = dict(m.point_data.items())
        kwargs["face_data"] = dict(m.cell_data.items())
        faces = m.cells if m.faces is None else m.faces
        return cls(m.points, faces.reshape(-1, 4)[:, 1:], **kwargs)

class ManifoldSurface(NonManifoldSurface):
    def __init__(
        self,
        vertices: npt.NDArray,
        faces: npt.NDArray,
        *,
        check_topology: bool = True,
        **kwargs,
    ) -> None:
        """Class for representing a triangulated manifold surface. The surface
        is required to be topologically manifold, e.g., an edge belongs to
        either one (boundary) or two (internal) triangles but can have self-
        intersections.

        Parameters
        ----------
        vertices
        faces

        Notes
        -----
        Validity check of the triangulation is implemented using

            CGAL::Polygon_mesh_processing::is_polygon_soup_a_polygon_mesh

        From the description of this function

            It checks that each edge has at most two incident faces and such an
            edge is visited in opposite direction along the two face
            boundaries, no polygon has twice the same vertex, and the polygon
            soup describes a manifold surface.

        The check is purely topological.
        """
        if check_topology and not pmp.is_polygon_soup_a_polygon_mesh(faces):
            _msg = "Triangulation does not define a manifold surface."
            raise InvalidTopologyError(_msg)
        super().__init__(vertices, faces, **kwargs)

    # def is_valid(self):
    #     return self.n_faces == self.n_vertices * 2 - 4

    def apply_affine(
        self, affine: npt.NDArray, move: bool = True, inplace=False
    ) -> npt.NDArray:
        """Apply an affine to an array of points.

        Parameters
        ----------
        vertices : npt.NDArray
            Node coordinates
        affine : npt.NDArray
            A 4x4 array defining the vox2world transformation.
        move : bool
            If True (default), apply translation.

        Returns
        -------
        out_coords : shape = (3,) | (n,
            Transformed point(s).
        """

        # apply rotation & scale
        out_coords = np.dot(self.vertices, affine[:3, :3].T)
        # apply translation
        if move:
            out_coords += affine[:3, 3]

        if inplace:
            self.vertices = out_coords
            return self
        else:
            return self.new(out_coords)

    # def as_nonmanifold_surface(self):
    #     """Convert `self` to NonManifoldSurface."""
    #     return self.astype(NonManifoldSurface)

    def clip(self, p: npt.ArrayLike, d: npt.ArrayLike, inplace: bool = False):
        """Clip `self` by keeping the part that is on the negative side of a
        plane defined by a point `p` and a direction `d`. (I.e., the side
        opposite to the direction of `d` is kept.)


        Parameters
        ----------
        p : npt.ArrayLike
            Point on the plane.
        d : npt.ArrayLike
            Direction vector of the plane.
        inplace : bool, optional
            Modify the surface in place(default = False).

        Returns
        -------


        Notes
        -----
        CGAL::Polygon_mesh_processing::clip
        """
        p = np.asarray(p)
        assert p.ndim == 1 and p.size == 3
        d = np.asarray(d)
        assert d.ndim == 1 and d.size == 3

        v, f = pmp.clip(self.vertices, self.faces, p, d)
        if inplace:
            self.vertices = v
            self.faces = f
        else:
            return self.new(v, f)

    def connected_components(self, connectivity: str = "face", select=None):
        A = self.adjacency_matrix(connectivity)
        A = A if select is None else A[select][:, select]
        _, cc = scipy.sparse.csgraph.connected_components(
            A, directed=False, return_labels=True
        )
        cc_size = np.bincount(cc)
        sorter = cc_size.argsort()[::-1]  # sort: largest first
        return sorter[cc], cc_size[sorter]

    def connected_components_cgal(self, constrained_edges: npt.NDArray | None = None):
        """Compute connected components on the surface using CGAL.

        Parameters
        ----------
        constrained_edges
            Array of size (n, 2) defining constrained edges. Connected
            components cannot include constrained edges.

        Returns
        -------
        component_label : npt.NDArray
            The label associated with each face.
        component_size : npt.NDArray
            The size associated with each label.
        """
        return pmp.connected_components(self.vertices, self.faces, constrained_edges)

    def corefine(self, other: "ManifoldSurface", return_intersection: bool = False):
        """Corefine the `self` with `other`. Corefinement resolves all
        intersections between two meshes by embedding the intersection lines
        into each mesh.

        Parameters
        ----------
        return_intersection : bool
            If True, returns a tuple of size two containing the intersection
            edges of `self` and `other`, respectively.

        Returns
        -------
        _type_
            If `return_intersection` is False then a tuple of

                corefined self
                corefined_other

            else a tuple of

                corefined self
                corefined other
                intersection edges of self
                intersection edges of other

        Notes
        -----
        CGAL::Polygon_mesh_processing::corefine
        """
        co_self, co_other, e_self, e_other = pmp.corefine(
            self.vertices,
            self.faces,
            other.vertices,
            other.faces,
            self.face_id,
            other.face_id,
            return_intersection,
        )
        out = (
            self.new(
                co_self[0],
                co_self[1],
                face_id=co_self[2],
                vertex_data=dict(original_id=co_self[3]),
                face_data=dict(original_id=co_self[4]),
            ),
            other.new(
                co_other[0],
                co_other[1],
                face_id=co_other[2],
                vertex_data=dict(original_id=co_other[3]),
                face_data=dict(original_id=co_other[4]),
            ),
        )
        return out + (e_self, e_other) if return_intersection else out

    def curvature(self, percentile_clip_range=(0.1, 99.9), smooth_iter: int = 0):
        """Compute principal, mean, and Guassian curvatures.

        Parameters
        ----------
        niter : int:
            Number of smoothing iterations. Defaults to 0.

        Returns
        -------
        curvature : dict
            k1,k2 : principal curvatures, i.e., the directions of maximum and
                    minimum curvature, respectively.
            H     : mean curvature
            K     : Gaussian curvature
        """
        D, _ = self.principal_curvatures()

        if percentile_clip_range is not None:
            clip_range = np.percentile(D, percentile_clip_range, axis=0)
            for i, (low, hi) in enumerate(clip_range.T):
                D[:, i] = np.clip(D[:, i], low, hi)

        k1, k2 = np.ascontiguousarray(D.T)
        H = D.mean(1)
        K = D.prod(1)

        if smooth_iter > 0:
            k1, k2, H, K = np.ascontiguousarray(
                self.smooth_laplacian(
                    n_iter=smooth_iter, array=np.stack((k1, k2, H, K), axis=1)
                ).T
            )

        return Curvature(k1=k1, k2=k2, H=H, K=K)
        # store the curvature directions as well
        # self.curv_vec = Curvature(k1=E[:, 0], k2=[E[:, 1]])


    def curvature_interpolated_and_corrected(self):
        """Compute principal, mean, and Gaussian curvatures using CGAL."""
        k1, k2, H, K, k1_vec, k2_vec = pmp.interpolated_corrected_curvatures(
            self.vertices, self.faces
        )
        return Curvature(k1=k1, k2=k2, H=H, K=K)

    def curvature_of_border_edges(self, fill_value: float = 0.0):
        return self.curvature_of_edges(self.find_border_edges(), fill_value)

    def curvature_of_edges(self, edges: npt.ArrayLike, fill_value: float = 0.0):
        """Estimate curvature of a set of edges defining a number of curves on
        the surface. The can be useful for adaptive remeshing purposes:

        The curvature of the surface itself in a flat region is close to zero,
        however, imagine that this flat region contains a circular patch with a
        different ID than the rest. This function allows the curvature of the
        edges defining the curve that makes the circle to be calculated.

        Two overloads are provided for convenience:

            curvature_of_border_edges
            curvature_of_patch_border

        The curvature of a vertex terminating a curve (endpoint) is not well
        defined. Consequently, the neighboring curvature value is propagated.

        Parameters
        ----------
        edges
            Array of shape (n, 2) that defines the edges.

        Returns
        -------
        k :
            Curvature at each vertex. Vertices not included in `edges` will
            have `fill_value`.
        """
        edges = np.asarray(edges)
        k = np.full(self.n_vertices, fill_value)
        if edges.size == 0:
            return k
        vi = np.unique(edges)
        v = self.vertices[vi]
        e = cortech.utils.map_values(vi, np.arange(len(v)), edges)
        edges = cortech.ManifoldEdges(v, e)
        k[vi] = edges.curvature()
        return k

    def curvature_of_patch_borders(self, fill_value: float = 0.0):
        return self.curvature_of_edges(self.find_patch_edges(), fill_value)

    def detect_sharp_edges(self, angle: float = 60.0):
        """Return edges whose face pairs form a dihedral angle larger than
        `angle`, i.e., where the normals deviate by more than `angle`.

        Note that this method will consider border edges as sharp edges.

        Parameters
        ----------
        angle : float
            The dihedral angle (formed by the two faces of an edge) above which
            an edge is considered sharp.



        """
        return pmp.detect_sharp_edges(self.vertices, self.faces, angle)

    def distance(self, other: "ManifoldSurface", accelerate: bool | str = "barycenter"):
        return self.distance_query(other.vertices, accelerate)

    def distance_query(
        self, query_points: npt.NDArray, accelerate: bool | str = "barycenter"
    ):
        """Query the distance between `query_points` and the surface.

        Parameters
        ----------
        query_points:
            The points to query distances for.
        accelerate:
            If True, use the default acceleration in CGAL's AABB tree package
            (provided by `accelerate_distance_queries`). If False, explicitly
            set `do_not_accelerate_distance_queries`. It seems that the
            acceleration is unstable when many (e.g., >150K) primitive (faces)
            are used for the AABB tree construction. Therefore, using
            `barycenter` will calculate the closest barycenter on the surface
            to each query point and use this as the "query hint". This seems to
            work well so we set this as the default.
        """
        assert isinstance(accelerate, bool) or accelerate in {
            "barycenter",
        }
        if accelerate == "barycenter":
            barycenters = self.face_centers()
            tree = KDTree(barycenters)
            _, index = tree.query(query_points)
            query_hints = barycenters[index]
        else:
            query_hints = None

        return aabb_tree.distance(
            self.vertices, self.faces, query_points, query_hints, accelerate
        )

    def euler_characteristic(self):
        n_edges = len(self.edges(unique=True))
        return self.n_vertices - n_edges + self.n_faces

    def expand_face_selection_for_removal(self, select: npt.ArrayLike):
        """Expand a face selection so that when removed, they will not create
        non-manifold vertices.
        """
        select = _ensure_array_is_index(select, self.n_faces)
        return boost_graph.expand_face_selection_for_removal(
            self.vertices, self.faces, select
        )

    def extract_boundary_cycles(self):
        return pmp.extract_boundary_cycles(self.vertices, self.faces)

    def fair(self, select, continuity: int = 1, inplace: bool = False):
        """Fair the selected vertices. Fairing smoothes the selection by
        computing an energy (e.g., spring, bending) minimizing approximation to
        the local neighborhood of vertices.

        Parameters
        ----------
        select :
            Indices or boolean mask of the vertices to fair.

        """
        select = _ensure_array_is_index(select, self.n_vertices)
        v = pmp.fair(self.vertices, self.faces, select, continuity)
        if inplace:
            self.vertices = v
        else:
            return self.new(
                v, keep_face_id=True, keep_vertex_data=True, keep_face_data=True
            )

    def find_border_edges(self):
        """Find border edges of `self`, i.e., edges which are only part of a
        single face.
        """
        return boost_graph.find_border_edges(self.vertices, self.faces)

    def flip_edges(self, edges: npt.ArrayLike, allow_normal_flips: bool = False):
        """Flip the specified edges of the surface.


        Parameters
        ----------
        edges :
            Array of shape (n,2), where n is the number of edges, containing
            vertex indices.
        allow_normal_flips
            If False, a flip that results in a face inverting, will not be
            performed (default = False).

        Returns
        -------
        _type_
            _description_


        """
        edges = np.asarray(edges)
        assert edges.ndim == 2 and edges.shape[1] == 2
        v, f, fid, v_pmap, f_pmap = pmp.flip_edges(
            self.vertices, self.faces, edges, allow_normal_flips, self.face_id
        )
        vd = dict(original_id=v_pmap)
        fd = dict(original_id=f_pmap)
        return self.new(v, f, face_id=fid, vertex_data=vd, face_data=fd)

    def genus(self):
        return 1 - self.euler_characteristic() // 2

    def halfedge_to_face_matrix(self, one_based_index: bool = False):
        """Return a matrix which maps halfedges (directed edges) to face
        indices. That is A[i,j] and A[j,i] will be neighboring faces sharing
        the edge (i,j). If (i,j) is a border edge, one of these will return an
        invalid index (i.e., 0).

        Parameters
        ----------
        one_based_indexing
            If True, the matrix stores `face_index + 1` instead of
            `face_index`. This is useful if one is unsure whether subsequent
            lookups correspond to a valid halfedge. If not, `csr_array` will
            return 0 hence making it indistinguishable from "real" zero
            entries.

        Returns
        -------
        A : scipy.sparse.csr_matrix
            Sparse matrix of shape (n_vertices, n_vertices).
        """
        face_index = np.repeat(np.arange(self.n_faces), 3)
        if one_based_index:
            face_index += 1
        return scipy.sparse.csr_array((face_index, self.edges().T))

    def new(
        self,
        vertices: npt.NDArray | None = None,
        faces: npt.NDArray | None = None,
        **kwargs,
    ):
        """Return a new instance of this object which inherits certain
        properties of `self`.

        Note that vertex and face data are not automatically carried over!

        """
        kwargs["make_manifold_if_possible"] = True # force this
        return super().new(vertices, faces, **kwargs)


    def split_connected_components(self):
        cc, cc_size = self.connected_components()
        return [self.select_faces(cc == i) for i in range(len(cc_size))]

    def triangulate_hole(self, inplace: bool = False):
        """Triangulate holes in `self`.

        Notes
        -----
        CGAL::Polygon_mesh_processing::triangulate_hole
        """
        v, f = pmp.triangulate_hole(self.vertices, self.faces)
        if inplace:
            self.vertices = v
            self.faces = f
        else:
            return self.new(v, f)

    def triangulate_and_refine_hole(self, inplace: bool = False):
        """Triangulate and refine holes in `self`.

        Notes
        -----
        CGAL::Polygon_mesh_processing::triangulate_and_refine_hole
        """
        v, f = pmp.triangulate_and_refine_hole(self.vertices, self.faces)
        if inplace:
            self.vertices = v
            self.faces = f
        else:
            return self.new(v, f)

    def triangulate_refine_and_fair_hole(self, inplace: bool = False):
        """Trinagulate, refine and fair holes in `self`.

        Notes
        -----
        CGAL::Polygon_mesh_processing::triangulate_refine_and_fair_hole
        """
        v, f = pmp.triangulate_refine_and_fair_hole(self.vertices, self.faces)
        if inplace:
            self.vertices = v
            self.faces = f
        else:
            return self.new(v, f)

    def integrate_on_vertices(self, indices, values):
        if values.ndim == 1:
            return np.bincount(indices, values, self.n_vertices)
        elif values.ndim == 2:
            return np.stack(
                [
                    np.bincount(indices, values[:, i], self.n_vertices)
                    for i in range(values.shape[1])
                ],
                axis=1,
            )
        else:
            raise ValueError(
                f"Only 1 or 2 dimensional value arrays supported (got shape {values.shape})"
            )

    def keep_largest_connected_component(
        self,
        connectivity="face",
        select: npt.ArrayLike | None = None,
        pass_original_id: bool = False,
    ):
        return self.keep_n_largest_connected_components(
            1, connectivity, select, pass_original_id
        )

    def keep_n_largest_connected_components(
        self,
        n: int = 1,
        connectivity="face",
        select=None,
        pass_original_id: bool = False,
    ):
        cc, _ = self.connected_components(connectivity, select)
        return self.select_faces(cc < n, pass_original_id)

    def interior_point(self):
        """Return a point that is guaranteed to be inside `self`. `self` must
        form a closed surface, be free of self-intersections, and contain
        non-degenerate faces.

        Returns
        -------
        Point:

        """
        return aabb_tree.point_enclosed_by_mesh(self.vertices, self.faces)

    def refine(self, density: float = 2.0, select: npt.ArrayLike | None = None):
        """Refine `self` by subdivision of faces."""
        select = _ensure_array_is_index(select, self.n_faces)
        v, f = pmp.refine(self.vertices, self.faces, density, select)
        return self.new(v, f)

    def signed_distance_function(
        self, cone_angle: float = 60.0, number_of_rays: int = 25
    ):
        """Compute the signed distance function (SDF) at each vertex. The SDF
        approximates the thickness of `self` at each vertex. This is computed
        by ray tracing in a cone in the anti-normal direction.
        """
        return ss.signed_distance_function(
            self.vertices, self.faces, np.deg2rad(cone_angle), number_of_rays
        )

    def sizing_from_curvature(
        self,
        delta: float = 0.001,
        theta: float = 15.0,
        k_min: float | None = None,
        k_max: float | None = None,
        sharp_angle: float | None = None,
        *,
        delta_is_relative: bool = True,
        compute_at_border_edges: bool = False,
        compute_at_patch_borders: bool = False,
    ):
        """Sizing field from curvature. The curvature estimate is the largest
        absolute values of the two principal curvatures, i.e.,
        max(abs(k1), abs(k2)). Curvature at border edges/patch border is
        calculated as the curvature of the curves formed by those edges.


        Parameters
        ----------
        delta : float
            Chordal criterion. Absolute deviation of an edge segment from an
            arc. Interpretation depends on the value of `delta_is_relative`.
        theta
            Angular criterion. Each edge is required to subtend maximally `theta`
            Gives N = 2*pi/np.deg2rad(theta) line segments around a full circle.
        sharp_angle : float | None
            If not None, vertices that are part of an edge whose faces form an
            angle larger (sharper) than this value (in degrees) will have their
            curvature value interpolated from neighboring vertices to avoid
            over-refinement. These edges should be considered feature edges in
            subsequent remeshing.
        delta_is_relative : bool
            If True (default), `delta` will be interpreted as a factor relative
            to the size of the diagonal of the bounding box, i.e., the delta
            used will be `delta * self.diagonal_length()`.
        compute_at_border_edges : bool
            If True, curvature at the curves formed by border edges is included
            in the curvature estimate.
        compute_at_patch_borders: bool
            If True, curvature at the curves formed by patch borders is
            included in the curvature estimate.

        Returns
        -------

        """
        curv = self.curvature_interpolated_and_corrected()
        k = np.maximum(np.abs(curv.k1), np.abs(curv.k2))
        if compute_at_border_edges:
            k = np.maximum(k, self.curvature_of_border_edges())
        if compute_at_patch_borders:
            k = np.maximum(k, self.curvature_of_patch_borders())

        if sharp_angle is not None:
            # Handle sharp edges by setting the curvature to the average of the
            # neighboring vertices which are not on a sharp edge
            sharp_edges = self.detect_sharp_edges(sharp_angle)
            sharp_vertices = np.unique(sharp_edges)
            A = self.adjacency_matrix()
            A = A[sharp_vertices]
            A.data = k[A.indices]
            A = A[:,~np.isin(np.arange(self.n_vertices), sharp_vertices)]
            k[sharp_vertices] = A.sum(1) / A.count_nonzero(1)

        delta_ = delta * self.diagonal_length() if delta_is_relative else delta
        return cortech.utils.sizing_from_curvature(k, delta_, theta, k_min, k_max)

    def sharp_edges_segmentation(self, angle: float = 60.0, *, return_face_id: bool = False):
        """Segment the surface in patched by splitting at sharp edges ()

        Parameters
        ----------
        angle
            Lower bound on the angle between face normals (in degrees) used for
            feature edge detection. That is, a high value of `angle` means that
            the angle between the normals have to be large for an edge to count
            as a feature. For example, `angle=179.0` will correspond to only
            *very* sharp edges being counted as features.
        return_face_id :
            If True, then the segmentation is returned together with the
            feature edges as a tuple. If False (default), the segmentation is
            set on self.face_id and only the feature edges are returned.

        Returns
        -------
        `(feature_edges, face_id)` if `return_face_id` is True else
        `feature_edges`.
        """
        face_id, edges = pmp.sharp_edges_segmentation(self.vertices, self.faces, angle)
        if return_face_id:
            return face_id, edges
        else:
            self.face_id = face_id
            return edges

    def split(self, other: "ManifoldSurface"):
        """Corefine `self` and `other` and duplicate edges on `self` that are
        on the intersection with `other`.

        Parameters
        ----------
        other


        Returns
        -------
        _type_
            Tuple of split versions of self and other.

        Notes
        -----
        CGAL::Polygon_mesh_processing::split
        """
        split_self, split_other = pmp.split_with_surface(
            self.vertices, self.faces, other.vertices, other.faces
        )
        return self.new(*split_self), other.new(*split_other)

    def split_edges(self, edges: npt.ArrayLike):
        """Split a number of edges.

        Parameters
        ----------
        edges
            Array of size (n, 2) containing vertex pairs defining the edges to
            split.

        Returns
        -------

        """
        edges = np.asarray(edges)
        assert edges.ndim == 2 and edges.shape[1] == 2
        v, f, fid, v_pmap, f_pmap = pmp.split_edges(
            self.vertices, self.faces, edges, self.face_id
        )
        vd = dict(original_id=v_pmap)
        fd = dict(original_id=f_pmap)
        return self.new(v, f, face_id=fid, vertex_data=vd, face_data=fd)

    def split_long_edges(self, sizing: float, select=None, face_id=None):
        """

        Parameters
        ----------
        sizing :
            Edges are split so that no edge is longer than this value.
        select
            Restrict edge splitting to these edges. Array of size (n, 2)
            containing vertex indices defining edges. If
            None, all edges.

        Returns
        -------
        Updated surface with

        """
        face_id = self._check_face_id(face_id)
        v, f, fid, orig_vid, orig_fid = pmp.split_long_edges(
            self.vertices, self.faces, sizing, face_id, select
        )
        vd = dict(original_id=orig_vid)
        fd = dict(original_id=orig_fid)
        return self.new(v, f, face_id=fid, vertex_data=vd, face_data=fd)

    def split_with_plane(self, p, d, inplace: bool = False):
        """Split the surface at a plane defined by a point `p` and a direction
        `d`.

        Parameters
        ----------
        p : npt.ArrayLike
            Point on the plane.
        d : npt.ArrayLike
            Direction vector of the plane.
        inplace : bool, optional
            Modify the surface in place(default = False).
        Returns
        -------
        _type_
            _description_

        Notes
        -----
        CGAL::Polygon_mesh_processing::split
        """
        v, f = pmp.split_with_plane(self.vertices, self.faces, p, d)
        if inplace:
            self.vertices = v
            self.faces = f
        else:
            return self.new(v, f)

    # def repair(self, inplace: bool = False):
    #     """Repair the surface mesh as polygon soup."""
    #     raise NotImplementedError("This method does not currently work")
    # v, f = pmp.repair_mesh(self.vertices, self.faces)
    # if inplace:
    #     self.vertices = v
    #     self.faces = f
    # else:
    #     return self.new(v, f)

    def remesh_adaptive(
        self,
        error_tol: float,
        edge_length_min: float,
        edge_length_max: float,
        face_is_selected: npt.ArrayLike | None = None,
        vertex_is_constrained: npt.ArrayLike | None = None,
        edge_is_constrained: npt.ArrayLike | None = None,
        *,
        n_iter: int = 1,
        relative: bool = False,
        protect_constraints: bool = False,
        collapse_constraints: bool = True,
        do_split: bool = True,
        do_collapse: bool = True,
        do_flip: bool = True,
        number_of_relaxation_steps: int = 1,
        disallow_surface_crossing: bool = False,
        inplace: bool = False,
    ):
        """Isotropic remeshing using a curvature adaptive sizing field.

        Parameters
        ----------
        error_tol : float
            _description_
        edge_length_min : float
            _description_
        edge_length_max : float
            _description_
        n_iter : int, optional
            _description_, by default 1
        protect_constraints : bool, optional
            If true, the edges set as constrained in edge_is_constrained
            (or by default the boundary edges) are neither split nor collapsed
            during remeshing.
        face_is_selected : npt.ArrayLike | None, optional
            Remesh only a subset of the faces in `self`.
        edge_is_constrained: npt.ArrayLike | None = None
            Do not remesh these edges.
            * A constrained edge can be split or collapsed, but not flipped,
                nor its endpoints moved by smoothing.
            * Sub-edges generated by splitting are set to be constrained.
            * Patch boundary edges (i.e. incident to only one face in the
                range) are always considered as constrained edges.
        relative : bool, optional
            If true, `error_tol`, `edge_length_min` and `edge_length_max` are
            considered as a factors with which to scale the mean edge length of
            the current surface rather than an absolute values.
        inplace : bool, optional
            _description_, by default False

        Returns
        -------
        _type_
            _description_
        """
        if relative:
            edge_norm_mean = self.edges_norm().mean()
            error_tol = error_tol * edge_norm_mean
            edge_length_min = edge_length_min * edge_norm_mean
            edge_length_max = edge_length_max * edge_norm_mean

        if face_is_selected is not None:
            face_is_selected = _ensure_array_is_index(face_is_selected, self.n_faces)
        if vertex_is_constrained is not None:
            vertex_is_constrained = _ensure_array_is_index(
                vertex_is_constrained, self.n_vertices
            )

        v, f, fid, v_pmap, f_pmap = pmp.adaptive_remeshing(
            self.vertices,
            self.faces,
            error_tol,
            edge_length_min,
            edge_length_max,
            self.face_id,
            face_is_selected,
            vertex_is_constrained,
            edge_is_constrained,
            n_iter,
            protect_constraints,
            collapse_constraints,
            do_split,
            do_collapse,
            do_flip,
            number_of_relaxation_steps,
            disallow_surface_crossing,
        )
        if inplace:
            self.vertices = v
            self.faces = f
            self.face_id = fid
            self.data.vertex["original_id"] = v_pmap
            self.data.face["original_id"] = f_pmap
            return self
        else:
            vd = dict(original_id=v_pmap)
            fd = dict(original_id=f_pmap)
            return self.new(v, f, face_id=fid, vertex_data=vd, face_data=fd)

    def remesh_sizing(
        self,
        sizing: npt.ArrayLike,
        face_is_selected: npt.ArrayLike | None = None,
        vertex_is_constrained: npt.ArrayLike | None = None,
        edge_is_constrained: npt.ArrayLike | None = None,
        *,
        n_iter: int = 1,
        # relative: bool = False,
        protect_constraints: bool = False,
        collapse_constraints: bool = True,
        do_split: bool = True,
        do_collapse: bool = True,
        do_flip: bool = True,
        number_of_relaxation_steps: int = 1,
        disallow_surface_crossing: bool = False,
        inplace: bool = False,
    ):
        """Isotropic remeshing using a custom sizing field.

        Parameters
        ----------
        custom :
            Custom sizing field. One value per vertex.
        n_iter : int, optional
            _description_, by default 1
        protect_constraints : bool, optional
            If true, the edges set as constrained in edge_is_constrained
            (or by default the boundary edges) are neither split nor collapsed
            during remeshing.
        face_is_selected : npt.ArrayLike | None, optional
            Remesh only a subset of the faces in `self`.
        edge_is_constrained: npt.ArrayLike | None = None
            Do not remesh these edges.
            * A constrained edge can be split or collapsed, but not flipped,
                nor its endpoints moved by smoothing.
            * Sub-edges generated by splitting are set to be constrained.
            * Patch boundary edges (i.e. incident to only one face in the
                range) are always considered as constrained edges.
        relative : bool, optional
            If true, `error_tol`, `edge_length_min` and `edge_length_max` are
            considered as a factors with which to scale the mean edge length of
            the current surface rather than an absolute values.
        inplace : bool, optional
            _description_, by default False

        Returns
        -------
        _type_
            _description_
        """
        assert len(sizing) == self.n_vertices
        # if relative:
        #     edge_norm_mean = self.edges_norm().mean()
        #     error_tol = error_tol * edge_norm_mean
        #     edge_length_min = edge_length_min * edge_norm_mean
        #     edge_length_max = edge_length_max * edge_norm_mean

        if face_is_selected is not None:
            face_is_selected = _ensure_array_is_index(face_is_selected, self.n_faces)
        if vertex_is_constrained is not None:
            vertex_is_constrained = _ensure_array_is_index(
                vertex_is_constrained, self.n_vertices
            )

        v, f, fid, v_pmap, f_pmap = pmp.custom_remeshing(
            self.vertices,
            self.faces,
            sizing,
            self.face_id,
            face_is_selected,
            vertex_is_constrained,
            edge_is_constrained,
            n_iter,
            protect_constraints,
            collapse_constraints,
            do_split,
            do_collapse,
            do_flip,
            number_of_relaxation_steps,
            disallow_surface_crossing,
        )
        if inplace:
            self.vertices = v
            self.faces = f
            self.face_id = fid
            self.data.vertex["original_id"] = v_pmap
            self.data.face["original_id"] = f_pmap
            return self
        else:
            vd = dict(original_id=v_pmap)
            fd = dict(original_id=f_pmap)
            return self.new(v, f, face_id=fid, vertex_data=vd, face_data=fd)

    def remesh_uniform(
        self,
        target_edge_length: float,
        face_is_selected: npt.ArrayLike | None = None,
        vertex_is_constrained: npt.ArrayLike | None = None,
        edge_is_constrained: npt.ArrayLike | None = None,
        *,
        n_iter: int = 1,
        relative: bool = False,
        protect_constraints: bool = False,
        collapse_constraints: bool = True,
        do_split: bool = True,
        do_collapse: bool = True,
        do_flip: bool = True,
        number_of_relaxation_steps: int = 1,
        disallow_surface_crossing: bool = False,
        inplace: bool = False,
    ):
        """Uniform remeshing using a uniform sizing field.

        Adds `original_id` fields to vertex and face data where -1 marks a new
        vertex or face.

        Parameters
        ----------
        target_edge_length : float
            This remeshing uses a uniform sizing field where this value
            specifies the desired (global) target edges length in output.
        face_is_selected : npt.ArrayLike | None
            Remesh only this subset of faces.
        vertex_is_constrained : npt.ArrayLike | None

        edge_is_constrained: npt.ArrayLike | None
            Do not remesh these edges.
            * A constrained edge can be split or collapsed, but not flipped,
                nor its endpoints moved by smoothing.
            * Sub-edges generated by splitting are set to be constrained.
            * Patch boundary edges (i.e. incident to only one face in the
                range) are always considered as constrained edges.
        n_iter : int, optional
            Number of remeshing iterations (default = 1)
        relative : bool, optional
            If true, `target_edge_length` is considered as a factor with which
            to scale the mean edge length of the current surface rather than
            an absolute value.
        collapse_constraints : bool
            Allow collapse of constrained edges.
        do_split : bool
            Allow face splits during remeshing.
        do_collapse : bool
            Allow face collapse during remeshing.
        do_flip : bool
            Allow face flips during remeshing.
        protect_constraints : bool
            If true, the edges set as constrained in edge_is_constrained
            (or, by default, the boundary edges) are neither split nor
            collapsed during remeshing.
        number_of_relaxation_steps : 1
            Number of Laplacian smoothing
        inplace : bool, optional
            _description_, by default False

        Returns
        -------
        A remeshed instance of self.

        Notes
        -----
        """
        if relative:
            target_edge_length = target_edge_length * self.edges_norm().mean()

        if face_is_selected is not None:
            face_is_selected = _ensure_array_is_index(face_is_selected, self.n_faces)
        if vertex_is_constrained is not None:
            vertex_is_constrained = _ensure_array_is_index(
                vertex_is_constrained, self.n_vertices
            )

        v, f, fid, v_pmap, f_pmap = pmp.isotropic_remeshing(
            self.vertices,
            self.faces,
            target_edge_length,
            self.face_id,
            face_is_selected,
            vertex_is_constrained,
            edge_is_constrained,
            n_iter,
            protect_constraints,
            collapse_constraints,
            do_split,
            do_collapse,
            do_flip,
            number_of_relaxation_steps,
            disallow_surface_crossing,
        )
        if inplace:
            self.vertices = v
            self.faces = f
            self.face_id = fid
            self.data.vertex["original_id"] = v_pmap
            self.data.face["original_id"] = f_pmap
            return self
        else:
            vd = dict(original_id=v_pmap)
            fd = dict(original_id=f_pmap)
            return self.new(v, f, face_id=fid, vertex_data=vd, face_data=fd)

    def remeshing_with_projection(
        self, method="isotropic", tris=None, weights=None, data=None, **kwargs
    ):
        match method:
            case "adaptive":
                # siso = self.adaptive_remeshing(0.5, 0.5, 2.0, n_iter=3, relative_edge_length=True)
                sr = self.remesh_adaptive(**kwargs)
            case "isotropic":
                # siso = self.isotropic_remeshing(0.5, n_iter=3, relative_edge_length=True)
                sr = self.remesh_uniform(**kwargs)
            case _:
                raise ValueError(f"Invalid `method` {method}.")

        if tris is not None and weights is not None:
            v = np.sum(self.mesh(tris) * weights[..., None], 1)
        else:
            v = self.vertices
        tris_on_sr, weights_on_sr, _, _ = sr.project_points(v)

        if data is None:
            return sr, tris_on_sr, weights_on_sr
        else:
            tris_on_self, w_on_self, _, _ = self.project_points(sr.vertices)
            data_proj = np.sum(data[self.faces[tris_on_self]] * w_on_self, 1)
            return sr, tris_on_sr, weights_on_sr, data_proj

    def inflate(self):
        raise NotImplementedError

    def deflate(self):
        raise NotImplementedError

    def orient(self, outward_orientation: bool = True):
        """Ensure that the surface is consistently oriented."""
        v, f = pmp.orient(self.vertices, self.faces, outward_orientation)
        return self.new(v, f, keep_vertex_data=True, keep_face_data=True)

    def points_inside(self, points: npt.ArrayLike, on_boundary_is_inside: bool = True):
        """For each point in `points`, test it is inside the surface or not."""
        points = np.atleast_2d(points)
        return pmp.points_inside_surface(
            self.vertices, self.faces, points, on_boundary_is_inside
        )

    def principal_curvatures(self):
        """Compute principal curvatures and corresponding directions. From these,
        the following curvature estimates can easily be calculated

        Mean curvature

            H = 0.5*(k1+k2)

        Gaussian curvature

            K = k1*k2


        Parameters
        ----------
        v : npt.NDArray
            Vertices
        f : npt.NDArray
            Faces

        Returns
        -------
        D : ndarray
            Principal curvatures with k1 and k2 (maximum and minimum curvature,
            respectively) in first and second column.
        E : ndarray
            Principal directions corresponding to the principal curvatures
            (E[:, 0] and E[:, 1] correspond to k1 and k2, respectively).

        Notes
        -----
        This function is similar to Freesurfer's
        `MRIScomputeSecondFundamentalForm`.
        """
        n = self.n_vertices
        adj = self.adjacency_matrix()
        vn = self.vertex_normals()
        vt = cortech.utils.compute_tangent_vectors(vn)

        m = np.array(adj.sum(1)).squeeze().astype(int)  # number of neighbors
        muq = np.unique(m)

        # Estimate the parameters of the second fundamental form at each vertex.
        # The second fundamental form is a quadratic form on the tangent plane of
        # the vertex
        # (see https://en.wikipedia.org/wiki/Second_fundamental_form)

        # We cannot solve for all vertices at the same time as the number of
        # equations in the system equals the number of neighbors. However, we can
        # solve all vertices with the same number of neighbors concurrently as this
        # is broadcastable

        H_uv = np.zeros((n, 2, 2))
        for mm in muq:
            i = np.where(m == mm)[0]
            vi = self.vertices[i]
            ni = self.vertices[adj[i].indices.reshape(-1, mm)]  # neighbors

            H_uv[i] = self._second_fundamental_form_coefficients(vi, ni, vt[i], vn[i])

            # # only needed for bad conditioning?
            # rsq = A[:,:2].sum(1) # u**2 + v**2
            # k = b/rsq
            # kmin[i] = k.min()
            # kmax[i] = k.max()

        # Estimate curvature from the second fundamental form
        # (see https://en.wikipedia.org/wiki/Principal_curvature)
        # D = principal curvatures
        # E = principal directions, i.e., the directions of maximum and minimum
        #     curvatures.
        # Positive curvature means that the surface bends towards the normal (e.g.,
        # in a sulcus)
        D, E = np.linalg.eigh(H_uv)
        # sort in *descending* order
        D = D[:, ::-1]
        E = E[:, ::-1]
        # Rotate the tangent vectors so they correspond to the principal
        # curvature directions (i.e., we are back in the original space).
        E_tangent = E.swapaxes(1, 2) @ vt
        return D, E_tangent

    def remove_almost_degenerate_faces(
        self,
        face_is_selected: npt.ArrayLike | None = None,
        cap_threshold=-0.9396926207859083,
        needle_threshold=4.0,
        constrain_border_edges: bool = True,
        constrain_patch_edges: bool = True,
        vertex_is_constrained: npt.ArrayLike | None = None,
        edge_is_constrained: npt.ArrayLike | None = None,
        inplace: bool = False,
    ):
        """Remove faces that are caps or needles. Caps are faces with one angle
        close to 180 degrees; needles are faces where the longest/shortest edge
        ratio is high.

        Parameters
        ----------
        cap_threshold : float
            Specified as the cosine to the angle (i.e., -1 corresponds to 180
            degrees), this gives the threshold below which a triangle is
            considered a cap.
        needle_threshold : float
            The longest/shortest edge ratio above which a triangle is
            considered a needle.
        edge_is_constrained:
        """
        if face_is_selected is not None:
            face_is_selected = _ensure_array_is_index(face_is_selected, self.n_faces)
        if vertex_is_constrained is not None:
            vertex_is_constrained = _ensure_array_is_index(
                vertex_is_constrained, self.n_vertices
            )
        if constrain_border_edges:
            border = self.find_border_edges().reshape(-1, 2)
        else:
            border = np.empty((0, 2))
        if constrain_patch_edges:
            patch = self.find_patch_edges().reshape(-1, 2)
        else:
            patch = np.empty((0, 2))

        ec = np.concat((border, patch))

        if edge_is_constrained is not None:
            ec = np.concat((edge_is_constrained, ec))

        v, f, vid, fid = pmp.remove_almost_degenerate_faces(
            self.vertices,
            self.faces,
            face_is_selected,
            cap_threshold,
            needle_threshold,
            vertex_is_constrained,
            ec,
        )
        if inplace:
            raise NotImplementedError("need to handle face_id ...")
            self.vertices = v
            self.faces = f
            self.data.vertex["original_id"] = vid
            self.data.face["original_id"] = fid
            return self
        else:
            vd = {k:v[vid] for k,v in self.data.vertex.items()}
            if "original_id" not in vd:
                vd["original_id"] = vid

            fd = {k:v[fid] for k,v in self.data.face.items()}
            if "original_id" not in fd:
                fd["original_id"] = fid

            return self.new(
                v, f, face_id=self.face_id[fid], vertex_data=vd, face_data=fd
            )

    def remove_self_intersections(self, select: npt.ArrayLike | None = None):
        """Attempt to remove self-intersections by smoothing and possibly hole
        filling.

        Raises
        ------
        RuntimeError
            If unable to remove all self-intersections.
        """
        v, f, vid, fid = pmp.remove_self_intersections(
            self.vertices, self.faces, select
        )
        vd = dict(original_id=vid)
        fd = dict(original_id=fid)
        return self.new(v, f, vertex_data=vd, face_data=fd)

    @staticmethod
    def _second_fundamental_form_coefficients(vi, ni, vit, vin):
        """

        V = number of vertices
        N = number of neighbors

        vi : vertex at which to estimate curvature (V, 3)
        ni : neighbors (V, N, 3)
        vit : vertex tangent plane vectors (V, 2, 3)
        vin : vector normal (V, 3)

        """
        n_vi = vi.shape[0]

        # Fit a quadratic function centered on the current vertex using its
        # tangent vectors (say, u and v) as basis. The "function values" are
        # the distances from each neighbor to its projection on the tangent
        # plane
        nivi = ni - vi[:, None]
        # Quadratic features
        # (inner product of tangent vectors and vector from v to its neighbors)
        uv = vit[:, :, None] @ nivi[:, None].swapaxes(2, 3)
        uv = uv[:, :, 0]  # (V, 2, N)

        A = np.concatenate(
            (uv**2, 2 * np.prod(uv, axis=1, keepdims=True)), axis=1
        ).swapaxes(1, 2)
        # Function values
        # (inner product of normal vector and vector from v to its neighbors)
        b = nivi @ vin[..., None]
        b = b[..., 0]

        # Least squares solution
        U, S, Vt = np.linalg.svd(A, full_matrices=False)

        # coefficients for u**2, v**2, u*v
        x = Vt.swapaxes(1, 2) @ (U.swapaxes(1, 2) @ b[..., None] / S[..., None])
        x = x[..., 0]

        # Estimate the coefficients of the second fundamental form
        # Hessian
        H_uv = np.zeros((n_vi, 2, 2))
        H_uv[:, 0, 0] = 2 * x[:, 0]
        H_uv[:, 1, 1] = 2 * x[:, 1]
        H_uv[:, 0, 1] = H_uv[:, 1, 0] = 2 * x[:, 2]

        return H_uv.squeeze()

    def self_intersections(self):
        """Compute intersecting pairs of triangles."""
        return pmp.self_intersections(self.vertices, self.faces)

    def simplify(self, stop_face_count: int, inplace: bool = False):
        """Decimate the surface by edge collapse until `stop_face_count` number
        of faces has been reached.

        Parameters
        ----------
        stop_face_count
            Target number of faces.
        inplace : bool, optional
            Modify the surface in place(default = False).


        Returns
        -------
        surface
            New Surface or inplace update of self.

        Notes
        -----
        CGAL::Surface_mesh_simplification::edge_collapse
        """
        v, f = sms.simplify(self.vertices, self.faces, stop_face_count)
        if inplace:
            self.vertices = v
            self.faces = f
        else:
            return self.new(v, f)

    def skeletonize(self):
        """Return the skeleton (medial axis) of `self`.

        vertices :
        edges :

        """
        return smskel.skeletonize(self.vertices, self.faces)

    def smooth_angle_and_area(
        self,
        constrained_vertices: npt.ArrayLike | None = None,
        use_angle_smoothing: bool = True,
        use_area_smoothing: bool = False,
        use_delaunay_flips: bool = True,
        use_safety_constraints: bool = False,
        n_iter: int = 1,
        inplace: bool = False,
    ):
        v = pmp.smooth_angle_and_area(
            self.vertices,
            self.faces,
            constrained_vertices,
            n_iter,
            use_angle_smoothing,
            use_area_smoothing,
            use_delaunay_flips,
            use_safety_constraints,
        )
        if inplace:
            self.vertices = v
        else:
            return self.new(v, keep_vertex_data=True, keep_face_data=True)

    def smooth_shape(
        self,
        time: float = 0.1,
        n_iter: int = 1,
        constrained_vertices: npt.NDArray | None = None,
        inplace: bool = False,
    ):
        """Perform shape smoothing via mean curvature flow.

        Parameters
        ----------
        constrained_vertices:
            Indices of vertices to fix (smoothing will not be applied to these
            vertices).
        time
        n_iter
        inplace : bool

        References
        ----------
        https://doc.cgal.org/latest/Polygon_mesh_processing/index.html
        """
        v = pmp.smooth_shape(
            self.vertices, self.faces, constrained_vertices, time, n_iter
        )
        if inplace:
            self.vertices = v
        else:
            return self.new(v, keep_vertex_data=True, keep_face_data=True)

    def smooth_shape_by_curvature_threshold(
        self,
        time: float = 0.1,
        n_iter: int = 1,
        curv_threshold: float = 0.0,
        apply_above_curv_threshold: bool = True,
        ball_radius: float = -1.0,
        inplace: bool = False,
    ):
        """Perform shape smoothing via mean curvature flow while constraining
        vertices whose curvature is either above or below a certain threshold.
        This allows strict shrinking or inflation of the surface whereas the
        standard mean curvature flow of vertices (as performed by
        `smooth_shape`) will shrink convex areas and inflate concave areas. The
        default settings (`curv_threshold = 0.0` and
        `apply_above_curv_threshold = True`) results in strict shrinkage.

        Parameters
        ----------
        time : float
            Amount of smoothing to apply at each iteration (higher values means
            more aggressive smoothing).
        n_iter : int
            Number of curvature estimation and smoothing steps to apply.
        curv_threshold : float
            Apply smoothing to vertices above/below `curv_threshold` (default = 0.0).
        apply_above_curv_threshold : bool
            If true, apply smoothing to vertices whose curvature is *above*
            `curv_threshold` (and vice verse if false) (default = True). If
            true (and curv_threshold = 0.0), the surface will strictly shrink.
        ball_radius : float
            Smooth curvature estimates within a ball with `ball_radius`. Must
            be > 0.0 except -1.0 which disables smoothing (default = -1.0).
        inplace : bool

        References
        ----------
        https://doc.cgal.org/latest/Polygon_mesh_processing/index.html
        """
        v = pmp.smooth_shape_by_curvature_threshold(
            self.vertices,
            self.faces,
            time,
            n_iter,
            curv_threshold,
            apply_above_curv_threshold,
            ball_radius,
        )
        if inplace:
            self.vertices = v
        else:
            return self.new(v)

    def tangent_plane_vectors(self) -> npt.NDArray:
        """Compute vectors spanning the tangent plane of a vertex, i.e., the
        plane to which the vertex normal is orthogonal. The returned tangent
        vectors are orthogonal but their directions are arbitrary.

        Returns
        -------
        tangent vectors : npt
            Array of size (self.n_vertices, 2, 3).
        """
        return cortech.utils.compute_tangent_vectors(self.vertex_normals())

    def tangential_relaxation(
        self,
        constrained_vertices: npt.NDArray | None = None,
        n_iter: int = 1,
        inplace: bool = False,
    ):
        """

        Parameters
        ----------
        constrained_vertices:
            Indices of vertices.
        time
        n_iter
        inplace : bool

        References
        ----------
        https://doc.cgal.org/latest/Polygon_mesh_processing/index.html
        """
        v = pmp.tangential_relaxation(
            self.vertices, self.faces, constrained_vertices, n_iter
        )
        if inplace:
            self.vertices = v
            return self
        else:
            return self.new(v, keep_vertex_data=True)

    def triangle_quality(self):
        """The 'volume-length' quality metric for a triangle is defined as

            Q = 4*sqrt(3) * Area / sum(EdgeLengths**2)

        in table 6, row 4 of Shewchuk (2002). Q=0 (worst), Q=1 (best)

        References
        ----------
        Shewchuk (2002). What Is a Good Linear Finite Element? Interpolation,
            Conditioning, Anisotropy, and Quality Measures.
            https://people.eecs.berkeley.edu/~jrs/papers/elemj.pdf
        """
        a = 6.928203230275509  # 4 * sqrt(3.0)
        A = self.face_areas()
        E = self.edges_norm().reshape(-1, 3)
        return a * A / np.sum(E**2, -1)  # 0=worst, 1=best

    def vertex_normals(self):
        """ """
        face_normals = self.face_normals()
        out = np.stack(
            [
                np.bincount(
                    self.faces.ravel(),
                    weights=np.broadcast_to(n[:, None], self.faces.shape).ravel(),
                    minlength=self.n_vertices,
                )
                for n in face_normals.T
            ],
            axis=1,
        )
        return out / np.linalg.norm(out, ord=2, axis=1, keepdims=True)

    def stitch_borders(self, inplace: bool = False):
        v, f, vmap, fmap = pmp.stitch_borders(self.vertices, self.faces)
        vd = self.data.vertex.new_from_subset(vmap)
        fd = self.data.face.new_from_subset(fmap)
        key = "original_id"
        if key not in vd:
            vd[key] = vmap
        if key not in fd:
            fd[key] = fmap
        if inplace:
            self.vertices = v
            self.faces = f
            self.data = TriangulationData(vd, fd)
            return self
        else:
            return self.new(v, f, vertex_data=vd, face_data=fd)

    # def snap_borders(self):
    #     return pmp.snap_borders(self.vertices, self.faces)

    @classmethod
    def from_point_set(
        cls,
        points: npt.NDArray,
        alpha: float = 0.01,
        offset: float = 0.002,
        relative: bool = False,
    ):
        """Generate a surface from a point cloud by alpha wrapping.

        Parameters
        ----------
        points : _type_
            Points to be alpha wrapped.
        alpha : float
            Controls the size of the output triangles. Smaller value results in
            smaller triangles.
        offset : float
            Controls how tight the points should be wrapped. Smaller value
            gives a better approximation of the object.
        relative : bool, optional
            If true, `alpha` and `offset` are interpreted as relative to the
            diagonal length of the bounding box of `points`, i.e.,

                alpha = alpha * diagonal_length
                offset = offset * diagonal_length

        Returns
        -------
        _type_
            _description_
        """

        if relative:
            diag_length = np.linalg.norm(points.max(0) - points.min(0))
            alpha = diag_length * alpha
            offset = diag_length * offset

        v, f = alpha_wrap_3.alpha_wrap_3_points(points, alpha, offset)
        return cls(v, f)

    def alpha_wrap(
        self, alpha: float = 0.01, offset: float = 0.002, relative: bool = False
    ):
        """Generate a surface by alpha wrapping this surface.

        Parameters
        ----------
        alpha : float
            Controls the size of the output triangles. Smaller value results in
            smaller triangles.
        offset : float
            Controls how tight the points should be wrapped. Smaller value
            gives a better approximation of the object.
        relative : bool, optional
            If True, `alpha` and `offset` are interpreted as relative to the
            diagonal length of the bounding box of `points`, i.e.,

                alpha = alpha * diagonal_length
                offset = offset * diagonal_length

        Returns
        -------
        _type_
            _description_
        """
        v = self.vertices
        if relative:
            diag_length = self.diagonal_length()
            alpha = diag_length * alpha
            offset = diag_length * offset

        v, f = alpha_wrap_3.alpha_wrap_3_surface(v, self.faces, alpha, offset)
        return self.new(v, f)

    def vertex_and_opposing_edge(self):
        """For each vertex in a face, get the three pairs

            [ v_i, (v_j, v_k) ]
            [ v_j, (v_i, v_k) ]
            [ v_k, (v_i, v_j) ]

        i.e., the vertex and its opposing edge.
        """
        vs = np.arange(self.vertices_per_face)
        vertex_opposite_edge = np.concatenate(
            [
                vs[np.isin(vs, e, assume_unique=True, invert=True)]
                for e in self.edge_pairs
            ]
        )
        # indices of edge pairs associated with vertex_opposite_edge
        vertex_edges = np.stack(
            [np.where(v == self.edge_pairs)[0] for v in vertex_opposite_edge]
        )
        return vertex_edges, vertex_opposite_edge

    def opposing_angles(
        self, faces: npt.ArrayLike | None = None, min_edge_length=1e-6, min_angle=1e-3
    ):
        """For each face, compute the angle opposite each edge. Optionally,
        integrate the total angle at each vertex

        Theta in Fig. 3 (c) of Meyer (2003).

        Parameters
        ----------
        integrate_vertex_angles
            For each vertex, integrate the corresponding angles for all faces
            which it is part of.


        """
        # EI = self.topology.edge_pairs
        # VI = self.topology.vertex_edges
        # V = self.topology.vertex_opposite_edge
        edge_idx = self.edge_pairs
        e_op_vi, vi = self.vertex_and_opposing_edge()

        m = self.mesh(faces)
        E = np.stack([m[:, i] - m[:, j] for i, j in edge_idx])
        # edge_norm = self.edges_norm().reshape(-1,3)
        edge_norm = np.maximum(np.linalg.vector_norm(E, axis=-1), min_edge_length)

        # we need to clip due to numerical inaccuracies
        face_angles = np.clip(
            np.acos(
                np.clip(
                    np.stack(
                        [
                            np.sum(
                                self._bool_to_sign(edge_idx[ej, 0] == vi)
                                * E[ej]
                                * self._bool_to_sign(edge_idx[ek, 0] == vi)
                                * E[ek],
                                -1,
                            )
                            / (edge_norm[ej] * edge_norm[ek])
                            for vi, (ej, ek) in zip(vi, e_op_vi)
                        ],
                        -1,
                    ),
                    -1.0,
                    1.0,
                )
            ),
            min_angle,
            np.pi - min_angle,
        )

        return face_angles

    def collapse_halfedges(self, halfedges):
        """Collapse a number of halfedges. By halfedges (CGAL terminology), we
        mean a *directed* edge.

        A few checks are performed to verify the validity of the edge collapse
        but generally it is the responsibility of the user to ensure that
        progressive edge collapses will give the desired outcome.

        Parameters
        ----------
        halfedges
            An array of shape (n,2) where the first and second columns are the
            sources and targets of the edges, respectively. Edges are collapsed
            by collapsing the source vertices onto the target vertices.

        Returns
        -------
        _type_
            _description_


        """
        assert halfedges.ndim == 2 and halfedges.shape[1] == 2
        v, f, fid, v_pmap, f_pmap = pmp.collapse_halfedges(
            self.vertices, self.faces, halfedges, self.face_id
        )
        vd = dict(original_id=v_pmap)
        fd = dict(original_id=f_pmap)
        return self.new(v, f, face_id=fid, vertex_data=vd, face_data=fd)

    def collapse_short_edges(
        self,
        target_edge_length: float,
        face_is_selected: npt.ArrayLike | None = None,
        vertex_is_constrained: npt.ArrayLike | None = None,
        edge_is_constrained: npt.ArrayLike | None = None,
        *,
        relative: bool = False,
        inplace: bool = False,
    ):
        """_summary_

                Parameters
        ----------
        target_edge_length : float
            _description_
        face_is_selected : npt.ArrayLike | None, optional
            Remesh only a subset of the faces in `self`.
        edge_is_constrained: npt.ArrayLike | None = None
            Do not remesh these edges.
            * A constrained edge can be split or collapsed, but not flipped,
                nor its endpoints moved by smoothing.
            * Sub-edges generated by splitting are set to be constrained.
            * Patch boundary edges (i.e. incident to only one face in the
                range) are always considered as constrained edges.
        relative : bool, optional
            If true, `target_edge_length` is considered as a factor with which
            to scale the mean edge length of the current surface rather than
            an absolute value.
        inplace : bool, optional
            _description_, by default False

        Returns
        -------
        _type_
            _description_


        """
        if relative:
            target_edge_length = target_edge_length * self.edges_norm().mean()

        if face_is_selected is not None:
            face_is_selected = _ensure_array_is_index(face_is_selected, self.n_faces)
        if vertex_is_constrained is not None:
            vertex_is_constrained = _ensure_array_is_index(
                vertex_is_constrained, self.n_vertices
            )

        v, f, fid, v_pmap, f_pmap = pmp.collapse_short_edges(
            self.vertices,
            self.faces,
            target_edge_length,
            self.face_id,
            face_is_selected,
            vertex_is_constrained,
            edge_is_constrained,
        )
        if inplace:
            self.vertices = v
            self.faces = f
            self.face_id = fid
            self.data.vertex["original_id"] = v_pmap
            self.data.face["original_id"] = f_pmap
            return self
        else:
            vd = dict(original_id=v_pmap)
            fd = dict(original_id=f_pmap)
            return self.new(v, f, face_id=fid, vertex_data=vd, face_data=fd)

    def cotangents(self, face_angles: npt.NDArray | None = None):
        """Compute the cotangent to `face_angles`, i.e., all angles in

        Parameters
        ----------
        face_angles : npt.NDArray | None, optional
            _description_, by default None

        Returns
        -------
        _type_
            _description_
        """
        face_angles = self.opposing_angles() if face_angles is None else face_angles
        return 1.0 / np.tan(face_angles)

    def voronoi_area(
        self, face_angles: npt.NDArray | None = None, apply_correction: bool = True
    ):
        """Calculate Voronoi area (eq. 7) of each vertex or, if
        `apply_correction` is True, calculcate "A_mixed" (fig. 4) from Meyer
        (2003).

        Parameters
        ----------

        Returns
        -------

        References
        ----------
        Meyer (2003). Discrete Differential-Geometry Operator for Triangulated
            2-Manifolds.
        """
        face_angles = self.opposing_angles() if face_angles is None else face_angles
        cotangents = self.cotangents(face_angles).ravel()

        edges = self.edges()
        edge_len_sq = np.ravel(self.edges_norm(edges) ** 2)

        # The two contributions to the Voronoi area
        # A = (cot_alpha_ij + cot_beta_ij) * (x_i - x_j)
        #   = cot_alpha_ij * (x_i - x_j) + cot_beta_ij * (x_i - x_j)
        cot_x_E2_0 = cotangents * edge_len_sq

        if apply_correction:
            # Each cot_ij * (x_i - x_j) is collected into both x_i and x_j,
            # however, the angle might be obtuse at x_i but not x_j (or vice
            # versa). Hence, we need to duplicate the array: one where x_i is the
            # source vertex and one where x_j is the source vertex
            cot_x_E2_1 = cot_x_E2_0.copy()

            # The Voronoi areas are not valid for obtuse triangles (i.e.,
            # triangles with any angle larger than pi/2). Apply correction
            # (fig. 4)
            is_obtuse_angle = face_angles > np.pi / 2.0
            is_obtuse_triangle = is_obtuse_angle.any(-1)

            # Get obtuse-ness at each vertex (related to source vertex in last dim)
            obtuse = is_obtuse_angle[..., self.edge_pairs].reshape(-1, 2)
            obtuse_tri = np.broadcast_to(
                is_obtuse_triangle[..., None], face_angles.shape
            ).ravel()

            face_area = np.broadcast_to(
                self.face_areas()[..., None], face_angles.shape
            ).ravel()

            # If angle is obtuse at x (vertex of interest), use face_area / 2.0
            # instead of Voronoi area contribution
            # (The factor 4.0 is to compensate for 1.0 / 8.0 later)
            cot_x_E2_0[obtuse[..., 0]] = 0.5 * face_area[obtuse[..., 0]] * 4.0
            cot_x_E2_1[obtuse[..., 1]] = 0.5 * face_area[obtuse[..., 1]] * 4.0

            # If not obtuse at x but triangle is obtuse at any vertex, use
            # face_area / 4.0 instead of Voronoi area contribution
            m = obtuse_tri & ~obtuse[..., 0]
            cot_x_E2_0[m] = 0.25 * face_area[m] * 4.0
            m = obtuse_tri & ~obtuse[..., 1]
            cot_x_E2_1[m] = 0.25 * face_area[m] * 4.0
        else:
            cot_x_E2_1 = cot_x_E2_0

        # collect all contributions per vertex
        A_mixed = np.bincount(
            edges.T.ravel(),
            weights=np.concat((cot_x_E2_1, cot_x_E2_0)),
            minlength=self.n_vertices,
        )
        A_mixed /= 8.0
        return A_mixed

    @staticmethod
    def _bool_to_sign(b: bool):
        return 1.0 if b else -1.0

    def degree(self, edges: npt.NDArray | None = None):
        edges = self.edges() if edges is None else edges
        return 0.5 * np.bincount(edges.ravel())

    # def degree_matrix(self, A: scipy.sparse.csr_array | None = None):
    #     A = self.vertex_adjacency() if A is None else A
    #     return scipy.sparse.diags_array(A.sum(1))

    # def laplacian_matrix(
    #     self,
    #     A: scipy.sparse.csr_array | None = None,
    #     D: scipy.sparse.dia_array | None = None,
    # ):
    #     A = self.vertex_adjacency() if A is None else A
    #     D = self.degree_matrix(A) if D is None else D
    #     return D - A

    def mass_matrix(self, mode="voronoi area", inverse: bool = False):
        match mode:
            case "degree":
                mass = self.degree()
            case "voronoi area":
                mass = self.voronoi_area()
            case _:
                raise ValueError("Invalid mass matrix ")
        return scipy.sparse.diags_array(1.0 / mass if inverse else mass)

    def stiffness_matrix(self, mode: str = "cotangent"):
        """Form a stiffness matrix from the geometry of the surface.

        Parameters
        ----------
        mode : str


        Returns
        -------
        S : scipy.sparse.csr_array
            The stiffness matrix.

        """
        edges = self.edges()

        match mode:
            case "uniform":
                # 1 if neighbor
                # data =
                data = 0.5 * np.ones_like(edges[:, 0]).ravel()
            case "distance-inverse":
                # distance to neighbor
                data = 0.5 * 1 / self.edges_norm().ravel()

            case "cotangent":
                # Stiffness matrix (cotangent of angles)
                #
                #   L[i,j] = L[j,i] = -0.5 * (cot[a] + cot[b])
                #
                # where a and b are the angles of the edge between i and j.
                cot = self.cotangents().ravel()
                data = 0.5 * cot

        data = np.broadcast_to(data[:, None], edges.shape).T.ravel()
        ix_row = edges.T.ravel()
        ix_col = edges[:, ::-1].T.ravel()
        S = scipy.sparse.csr_array(
            (data, (ix_row, ix_col)), shape=(self.n_vertices, self.n_vertices)
        )
        # S.setdiag(-S.sum(1))

        return S

    def laplacian_matrix(
        self,
        mass_matrix: str = "voronoi area",
        stiffness_matrix: str = "cotangent",
    ):
        """Compute the Laplacian matrix, L, of the discrete Laplace-Beltrami
        operator.

        Computes an estimate of the mean curvature over a function at each
        vertex using discrete Laplace-Beltrami operator. If `f` is None, we
        compute the curvature of the surface itself (i.e., using the vertex
        positions).

        The Laplace-Beltrami operator (also known as the mean curvature
        normal operator)

            K(i) = 2 * H(i) * n(i)
            K(i) = 0.5 * 1.0 / area * sum_{j in N(i)} [ cot(a_ij) + cot(b_ij) ] * (f_i - f_j)

        where N(i) is the neighborhood of i, n(i) is the normal at i, and H(i)
        is the mean curvature. The latter is therefore given by

            H(i) = 0.5 * n(i).T * K(i)  # signed
                = 0.5 * |K(i)|         # unsigned

        Parameters
        ----------
        mass_matrix : str
            The type of mass matrix to use.
        stiffness_matrix : str
            The type of stiffness matrix to use.

        Returns
        -------
        _type_
            _description_

        References
        ----------
        Meyer et al. (2003). Discrete Differential-Geometry Operators for
            Triangulated 2-Manifolds.
        https://computergraphics.stackexchange.com/questions/1718/what-is-the-simplest-way-to-compute-principal-curvature-for-a-mesh-triangle
        """
        M_inv = self.mass_matrix(mass_matrix, inverse=True)
        S = self.stiffness_matrix(stiffness_matrix)

        # Mass matrix (vertex areas)

        # edges = self.compute_edges()
        # diff_vector = np.diff(f[edges], axis=1).squeeze()
        # cot_vec_sum = torch.zeros_like(f)
        # cot_vec_sum = torch.index_add(cot_vec_sum, 1, edges[:, 0], cot * diff_vector)
        # cot_vec_sum = torch.index_add(cot_vec_sum, 1, edges[:, 1], -cot * diff_vector)
        # return 0.5 * 1.0 / atleast_nd_append(vertex_area, f.ndim) * cot_vec_sum

        return M_inv @ S
