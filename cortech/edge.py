import numpy as np
import numpy.typing as npt
import scipy

from cortech.data import ElementData
import cortech.graph
from cortech.polynomial import Polynomial
from cortech.utils import _ensure_array_is_index, map_values

class EdgeData:
    def __init__(
        self,
        vertex: dict | ElementData | None = None,
        edge: dict | ElementData | None = None,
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

        match edge:
            case None:
                self.edge = ElementData()
            case ElementData():
                self.edge = edge
            case dict():
                self.edge = ElementData(edge)
            case _:
                raise ValueError()

    def __str__(self):
        s = "\033[1mVertex data\033[0m\n" + str(self.vertex) + "\n\n"
        s += "\033[1mEdge data\033[0m\n" + str(self.edge)
        return s

    def __repr__(self):
        s = "\033[1mVertex data\033[0m\n" + repr(self.vertex) + "\n\n"
        s += "\033[1mEdge data\033[0m\n" + repr(self.edge)
        return s

class NonManifoldEdges:
    def __init__(
        self,
        vertices: npt.ArrayLike,
        edges: npt.ArrayLike,
        edge_id: npt.ArrayLike | int | None = None,
        vertex_data: ElementData | dict | None = None,
        edge_data: ElementData | dict | None = None
    ):
        vr = np.arange(len(vertices))
        uv = np.unique(edges)
        if (vr.size != uv.size) or (not np.all(vr == uv)):
            vertices = vertices[uv]
            edges = map_values(uv, vr, edges)
            if vertex_data is None:
                vertex_data = dict(map_id=uv)
            else:
                assert "map_id" not in vertex_data
                vertex_data["map_id"] = uv
        self.vertices = vertices
        self.edges = edges
        self.edge_id = edge_id

        vertex_data = ElementData(vertex_data, self.n_vertices)
        edge_data = ElementData(edge_data, self.n_edges)
        self.data = EdgeData(vertex_data, edge_data)

    # Properties

    @property
    def edge_id(self):
        return self._edge_id

    @edge_id.setter
    def edge_id(self, value):
        value = np.asarray(value) if isinstance(value, (list, tuple)) else value
        if value is None:
            self._edge_id = np.full(self.n_edges, 0)
        elif isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.integer):
            assert len(value) == self.n_edges and value.ndim == 1
            self._edge_id = np.asarray(value)
        elif np.issubdtype(type(value), np.integer):
            self._edge_id = np.full(self.n_edges, value)
        else:
            raise ValueError(f"Invalid edge_id ({value})")

    @property
    def edges(self):
        return self._edges

    @edges.setter
    def edges(self, value):
        value = np.atleast_2d(np.asarray(value)).astype(int)
        assert value.ndim == 2
        self._edges = value
        self.n_edges, self.vertices_per_edge = value.shape
        self.ne = self.n_edges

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

    def adjacency_matrix(self, include_self: bool = False):
        """Assemble the vertex adjacency matrix."""

        row_ind = self.edges.ravel()
        col_ind = self.edges[:,::-1].ravel()
        data = np.ones_like(row_ind)
        shape = (self.n_vertices, self.n_vertices)

        A = scipy.sparse.csr_array((data, (row_ind, col_ind)), shape)
        if include_self:
            A = A.tolil()
            A.setdiag(1)
            A = A.tocsr()
        A.sum_duplicates()  # ensure canonical format
        A.data[:] = 1
        return A

    def connected_components(self):
        """Compute connected components.

        Returns
        -------
        ncc
            Number of vertices in each connected component.
        cc
            List of indices into `self.edges` forming each connected component.
        """
        A = self.adjacency_matrix()
        return scipy.sparse.csgraph.connected_components(A, directed=False)
        # cc_edges = []
        # for i in range(ncc):
        #     start = np.flatnonzero(cc == i)[0]
        #     polyline = scipy.sparse.csgraph.depth_first_order(
        #         A, start, directed=False, return_predecessors=False)
        #     cc_edges.append(self.edges[np.isin(self.edges, polyline).all(1)])
        # return cc_edges

    def duplicate_non_manifold_vertices(self):
        """Duplicate non-manifold vertices (i.e., those with degree > 2).

        Returns
        -------
        ManifoldEdge with the non-manifold vertices duplicated.
        """
        # vertex indices are 0, ..., n_vertices-1 so self.edges == inverse indices
        edges1d = self.edges.ravel()
        uv, degree = np.unique(self.edges, return_counts=True)
        nm_vertex_idx = np.flatnonzero(degree>2)
        # number of new vertices is the total number of duplicates minus the unique
        # number of vertices with a duplicate since we keep the first occurrence
        n_new_v = degree[nm_vertex_idx].sum() - nm_vertex_idx.size

        nmvi_in_edges1d = np.flatnonzero(np.isin(edges1d, uv[nm_vertex_idx]))
        # ui is the index of the *first* occurrence of each non-manifold vertex
        # we keep this and duplicate the remaining
        _, ui = np.unique(edges1d[nmvi_in_edges1d], return_index=True)
        v2dup_idx = np.setdiff1d(np.arange(nmvi_in_edges1d.size), ui)

        idx2dup_in_edges1d = nmvi_in_edges1d[v2dup_idx]
        # e.g., from [13, 13, 13, 99, 99, 190, ...]
        vi2dup_old = edges1d[idx2dup_in_edges1d]
        # to [3743, 3744, 3745, 3746, 3747, 3748, ...]
        vi2dup_new = np.arange(self.n_vertices, self.n_vertices + n_new_v)

        new_v = np.concat(
            (self.vertices, np.atleast_2d(self.vertices[vi2dup_old])),
            axis=0)
        new_e = edges1d.copy()
        new_e[idx2dup_in_edges1d] = vi2dup_new
        vd = {k: np.concat((v, v[vi2dup_old])) for k,v in self.data.vertex.items()}
        vd["original_id"] = np.concat((np.arange(self.n_vertices), vi2dup_old))

        return ManifoldEdges(new_v, new_e.reshape(-1, 2), self.edge_id, vd)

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
        e = self.edges if edges is None else np.asarray(edges)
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

    def smooth_laplacian(
        self,
        a: float = 0.33,
        n_iter: int = 1,
        select: npt.ArrayLike | None = None,
        array: npt.ArrayLike | None = None,
        inplace: bool = False,
    ):
        """Perform a number of explicit Laplacian smoothing steps.

        select
            Apply smoothing only to this subset.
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

        A = self.adjacency_matrix()
        array = cortech.graph.smooth_laplacian(array, A, a, n_iter, select)

        if apply_to_vertices:
            if inplace:
                self.vertices = array
                return self
            else:
                return type(self)(array, self.edges)
        else:
            return array

    def smooth_taubin(
        self,
        a: float = 0.33,
        b: float = -0.34,
        n_iter: int = 1,
        select: npt.ArrayLike | None = None,
        array: npt.ArrayLike | None = None,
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
                return type(self)(array, self.edges)
        else:
            return array

class ManifoldEdges(NonManifoldEdges):
    def __init__(
        self,
        vertices: npt.ArrayLike,
        edges: npt.ArrayLike,
        edge_id: npt.ArrayLike | int | None = None,
        vertex_data: ElementData | dict | None = None,
        edge_data: ElementData | dict | None = None
    ):
        assert not np.any(np.unique_counts(edges).counts > 2), "Non-manifold vertices in edges"
        super().__init__(vertices, edges, edge_id, vertex_data, edge_data)

    def curvature(self):
        """
        """
        A = self.adjacency_matrix()
        nn = np.array(A.sum(1)).squeeze().astype(int)  # number of neighbors
        assert np.unique(nn).max() < 3 # this should already be ensured...
        degree1 = nn == 1
        degree2 = nn == 2

        k = np.zeros(self.n_vertices)

        xyz = np.concat(
            (
                self.vertices[degree2][:,None],
                self.vertices[A[degree2].indices.reshape(-1,2)]
            ), axis=1
        )
        # reparameterization from xyz to "time"
        # t[0]   : the point at which we compute the curvature
        # t[1:2] : the neighboring points
        t = np.linalg.norm(xyz - xyz[:, [1]], axis=2)
        t /= t[:, [2]]

        p = Polynomial()
        p.fit(t, xyz, deg=2)
        k[degree2] = p.curvature(t[:, 0])
        k[degree1] = k[A[degree1].indices] # exactly one neighbor

        return k

    def split_curves(self, return_curves: bool = False):
        """Split the edges into a number of connected curves.

        Parameters
        ----------
        return_curves
            If True, return a list of OpenCurves and ClosedCurves. If False,
            return a list of indices to the vertices defining each curve.

        """
        counts = np.unique_counts(self.edges).counts
        A = self.adjacency_matrix()
        ncc, cc = scipy.sparse.csgraph.connected_components(A, directed=False)
        curves = []
        for i in range(ncc):
            idx = np.flatnonzero(cc == i)
            uc, uc_idx = np.unique(counts[idx], return_index=True)
            # assert not np.any(uc <= 2), "Some vertices occur more than two times in the edge soup"
            if np.any(occur_once := (uc == 1)):
                start = idx[uc_idx[occur_once][0]]
                curve_is_open = True
            else:
                start = idx[0]
                curve_is_open = False
            curve_idx = scipy.sparse.csgraph.depth_first_order(
                A, start, directed=False, return_predecessors=False)
            if return_curves:
                if curve_is_open:
                    curves.append(OpenCurve(self.vertices[curve_idx]))
                else:
                    curves.append(ClosedCurve(self.vertices[curve_idx]))
            else:
                curves.append(curve_idx)
        return curves


class Curve:
    def __init__(self, vertices: npt.ArrayLike):
        """Base class for open and closed curves defined by an ordered set of
        vertices, (0, 1, ..., n-1).
        """
        self.vertices = vertices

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

    def adjacency_matrix(self, include_self: bool = False):
        """Assemble the vertex adjacency matrix."""
        edges = self.edges()
        row_ind = edges.ravel()
        col_ind = edges[:,::-1].ravel()
        data = np.ones_like(row_ind)
        shape = (self.n_vertices, self.n_vertices)

        A = scipy.sparse.csr_array((data, (row_ind, col_ind)), shape)
        if include_self:
            A = A.tolil()
            A.setdiag(1)
            A = A.tocsr()
        A.sum_duplicates()  # ensure canonical format
        A.data[:] = 1
        return A

    def edges(self):
        raise NotImplementedError("This is implemented by OpenCurve and ClosedCurve.")

    def reverse(self):
        """Reverse the order of the vertices like

            (0, 1, ..., n-1) to (0, n-1, n-2, ..., 1)

        i.e., vertex 0 remains the first element.
        """
        return type(self)(np.roll(self.vertices[::-1],1,0))


class OpenCurve(Curve):
    def __init__(self, vertices: npt.ArrayLike):
        """Class defining an open curve. For a curve consisting of n vertices,
        the edges are

            (0, 1), (1, 2), ..., (n-2, n-1)

        """
        super().__init__(vertices)

    def edges(self):
        indices = np.arange(self.n_vertices)
        return np.stack((indices[:-1], indices[1:]), -1)

class ClosedCurve(Curve):
    def __init__(self, vertices: npt.ArrayLike):
        """Class defining a closed curve. For a curve consisting of n vertices,
        the edges are

            (0, 1), (1, 2), ..., (n-2, n-1), (n-1, 0)

        where the last edge closes the curve.
        """
        super().__init__(vertices)

    def edges(self):
        indices = np.arange(self.n_vertices)
        return np.stack((indices, np.roll(indices, -1)), -1)
