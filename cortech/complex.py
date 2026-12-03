import warnings

import numpy as np
import numpy.typing as npt

import scipy.sparse
from scipy.sparse.csgraph import connected_components

try:
    import pyvista as pv
    HAS_PYVISTA = True
except ImportError:
    HAS_PYVISTA = False

if HAS_PYVISTA:
    from cortech.utils_vtk import faces_and_cells_from_UnstructuredGrid

try:
    import tetgen
    HAS_TETGEN = True
except ImportError:
    HAS_TETGEN = False

# from cortech import merge
from  cortech.cgal import mesh_3
import cortech.cgal.tetrahedral_remeshing as tet_remesh
from cortech.data import ElementData
from cortech.surface import make_manifold_surface_if_possible, ManifoldSurface, NonManifoldSurface
import cortech.utils
from cortech.utils import _ensure_array_is_index

class Triangulation3Data:
    def __init__(
        self,
        vertex: dict | ElementData | None = None,
        cell: dict | ElementData | None = None,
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

        match cell:
            case None:
                self.cell = ElementData()
            case ElementData():
                self.cell = cell
            case dict():
                self.cell = ElementData(cell)
            case _:
                raise ValueError()
        self.fields = ["vertex", "cell"]

    def __str__(self):
        s = "\033[1mVertex data\033[0m\n" + str(self.vertex) + "\n\n"
        s += "\033[1mCell data\033[0m\n" + str(self.cell)
        return s

    def __repr__(self):
        s = "\033[1mVertex data\033[0m\n" + repr(self.vertex) + "\n\n"
        s += "\033[1mCell data\033[0m\n" + repr(self.cell)
        return s

class MeshComplexData(Triangulation3Data):
    def __init__(
        self,
        vertex: dict | ElementData | None = None,
        face: dict | ElementData | None = None,
        cell: dict | ElementData | None = None,
    ):
        super().__init__(vertex, cell)
        match face:
            case None:
                self.face = ElementData()
            case ElementData():
                self.face = face
            case dict():
                self.face = ElementData(face)
            case _:
                raise ValueError()
        self.fields.append("face")

    def __str__(self):
        s = super().__str__() + "\n\n"
        s += "\033[1mFace data\033[0m\n" + repr(self.face)
        return s

    def __repr__(self):
        s = super().__repr__() + "\n\n"
        s += "\033[1mFace data\033[0m\n" + repr(self.face)
        return s
class Triangulation3:
    def __init__(
        self,
        vertices: npt.ArrayLike,
        cells: npt.ArrayLike,
        cell_id: npt.ArrayLike | None = None,
        vertex_data: dict | ElementData | None = None,
        cell_data: dict | ElementData | None = None,
    ):
        self.vertices = vertices
        self.cells = cells
        self.cell_id = cell_id

        self.cell_face_triplets = [
            (1, 2, 3), # opposite v0
            (0, 3, 2), # opposite v1
            (0, 1, 3), # opposite v2
            (0, 2, 1)  # opposite v3
        ]
        self.cell_edge_pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        self.face_edge_pairs = [(0, 1), (1, 2), (2, 0)]

        vertex_data = ElementData(vertex_data, self.n_vertices)
        cell_data = ElementData(cell_data, self.n_cells)
        self.data = Triangulation3Data(vertex_data, cell_data)

    # Properties

    @property
    def cells(self):
        return self._cells

    @cells.setter
    def cells(self, value):
        value = np.empty((0, 4), int) if value is None else value
        value = np.atleast_2d(value)
        assert value.ndim == 2
        self._cells = value
        self.n_cells, self.vertices_per_cell = value.shape

        self._edge_dtype = np.dtype([(f"v{i}", value.dtype) for i in range(2)])
        self._face_dtype = np.dtype([(f"v{i}", value.dtype) for i in range(3)])

    @property
    def vertices(self):
        return self._vertices

    @vertices.setter
    def vertices(self, value):
        value = np.atleast_2d(value)
        assert value.ndim == 2
        self._vertices = value
        self.n_vertices, self.n_dim = value.shape

    @property
    def cell_id(self):
        return self._cell_id

    @cell_id.setter
    def cell_id(self, value):
        value = np.asarray(value) if isinstance(value, (list, tuple)) else value
        if value is None:
            self._cell_id = np.full(self.n_cells, 1)
        elif isinstance(value, int):
            self._cell_id = np.full(self.n_cells, value)
        elif isinstance(value, np.ndarray) and np.isdtype(value.dtype, "integral"):
            assert len(value) == self.n_cells and value.ndim == 1
            self._cell_id = np.asarray(value)
        else:
            raise ValueError(f"Invalid cell_id ({value})")

    # Methods

    def __repr__(self):
        out = f"{str(type(self))}\n"
        out += f"\033[1m# vertices\033[0m {self.n_vertices:12d}\n"
        out += f"\033[1m# cells\033[0m    {self.n_cells:12d}\n\n"
        out += repr(self.data)
        return out

    def cell_adjacency_matrix(self, *, return_cell_pair_to_face_map: bool = False):
        faces = self.cell_faces(sort=True).reshape(-1, 3)

        # Sort faces lexicographically so duplicates end up next to each other
        order = np.lexsort(faces.T[::-1])
        faces = faces[order]
        cells = np.repeat(np.arange(self.n_cells), 4)[order]

        # Consecutive identical faces connect their respective cells
        share_face = np.all(faces[1:] == faces[:-1], axis=1)
        c0 = cells[:-1][share_face]
        c1 = cells[1:][share_face]

        A = scipy.sparse.csr_array(
            (np.ones(2*len(c0), dtype=int),
             (np.concat((c0,c1)), np.concat((c1,c0)))),
             shape=(self.n_cells, self.n_cells)
        )
        if return_cell_pair_to_face_map:
            keys = np.sort(np.stack((c0,c1),-1),-1)
            values = faces[:-1][share_face]
            cell_pair_to_face = {(int(k[0]),int(k[1])): v for k,v in zip(keys, values)}
            return A, cell_pair_to_face
        else:
            return A

    def cell_centers(self, selection: npt.ArrayLike | None = None):
        cells = self.cells if selection is None else self.cells[selection]
        return self.vertices[cells].mean(-2)

    def cell_determinant(self, selection: npt.ArrayLike | None = None, i: int = 0):
        """Compute the determinant of each cell.


        Parameters
        ----------
        selection :

        i : int
            Reference vertex for the determinant calculation. For linear
            elements, the reference vertex, `i`, is irrelevant.
        """
        c = self.cells if selection is None else self.cells[selection]
        v = self.vertices[c]
        j,k,m = self.cell_face_triplets[i]
        return np.sum(
            (v[:,j]-v[:,i]) * np.cross(v[:,k]-v[:,i], v[:,m]-v[:,i]), -1
        )

    def cell_dihedral_angles(self, selection: npt.ArrayLike | None = None):
        """Compute the dihedral angles between all faces of cells. This is the
        angle from the negative side of the planes defined by the normal
        vectors, e.g.,

            ni @ nj = 0 -> 180.0
            ni @ nj = 1 ->   0.0

        For a regular tetrahedron, this angle is ~70.5 when the normals point
        outwards.
        """
        f = self.cell_faces(selection).reshape(-1,3)
        s = NonManifoldSurface(self.vertices, f).remove_unused_vertices()
        n = s.face_normals().reshape(-1,4,3) # (n_cells, 4, 3)
        n = n[:, self.cell_edge_pairs] # (n_cells, 6, 2, 3)
        return cortech.utils.dihedral_angles(n[:, :, 0], n[:, :, 1])

    def cell_edges(
        self, selection: npt.ArrayLike | None = None,
        *,
        sort: bool = False,
        as_edge_dtype: bool = False
    ):
        c = self.cells if selection is None else self.cells[selection]
        ce = c[:, self.cell_edge_pairs]
        if sort:
            ce = np.sort(ce, -1)
        if as_edge_dtype:
            ce = np.ascontiguousarray(ce).view(self._face_dtype).squeeze()
        return ce

    def cell_edge_triplets(self, i: int, selection: npt.ArrayLike | None = None):
        """For each cell, return the three edges enamating from vertex `i`."""
        c = self.cells if selection is None else self.cells[selection]
        v = self.vertices[c]
        j,k,m = self.cell_face_triplets[i]
        return np.stack((v[:,j]-v[:,i], v[:,k]-v[:,i], v[:,m]-v[:,i]), axis=1)

    def cell_faces(self, selection: npt.ArrayLike | None = None, *, sort: bool = False, as_face_dtype: bool = False):
        c = self.cells if selection is None else self.cells[selection]
        cf = c[:, self.cell_face_triplets]
        if sort:
            cf = np.sort(cf, -1)
        if as_face_dtype:
            cf = np.ascontiguousarray(cf).view(self._face_dtype).squeeze()
        return cf

    def cell_selection_to_vertex_selection(self, select: npt.ArrayLike):
        """Get the (unique) vertex indices corresponding to the cells in
        `select`.

        Parameters
        ----------
        select
            Indices or boolean mask of selected faces.

        """
        return np.unique(self.cells[select])

    def cell_volumes(self, selection: npt.ArrayLike | None = None):
        return self.cell_determinant(selection) / 6.0

    def connected_components(self, split_by_cell_id: bool = False):
        """Find face-connected components of a tetrahedral mesh.

        Parameters
        ----------
        cells : (n, 4) int array
            Vertex indices of each tetrahedron.
        split_by_cell_id
            If True, two cells are only considered connected if they share the
            same cell id.

        Returns
        -------
        n_components : int
            Number of connected components.
        labels : (n,) int array
            Component label (0 .. n_components-1) for each tetrahedron.
        """
        # The 4 triangular faces of every tet -> (4n, 3), sorted so that
        # the same face seen from two tets gets an identical key.
        faces = self.cell_faces(sort=True).reshape(-1, 3)

        # Sort faces lexicographically so duplicates end up next to each other
        order = np.lexsort(faces.T[::-1])
        faces = faces[order]
        cells = np.repeat(np.arange(self.n_cells), 4)[order]

        # Consecutive identical faces connect their respective cells
        share_face = np.all(faces[1:] == faces[:-1], axis=1)
        if split_by_cell_id:
            cell_id = np.repeat(self.cell_id, 4)[order]
            share_id = cell_id[1:] == cell_id[:-1]
            share_face &= share_id
        c0 = cells[:-1][share_face]
        c1 = cells[1:][share_face]

        # Build adjacency graph and label components
        A = scipy.sparse.coo_array(
            (np.ones(len(c0), dtype=np.int8), (c0, c1)),
            shape=(self.n_cells, self.n_cells)
        )
        return connected_components(A, directed=False)

    def connected_components_of_boundary(self):
        faces = self.cell_faces(sort=True).reshape(-1,3)
        uf, ufc = np.unique(faces, axis=0, return_counts=True)

        # Boundary surface: components and genus of each
        bnd_faces = uf[ufc == 1]
        bnd_edges = np.unique(np.sort(bnd_faces[:,self.face_edge_pairs], -1).reshape(-1, 2), axis=0)
        n = self.cells.max() + 1
        A = scipy.sparse.coo_matrix(
            (np.ones(len(bnd_edges)), (bnd_edges[:, 0], bnd_edges[:, 1])),
            shape=(n, n)
        )
        _, labels = connected_components(A, directed=False)

        face_comp = labels[bnd_faces[:, 0]]
        for comp in np.unique(face_comp):
            f = bnd_faces[face_comp == comp]
            e = np.unique(np.sort(f[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2), axis=1), axis=0)
            chi = len(np.unique(f)) - len(e) + len(f)
            print(f"boundary component {comp}: {len(f)} faces, genus {(2 - chi) // 2}")

    def expand_cell_selection(self, select: npt.ArrayLike, k: int = 1):
        """Expand a selection of cells by the kth ring neighborhood."""
        return self.expand_selection(select, k, "cell")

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
                case "cell":
                    n = self.n_cells
            expand_as_bool = np.zeros(n, bool)
            expand_as_bool[expand] = True
            return expand_as_bool
        else:
            return expand

    def expand_vertex_selection(self, select: npt.ArrayLike, k: int = 1):
        """Expand a selection of vertices by the kth ring neighborhood."""
        return self.expand_selection(select, k, "vertex")

    def extract_boundary_surface(self, pass_original_id: bool = False):
        """Extract the faces forming the outer boundary of the domain.

        Returns
        -------
        ManifoldSurface or NonManifoldSurface
        """
        cf = self.cell_faces().reshape(-1,3)
        _, ufi, ufc = np.unique(np.sort(cf, 1), return_index=True, return_counts=True, axis=0)
        faces = cf[ufi[ufc == 1]]
        s = make_manifold_surface_if_possible(self.vertices, faces)
        return s.remove_unused_vertices(pass_original_id)

    def extract_cells(self, selection: npt.ArrayLike):
        s = _ensure_array_is_index(selection, self.n_cells)
        # this way, extract_cells of c3 also produces t3
        return Triangulation3(
            self.vertices,
            self.cells[s],
            self.cell_id[s],
            self.data.vertex,
            self.data.cell.new_from_subset(s)
        ).remove_unused_vertices()

    def euler_characteristic(self):
        """Euler characteristic of cell mesh."""
        ucf = np.unique(self.cell_faces(sort=True).reshape(-1, 3), axis=0)
        uce = np.unique(self.cell_edges(sort=True).reshape(-1, 2), axis=0)
        return len(np.unique(self.cells)) - len(uce) + len(ucf) - self.n_cells

    def limit_gradient(self, h, g: float = 0.5):
        """Gradient limiting (or gradation) of a field, h,  enforces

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
        return cortech.utils.limit_gradient(self.vertices, self.cells, h, g)

    def genus_of_boundary_components(self):
        """For each connected component of the boundary genus and whether or """
        bnd = self.extract_boundary_surface()
        # this will fail if bnd is NonManifoldSurface..?
        cc, cc_size = bnd.connected_components()

        surfaces = []
        genus = []
        is_hole = []
        for c in range(len(cc_size)):
            s = bnd.select_faces(cc == c)
            surfaces.append(s)
            is_hole.append(not np.allclose(s.faces, s.orient().faces))
            genus.append(s.genus())
        return surfaces, genus, is_hole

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
                adj = self.vertex_adjacency_matrix() if adj is None else adj
                n = self.n_vertices
            case "cell":
                adj = self.cell_adjacency_matrix() if adj is None else adj
                n = self.n_cells
            case _:
                raise ValueError

        select = np.arange(n) if select is None else select
        select = select[:, None] if select.ndim == 1 else select
        assert select.ndim == 2, "`indices` must be (n, n_start_indices)"

        return cortech.utils.k_ring_neighbors(k, select, n, adj.indices, adj.indptr)

    def new(
        self,
        vertices: npt.NDArray | None = None,
        cells: npt.NDArray | None = None,
        cls = None,
        *,
        keep_cell_id: bool = False,
        keep_vertex_data: bool = False,
        keep_cell_data: bool = False,
        **kwargs,
    ):
        """Return a new instance of this object which inherits certain
        properties of `self`.

        Note that vertex and face data are not automatically carried over!

        """
        vertices = self.vertices.copy() if vertices is None else vertices
        cells = self.cells.copy() if cells is None else cells
        if keep_cell_id:
            kwargs["cell_id"] = self.cell_id.copy()
        if keep_vertex_data:
            assert "vertex_data" not in kwargs
            kwargs["vertex_data"] = self.data.vertex.copy()
        if keep_cell_data:
            assert "cell_data" not in kwargs
            kwargs["cell_data"] = self.data.cell.copy()

        cls = type(self) if cls is None else cls
        return cls(vertices, cells, **kwargs)

    def remove_unused_vertices(
        self, overwrite_original_id: bool = True, inplace: bool = False
    ):
        """Remove unused vertices and reindex the cells accordingly."""
        v_is_used = np.unique(self.cells)
        v = self.vertices[v_is_used]
        c = cortech.utils.map_values(v_is_used, np.arange(v_is_used.size), self.cells)

        vertex_data = self.data.vertex.new_from_subset(v_is_used)
        if overwrite_original_id or ("original_id" not in vertex_data):
            vertex_data["original_id"] = v_is_used

        if inplace:
            self.vertices = v
            self.cells = c
            self.data.vertex = vertex_data
            return self
        else:
            return self.new(v, c, keep_cell_id=True, vertex_data=vertex_data, keep_cell_data=True)


    def to_unstructured_grid(
        self, label: str = "label", remove_unused_points: bool = True
    ):
        assert HAS_PYVISTA, "Conversion to VTK UnstructuredGrid requires PyVista"
        grid = pv.UnstructuredGrid({pv.CellType.TETRA: self.cells}, self.vertices)
        grid[label] = self.cell_id
        for k,v in self.data.cell.items():
            grid[k] = v
        for k,v in self.data.vertex.items():
            grid[k] = v
        return grid.remove_unused_points() if remove_unused_points else grid

    def vertex_adjacency_matrix(self, include_self: bool = False):
        row_ind = np.concat(
            [self.cells[:, i] for p in self.cell_edge_pairs for i in p]
        )
        col_ind = np.concat(
            [self.cells[:, i] for p in self.cell_edge_pairs for i in p[::-1]]
        )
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

    def vertex_selection_to_cell_selection(self, select: npt.ArrayLike, n: int = 4):
        """Convert a vertex selection to a face selection.

        Parameters
        ----------
        select : npt.ArrayLike
            Selection specified as indices or boolean array.
        n : int
            The number of selected vertices that a cell must contain in order
            to be included in the selection (default = 4).

        Returns
        -------
        cell selection
            The selection will be indices or boolean array depending on dtype
            of `selection` (e.g., boolean vertex selection will return a
            boolean face selection).
        """
        assert 0 < n <= 4
        select = np.asarray(select)
        if select.dtype == bool:
            assert len(select) == self.n_vertices
            valid_vertices = select[self.cells]
            return valid_vertices.sum(1) >= n
        else:
            valid_vertices = np.isin(self.cells, select)
            return np.flatnonzero(valid_vertices.sum(1) >= n)

    def scaled_jacobian(self, selection: npt.ArrayLike | None = None):
        """

        Interpretation:

        [-1,0)  cell is inverted
        0       cell has collinear edges
        1       cell is a regular tetrahedron

        """
        J = self.cell_determinant(selection)
        e = []
        for i in range(4):
            elen = np.linalg.norm(self.cell_edge_triplets(i, selection), axis=-1)
            e.append(elen.prod(-1))
        return np.sqrt(2.0) * J/np.stack(e).max(0)

    def volume_length(self, selection: npt.ArrayLike | None = None):
        """Compute volume-length metric of cells. The volume-length, q, for a
        cell, c, is defined as

            V(c) = det(c) / 6
            q(c) = sqrt(2) * 6 *  V(c) / e_rms(c)**3
                  = sqrt(2) * det(c) / e_rms(c)**3

        whre V is the volume, det is the determinant, and e_rms is the
        root-mean-square of the edge lengths of c.
        """
        ev = np.diff(self.vertices[self.cell_edges(selection)], axis=-2).squeeze()
        e_rms = np.sqrt(np.mean(np.linalg.norm(ev, axis=-1)**2,-1))
        return np.sqrt(2.0) * self.cell_determinant(selection) / e_rms**3

class MeshComplex(Triangulation3):
    def __init__(
        self,
        vertices: npt.ArrayLike,
        faces: npt.ArrayLike,
        cells: npt.ArrayLike,
        face_id: npt.ArrayLike | None = None,
        cell_id: npt.ArrayLike | None = None,
        vertex_data: dict | None = None,
        face_data: dict | None = None,
        cell_data: dict | None = None,
    ):
        """Mesh containing a mix of faces (triangles) and cells (tetrahedra)
        and associated properties (face/cell ID and data).

        Parameters
        ----------
        property_maps : dict | None
            Dict of properties/data associates with each vertex, face, or cell.

        """
        super().__init__(vertices, cells, cell_id, vertex_data, cell_data)
        self.faces = faces.astype(cells.dtype)
        self.face_id = face_id

        vertex_data = ElementData(vertex_data, self.n_vertices)
        cell_data = ElementData(cell_data, self.n_cells)
        face_data = ElementData(face_data, self.n_faces)
        self.data = MeshComplexData(vertex_data, face_data, cell_data)

    # Properties

    @property
    def faces(self):
        return self._faces

    @faces.setter
    def faces(self, value):
        value = np.empty((0, 3), int) if value is None else value
        value = np.atleast_2d(value)
        assert value.ndim == 2
        self._faces = value
        self.n_faces, self.vertices_per_face = value.shape

    @property
    def face_id(self):
        return self._face_id

    @face_id.setter
    def face_id(self, value):
        value = np.asarray(value) if isinstance(value, (list, tuple)) else value
        if value is None:
            self._face_id = np.full(self.n_faces, 1)
        elif isinstance(value, int):
            self._face_id = np.full(self.n_faces, value)
        elif isinstance(value, np.ndarray) and np.isdtype(value.dtype, "integral"):
            assert len(value) == self.n_faces and value.ndim == 1
            self._face_id = np.asarray(value)
        else:
            raise ValueError(f"Invalid face_id ({value})")

    # Methods

    def __repr__(self):
        out = f"{str(type(self))}\n"
        out += f"\033[1m# vertices\033[0m {self.n_vertices:12d}\n"
        out += f"\033[1m# cells\033[0m    {self.n_cells:12d}\n"
        out += f"\033[1m# faces\033[0m    {self.n_faces:12d}\n\n"
        out += repr(self.data)
        return out

    def face_edges(self, selection: npt.ArrayLike | None = None, *, sort: bool = False, as_edge_dtype: bool = False):
        f = self.faces if selection is None else self.faces[selection]
        fe = f[:, self.face_edge_pairs]
        if sort:
            fe = np.sort(fe, -1)
        if as_edge_dtype:
            fe = np.ascontiguousarray(fe).view(self._edge_dtype).squeeze()
        return fe

    def extract_boundary_surface(self, pass_original_id: bool = False):
        """

        Parameters
        ----------
        check_face_in_complex
            If True, add a face data field named 'face_in_complex' which is
            true if a boundary face is in self.faces, i.e., it is in the mesh
            complex.


        """
        s = super().extract_boundary_surface(pass_original_id)

        # recover the ID of the faces in `self`
        ff = np.sort(s.data.vertex["original_id"][s.faces], 1).view(s._face_dtype).squeeze()
        f = np.sort(self.faces, 1).view(self._face_dtype).squeeze()
        s.data.face["face_in_complex"] = np.isin(ff,f)
        bnd_in_self = np.flatnonzero(s.data.face["face_in_complex"])
        self_in_bnd = np.flatnonzero(np.isin(f,ff))
        # sort bnd_in_self using ff as key
        bnd_in_self = bnd_in_self[np.argsort(ff[bnd_in_self])]
        self_in_bnd = self_in_bnd[np.argsort(f[self_in_bnd])]
        assert np.all(ff[bnd_in_self] == f[self_in_bnd])

        s.data.face["original_id"] = np.full(s.n_faces, -1)
        s.data.face["original_id"][bnd_in_self] = self_in_bnd
        s.face_id[bnd_in_self] = self.face_id[self_in_bnd]

        return s

    def extract_cells(self, selection: npt.ArrayLike | None = None):
        """Extract all or a subset of cells.

        Parameters
        ----------
        selection

        Returns
        -------
        Instance of Triangulation3.
        """
        if selection is None:
            return Triangulation3(
            self.vertices,
            self.cells,
            self.cell_id,
            self.data.vertex,
            self.data.cell
        ).remove_unused_vertices()
        else:
            return super().extract_cells(selection)

    def extract_faces(self, selection: npt.ArrayLike | None = None):
        """Extract all or a subset of faces.

        Parameters
        ----------
        selection

        Returns
        -------
        ManifoldSurface or NonManifoldSurface
        """
        s = make_manifold_surface_if_possible(
            self.vertices, self.faces,
            face_id=self.face_id, vertex_data=self.data.vertex,
            face_data=self.data.face,
        ).remove_unused_vertices()

        if selection is None:
            return s
        else:
            return s.select_faces(selection, pass_original_id=True)

    def new(
        self,
        vertices: npt.NDArray | None = None,
        faces: npt.NDArray | None = None,
        cells: npt.NDArray | None = None,
        cls = None,
        *,
        keep_face_id: bool = False,
        keep_cell_id: bool = False,
        keep_vertex_data: bool = False,
        keep_face_data: bool = False,
        keep_cell_data: bool = False,
        **kwargs,
    ):
        """Return a new instance of this object which inherits certain
        properties of `self`.

        Note that vertex and face data are not automatically carried over!

        """
        vertices = self.vertices.copy() if vertices is None else vertices
        faces = self.faces.copy() if faces is None else faces
        cells = self.cells.copy() if cells is None else cells
        if keep_face_id:
            kwargs["face_id"] = self.face_id.copy()
        if keep_cell_id:
            kwargs["cell_id"] = self.cell_id.copy()
        if keep_vertex_data:
            assert "vertex_data" not in kwargs
            kwargs["vertex_data"] = self.data.vertex.copy()
        if keep_face_data:
            assert "face_data" not in kwargs
            kwargs["face_data"] = self.data.face.copy()
        if keep_cell_data:
            assert "cell_data" not in kwargs
            kwargs["cell_data"] = self.data.cell.copy()

        cls = type(self) if cls is None else cls
        return cls(vertices, faces, cells, **kwargs)

    def remesh_adaptive(
        self,
        n_iterations: int = 1,
        remesh_boundaries: bool = True,
        check_triangulation: bool = True
    ):
        assert self.n_cells > 0, "Remeshing requires cells in the complex!"
        if np.any(self.cell_id < 1):
            warnings.warn("`cell_id` contains values smaller than 1. Cells marked as such will be interpreted as being outside of the domain by CGAL!")
        if np.any(self.face_id < 1):
            warnings.warn("`face_id` contains values smaller than 1. Faces marked as such will be interpreted as being outside of the domain by CGAL!")

        v, f, c, fid, cid, v_idx = tet_remesh.remesh_uniform(
            self.vertices,
            self.cells,
            self.cell_id,
            self.faces if self.n_faces > 0 else None,
            self.face_id if self.n_faces > 0 else None,
            remesh_boundaries,
            n_iterations,
            check_triangulation,
        )
        return MeshComplex(v,f,c,fid,cid, dict(original_id=v_idx))

    def remesh_uniform(
        self,
        sizing: float | npt.ArrayLike | None,
        n_iterations: int = 1,
        remesh_boundaries: bool = True,
        do_collapse: bool = True,
        do_flip: bool = True,
        do_split: bool = True,
        nb_smoothing_iterations: int = 1,
        nb_flip_smooth_iterations: int = 3,
        check_triangulation: bool = True
    ):
        assert self.n_cells > 0, "Remeshing requires cells in the complex!"
        if np.any(self.cell_id < 1):
            warnings.warn("`cell_id` contains values smaller than 1. Cells marked as such will be interpreted as being outside of the domain by CGAL!")
        if np.any(self.face_id < 1):
            warnings.warn("`face_id` contains values smaller than 1. Faces marked as such will be interpreted as being outside of the domain by CGAL!")

        v, f, c, fid, cid, v_idx = tet_remesh.remesh_uniform(
            self.vertices,
            self.cells,
            self.cell_id,
            self.faces if self.n_faces > 0 else None,
            self.face_id if self.n_faces > 0 else None,
            sizing,
            remesh_boundaries,
            n_iterations,
            do_collapse,
            do_flip,
            do_split,
            nb_smoothing_iterations,
            nb_flip_smooth_iterations,
            check_triangulation,
        )
        return MeshComplex(v,f,c,fid,cid, dict(original_id=v_idx))

    # def remesh_sizing(
    #     self,
    #     sizing: npt.ArrayLike,
    #     n_iterations: int = 1,
    #     edge_is_protected: npt.ArrayLike | None = None,
    #     edge_is_constrained: npt.ArrayLike | None = None,
    #     remesh_boundaries: bool = True,
    #     nb_neighbors_dim3: int = 6, # 30
    #     nb_neighbors_dim2: int = 3, # 6
    #     check_triangulation: bool = True,
    #     # warn_on_zero_id: bool = True,
    # ):
    #     if not remesh_boundaries and edge_is_protected is not None:
    #         raise ValueError("Cannot specify `remesh_boundaries=True` and `edge_is_protected` at the same time!")
    #     sizing = np.asarray(sizing)
    #     assert sizing.size == len(self.vertices)

    #     assert self.n_cells > 0, "Remeshing requires cells in the complex!"
    #     # if warn_on_zero_id:
    #     #     if np.any(self.cell_id < 1):
    #     #         warnings.warn("`cell_id` contains values smaller than 1. Cells marked as such will be interpreted as being outside of the domain by CGAL!")
    #     #     if np.any(self.face_id < 1):
    #     #         warnings.warn("`face_id` contains values smaller than 1. Faces marked as such will be interpreted as being outside of the domain by CGAL!")

    #     if not remesh_boundaries:
    #         v, f, c, fid, cid, v_idx = tet_remesh.remesh_protect_boundaries(
    #             sizing,
    #             self.vertices,
    #             self.cells,
    #             self.cell_id,
    #             self.faces if self.n_faces > 0 else None,
    #             self.face_id if self.n_faces > 0 else None,
    #             edge_is_constrained,
    #             n_iterations,
    #             nb_neighbors_dim3,
    #             nb_neighbors_dim2,
    #             check_triangulation
    #         )
    #         return MeshComplex(v,f,c,fid,cid, dict(original_id=v_idx))
    #     else:
    #         v, f, c, fid, cid, v_idx = tet_remesh.remesh_protect_edges(
    #             sizing,
    #             self.vertices,
    #             self.cells,
    #             self.cell_id,
    #             self.faces if self.n_faces > 0 else None,
    #             self.face_id if self.n_faces > 0 else None,
    #             edge_is_constrained,
    #             edge_is_protected,
    #             n_iterations,
    #             nb_neighbors_dim3,
    #             nb_neighbors_dim2,
    #             check_triangulation
    #         )
    #     return MeshComplex(v,f,c,fid,cid, dict(original_id=v_idx))

    def remesh_sizing(
        self,
        sizing: npt.ArrayLike,
        n_iter: int = 1,
        cell_is_not_selected: npt.ArrayLike | None = None,
        edge_is_constrained: npt.ArrayLike | None = None,
        vertex_is_constrained: npt.ArrayLike | None = None,
        nb_neighbors_dim3: int = 6, # 30
        nb_neighbors_dim2: int = 3, # 6
        check_triangulation: bool = True,
    ):
        assert self.n_cells > 0, "Remeshing requires cells in the complex!"
        assert n_iter > 0
        assert nb_neighbors_dim3 > 0
        assert nb_neighbors_dim2 > 0

        sizing = np.asarray(sizing)
        assert sizing.size == len(self.vertices)

        if cell_is_not_selected is not None:
            cell_is_not_selected = _ensure_array_is_index(cell_is_not_selected, self.n_cells)

        v, f, c, fid, cid, v_idx = tet_remesh.remesh_select_cells(
            sizing,
            self.vertices,
            self.cells,
            self.cell_id,
            self.faces if self.n_faces > 0 else None,
            self.face_id if self.n_faces > 0 else None,
            cell_is_not_selected,
            edge_is_constrained,
            vertex_is_constrained,
            n_iter,
            nb_neighbors_dim3,
            nb_neighbors_dim2,
            check_triangulation
        )
        return MeshComplex(v,f,c,fid,cid, dict(original_id=v_idx))

    def remove_cells(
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
        select = _ensure_array_is_index(select, self.n_cells, invert=True)
        return self.select_cells(select, pass_original_id, inplace)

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
        select = _ensure_array_is_index(select, self.n_faces, invert=True)
        return self.select_faces(select, pass_original_id, inplace)

    def remove_unused_vertices(
        self, pass_original_id: bool = False, inplace: bool = False
    ):
        """Remove unused vertices and reindex the faces and cells accordingly."""
        v_is_used = np.unique(np.concat((self.faces.ravel(), self.cells.ravel())))
        v = self.vertices[v_is_used]
        c = cortech.utils.map_values(v_is_used, np.arange(v_is_used.size), self.cells)
        f = cortech.utils.map_values(v_is_used, np.arange(v_is_used.size), self.faces)

        vertex_data = self.data.vertex.new_from_subset(v_is_used)
        if not pass_original_id or ("original_id" not in vertex_data):
            vertex_data["original_id"] = v_is_used

        if inplace:
            self.vertices = v
            self.faces = f
            self.cells = c
            self.data.vertex = vertex_data
            return self
        else:
            return self.new(
                v, f, c,
                keep_face_id=True, keep_cell_id=True, keep_face_data=True,
                keep_cell_data=True, vertex_data=vertex_data
            )

    def select(
        self,
        faces: npt.ArrayLike | None = None,
        cells: npt.ArrayLike | None = None,
        pass_original_id: bool = False,
        inplace: bool = False
    ):
        """

        Parameters
        ----------
        faces
            If None, all faces are selected.
        cells
            If None, all cells are selected.

        """
        kwargs = dict(pass_original_id=pass_original_id, inplace=inplace)
        out = self if faces is None else self.select_faces(faces, **kwargs)
        out = out if cells is None else self.select_cells(faces, **kwargs)
        return out

    def select_cells(
        self,
        select: npt.ArrayLike,
        pass_original_id: bool = False,
        inplace: bool = False,
    ):
        """Return a new instance of `self` constrained to the cells in
        `select`. Faces are carried over.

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
        select = _ensure_array_is_index(select, self.n_cells)

        selected_cells = self.cells[select]
        cell_id = self.cell_id[select]
        cell_data = self.data.cell.new_from_subset(select)
        if not pass_original_id or ("original_id" not in cell_data):
            cell_data["original_id"] = select
        if inplace:
            self.cells = selected_cells
            self.cell_id = cell_id
            self.data.cell = cell_data
            out = self
        else:
            out = self.new(
                cells=selected_cells,
                cell_id=cell_id,
                cell_data=cell_data,
                keep_face_data=True,
                keep_face_id=True,
                keep_vertex_data=True
            )
        return out.remove_unused_vertices(pass_original_id, inplace)

    def select_faces(
        self,
        select: npt.ArrayLike,
        pass_original_id: bool = False,
        inplace: bool = False,
    ):
        """Return a new instance of `self` constrained to the faces in
        `select`. Cells are carried over.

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
                face_id=face_id,
                face_data=face_data,
                keep_cell_data=True,
                keep_cell_id=True,
                keep_vertex_data=True
            )
        return out.remove_unused_vertices(pass_original_id, inplace)

    def to_unstructured_grid(
        self,
        label: str = "label",
        include_faces=True,
        include_cells=True,
        remove_unused_points: bool = True
    ):
        """

        Since PyVista's UnstructuredGrid collects all cells (triangles,
        tetrahedra, etc.) in one field called cells, so does potential data
        have to exist for all cell types. This is not the case for this class.
        Consequently, if some data only exist for faces or cells then the array
        is padded with np.nan (potentially changing the data type to float!).
        If the data field exists for both faces and cells they are simply
        concatenated.




        """
        assert HAS_PYVISTA, "Conversion to VTK UnstructuredGrid requires PyVista"

        cells_dict = {}
        if include_faces and self.n_faces > 0:
            cells_dict[pv.CellType.TRIANGLE] = self.faces
            face_id = self.face_id
        else:
            face_id = np.array([])
        if include_cells and self.n_cells > 0:
            cells_dict[pv.CellType.TETRA] = self.cells
            cell_id = self.cell_id
        else:
            cell_id = np.array([])
        grid = pv.UnstructuredGrid(cells_dict, self.vertices)
        grid[label] = np.concat([face_id, cell_id])

        # face and cell data
        for k,vf in self.data.face.items():
            if k in self.data.cell:
                vc = self.data.cell[k]
            else:
                vc = np.full(self.n_cells, np.nan)
            grid.cell_data[k] = np.concat([vf, vc])

        for k,vc in self.data.cell.items():
            if k in grid.cell_data:
                continue # we already added this
            if k in self.data.face:
                vf = self.data.face[k]
            else:
                vf = np.full(self.n_faces, np.nan)
            grid.cell_data[k] = np.concat([vf, vc])

        # vertex data
        for k,v in self.data.vertex.items():
            grid.point_data[k] = v

        # for k, v in self.face_data.items():
        #     grid[k] = np.concat([v, self.cell_data[k]])
        return grid.remove_unused_points() if remove_unused_points else grid

    def to_multiblock(self, id_label: str = "id"):
        assert HAS_PYVISTA, "Conversion to VTK MultiBlock requires PyVista"

        mb = pv.MultiBlock()
        if self.n_faces > 0:
            mb["faces"] = pv.make_tri_mesh(self.vertices, self.faces)
            mb["faces"][id_label] = self.face_id
            for k, v in self.face_data.items():
                mb["faces"][k] = v

        if self.n_cells > 0:
            mb["cells"] = self.to_unstructured_grid(include_faces=False)
            mb["cells"][id_label] = self.cell_id
            for k, v in self.cell_data.items():
                mb["cells"][k] = v
        return mb

    @classmethod
    def from_unstructured_grid(cls, grid, label: str | None = None):
        assert HAS_PYVISTA

        f,c,fid,cid,fd,cd = faces_and_cells_from_UnstructuredGrid(grid, label)
        vd = {k:v for k,v in grid.point_data.items()}

        if f is None:
            parent_class = cls.__bases__[0]
            return parent_class(grid.points,c,cid,vd,cd)
        else:
            return cls(grid.points, f, c, fid, cid, vd, fd, cd)

    @classmethod
    def from_surface(cls, surface, **kwargs):
        v, f, c, fmap, cmap = mesh_3(
            surface.vertices, surface.faces, **kwargs
        )

        return cls(
            v, f, c, face_data=dict(subdomain=fmap), cell_data=dict(subdomain=cmap)
        )

    # @classmethod
    # def from_indicent_domains(cls, surfaces, incident_domains, **kwargs):
    #     v, f, c, fmap, cmap = make_mesh_complex(
    #         [s.vertices for s in surfaces],
    #         [s.faces for s in surfaces],
    #         incident_domains,
    #         **kwargs,
    #     )
    #     return cls(v, f, c), fmap, cmap

    @classmethod
    def from_triangle_soup(
        cls,
        triangle_soup: NonManifoldSurface,
        region_points: npt.ArrayLike | None = None,
        region_labels: npt.ArrayLike | None = None,
        boundary_faces: npt.ArrayLike | None = None,
        add_box: bool = True,
        box_padding: float = 0.1,
        *,
        nobisect: bool = True,
        quality: bool = True,
        mindihedral: float = 20.0,
        minratio=1.1,
        **kwargs
    ):
        """

        Adds a box

        """

        if add_box:
            box, padded_box = make_domain_bounding_box(triangle_soup, box_padding)
            plc = cortech.merge(triangle_soup, padded_box)
            tgen = tetgen.TetGen(plc.vertices, plc.faces, plc.face_id)
            # a point between the bounding box and the padded bounding box
            tgen.add_region(0, (padded_box.vertices[-1] + box.vertices[-1])/2.0)
            original_faces = plc.faces
        else:
            tgen = tetgen.TetGen(triangle_soup.vertices, triangle_soup.faces, triangle_soup.face_id)
            original_faces = triangle_soup.faces

        if boundary_faces is not None:
            bnd = triangle_soup.select_faces(boundary_faces)
            bnd_comps, genus, is_hole = _get_cc_status(bnd)
            for s,ih in zip(bnd_comps,is_hole):
                if ih:
                    tgen.add_region(0, s.orient().interior_point())
                # non-holes are handled below

        if region_points is not None and region_labels is not None:
            region_points = np.asarray(region_points)
            region_labels = np.asarray(region_labels)
            assert len(region_labels) == len(region_points)
            for point,label in zip(region_points, region_labels):
                tgen.add_region(label, point)

        explicit_kwargs = dict(
            nobisect=nobisect, quality=quality, mindihedral=mindihedral, minratio=minratio
        )
        kwargs = explicit_kwargs | kwargs

        v, c, cid, fid = tgen.tetrahedralize(regionattrib=True, **kwargs)
        cid = cid.squeeze().astype(int)

        # TetGen might flip some of the faces
        if kwargs["nobisect"]:
            assert np.allclose(np.sort(original_faces, 1), np.sort(tgen.trifaces, 1))

        return cls(v,original_faces,c,fid,cid)

    @classmethod
    def from_indicent_subdomains(
        cls,
        surfaces: list[ManifoldSurface] | tuple,
        indicent_subdomains: list[tuple[int, int]] | tuple,
        cell_size: float | None = None,
        cell_radius_edge_ratio: float = 2.0,
        edge_size: float | None = None,
        facet_angle: float = 25.0,
        facet_distance: float = 0.01,
        facet_size: float | None = None,
        factor: float = 1.0,
    ):
        """Generate a tetrahedral mesh from a list of surfaces defining a set
        of incident subdomains each with its own unique subdomain index
        (label).

        Parameters
        ----------
        surfaces : list[cortech.Surface] | tuple
            _description_
        indicent_subdomains : list[tuple[int,int]] | tuple
            _description_
        cell_size : float | None, optional
            (default = 2 * mean edge length).
        cell_radius_edge_ratio : float, optional
            _description_, by default 2.0
        edge_size : float | None, optional
            (default = mean edge length).
        facet_angle : float, optional
            _description_, by default 25.0
        facet_distance : float | None, optional
            (default = 0.01).
        facet_size : float | None, optional
            (default = 2.0 * mean edge length)
        factor : float, optional
            _description_, by default 1.0

        Returns
        -------
        _type_
            _description_
        """
        mean_edge_length = np.mean([s.edges_norm().mean() for s in surfaces])
        mean_edge_length = mean_edge_length * factor
        mesh_kw = dict(
            cell_radius_edge_ratio=cell_radius_edge_ratio,
            cell_size=cell_size or 2 * mean_edge_length,
            edge_size=edge_size or mean_edge_length,
            facet_angle=facet_angle,
            facet_distance=facet_distance,
            facet_size=facet_size or 2 * mean_edge_length,
        )
        v, f, c, fmap, cmap = mesh_3.make_mesh_complex(
            [s.vertices for s in surfaces],
            [s.faces for s in surfaces],
            indicent_subdomains,
            **mesh_kw,
        )
        return cls(v, f, c), fmap, cmap
