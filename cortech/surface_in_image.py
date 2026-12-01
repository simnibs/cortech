from pathlib import Path
import warnings

import nibabel as nib
import numpy as np
import numpy.typing as npt
from scipy.ndimage import map_coordinates
import scipy.sparse
from scipy.spatial import KDTree

import cortech.freesurfer
from cortech.freesurfer import VolumeGeometry, read_geometry
from cortech.surface import ManifoldSurface
import cortech.sphere_utils
import cortech.utils

class SurfaceInImage(ManifoldSurface):
    def __init__(
        self,
        vertices,
        faces,
        space: str = "scanner",
        geometry: dict | VolumeGeometry | None | str = "default",
        check_topology: bool = False,
        **kwargs
    ):
        """This class represents a surface embedded in an image with geometry
        information (e.g., an MRI scan).

        Note that this class inherits from `ManifoldSurface` although the
        topological check is disabled by default.

        Parameters
        ----------


        """
        super().__init__(vertices, faces, check_topology=check_topology, **kwargs)

        assert space in {"scanner", "surface"}
        self.space = space

        if isinstance(geometry, dict):
            self.geometry = VolumeGeometry(**geometry)
        elif isinstance(geometry, VolumeGeometry):
            self.geometry = geometry
        elif geometry is None:
            self.geometry = VolumeGeometry(False)
        elif geometry == "default":
            self.geometry = VolumeGeometry.with_defaults()
        else:
            raise ValueError("Invalid geometry")

    def as_gifti(self):
        header = None
        vol_geom = self.geometry.as_gifti_dict()

        if self.is_scanner_ras():
            fs_from = "scanner"
            fs_to = "tkr"
        elif self.is_surface_ras():
            fs_from = "tkr"
            fs_to = "scanner"
        nii_from = self.geometry._fsstring_to_niistring[fs_from]
        nii_to = self.geometry._fsstring_to_niistring[fs_to]
        affine = self.geometry.get_affine(fs_to, fr=fs_from)
        coordsys = nib.gifti.GiftiCoordSystem(nii_from, nii_to, affine)

        vertices = nib.gifti.GiftiDataArray(
            self.vertices.astype(np.float32),
            intent="NIFTI_INTENT_POINTSET",
            coordsys=coordsys,
            meta=vol_geom,
        )
        faces = nib.gifti.GiftiDataArray(
            self.faces.astype(np.int32),
            intent="NIFTI_INTENT_TRIANGLE",
            coordsys=coordsys,
        )
        faces.coordsys = None

        return nib.gifti.GiftiImage(header=header, darrays=[vertices, faces])

    def interpolate_to_nodes(
        self, vol: npt.NDArray, affine: npt.NDArray, order: int = 3
    ) -> npt.NDArray:
        """Interpolate values from a volume to surface node positions.

        Parameters
        ----------
        vol : npt.NDArray
            A volume array as read by e.g., nib.load(image).get_fdata()
        affine: npt.NDArray
            A 4x4 array storing the vox2world transformation of the image
        order: int
            Interpolation order (0-5)

        Returns
        -------
        values_at_coords: npt.NDArray
                        An Nx1 array of intensity values at each node

        """
        vertices = self.to_scanner_ras(inplace=False)

        # Map node coordinates to volume
        inv_affine = np.linalg.inv(affine)
        vox_coords = self.apply_affine(vertices, inv_affine)

        # Deal with edges ala simnibs
        im_shape = vol.shape
        for i, s in enumerate(im_shape):
            vox_coords[(vox_coords[:, i] > -0.5) * (vox_coords[:, i] < 0), i] = 0.0
            vox_coords[(vox_coords[:, i] > s - 1) * (vox_coords[:, i] < s - 0.5), i] = (
                s - 1
            )

        # Keeping the map_coordinates options exposed in case we want to change these
        return map_coordinates(
            vol, vox_coords.T, order=order, mode="constant", cval=0.0, prefilter=True
        )

    def is_surface_ras(self):
        return self.space == "surface"

    def is_scanner_ras(self):
        return self.space == "scanner"

    def new(
        self,
        vertices: npt.NDArray | None = None,
        faces: npt.NDArray | None = None,
        *,
        keep_face_id: bool = False,
        keep_vertex_data: bool = False,
        keep_face_data: bool = False,
        **kwargs,
    ):
        """Return a new instance of this object which inherits certain
        properties of `self`.

        Note that vertex and face data are not automatically carried over!

        """
        vertices = self.vertices.copy() if vertices is None else vertices
        faces = self.faces.copy() if faces is None else faces
        if keep_face_id:
            kwargs["face_id"] = self.face_id.copy()
        if keep_vertex_data:
            assert "vertex_data" not in kwargs
            kwargs["vertex_data"] = self.data.vertex.copy()
        if keep_face_data:
            assert "face_data" not in kwargs
            kwargs["face_data"] = self.data.face.copy()
        return type(self)(
            vertices,
            faces,
            space=self.space,
            geometry=self.geometry,
            edge_pairs=self.edge_pairs,
            **kwargs,
        )


    def save(self, filename: Path | str, scalars: dict | None = None):
        filename = Path(filename)
        _warn_msg = "`scalars` were provided but {ext} format does not support data fields (ignoring them)"
        if scalars is not None and filename.suffix in {".gii", ".off", ".stl"}:
            warnings.warn(_warn_msg.format(ext=filename.suffix))

        match filename.suffix:
            case ".obj" | ".stl" | ".vtk" | ".off":
                super().save(filename, scalars)
            case ".gii":
                self.as_gifti().to_filename(filename)
            case _:
                if scalars is not None:
                    warnings.warn(_warn_msg.format(ext="FreeSurfer's surface"))
                cortech.freesurfer.write_geometry(
                    filename,
                    self.vertices,
                    self.faces,
                    real_ras=self.is_scanner_ras(),
                    vol_geom=self.geometry.as_freesurfer_dict(),
                )


    def to_scanner_ras(self, *, inplace: bool = True):
        """Convert the surface vertex coordinates to scanner RAS.

        Parameters
        ----------
        inplace : bool
            Modify this instance in-place. Otherwise, return a new instance
            (default = True)
        """
        if self.is_surface_ras():
            trans = self.geometry.get_affine("scanner", fr="tkr")
            v = nib.affines.apply_affine(trans, self.vertices)
            if inplace:
                self.vertices = v
                self.space = "scanner"
        else:
            v = self.vertices
        return v

    def to_surface_ras(self, *, inplace: bool = True):
        """Convert the surface vertex coordinates to surface RAS.

        Parameters
        ----------
        inplace : bool
            Modify this instance in-place. Otherwise, return a new instance
            (default = True)
        """
        if self.space == "scanner":
            trans = self.geometry.get_affine("tkr", fr="scanner")
            v = nib.affines.apply_affine(trans, self.vertices)
            if inplace:
                self.vertices = v
                self.space = "surface"
        else:
            v = self.vertices
        return v

    # CONSTRUCTORS

    @classmethod
    def from_freesurfer(cls, filename: Path | str, **kwargs):
        """Read default and .srf files from FreeSurfer.


        Parameters
        ----------
        filename : Path | str
            File to read.

        Returns
        -------
        Surface :
            Instance of self.

        """
        v, f, m = read_geometry(filename, read_metadata=True)
        space = "scanner" if m.real_ras else "surface"
        geometry = VolumeGeometry(**m.vol_geom)
        return cls(v, f, space=space, geometry=geometry, **kwargs)

    @classmethod
    def from_freesurfer_subject_dir(cls, subject_dir: Path | str, surface: str):
        special_subjects = ("bert", "fsaverage", "fsaverage6", "fsaverage5")
        if any(i == subject_dir for i in special_subjects):
            assert cortech.freesurfer.HAS_FREESURFER, "Could not find FREESURFER_HOME"
            subject_dir = cortech.freesurfer.HOME / "subjects" / subject_dir

        subject_dir = Path(subject_dir)
        filename = subject_dir / "surf" / surface
        if filename.exists():
            return cls.from_freesurfer(filename)
        elif (filename_gii := filename.parent / f"{filename.name}.gii").exists():
            return cls.from_gifti(filename_gii)
        else:
            raise ValueError(
                f"Unable to find {surface} in {subject_dir}. Tried {filename} and {filename_gii}."
            )

    @classmethod
    def from_gifti(cls, filename: nib.GiftiImage | Path | str, **kwargs):
        """Read surface from Gifti file. Will also read the following metadata
        from FreeSurfer if present

        - real_ras
        - volume geometry
            VolGeomWidth
            VolGeomHeight
            VolGeomDepth
            VolGeomXsize
            VolGeomYsize
            VolGeomZsize
            VolGeomX_R
            VolGeomX_A
            VolGeomX_S
            VolGeomY_R
            VolGeomY_A
            VolGeomY_S
            VolGeomZ_R
            VolGeomZ_A
            VolGeomZ_S
            VolGeomC_R
            VolGeomC_A
            VolGeomC_S

        Parameters
        ----------
        filename : Path | str
            File to read.

        Returns
        -------
        Surface :
            Instance of self.
        """
        if isinstance(filename, (Path, str)):
            gii = nib.load(filename)
        else:
            gii = filename
            assert isinstance(gii, nib.GiftiImage)
        v = gii.agg_data("NIFTI_INTENT_POINTSET").astype(float)
        f = gii.agg_data("NIFTI_INTENT_TRIANGLE")
        space, geometry = cortech.freesurfer.metadata.read_metadata_gifti(gii)
        return cls(v, f, space=space, geometry=geometry, **kwargs)

    @classmethod
    def from_file(cls, filename: Path | str, **kwargs):
        filename = Path(filename)
        match filename.suffix:
            case ".gii":
                return cls.from_gifti(filename, **kwargs)
            case ".obj" | ".stl" | ".vtk" | ".vtp":
                return cls.from_vtk(filename, **kwargs)
            case _:
                # if it doesn't match any of the above extensions, assume
                # FreeSurfer format
                return cls.from_freesurfer(filename, **kwargs)



Surface = SurfaceInImage

class FixedTopologySurface(ManifoldSurface):
    def __init__(self, vertices, faces, **kwargs):
        # when the topology is fixed, we do not need to check it
        kwargs["check_topology"] = False
        super().__init__(vertices, faces, **kwargs)


    def subdivide(self, *args, **kwargs):
        return self.new(
            self.subdivide_vertices(*args, **kwargs),
            self.subdivide_faces(*args, **kwargs),
        )

    def subdivide_faces(self):
        raise NotImplementedError(
            "`FixedTopologySurface` is a base class and does not implement a subdivision scheme."
        )

    def subdivide_vertices(self):
        raise NotImplementedError(
            "`FixedTopologySurface` is a base class and does not implement a subdivision scheme."
        )

    def subsample(self):
        return self.new(self.subsample_vertices(), self.subsample_faces())

    def subsample_vertices(self):
        raise NotImplementedError(
            "`FixedTopologySurface` is a base class and does not implement a subsampling scheme."
        )

    def subsample_faces(self):
        raise NotImplementedError(
            "`FixedTopologySurface` is a base class and does not implement a subsampling scheme."
        )

    @classmethod
    def recursive_subdivision(cls, n: int, **kwargs):
        assert n >= 0
        surface = cls(**kwargs)
        surfaces = []
        if "faces" in kwargs:
            del kwargs["faces"]
        for _ in range(0, n):
            surface = cls(surface.subdivide_faces(), **kwargs)
            surfaces.append(surface)
        return surfaces


class DeepSurferSurface(FixedTopologySurface):
    def __init__(self, vertices, faces, **kwargs):
        assert len(vertices) == 245762
        assert len(faces) == 491520
        # this cannot be specified
        kwargs["edge_pairs"] = np.array([[0, 1], [1, 2], [2, 0]])
        super().__init__(vertices, faces, **kwargs)

        self.n_faces_prev = self.n_faces // 4
        self.n_vertices_prev = (self.n_faces_prev + 4) // 2
        self.n_faces_next = self.n_faces * 4
        self.n_vertices_next = (self.n_faces_next + 4) // 2

    def subsample_faces(self):
        original_vertices = self.faces < self.n_vertices_prev
        # these are faces consisting strictly of vertices from this level
        newest_faces = np.sum(original_vertices, 1) == 0
        A = self.adjacency_matrix("face")
        # neighbors of the newest faces
        nn = A[newest_faces].indices.reshape(-1, 3)
        # prev_faces_soup = self.faces[~newest_faces][nn]
        prev_faces_soup = self.faces[nn]
        return prev_faces_soup[original_vertices[nn]].reshape(-1, 3)

    def subsample_vertices(self):
        return self.vertices[: self.n_vertices_prev]

    def subdivide_faces(self, retain_edge_order: bool = False):
        """Subdivide all faces, increasing the face count by a factor of four.

        References
        ----------
        This is based on pytorch3d.ops.subdivide_meshes.
        """
        # The subdivision scheme of the face (V0,V1,V2)
        #
        #               V0
        #              /  \
        #             /    \
        #            /      \
        #           /        \
        #          /    f0    \
        #         /            \
        #        v0 ---------- v2
        #       /  \          /  \
        #      /    \   f3   /    \
        #     /      \      /      \
        #    /   f1   \    /   f2   \
        #   /          \  /          \
        # V1 ---------- v1 ---------- V2
        #
        # where V* = original vertices and v* = new vertices

        # These are the faces made up entirely of new vertices
        f3 = self.faces_to_edges(retain_edge_order) + self.n_vertices

        # Concatenate each "original" vertex with the vertices placed on it's
        # adjacent edges such that the orientation (e.g., counter-clockwise) is
        # preserved

        # original vertices
        V0 = self.faces[:, 0]
        V1 = self.faces[:, 1]
        V2 = self.faces[:, 2]
        # new vertices
        v0 = f3[:, 0]
        v1 = f3[:, 1]
        v2 = f3[:, 2]

        f0 = np.stack([V0, v0, v2], -1)
        f1 = np.stack([V1, v1, v0], -1)
        f2 = np.stack([V2, v2, v1], -1)

        return np.concat((f3, f0, f1, f2))

    def subdivide_vertices(self, retain_edge_order: bool = False):
        """From (V0,V1,V2), insert (v0, v1, v2), at the midpoint of the edges
        (V0, V1), (V0, V2), (V1, V2).
        """
        e = self.edges(unique=True, retain_edge_order=retain_edge_order)
        new_vertices = self.vertices[e].mean(-2)
        return np.concat((self.vertices, new_vertices))


class FsAverageSurface(FixedTopologySurface):
    def __init__(self, vertices):
        super().__init__(vertices, edge_pairs=np.array([[2, 0], [1, 2], [0, 1]]))

    @staticmethod
    def reorder_subdivided_faces(faces):
        return np.concat((faces[::4], faces.reshape(-1, 4, 3)[:, 1:].reshape(-1, 3)))

    def subdivide_faces(self):
        r"""Subdivide all faces, increasing the face count by a factor of four.

        FreeSurfer subdivision scheme

                      V0------------ v15---------- V5
                     /  \           / \           /
                    /    \   f4    /   \   f5    /
                   /      \       /     \       /
                  /        \     /       \     /
                 /    f0    \   /    f6   \   /
                /            \ /           \ /
               v14---------- v12 --------- v16
              /  \          /  \          /
             /    \   f3   /    \   f7   /
            /      \      /      \      /
           /   f3   \    /   f1   \    /
          /          \  /          \  /
        V3 ---------- v13---------- V4
                Originally,
          F0 = (V0, V3, V4).
          F1 = (V0, V4, V5).
        After subdivision, F0 and F1 are replaced by
          (f0, f1, f2, f3)
          (f4, f5, f6, f7)
        i.e., vertices are placed on edges in this order: [2,0], [1,2], [0,1]

        Notes
        -----
        In order to reproduce the faces from

            FREESURFER_HOME/average/surf/lh.sphere.ico{i}.reg

        we would need the following subdivision. However, when indexing into the
        vertices of fsaverage7 in order to obtain the lower resolution icos (e.g.,
        v[:N_FACES_ICO_0], v[:N_FACES_ICO_1], etc.), we simply have to reorder the
        faces each time!

        def fsaverage_reorder_faces_once(faces):
            return torch.cat((faces[::4], faces.reshape(-1, 4, 3)[:, 1:].reshape(-1, 3)))
        def get_fsaverage_topology(ico_order: int = 0):
            assert ico_order >= 0
            topologies = [topology := FsAverageTopology()]
            topologies_reordered = [topology_reordered := FsAverageTopology()]
            for i in range(0, ico_order):
                if i <= 3:
                    topology = FsAverageTopology(topology.subdivide_faces())
                    topologies.append(topology)
                if ico_order >= 5:
                    topology_reordered = FsAverageTopology(fsaverage_reorder_faces_once(topology_reordered.subdivide_faces()))
                    topologies_reordered.append(topology_reordered)
            return topologies + topologies_reordered[5:] if ico_order >= 5 else topologies

        References
        ----------
        This is based on pytorch3d.ops.subdivide_meshes.
        """

        new_vertices = np.arange(
            self.n_vertices,
            4 * self.n_faces,
        )

        # the vertex to be inserted at each edge
        ve = new_vertices[self.faces_to_edges]

        faces = torch.stack(
            (
                np.stack((self.faces[:, 0], ve[:, 2], ve[:, 0]), axis=1),
                np.stack((ve[:, 0], ve[:, 1], self.faces[:, 2]), axis=1),
                np.stack((ve[:, 2], ve[:, 1], ve[:, 0]), axis=1),
                np.stack((ve[:, 2], self.faces[:, 1], ve[:, 1]), axis=1),
            ),
            dim=1,
        ).reshape(4 * self.n_faces, 3)

        return self.reorder_subdivided_faces(faces)


class MultiSurface(ManifoldSurface):
    @property
    def vertices(self):
        return self._vertices

    @vertices.setter
    def vertices(self, value):
        value = cortech.utils.atleast_nd_prepend(value, 3)
        assert value.ndim == 3
        self._vertices = value
        self.n_surfaces, self.n_vertices, self.n_dim = value.shape
        # self._ix_surfaces = np.arange(self.n_surfaces)[:, None]

    def mesh(self, subset=None):
        f = self.faces if subset is None else self.faces[subset]
        return self.vertices[np.arange(self.n_surfaces), f]

    def bounding_box(self):
        return np.stack((self.vertices.min((0, 1)), self.vertices.max((0, 1))))


class Sphere(ManifoldSurface):
    def __init__(
        self,
        vertices: npt.NDArray,
        faces: npt.NDArray,
        normalize: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(vertices, faces, space="scanner", geometry=None, **kwargs)
        # Ensure on unit sphere
        if normalize:
            self.vertices = cortech.utils.normalize(self.vertices, axis=-1)
        self._proj_matrix = None

    def to_spherical_coordinates(self):
        return cortech.sphere_utils.cart_to_sph(self.vertices)

    def set_projection(
        self, points: npt.NDArray, method: str = "linear", n_closest_vertices: int = 5
    ):
        """Project `points` to `self`, i.e., compute a mapping that can be used
        to map vertex data from `self` to `points`.

        The projection matrix is a sparse matrix with dimensions
        (len(points), self.n_vertices) where each row has exactly one
        (nearest) or three (linear) entries that sum to one.

        For example, to map data from fsaverage to subject space,

            data_on_fsavg = ...
            fsavg = SphericalRegistration( ... )
            subject = SphericalRegistration( ... )
            fsavg.project(subject.vertices)
            data_on_subject = fsavg.resample( data_on_fsavg )

        PARAMETERS
        ----------
        target :
            The target mesh (i.e., the mesh to interpolate *to*).
        n_nearest_vertices: int
            When using linear interpolation, we need to identify the triangle
            to which each vertex in `target` projects. Testing all target
            vertices against all triangles in `self` is expensive and
            inefficient, thus we compute an approximation by finding, for each
            vertex in `target`, the `n_nearest_vertices` closest vertices in
            `self`. We find the triangles to which these points belong and then
            test only against these triangles.
        """
        n_points, n_dim = points.shape

        match method:
            case "nearest":
                kdtree = KDTree(self.vertices)
                cols = kdtree.query(points)[1]
                rows = np.arange(n_points)
                weights = np.ones(n_points, dtype=int)
            case "linear":
                tris, weights, _, _ = self.project_points(points, n_closest_vertices)
                rows = np.repeat(np.arange(n_points), n_dim)
                cols = self.faces[tris].ravel()
                weights = weights.ravel()
            case _:
                raise ValueError(
                    f"Invalid projection method, please select `nearest` or `linear` (got {method})."
                )

        self._proj_matrix = scipy.sparse.csr_array(
            (weights, (rows, cols)), shape=(n_points, self.n_vertices)
        )
        self._proj_matrix.sum_duplicates()

    def resample(self, values: npt.NDArray):
        """Pull values defined on `self` to the points used as input to
        `set_projection`.

        Parameters
        ----------
        values : npt.NDArray
            Data to map to the target points. The shape must be
            (self.n_vertices, ...)

        Returns
        -------
        mapped values: npt.NDArray
            Data mapped onto the target surface. The shape is
            (len(points), ...)
        """
        if self._proj_matrix is None:
            raise RuntimeError(
                "No projection matrix found. Please run `set_projection`."
            )
        return self._proj_matrix @ values

    def set_projection_and_resample(
        self, target_points: npt.NDArray, values: npt.NDArray, *args, **kwargs
    ):
        self.set_projection(target_points, *args, **kwargs)
        return self.resample(values)

    @classmethod
    def from_freesurfer(cls, filename: Path | str, **kwargs):
        """Read default and .srf files from FreeSurfer.

        We do not need metadata for spheres.


        Parameters
        ----------
        filename : Path | str
            File to read.

        Returns
        -------
        Surface :
            Instance of self.

        """
        v, f = read_geometry(filename)
        return cls(v, f, **kwargs)

    @classmethod
    def from_gifti(cls, filename: nib.GiftiImage | Path | str, **kwargs):
        """Read surface from Gifti file.

        We do not need metadata for spheres.

        Parameters
        ----------
        filename : Path | str
            File to read.

        Returns
        -------
        Surface :
            Instance of self.
        """
        if isinstance(filename, (Path, str)):
            gii = nib.load(filename)
        else:
            gii = filename
            assert isinstance(gii, nib.GiftiImage)
        v = gii.agg_data("NIFTI_INTENT_POINTSET").astype(float)
        f = gii.agg_data("NIFTI_INTENT_TRIANGLE")
        return cls(v, f, **kwargs)

def iterative_smooth_shape_by_curvature_threshold(
    s: ManifoldSurface,
    smooth_kwargs: list[dict] | None = None,
    remesh_kwargs: dict | None = None,
    decoupling_amount: float = 0.1,
    do_remesh: bool = True,
    do_decouple: bool = True,
):
    if smooth_kwargs is None:
        smooth_kwargs = [
            dict(time=1.0, n_iter=10, curv_threshold=0.2, ball_radius=0.5),
            dict(time=1.0, n_iter=10, curv_threshold=0.1, ball_radius=0.5),
            dict(time=1.0, n_iter=10, curv_threshold=0.05, ball_radius=0.5),
            dict(time=1.0, n_iter=5, curv_threshold=0.025, ball_radius=0.5),
            dict(time=1.0, n_iter=5, curv_threshold=0.0, ball_radius=0.5),
        ]

    if remesh_kwargs is None:
        # siso = self.adaptive_remeshing(0.5, 0.5, 2.0, n_iter=3, relative_edge_length=True)
        # siso = self.isotropic_remeshing(0.5, n_iter=3, relative_edge_length=True)
        remesh_kwargs = dict(target_edge_length=0.75, n_iter=5, relative=True)

    tri = None
    weight = None
    faces = s.faces.copy()
    for i, kw in enumerate(smooth_kwargs, 1):
        print(f"Iteration :: {i} of {len(smooth_kwargs)}")

        print(">> Smoothing")
        s.smooth_shape_by_curvature_threshold(**kw, inplace=True)
        if do_remesh:
            print(">> Remeshing")
            # s.isotropic_remeshing(**remesh_kwargs, inplace=True)
            s, tri, weight = s.remeshing_with_projection(
                "isotropic", tri, weight, remesh_kwargs=remesh_kwargs
            )
            # s.tangential_relaxation(n_iter=5, inplace=True)

        if do_decouple:
            if i < len(smooth_kwargs):
                curv = s.curvature_interpolated_and_corrected()
                n = s.vertex_normals()
                mask = curv.H <= 0.0
                s.vertices[mask] = s.vertices[mask] - decoupling_amount * n[mask]

    # original vertices projected on final (remeshed) surface
    v = np.sum(s.mesh(tri) * weight[..., None], 1)
    # sulc_at_orig = np.sum(sulc_smooth[s.faces[tris1]] * weights1, 1)

    # assert not self.does_self_intersect()
    return s.new(v, faces)


# def inflate_surface(s: Surface, smooth_kwargs: list[dict] | None):
# inflate
# smooth_kwargs = [
#     dict(time=1.0, n_iter=10, curv_threshold=-0.2, ball_radius=0.5, apply_above_curv_threshold=False),
#     dict(time=1.0, n_iter=10, curv_threshold=-0.1, ball_radius=0.5, apply_above_curv_threshold=False),
#     dict(time=1.0, n_iter=10, curv_threshold=-0.05, ball_radius=0.5, apply_above_curv_threshold=False),
#     dict(time=1.0, n_iter=10, curv_threshold=-0.025, ball_radius=0.5, apply_above_curv_threshold=False),
#     dict(time=1.0, n_iter=10, curv_threshold=0.0, ball_radius=0.5, apply_above_curv_threshold=False),
# ]
