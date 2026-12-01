import copy
from pathlib import Path
import tempfile

import nibabel as nib
import numpy as np
import pytest
from scipy.spatial import KDTree

from cortech.surface_in_image import SurfaceInImage, Sphere
from cortech.freesurfer import VolumeGeometry


@pytest.fixture
def triangulation():
    # Points
    # (coords)       (indices)
    #  1    .  .  .   2  5  9
    #  0    .  .  .   1  4  7
    # -1    .  .  .   0  3  6
    #      -1  0  1

    # Triangle indices
    # | 3 /  \ 7 |
    # |  /    \  |
    # | / 2  6 \ |
    # | \ 1  5 / |
    # |  \    /  |
    # | 0 \  / 4 |
    x, y, z = (-1, 0, 1), (-1, 0, 1), (0,)
    return SurfaceInImage(
        np.dstack(np.meshgrid(x, y, z)).reshape(-1, 3),
        np.array(
            [
                [0, 3, 1],
                [1, 3, 4],
                [3, 7, 4],
                [3, 6, 7],
                [1, 5, 2],
                [1, 4, 5],
                [4, 7, 5],
                [5, 7, 8],
            ]
        ),
    )


@pytest.fixture
def one_triangle():
    return SurfaceInImage(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]), np.array([[0, 1, 2]]))


@pytest.fixture
def diamond(diamond_vertices, diamond_faces):
    return SurfaceInImage(diamond_vertices, diamond_faces)


@pytest.fixture
def diamond_intersect(diamond, diamond_barycenters):
    # Create face intersections by moving vertex 0 through the plane of face 4
    diamond_intersect = copy.deepcopy(diamond)
    diamond_intersect.vertices[0] = diamond_barycenters[4] * 1.1
    return diamond_intersect


@pytest.fixture
def sphere(sphere_tuple):
    return SurfaceInImage(*sphere_tuple)


@pytest.fixture
def sphere_reg(sphere_tuple):
    return Sphere(*sphere_tuple)


def sph_to_cart(theta, phi):
    """
    points : r, theta, phi in columns
    """
    theta = np.atleast_2d(theta)
    phi = np.atleast_2d(phi)
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    return np.squeeze(np.stack([x, y, z], axis=1))


class TestSurfaceInImage:
    @pytest.mark.parametrize("space", ["scanner", "surface"])
    def test_to_surface_ras(self, diamond_vertices, diamond_faces, space):
        """Test conversion of coordinates to scanner/surface ras."""
        geom = VolumeGeometry(
            valid=True,
            cosines=[[-1, 0, 0], [0, 0, 1], [0, -1, 0]],
            cras=[10.0, 5.0, 0.0],
        )
        ras2tkr = geom.get_affine("tkr", fr="scanner")
        diamond_vertices_tkr = nib.affines.apply_affine(ras2tkr, diamond_vertices)

        s_ras = SurfaceInImage(diamond_vertices, diamond_faces, space="scanner", geometry=geom)
        s_tkr = SurfaceInImage(diamond_vertices_tkr, diamond_faces, space="surface", geometry=geom)

        assert not np.allclose(s_ras.vertices, s_tkr.vertices)

        match space:
            case "scanner":
                s_tkr.to_scanner_ras()
            case "surface":
                s_ras.to_surface_ras()
        np.testing.assert_allclose(s_ras.vertices, s_tkr.vertices)


class TestSurfaceLoad:
    def test_from_freesurfer(self, BERT_DIR):
        s = SurfaceInImage.from_freesurfer(BERT_DIR / "surf" / "lh.white")
        assert s.n_vertices == 2562
        assert s.n_faces == 5120

    def test_from_gifti(self, BERT_DIR):
        s = SurfaceInImage.from_gifti(BERT_DIR / "surf" / "lh.white.gii")
        assert s.n_vertices == 2562
        assert s.n_faces == 5120

    @pytest.mark.skip
    def test_from_vtk(self, BERT_DIR):
        s = SurfaceInImage.from_vtk(BERT_DIR / "surf" / "lh.white.vtk")
        assert s.n_vertices == 2562
        assert s.n_faces == 5120

    def test_from_freesurfer_subject_dir(self, BERT_DIR):
        s = SurfaceInImage.from_freesurfer_subject_dir(BERT_DIR, "lh.white")
        assert s.n_vertices == 2562
        assert s.n_faces == 5120

    @pytest.mark.parametrize("filename", ["lh.white", "lh.pial"])
    def test_from_file(self, BERT_DIR, filename):
        s0 = SurfaceInImage.from_file(BERT_DIR / "surf" / filename)
        s1 = SurfaceInImage.from_freesurfer(BERT_DIR / "surf" / filename)
        np.testing.assert_allclose(s0.vertices, s1.vertices)
        np.testing.assert_allclose(s0.faces, s1.faces)

    def test_read_dataspace(self, BERT_DIR):
        s_tkr = SurfaceInImage.from_file(BERT_DIR / "surf" / "lh.white")
        s_ras = SurfaceInImage.from_file(BERT_DIR / "surf" / "lh.white.scanner")

        assert s_tkr.is_surface_ras()
        assert s_ras.is_scanner_ras()
        assert not np.allclose(s_tkr.vertices, s_ras.vertices)

    def test_read_vol_geom(self, BERT_DIR, VOL_GEOM):
        s = SurfaceInImage.from_file(BERT_DIR / "surf" / "lh.white")

        assert s.geometry.valid
        assert s.geometry.filename == VOL_GEOM["filename"]
        np.testing.assert_allclose(s.geometry.volume, VOL_GEOM["volume"])
        np.testing.assert_allclose(s.geometry.voxelsize, VOL_GEOM["voxelsize"])
        np.testing.assert_allclose(
            s.geometry.cras, VOL_GEOM["cras"], rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(s.geometry.cosines, VOL_GEOM["cosines"])

    def test_read_vol_geom_gifti(self, BERT_DIR):
        sfs = SurfaceInImage.from_file(BERT_DIR / "surf" / "lh.white")
        sgii = SurfaceInImage.from_file(BERT_DIR / "surf" / "lh.white.gii")

        assert sfs.geometry.valid == sgii.geometry.valid
        assert sfs.geometry.filename == sgii.geometry.filename
        np.testing.assert_allclose(sfs.geometry.volume, sgii.geometry.volume)
        np.testing.assert_allclose(sfs.geometry.voxelsize, sgii.geometry.voxelsize)
        np.testing.assert_allclose(
            sfs.geometry.cras, sgii.geometry.cras, rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(sfs.geometry.cosines, sgii.geometry.cosines)

    def test_read_vol_geom_invalid(self, BERT_DIR):
        s = SurfaceInImage.from_file(BERT_DIR / "surf" / "lh.white.no_volgeom")
        assert not s.geometry.valid


class TestSurfaceSave:
    @pytest.mark.parametrize(
        "filename",
        [
            "lh.white",
            "lh.white.gii",
            "lh.white.no_volgeom",  # has vol geom but valid = False
            "lh.white.no_volgeom.gii",  # has no vol geom
            "lh.white.stripped",  # has no vol geom
        ],
    )
    @pytest.mark.parametrize("ext", ["", ".gii"])
    def test_save(self, BERT_DIR, filename, ext):
        """Test that volume geometry information (whether present or not) is
        correctly preserved upon saving and loading a file.
        """
        s = SurfaceInImage.from_file(BERT_DIR / "surf" / filename)

        with tempfile.TemporaryDirectory() as tmpdir:
            p = (Path(tmpdir) / "tmpfile").with_suffix(ext)
            s.save(p)
            t = SurfaceInImage.from_file(p)

        np.testing.assert_allclose(s.vertices, t.vertices)
        np.testing.assert_allclose(s.faces, t.faces)

        assert s.geometry.valid == t.geometry.valid
        if filename == "lh.white.no_volgeom" and ext == ".gii":
            # This file actually has vol geom info but `valid` is set to False.
            # When the vol geom is invalid, we don't write it into the gifti
            # file as otherwise it would be considered valid!
            return
        assert s.geometry.filename == t.geometry.filename
        np.testing.assert_allclose(s.geometry.volume, t.geometry.volume)
        np.testing.assert_allclose(s.geometry.voxelsize, t.geometry.voxelsize)
        np.testing.assert_allclose(s.geometry.cras, t.geometry.cras)
        np.testing.assert_allclose(s.geometry.cosines, t.geometry.cosines)


@pytest.mark.parametrize("method", ["nearest", "linear"])
class TestSphere:
    def test_project_and_resample(self, sphere_reg, method):
        # Project 'source_field' defined on 'fibonacci_sphere' to dest_points.
        rng = np.random.default_rng(0)

        # Generate a smooth field to resample
        source_field = sphere_reg.vertices[:, 0]

        # Generate a point for each face on sphere_reg (to resample the field
        # to)
        weights = rng.uniform(size=(sphere_reg.n_faces, 3))
        weights /= weights.sum(1, keepdims=True)

        # the triangles of the surface being morphed *to* are unused so just
        # generate some random ones
        dest_points = np.sum(sphere_reg.mesh() * weights[..., None], 1)

        dest_field = sphere_reg.set_projection_and_resample(
            dest_points, source_field, method=method
        )

        match method:
            case "nearest":
                _, closest = KDTree(sphere_reg.vertices).query(dest_points)
                # Test projection
                np.testing.assert_allclose(sphere_reg._proj_matrix.data, 1)
                # Test sampling
                np.testing.assert_allclose(source_field[closest], dest_field)
            case "linear":
                # The weights in _proj_matrix are sorted by face index,
                # hence we need to sort the `weights` array before checking
                weights_sorted = weights[
                    np.repeat(np.arange(sphere_reg.n_faces), 3).reshape(-1, 3),
                    sphere_reg.faces.argsort(1),
                ]
                # Test projection
                np.testing.assert_allclose(
                    sphere_reg._proj_matrix.data, weights_sorted.ravel()
                )
                # Test sampling
                np.testing.assert_allclose(
                    np.sum(source_field[sphere_reg.faces] * weights, 1), dest_field
                )
