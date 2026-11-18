"""Test scripts/exvivo_layer_models/border_aligned_profiles.py on a synthetic
folded sheet with a bright band at a known, curvature-dependent depth."""

import csv
import importlib
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from scipy.spatial import cKDTree

try:
    import cortech.cgal.polygon_mesh_processing  # noqa: F401
    import cortech.utils_cpp  # noqa: F401
    from cortech.freesurfer import write_geometry
except ImportError as e:
    pytest.skip(f"cortech's compiled extensions are not available ({e})", allow_module_level=True)

SCRIPT_DIR = Path(__file__).parents[1] / "scripts" / "exvivo_layer_models"

# Sheet: white z = A sin(2 pi x / L), pial offset by T along the normal
A, L, T = 2.5, 20.0, 2.5
X_MAX, Y_MAX = 2 * L, 10.0
F_AMP = 0.12  # band at fraction 0.5 + F_AMP * sin(2 pi x / L) of T from white
SIGMA = 0.2  # band width (mm)


def white_curve(x):
    """Height and unit normal (pointing to pial) of the white surface."""
    w = 2 * np.pi / L
    z = A * np.sin(w * x)
    dz = A * w * np.cos(w * x)
    n = np.stack([-dz, np.ones_like(x)], -1) / np.sqrt(1 + dz**2)[:, None]
    return z, n


def f_true(x):
    return 0.5 + F_AMP * np.sin(2 * np.pi * x / L)


def white_mean_curvature(x):
    """Mean curvature of the white surface (positive in sulci), i.e., half
    the curvature of the sine (the sheet is flat along y)."""
    w = 2 * np.pi / L
    dz = A * w * np.cos(w * x)
    d2z = -A * w**2 * np.sin(w * x)
    return 0.5 * d2z / (1 + dz**2) ** 1.5


def band_intensity(depth, x0):
    """Background 1 and a band of intensity 3 at f_true(x0) * T from white."""
    return 1 + 2 * np.exp(-((depth - f_true(x0) * T) ** 2) / (2 * SIGMA**2))


def make_subject(root: Path, real_ras: bool = True, intensity=band_intensity):
    """Write surfaces, labels, and an intensity volume. `intensity(depth,
    x0)` gives the intensity at `depth` (mm) from the white surface along the
    normal at the closest white point, whose x coordinate is x0. Returns the
    subject folder, the volume filename, and the white vertex x coordinates."""
    rng = np.random.default_rng(0)
    sub = root / "sub"
    (sub / "surf").mkdir(parents=True)
    (sub / "label").mkdir()

    xs, ys = np.arange(0, X_MAX + 1e-6, 0.25), np.arange(0, Y_MAX + 1e-6, 0.5)
    nx, ny = len(xs), len(ys)
    x, y = (a.ravel() for a in np.meshgrid(xs, ys, indexing="ij"))
    z, n2 = white_curve(x)
    normal = np.stack([n2[:, 0], np.zeros_like(x), n2[:, 1]], 1)
    white = np.stack([x, y, z], 1)

    idx = np.arange(nx * ny).reshape(nx, ny)
    v00, v10, v01, v11 = idx[:-1, :-1], idx[1:, :-1], idx[:-1, 1:], idx[1:, 1:]
    faces = np.concatenate(
        [np.stack([v00, v10, v11], -1).reshape(-1, 3), np.stack([v00, v11, v01], -1).reshape(-1, 3)]
    )

    surfaces = {
        "white": white,
        "pial": white + T * normal,
        "inf.equidistance": white + 0.5 * T * normal,
        "inf.noisy": white + np.clip(f_true(x) + 0.05 * rng.standard_normal(len(x)), 0.1, 0.9)[:, None] * T * normal,
        "inf.true": white + f_true(x)[:, None] * T * normal,
    }
    for name, v in surfaces.items():
        write_geometry(sub / "surf" / f"lh.{name}", v, faces, real_ras=real_ras)

    # Cortex label away from the edges and two parcels
    interior = np.where((x > 2) & (x < X_MAX - 2) & (y > 1) & (y < Y_MAX - 1))[0]
    with open(sub / "label" / "lh.cortex.label", "w") as f:
        f.write(f"#!ascii label\n{len(interior)}\n")
        f.writelines(f"{i} {x[i]:.3f} {y[i]:.3f} {z[i]:.3f} 0.0\n" for i in interior)
    ctab = np.array([[255, 0, 0, 0, 0], [0, 0, 255, 0, 0]])
    nib.freesurfer.write_annot(
        sub / "label" / "lh.parc.annot", (x >= L).astype(int), ctab, [b"first", b"second"], fill_ctab=True
    )

    # Volume: intensity(depth, x0), where x0 is the closest point on the
    # white surface
    voxel = 0.1
    origin = np.array([-1.0, -1.0, -A - 1.0])
    shape = (int((X_MAX + 2) / voxel), int((Y_MAX + 2) / voxel), int((2 * A + T + 2) / voxel))
    gx = origin[0] + voxel * np.arange(shape[0])
    gz = origin[2] + voxel * np.arange(shape[2])
    px, pz = (a.ravel() for a in np.meshgrid(gx, gz, indexing="ij"))
    x0 = np.arange(-5, X_MAX + 5, 0.005)
    z0, n0 = white_curve(x0)
    _, i = cKDTree(np.stack([x0, z0], 1)).query(np.stack([px, pz], 1))
    depth = (px - x0[i]) * n0[i, 0] + (pz - z0[i]) * n0[i, 1]
    band = intensity(depth, x0[i])
    vol = np.repeat(band.reshape(shape[0], 1, shape[2]), shape[1], axis=1).astype(np.float32)
    affine = np.diag([voxel, voxel, voxel, 1.0])
    affine[:3, 3] = origin
    volume = root / "volume.nii.gz"
    nib.save(nib.Nifti1Image(vol, affine), volume)
    return sub, volume, x


@pytest.fixture(scope="module")
def bap():
    sys.path.insert(0, str(SCRIPT_DIR))
    try:
        yield importlib.import_module("border_aligned_profiles")
    finally:
        sys.path.remove(str(SCRIPT_DIR))


def run(bap, sub, volume, out, extra=(), methods=("equidistance", "noisy", "true")):
    args = bap.parse_args(
        [
            "--subjects-dir", str(sub.parent),
            "--subject", sub.name,
            "--volume", str(volume),
            "--out", str(out),
            "--hemis", "lh",
            "--methods", *methods,
            "--from-files",
            "--skip-fsaverage",
            "--annot", "parc",
            "--save-profiles",
            *extra,
        ]
    )  # fmt: skip
    bap.main(args)


def read_metrics(filename):
    with open(filename) as f:
        return {
            (r["method"], r["axis"], r["region"], r["metric"]): float(r["value"])
            for r in csv.DictReader(f)
        }


def test_border_aligned_profiles(bap, tmp_path):
    sub, volume, x = make_subject(tmp_path)
    out = tmp_path / "out"
    run(bap, sub, volume, out)

    for f in (
        "metrics.csv",
        "border_diagnostics.csv",
        "lh.profiles.png",
        "lh.profiles.npz",
        "lh.border_intensity.true.mgh",
        "lh.mean_profiles.npz",
    ):
        assert (out / f).exists()

    m = read_metrics(out / "metrics.csv")
    regions = {k[2] for k in m}
    assert regions == {"cortex", "first", "second"}

    # Curvature is positive in sulci: gyral vertices (crowns, large z) have
    # the most negative curvature
    p = np.load(out / "lh.profiles.npz")
    mask = p["mask"]
    sin = np.sin(2 * np.pi * x[mask] / L)
    assert sin[p["gyral"]].mean() > 0.8
    assert sin[p["sulcal"]].mean() < -0.8

    # The band is at the true border in gyri and sulci
    shift = {method: m[(method, "distance", "cortex", "gyral_sulcal_shift")] for method in ("equidistance", "noisy", "true")}
    assert abs(shift["true"]) < 0.05

    # With equidistance, the band is (f_sulcal - f_gyral) * T further from WM
    # in sulci than in gyri (i.e., deeper in sulci, which is a negative shift)
    expected = T * (f_true(x[mask][p["sulcal"]]).mean() - f_true(x[mask][p["gyral"]]).mean())
    assert expected < -0.4
    assert shift["equidistance"] == pytest.approx(expected, abs=0.1)

    for metric in ("within_sd", "border_curv_slope"):
        values = {method: m[(method, "distance", "cortex", metric)] for method in ("equidistance", "noisy", "true")}
        assert values["true"] == min(values.values()), metric

    with open(out / "border_diagnostics.csv") as f:
        diag = {r["method"]: r for r in csv.DictReader(f)}
    assert float(diag["equidistance"]["median_border_fraction"]) == pytest.approx(0.5, abs=1e-3)
    assert float(diag["true"]["median_off_line_distance"]) < 1e-3


def test_surface_ras_without_geometry(bap, tmp_path):
    sub, volume, _ = make_subject(tmp_path, real_ras=False)
    with pytest.raises(ValueError, match="volume geometry"):
        run(bap, sub, volume, tmp_path / "out")


# ---------------------------------------------------------------------------
# Shift search and offset-free metrics
# ---------------------------------------------------------------------------

OLD_SHIFT_SEARCH = [
    "--min-overlap", "0",
    "--max-shift-distance", "1.5",
    "--max-shift-normalised", "1",
    "--min-peak-contrast", "0",
]  # fmt: skip


def cortex_metrics(m, method, axis):
    return {k[3]: v for k, v in m.items() if k[:3] == (method, axis, "cortex")}


def test_offset_is_not_a_shift(bap, tmp_path):
    """The band follows the true border, plus an intensity offset that is
    uniform over depth and proportional to H. The plain metrics penalise the
    true border for the offset, the shape metrics do not."""

    def intensity(depth, x0):
        return band_intensity(depth, x0) + 8 * white_mean_curvature(x0)

    sub, volume, _ = make_subject(tmp_path, intensity=intensity)
    run(bap, sub, volume, tmp_path / "out", methods=("equidistance", "true"))
    m = read_metrics(tmp_path / "out" / "metrics.csv")
    true = cortex_metrics(m, "true", "distance")
    equi = cortex_metrics(m, "equidistance", "distance")

    assert true["border_curv_slope"] > 5
    assert true["border_curv_slope_shape"] < 0.02 * true["border_curv_slope"]
    assert abs(true["gyral_sulcal_shift_shape"]) < 0.05
    assert true["gyral_sulcal_rms_shape"] < 0.05 < 1 < true["gyral_sulcal_rms"]
    assert true["profile_curv_slope_shape"] < 0.1
    assert true["border_curv_slope_deriv"] < 0.5
    # The shape metrics still detect the misplaced equidistance border
    assert equi["border_curv_slope_shape"] > 10 * true["border_curv_slope_shape"]
    assert equi["gyral_sulcal_shift_shape"] < -0.4
    # The offset is border independent (gyri are darker here, as H < 0)
    assert true["gyral_sulcal_offset"] == pytest.approx(equi["gyral_sulcal_offset"])
    assert true["gyral_sulcal_offset"] < -1


def test_featureless_ramp(bap, tmp_path):
    """A linear WM-pial ramp has no laminar feature to align. On the distance
    axis, the profiles of any border are linear, correlate perfectly at every
    shift, and the shift is not identifiable."""
    sub, volume, _ = make_subject(tmp_path, intensity=lambda depth, x0: 1 + depth / T)
    run(bap, sub, volume, tmp_path / "new", methods=("equidistance", "true"))
    run(bap, sub, volume, tmp_path / "old", methods=("equidistance", "true"), extra=OLD_SHIFT_SEARCH)
    new = read_metrics(tmp_path / "new" / "metrics.csv")
    old = read_metrics(tmp_path / "old" / "metrics.csv")

    for method in ("equidistance", "true"):
        m = cortex_metrics(new, method, "distance")
        assert np.isnan(m["gyral_sulcal_shift"]) and np.isnan(m["shift_at_bound"])
        assert np.isnan(m["gyral_sulcal_shift_shape"])
        # The old search returns a shift (determined by numerical noise)
        assert np.isfinite(cortex_metrics(old, method, "distance")["gyral_sulcal_shift"])
        # The derivative is constant, so it does not depend on curvature
        assert m["border_curv_slope_deriv"] < 0.05

    # On the normalised axis, the true border (at different fractions in gyri
    # and sulci) gives profiles with different slopes on either side of the
    # border, whose correlation increases with the shift up to the bound of
    # the search: the old search ends at its bound (0.9, half the profile),
    # the new one at --max-shift-normalised, which shift_at_bound flags.
    m_old = cortex_metrics(old, "true", "normalised")
    m_new = cortex_metrics(new, "true", "normalised")
    assert m_old["gyral_sulcal_shift"] == pytest.approx(0.9)
    assert m_old["shift_at_bound"] == 1
    assert m_new["gyral_sulcal_shift"] == pytest.approx(0.5)
    assert m_new["shift_at_bound"] == 1


def test_known_shift(bap, tmp_path):
    """The band is displaced by s towards WM in gyri and by s towards pial
    in sulci (relative to the true border), i.e., a shift of 2s."""
    s = 0.2

    def intensity(depth, x0):
        displacement = s * np.clip(3 * np.sin(2 * np.pi * x0 / L), -1, 1)  # +s in gyri, -s in sulci
        center = f_true(x0) * T - displacement
        return 1 + 2 * np.exp(-((depth - center) ** 2) / (2 * SIGMA**2))

    sub, volume, _ = make_subject(tmp_path, intensity=intensity)
    run(bap, sub, volume, tmp_path / "out", methods=("true",))
    m = cortex_metrics(read_metrics(tmp_path / "out" / "metrics.csv"), "true", "distance")
    assert m["gyral_sulcal_shift"] == pytest.approx(2 * s, abs=0.03)
    assert m["shift_at_bound"] == 0
    assert m["gyral_sulcal_shift_shape"] == pytest.approx(2 * s, abs=0.03)
    assert m["shift_at_bound_shape"] == 0


def test_profile_shift(bap):
    axis = np.arange(-1.5, 1.5 + 1e-9, 0.05)

    def bump(c):
        return np.exp(-((axis - c) ** 2) / (2 * 0.2**2))

    # sulcal(x + s) = gyral(x)
    shift, corr, at_bound = bap.profile_shift(axis, bump(0.0), bump(0.3), max_shift=1.0, min_overlap=0.6)
    assert shift == pytest.approx(0.3, abs=0.01) and corr > 0.99 and at_bound == 0
    # A shift beyond the search range ends at the bound
    shift, _, at_bound = bap.profile_shift(axis, bump(-0.5), bump(0.5), max_shift=0.5)
    assert shift == pytest.approx(0.5) and at_bound == 1
    # The overlap requirement limits the search before max_shift
    shift, _, at_bound = bap.profile_shift(axis, bump(-0.5), bump(0.5), max_shift=1.5, min_overlap=0.8)
    assert shift == pytest.approx(0.6) and at_bound == 1  # 20% of 61 samples: 12 lags
    # No lag can be evaluated
    g, s = bump(0.0), bump(0.0)
    g[30:], s[:30] = np.nan, np.nan
    assert np.isnan(bap.profile_shift(axis, g, s, min_overlap=0.6)).all()
    # Featureless (linear) profiles
    shift, corr, at_bound = bap.profile_shift(axis, axis, 2 * axis + 1, min_contrast=1e-3)
    assert np.isnan(shift) and np.isnan(at_bound) and corr == pytest.approx(1)


def test_depth_derivative(bap):
    axis = np.linspace(0, 1, 11)
    z = np.stack([axis**2, axis**2])
    z[1, 5] = np.nan
    dz = bap.depth_derivative(z, axis)
    assert np.isnan(dz[:, [0, -1]]).all()
    assert np.allclose(dz[0, 1:-1], 2 * axis[1:-1])
    assert np.isnan(dz[1, [4, 5, 6]]).all() and np.isfinite(dz[1, [3, 7]]).all()


def test_curv_quantile_scope(bap, tmp_path):
    sub, volume, _ = make_subject(tmp_path)
    run(bap, sub, volume, tmp_path / "cortex", methods=("true",))
    run(bap, sub, volume, tmp_path / "region", methods=("true",), extra=["--curv-quantile-scope", "region"])
    for scope in ("cortex", "region"):
        m = read_metrics(tmp_path / scope / "metrics.csv")
        for region in ("cortex", "first", "second"):
            for group in ("n_gyral", "n_sulcal"):
                assert 0.1 < m[("true", "distance", region, group)] < 0.4
    # Whole cortex metrics do not depend on the scope
    c = read_metrics(tmp_path / "cortex" / "metrics.csv")
    r = read_metrics(tmp_path / "region" / "metrics.csv")
    assert c[("true", "distance", "cortex", "within_sd")] == r[("true", "distance", "cortex", "within_sd")]
