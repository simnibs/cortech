"""Tests of scripts/exvivo_layer_models/curvature_scale_check.py and of
border_aligned_profiles.py with fitted models (ex vivo ground-truth runs),
on synthetic closed surfaces with a synthetic fsaverage."""

import csv
import importlib
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

try:
    import cortech.cgal.polygon_mesh_processing  # noqa: F401
    import cortech.utils_cpp  # noqa: F401
    from cortech.freesurfer import write_geometry
except ImportError as e:
    pytest.skip(f"cortech's compiled extensions are not available ({e})", allow_module_level=True)

import cortech
import cortech.freesurfer
from cortech.sphere_utils import fibonacci_sphere

SCRIPT_DIR = Path(__file__).parents[1] / "scripts" / "exvivo_layer_models"
LINEAR_PARAMETERS = {"intercept": 0.5, "beta_k1": 0.05, "beta_k2": 0.05, "beta_k1k2": 0.0}
LOO_INTERCEPT = 0.3


@pytest.fixture(scope="module")
def scripts():
    sys.path.insert(0, str(SCRIPT_DIR))
    try:
        yield {n: importlib.import_module(n) for n in ("curvature_scale_check", "border_aligned_profiles", "common")}
    finally:
        sys.path.remove(str(SCRIPT_DIR))


# ---------------------------------------------------------------------------
# Smoothing calibration on a planar mesh
# ---------------------------------------------------------------------------


def planar_mesh(n: int, h: float):
    """Regular triangulated (n x n) grid with edge length h."""
    xs = np.arange(n) * h
    x, y = (a.ravel() for a in np.meshgrid(xs, xs, indexing="ij"))
    idx = np.arange(n * n).reshape(n, n)
    v00, v10, v01, v11 = idx[:-1, :-1], idx[1:, :-1], idx[:-1, 1:], idx[1:, 1:]
    faces = np.concatenate([np.stack([v00, v10, v11], -1).reshape(-1, 3), np.stack([v00, v11, v01], -1).reshape(-1, 3)])
    return cortech.Surface(np.stack([x, y, np.zeros_like(x)], 1), faces), idx


def planar_sigma(csc, n_grid, h, n_iters):
    surf, idx = planar_mesh(n_grid, h)
    c = n_grid // 2
    sources = idx[c - 3 : c + 4 : 3, c - 3 : c + 4 : 3].ravel()  # far from the (fixed) border
    rms = csc.impulse_kernel_rms(surf, sources, n_iters, surf.voronoi_area(), batch=4)
    return np.median(rms, 1) / np.sqrt(2)


def test_smoothing_calibration(scripts):
    csc = scripts["curvature_scale_check"]
    n_iters = [1, 5, 10, 20, 40]
    sigma = planar_sigma(csc, 81, 1.0, n_iters)
    # sigma grows like sqrt(n_iter)
    c = csc.fit_sqrt(n_iters, sigma)
    assert np.allclose(sigma[1:], c * np.sqrt(n_iters[1:]), rtol=0.05)
    # Halving the edge length halves sigma at a fixed number of iterations
    sigma_half = planar_sigma(csc, 81, 0.5, n_iters)
    assert np.allclose(sigma_half, 0.5 * sigma, rtol=1e-6)
    # The impulse response does not depend on the batch size
    surf, idx = planar_mesh(41, 1.0)
    src = idx[18:23:2, 18:23:2].ravel()
    a = csc.impulse_kernel_rms(surf, src, [2, 7], surf.voronoi_area(), batch=1)
    b = csc.impulse_kernel_rms(surf, src, [2, 7], surf.voronoi_area(), batch=9)
    assert np.allclose(a, b)


def test_weighted_helpers(scripts):
    csc = scripts["curvature_scale_check"]
    x = np.arange(100.0)
    w = np.ones(100)
    assert csc.weighted_percentiles(x, w, [50])[0] == pytest.approx(49.5)
    # Weights count like repeated samples
    assert csc.weighted_percentiles(np.array([0.0, 1.0]), np.array([1.0, 3.0]), [50])[0] > 0.5
    assert csc.weighted_slope(x, 2 * x + 1, w) == pytest.approx(2)
    hm, fm = csc.binned_curve(x, 2 * x, w, n_bins=4)
    assert np.allclose(fm, 2 * hm) and np.all(np.diff(hm) > 0)
    k, mean = csc.clip_and_centre(np.r_[np.zeros(999), 1000.0], (0.01, 99.9))
    assert k.max() < 10 and abs(k.mean()) < 1e-12


# ---------------------------------------------------------------------------
# Synthetic subjects, fsaverage, and fitted models
# ---------------------------------------------------------------------------


def bumpy_radius(u: np.ndarray) -> np.ndarray:
    return 40 + 3 * np.sin(3 * u[:, 0]) * np.cos(3 * u[:, 1]) + 2 * np.sin(4 * u[:, 2])


def write_sphere_subject(subject_dir: Path, n_vertices: int, inf: bool = True, hemi: str = "lh"):
    """Closed folded white surface, pial 2.5 mm further out (radially), the
    border (inf) in between, and a sphere registration."""
    (subject_dir / "surf").mkdir(parents=True)
    u, faces = fibonacci_sphere(n_vertices, 1.0)
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    r = bumpy_radius(u)
    surfaces = {"white": u * r[:, None], "pial": u * (r + 2.5)[:, None], "sphere.reg": 100 * u}
    if inf:
        surfaces["inf"] = u * (r + 1.0 + 0.1 * (r - 40))[:, None]
    for name, v in surfaces.items():
        write_geometry(subject_dir / "surf" / f"{hemi}.{name}", v, faces, real_ras=True)
    return u, faces


@pytest.fixture
def fake_freesurfer(tmp_path, monkeypatch):
    """FREESURFER_HOME with a (small) synthetic fsaverage."""
    home = tmp_path / "freesurfer"
    write_sphere_subject(home / "subjects" / "fsaverage", 2000, inf=False)
    monkeypatch.setenv("FREESURFER_HOME", str(home))
    monkeypatch.setattr(cortech.freesurfer, "HOME", home)
    monkeypatch.setattr(cortech.freesurfer, "HAS_FREESURFER", True)
    return home


def write_models(common, models_dir: Path, subjects_dir: Path, n_fsavg: int, samples):
    """A fit_layer_models.py output folder with constant models (lh only),
    and leave-one-out models of `samples`."""
    (models_dir / "linear_model").mkdir(parents=True)
    for p, v in LINEAR_PARAMETERS.items():
        common.save_overlay(np.full(n_fsavg, v), models_dir / "linear_model" / f"lh.{p}.linear_model.mgh")
        for sub, hemi in samples:
            loo = LOO_INTERCEPT if p == "intercept" else v
            common.save_overlay(np.full(n_fsavg, loo), models_dir / "linear_model" / f"lh.{p}.loo.{sub}.{hemi}.mgh")
    for method, frac in (("equivolume", 0.45), ("equidistance", 0.55)):
        (models_dir / method).mkdir()
        common.save_overlay(np.full(n_fsavg, frac), models_dir / method / f"lh.{method}.neighbor.frac.mgh")
        np.savetxt(models_dir / method / "global_fraction.csv", [frac])
        with open(models_dir / method / "global_fraction_loo.csv", "w") as f:
            f.write("left_out_subject,hemi,fraction\n")
            f.writelines(f"{sub},{hemi},0.35\n" for sub, hemi in samples)
    config = dict(
        processing=dict(sphere_reg="sphere.reg", surf_smooth=2, curv_smooth=5, subjects_dir=str(subjects_dir)),
        samples=[dict(subject=s, hemi=h) for s, h in samples],
    )
    with open(models_dir / "fit_config.json", "w") as f:
        json.dump(config, f)


def test_curvature_scale_check(scripts, tmp_path, fake_freesurfer):
    csc, common = scripts["curvature_scale_check"], scripts["common"]
    for name, n in (("coarse", 3000), ("fine", 12000)):
        for i in range(2):
            write_sphere_subject(tmp_path / name / f"sub{i}", n, inf=name == "coarse")
    write_models(common, tmp_path / "models", tmp_path / "coarse", 2000, [])
    (tmp_path / "subjects.txt").write_text("sub1 lh\n")

    out = tmp_path / "out"
    args = csc.parse_args(
        [
            str(out),
            "--dataset", "coarse", str(tmp_path / "coarse"),
            "--dataset", "fine", str(tmp_path / "fine"),
            "--dataset", "listed", str(tmp_path / "fine"), "--subjects-file", str(tmp_path / "subjects.txt"),
            "--models-dir", str(tmp_path / "models"),
            "--smooth-levels", "0", "5",
            "--calib-iters", "1", "5", "10",
            "--n-impulses", "20",
            "--impulse-spacing", "5",
            "--smooth-mm", "3",
            "--fail-fast",
        ]
    )  # fmt: skip
    assert [d["subjects_file"] for d in args.datasets] == [None, None, str(tmp_path / "subjects.txt")]
    csc.main(args)

    for f in (
        "hemisphere_stats.csv",
        "dataset_summary.csv",
        "fraction_vs_H.csv",
        "smoothing_equivalence.csv",
        "smooth_mm.csv",
        "config.json",
        "plots/curvature_densities.png",
        "plots/edge_length_hist.png",
        "plots/sigma_vs_niter.png",
        "plots/fraction_vs_H.png",
    ):
        assert (out / f).exists(), f

    with open(out / "dataset_summary.csv") as f:
        summary = {(r["dataset"], r["quantity"]): r for r in csv.DictReader(f)}
    med = {k: float(r["median"]) for k, r in summary.items()}
    assert int(summary[("coarse", "n_vertices")]["n"]) == 2
    assert int(summary[("listed", "n_vertices")]["n"]) == 1
    # Four times the vertices: half the edge length and half the smoothing scale
    ratio = med[("fine", "edge_length_median.white")] / med[("coarse", "edge_length_median.white")]
    assert ratio == pytest.approx(0.5, rel=0.1)
    assert med[("fine", "sigma_c")] / med[("coarse", "sigma_c")] == pytest.approx(ratio, rel=0.15)
    for d in ("coarse", "fine"):
        assert med[(d, "sigma.n10")] > med[(d, "sigma.n5")] > med[(d, "sigma.n1")] > 0
    # Smoothing reduces the spread of the curvature predictors
    assert med[("coarse", "pred.k1.s5.iqr")] < med[("coarse", "pred.k1.s0.iqr")]
    for q in ("pred.k1.s5.offset", "train.k2.s0.offset", "train_fsaverage.k1.s5.offset", "avg.H.s5.p50"):
        assert np.isfinite(med[("coarse", q)]), q
    # Predicted borders: constant fraction models are flat in H
    assert med[("coarse", "frac.equidistance.global.p50")] == pytest.approx(0.55, abs=1e-3)
    assert abs(med[("coarse", "frac.equidistance.global.slope_vs_H")]) < 1e-6
    assert np.isfinite(med[("coarse", "frac.linear_model.p50")])
    assert ("coarse", "frac.true.s5.slope_vs_H") in med and ("fine", "frac.true.s5.slope_vs_H") not in med

    with open(out / "smoothing_equivalence.csv") as f:
        eq = {(r["model"], r["dataset"]): r for r in csv.DictReader(f)}
    # curv_smooth 5 on the coarse meshes is ~20 iterations on the fine ones
    assert float(eq[("linear_model", "fine")]["n_iter_equivalent"]) == pytest.approx(20, rel=0.35)
    assert float(eq[("linear_model", "coarse")]["n_iter_equivalent"]) == pytest.approx(5)
    with open(out / "smooth_mm.csv") as f:
        mm = {r["dataset"]: float(r["n_iter_median"]) for r in csv.DictReader(f)}
    assert mm["fine"] > 2 * mm["coarse"]
    with open(out / "config.json") as f:
        config = json.load(f)
    assert config["reference_dataset"] == "coarse" and len(config["datasets"]) == 3


# ---------------------------------------------------------------------------
# Ex vivo ground-truth runs of border_aligned_profiles.py
# ---------------------------------------------------------------------------


def test_profiles_with_fitted_models(scripts, tmp_path, fake_freesurfer):
    """border_aligned_profiles.py on an ex vivo-like subject (with surf/?h.inf)
    with fitted models and an arbitrary volume in its scanner space."""
    bap, common = scripts["border_aligned_profiles"], scripts["common"]
    subjects = tmp_path / "subjects"
    write_sphere_subject(subjects / "exvivo1", 4000)
    write_models(common, tmp_path / "models", subjects, 2000, [("exvivo1", "lh")])

    n, voxel = 120, 1.0
    affine = np.diag([voxel, voxel, voxel, 1.0])
    affine[:3, 3] = -n * voxel / 2
    g = (np.indices((n, n, n)).reshape(3, -1).T + 0.5) * voxel - n * voxel / 2
    vol = np.sqrt((g**2).sum(1)).reshape(n, n, n) + np.random.default_rng(0).normal(0, 0.1, (n, n, n))
    nib.save(nib.Nifti1Image(vol.astype(np.float32), affine), tmp_path / "vol.nii.gz")

    methods = ["inf", "equidistance.global", "equivolume.global", "equidistance", "equivolume", "linear_model"]
    diag = {}
    for flag in ("--models-dir", "--loo-models-dir"):
        out = tmp_path / flag.strip("-")
        bap.main(
            bap.parse_args(
                [
                    "--subject", "exvivo1",
                    "--volume", str(tmp_path / "vol.nii.gz"),
                    "--out", str(out),
                    "--hemis", "lh",
                    flag, str(tmp_path / "models"),
                    "--methods", *methods,
                ]
            )  # fmt: skip
        )
        with open(out / "border_diagnostics.csv") as f:
            diag[flag] = {r["method"]: r for r in csv.DictReader(f)}
        with open(out / "metrics.csv") as f:
            assert {r["method"] for r in csv.DictReader(f)} == set(methods)
        assert (out / "fsaverage" / "lh.border_z_shape.linear_model.fsaverage.mgh").exists()

    in_sample, loo = diag["--models-dir"], diag["--loo-models-dir"]
    assert in_sample["linear_model"]["leave_one_out"] == "False"
    assert loo["linear_model"]["leave_one_out"] == "True"
    assert loo["equivolume.global"]["leave_one_out"] == "True"
    assert loo["equivolume"]["leave_one_out"] == "False"  # no leave-one-out local models
    assert loo["inf"]["leave_one_out"] == ""
    # The leave-one-out models are the ones applied
    frac = {k: float(v["linear_model"]["median_border_fraction"]) for k, v in diag.items()}
    assert frac["--models-dir"] == pytest.approx(0.5, abs=0.05)
    assert frac["--loo-models-dir"] == pytest.approx(LOO_INTERCEPT, abs=0.05)
    assert float(loo["equidistance.global"]["median_border_fraction"]) == pytest.approx(0.35, abs=1e-3)
    assert float(in_sample["equidistance.global"]["median_border_fraction"]) == pytest.approx(0.55, abs=1e-3)


def test_model_source_best_models(scripts, tmp_path):
    common = scripts["common"]
    write_models(common, tmp_path / "run_a", tmp_path / "subjects", 10, [])
    rows = [
        ("linear_model", tmp_path / "run_a", 5, 20),
        ("equivolume.local", tmp_path / "run_a", 5, 15),
        ("equidistance.global", tmp_path / "run_a", 5, 0),
    ]
    with open(tmp_path / "best_models.csv", "w") as f:
        f.write("model,surf_smooth,curv_smooth,models_dir\n")
        f.writelines(f"{m},{s},{c},{d}\n" for m, d, s, c in rows)
    source = common.model_source(best_models=tmp_path / "best_models.csv")
    assert source["kind"] == "best" and source["sphere_reg"] == "sphere.reg"
    assert source["subjects_dir"] == str(tmp_path / "subjects")
    assert common.source_models(source) == ["linear_model", "equivolume", "equidistance.global"]
    assert common.source_smoothing(source, "equivolume") == (5, 15)
    assert common.source_surf_smooth(source, ["linear_model", "equivolume"]) == 5
    params, curv_smooth, loo = common.load_source_model(source, "linear_model", "lh")
    assert params.shape == (10, 4) and curv_smooth == 20 and not loo
    with pytest.raises(ValueError, match="No best model"):
        common.check_source_models(source, ["equidistance"])
    with pytest.raises(ValueError, match="at most one"):
        common.model_source(models_dir=tmp_path / "run_a", best_models=tmp_path / "best_models.csv")
