"""Tests of the in vivo profile analysis in scripts/exvivo_layer_models:
per-vertex maps of border_aligned_profiles.py, group_profiles.py, and
compute_t1w_t2w.py (with FreeSurfer commands emulated)."""

import csv
import importlib
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from test_border_aligned_profiles import L, make_subject

SCRIPT_DIR = Path(__file__).parents[1] / "scripts" / "exvivo_layer_models"


@pytest.fixture(scope="module")
def scripts():
    sys.path.insert(0, str(SCRIPT_DIR))
    try:
        yield {n: importlib.import_module(n) for n in ("border_aligned_profiles", "group_profiles", "compute_t1w_t2w", "common")}
    finally:
        sys.path.remove(str(SCRIPT_DIR))


def profile_args(bap, sub, volume, out, extra=()):
    return bap.parse_args(
        [
            "--subjects-dir", str(sub.parent),
            "--subject", sub.name,
            "--volume", str(volume),
            "--out", str(out),
            "--hemis", "lh",
            "--methods", "equidistance", "noisy", "true",
            "--annot", "parc",
            "--from-files",
            "--skip-fsaverage",
            *extra,
        ]
    )  # fmt: skip


def test_vertex_maps(scripts, tmp_path):
    bap = scripts["border_aligned_profiles"]
    sub, volume, x = make_subject(tmp_path)
    args = profile_args(bap, sub, volume, tmp_path / "out")
    args.out.mkdir()
    image = nib.load(volume)
    vol = np.asarray(image.dataobj, dtype=np.float32)
    _, _, results = bap.process_hemisphere(sub, "lh", vol, image.affine, args, bap.border_source(args))
    maps, mask = results["vertex_maps"], results["mask"]

    expected = {"cortex_mean", "curv"} | {
        f"{m}.{method}"
        for m in (
            "border_intensity",
            "border_z",
            "border_z_shape",
            "border_dz",
            "infra_fraction",
            "infra_mean_z",
            "supra_mean_z",
        )
        for method in ("equidistance", "noisy", "true")
    }
    assert set(maps) == expected
    for data in maps.values():
        assert data.shape == mask.shape
        assert np.isnan(data[~mask]).all()

    assert np.allclose(maps["infra_fraction.equidistance"][mask], 0.5, atol=1e-3)
    # The band is at the true border, so the intensity there is high and
    # varies little; equidistance misses the band by |f_true - 0.5| * T
    true, equi = maps["border_z.true"][mask], maps["border_z.equidistance"][mask]
    assert true.mean() > equi.mean() + 0.5
    assert true.std() < 0.5 * equi.std()
    assert np.allclose(maps["border_intensity.true"][mask], 3, atol=0.3)


def test_border_source(scripts, tmp_path):
    bap = scripts["border_aligned_profiles"]
    args = bap.parse_args(["--subject", "s", "--volume", "v", "--out", "o"])
    assert bap.border_source(args) == dict(kind="packaged", registration="spherical")
    args = bap.parse_args(["--subject", "s", "--volume", "v", "--out", "o", "--from-files"])
    assert bap.border_source(args)["kind"] == "files"
    args = bap.parse_args(["--subject", "s", "--volume", "v", "--out", "o", "--methods", "foo"])
    with pytest.raises(ValueError, match="No packaged model"):
        bap.main(args)


@pytest.mark.parametrize("registration", ["spherical", "josa"])
def test_packaged_models(scripts, registration):
    common = scripts["common"]
    for model in common.PACKAGED_MODELS:
        params = common.load_packaged_model(model, "lh", registration)
        surf_smooth, curv_smooth = common.packaged_model_smoothing(model, registration)
        assert surf_smooth >= 0 and curv_smooth >= 0
        if model.endswith(".global"):
            assert params.ndim == 0 and 0 < params < 1
        elif model == "linear_model":
            assert params.shape == (163842, 4)
        else:
            assert params.shape == (163842,)


def fake_subject_maps(common, d: Path, rng, n_vertices, methods):
    """fsaverage maps of a subject: border_z of `true` independent of
    curvature, of the other methods correlated with it."""
    (d / "fsaverage").mkdir(parents=True)
    for hemi in ("lh", common.RH_ON_LH):
        curv = rng.standard_normal(n_vertices)
        maps = {"curv": curv, "cortex_mean": 1 + 0.1 * rng.standard_normal(n_vertices)}
        for m in methods:
            k = 0.0 if m == "true" else 1.0
            maps[f"border_z.{m}"] = k * curv + 0.1 * rng.standard_normal(n_vertices)
            for measure in ("border_intensity", "infra_mean_z", "supra_mean_z", "infra_fraction"):
                maps[f"{measure}.{m}"] = (0.6 if m == "true" else 0.5) + 0.01 * rng.standard_normal(n_vertices)
        for name, data in maps.items():
            common.save_overlay(data, d / "fsaverage" / f"{hemi}.{name}.fsaverage.mgh")


def test_group_profiles(scripts, tmp_path, monkeypatch):
    bap, gp, common = scripts["border_aligned_profiles"], scripts["group_profiles"], scripts["common"]
    sub, volume, _ = make_subject(tmp_path)
    profiles = tmp_path / "profiles"
    methods = ["equidistance", "noisy", "true"]
    n_vertices = 50
    rng = np.random.default_rng(1)
    for i in range(6):  # the same subject with different output names
        out = profiles / f"sub{i}"
        bap.main(profile_args(bap, sub, volume, out))
        fake_subject_maps(common, out, rng, n_vertices, methods)
    (profiles / "not_a_subject").mkdir()

    monkeypatch.setattr(gp, "fsaverage_cortex", lambda: np.arange(n_vertices) > 0)
    gp.main(gp.parse_args([str(profiles), "--reference", "equidistance", "--skip-plots"]))
    group = profiles / "group"

    with open(group / "summary.csv") as f:
        summary = {(r["method"], r["axis"], r["region"], r["metric"]): r for r in csv.DictReader(f)}
    r = summary[("true", "distance", "cortex", "abs_gyral_sulcal_shift")]
    ref = summary[("equidistance", "distance", "cortex", "abs_gyral_sulcal_shift")]
    assert int(r["n"]) == 6 and int(float(r["n_paired"])) == 6
    assert float(r["mean"]) < float(ref["mean"])
    assert float(r["diff_vs_reference"]) < 0
    assert np.isnan(float(ref["diff_vs_reference"]))
    assert ("true", "distance", "first", "within_sd") in summary
    assert 0 <= float(r["p_fdr"]) <= 1

    fs = group / "fsaverage"
    corr_true = common.load_overlay(fs / "lh.border_z.true.curv_corr.mgh")
    corr_equi = common.load_overlay(fs / "lh.border_z.equidistance.curv_corr.mgh")
    assert np.isnan(corr_true[0]) and np.isnan(corr_equi[0])  # outside the cortex mask
    assert np.nanmean(np.abs(corr_true)) < 0.5 < np.nanmean(corr_equi)
    diff = common.load_overlay(fs / "lh.border_intensity.true-minus-equidistance.diff.mgh")
    assert np.allclose(diff[1:], 0.1, atol=0.03)
    t = common.load_overlay(fs / "lh.border_intensity.true-minus-equidistance.t.mgh")
    assert (t[1:] > 5).all()
    assert (fs / "lh.cortex_mean.mean.mgh").exists()
    assert not (fs / "lh.border_z.equidistance-minus-equidistance.diff.mgh").exists()

    # New metrics: tested if they have a direction, not otherwise
    for metric in ("border_curv_slope_shape", "gyral_sulcal_rms_deriv", "abs_gyral_sulcal_shift_shape", "shift_at_bound"):
        r = summary[("true", "distance", "cortex", metric)]
        assert r["better"] and int(float(r["n_paired"])) == 6, metric
    for metric in ("gyral_sulcal_offset", "n_gyral", "n_vertices"):
        r = summary[("true", "distance", "cortex", metric)]
        assert r["better"] == "" and np.isnan(float(r["p_wilcoxon"])), metric
    assert 0 <= float(summary[("true", "distance", "cortex", "shift_at_bound")]["mean"]) <= 1

    # Plots of metrics and profiles (no pyvista needed)
    gp.main(gp.parse_args([str(profiles), "--out", str(tmp_path / "g2"), "--skip-fsaverage"]))
    for f in ("metrics_distance.png", "metrics_distance_shape.png", "metrics_normalised_shape.png", "mean_profiles.png"):
        assert (tmp_path / "g2" / f).exists()
    axes, mean_profiles = gp.read_mean_profiles(gp.find_subjects(profiles, None), methods)
    assert mean_profiles[("true", "distance", "gyral_shape")].shape == (6, len(axes["distance"]))


def test_subject_means(scripts):
    gp = scripts["group_profiles"]
    rows = [
        dict(subject="s", hemi=h, method="m", axis="distance", region="cortex", metric=metric, value=v)
        for h, v in (("lh", 0.0), ("rh", 1.0))
        for metric in ("shift_at_bound", "gyral_sulcal_rms")
    ]
    means = gp.subject_means(rows)
    # A subject is at the bound if any hemisphere is; other metrics are averaged
    assert means[("m", "distance", "cortex", "shift_at_bound")] == {"s": 1.0}
    assert means[("m", "distance", "cortex", "gyral_sulcal_rms")] == {"s": 0.5}


def test_fdr(scripts):
    gp = scripts["group_profiles"]
    q = gp.fdr_bh([0.01, 0.04, np.nan, 0.03])
    assert np.isnan(q[2])
    assert np.allclose(q[[0, 1, 3]], [0.03, 0.04, 0.04])


# ---------------------------------------------------------------------------
# T1w/T2w
# ---------------------------------------------------------------------------


def fake_run(cmd, env=None):
    """Emulate mri_vol2vol for images on the same grid."""
    assert cmd[0] == "mri_vol2vol"
    mov, out = Path(cmd[cmd.index("--mov") + 1]), Path(cmd[cmd.index("--o") + 1])
    image = nib.load(mov)
    nib.save(nib.Nifti1Image(np.asarray(image.dataobj, dtype=np.float32), image.affine), out)


def make_t1w_t2w_subject(root: Path):
    """HCP layout with T1w = R * receive * transmit and T2w = receive,
    where R is 1 in WM and 0.5 in a cortex shell."""
    hcp = root / "100307" / "T1w"
    sub = hcp / "100307"
    (sub / "mri").mkdir(parents=True)
    n, voxel = 64, 2.0
    affine = np.diag([voxel, voxel, voxel, 1.0])
    affine[:3, 3] = -n * voxel / 2
    g = (np.indices((n, n, n)) - n / 2 + 0.5) * voxel
    r = np.sqrt((g**2).sum(0))
    aseg = np.zeros((n, n, n), np.int32)
    aseg[r < 40] = 3  # cortex
    aseg[r < 34] = 2  # WM
    aseg[(r < 34) & (g[0] > 0)] = 41
    ratio_true = np.where(aseg == 3, 0.5, 1.0)
    receive = 1 + 0.5 * np.exp(-((g[1] - 30) ** 2) / (2 * 30**2))
    # Center-bright field with a left-right gradient
    transmit = (1 + 0.2 * g[0] / 64) * (1 + 0.3 * np.exp(-((g**2).sum(0)) / (2 * 40**2)))
    t1 = ratio_true * receive * transmit * 100
    t2 = receive * 100
    nib.save(nib.MGHImage(aseg, affine), sub / "mri" / "aseg.mgz")
    nib.save(nib.Nifti1Image(t1.astype(np.float32), affine), hcp / "T1w_acpc_dc_restore.nii.gz")
    nib.save(nib.Nifti1Image(t2.astype(np.float32), affine), hcp / "T2w_acpc_dc_restore.nii.gz")
    return sub, aseg, ratio_true, transmit


def test_compute_t1w_t2w(scripts, tmp_path, monkeypatch):
    ct = scripts["compute_t1w_t2w"]
    monkeypatch.setattr(ct, "run", fake_run)
    sub, aseg, ratio_true, transmit = make_t1w_t2w_subject(tmp_path)
    out = tmp_path / "out"
    ct.main(ct.parse_args([str(sub), str(out), "--wm-erode", "2"]))

    raw = nib.load(out / "T1wDividedByT2w.nii.gz").get_fdata()
    bc = nib.load(out / "T1wDividedByT2w_bc.nii.gz").get_fdata()
    brain = aseg > 0
    # The receive field cancels in the ratio
    assert np.allclose(raw[brain], (ratio_true * transmit)[brain], rtol=1e-4)
    # The residual (transmit) bias is reduced in WM and cortex
    for label in ((2, 41), (3,)):
        m = np.isin(aseg, label)
        assert np.std(bc[m]) / np.mean(bc[m]) < 0.35 * np.std(raw[m]) / np.mean(raw[m])
    # The contrast between cortex and WM is kept
    assert np.median(bc[aseg == 3]) / np.median(bc[aseg == 2]) == pytest.approx(0.5, rel=0.05)
    with open(out / "t1w_t2w_config.json") as f:
        config = json.load(f)
    assert config["inputs"]["source"] == "HCP"
    assert config["volume"] == str(out / "T1wDividedByT2w_bc.nii.gz")


def test_t1w_t2w_inputs(scripts, tmp_path):
    ct = scripts["compute_t1w_t2w"]
    sub = tmp_path / "sub"
    (sub / "mri" / "orig").mkdir(parents=True)
    (sub / "mri" / "transforms").mkdir()
    args = ct.parse_args([str(sub), str(tmp_path / "out")])
    with pytest.raises(FileNotFoundError, match="No T2w"):
        ct.find_inputs(sub, args)
    (sub / "mri" / "orig" / "T2raw.mgz").touch()
    (sub / "mri" / "transforms" / "T2raw.auto.lta").touch()
    inputs = ct.find_inputs(sub, args)
    assert inputs["align"] == "reg" and inputs["reg"].name == "T2raw.auto.lta"
    args = ct.parse_args([str(sub), str(tmp_path / "out"), "--t2", "t2.nii.gz"])
    inputs = ct.find_inputs(sub, args)
    assert inputs["align"] == "bbregister" and inputs["t1"] == sub / "mri" / "rawavg.mgz"


def test_plot_group_maps(scripts, tmp_path, monkeypatch):
    gp = scripts["group_profiles"]
    plotting = importlib.import_module("plotting")
    calls = {}
    monkeypatch.setattr(plotting, "plot_overlay", lambda data, name, filename, clim, **kw: calls.update({Path(filename).name: (clim, kw.get("cmap"))}))
    rng = np.random.default_rng(0)
    methods, ref = ["a", "b"], "a"
    maps = {"cortex_mean.mean": rng.random(20), "curv.mean": rng.standard_normal(20)}
    for m in methods:
        for measure in gp.METHOD_MAPS:
            maps[f"{measure}.{m}.mean"] = rng.random(20)
        maps[f"border_z.{m}.curv_corr"] = rng.uniform(-1, 1, 20)
    maps["border_z.b-minus-a.diff"] = rng.standard_normal(20)
    maps["border_z.b-minus-a.t"] = rng.standard_normal(20)
    gp.plot_group_maps(maps, methods, ref, tmp_path)
    assert set(calls) == {f"{k}.png" for k in maps}
    # Same color limits for the methods of a measure, symmetric for differences
    assert calls["border_z.a.mean.png"][0] == calls["border_z.b.mean.png"][0]
    lo, hi = calls["border_z.b-minus-a.t.png"][0]
    assert lo == -hi and calls["border_z.b-minus-a.t.png"][1] == "RdBu"
