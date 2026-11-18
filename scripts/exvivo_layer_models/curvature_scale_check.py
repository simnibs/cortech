"""Compare mesh scale, smoothing scale, and the curvature predictors of the
border models across datasets (e.g., ex vivo vs in vivo).

All smoothing in the border models is set in iterations (Taubin smoothing of
the surfaces, Laplacian smoothing of the curvature; see CURVATURE_SMOOTHING in
cortech/bin/fit_layers.py). If the meshes of two datasets have different
edge lengths, the same number of iterations smooths over a different
distance, so the curvatures the models see (and hence the borders) differ in
scale. This script quantifies that, per hemisphere, with the models applied
exactly as at prediction time.

Datasets
--------
`--dataset LABEL SUBJECTS_DIR` (repeatable) adds a dataset. The options
`--subjects-file FILE` (one `subject` or `subject hemi` per line) and
`--hcp` (HCP layout, FreeSurfer runs in <dir>/<subject>/T1w/<subject>, as in
run_invivo_profiles.py) apply to the preceding `--dataset`. Without a
subjects file, every folder with surf/?h.white and surf/?h.pial is used (the
HCP layout is detected if there are no plain FreeSurfer subjects).
`--max-subjects N` takes a reproducible random subset (seed 0) of each
dataset. Hemispheres need surf/?h.<sphere reg> of the models.

The models (and their smoothing) are the packaged ones (default,
`--registration`), those of `--models-dir` (fit_layer_models.py), or those
of `--best-models` (best_models.csv of sweep_smoothing.py), as in
border_aligned_profiles.py.

Per hemisphere
--------------
The surfaces are Taubin smoothed as the models use them. Unless stated
otherwise, statistics are over the cortex label (all vertices if there is
none) and weighted by vertex area (mean of the white and pial Voronoi areas).

- Mesh scale: number of vertices, total area of white and pial, median and
  mean edge length of white and pial, median thickness.
- Smoothing scale: unit impulses are placed at `--n-impulses` random
  vertices (at least `--impulse-spacing` mm apart) of the white surface and
  smoothed with Surface.smooth_laplacian with the arguments that
  Surface.curvature uses, for `--calib-iters` iterations (each impulse is a
  separate column, so the kernels do not interact). For each kernel K, the
  area-weighted RMS distance from its source is
  rms = sqrt(sum_i K_i A_i |x_i - x_src|^2 / sum_i K_i A_i), and
  sigma = rms / sqrt(2) is the per-axis standard deviation of an equivalent
  isotropic 2D Gaussian (whose RMS radial distance is sqrt(2) sigma), so
  FWHM = 2.355 sigma. The median over impulses is reported, and
  sigma ~ c sqrt(n_iter) is fitted (least squares) to give c (mm).
- Curvature predictors, for every `--smooth-levels` value and every model's
  curvature smoothing s: the average curvature of white and pial
  (Hemisphere.compute_average_curvature with smooth_iter=s), as is (`avg`),
  after the clipping and centring of Hemisphere._predict_linear_model
  (`pred`: percentiles (0.01, 99.9) and the unweighted mean over all native
  vertices), and with the clipping used when fitting
  (`train`: percentiles (0.1, 99.9) of fit_layer_models.PREDICTOR_CLIP_RANGE,
  same centring). H of `pred` and `train` is (k1 + k2) / 2 of the clipped and
  centred values. Percentiles (1, 5, 25, 50, 75, 95, 99), IQR, SD, and the
  subtracted means (`offset`) are reported. `train_fsaverage.<k>.offset` is
  the offset as in fit_layer_models.load_linear_model_data: the mean over
  fsaverage vertices of the clipped curvature resampled to fsaverage.
- Predicted border: each model is applied with common.predict_border and the
  border is projected on the WM-pial line (common.border_fraction).
  Percentiles of the fraction, its area-weighted least squares slope against
  H (avg, with the model's smoothing), and the mean fraction in 20
  area-weighted quantile bins of H. With surf/?h.inf (ex vivo), the same is
  computed for the true border (`frac.true.s<s>`).

Outputs (in OUT)
----------------
- hemisphere_stats.csv: dataset, subject, hemi, quantity, value.
- dataset_summary.csv: median, 25th and 75th percentile, and IQR over
  hemispheres of each quantity per dataset.
- fraction_vs_H.csv: the binned fraction-vs-H curves of every hemisphere.
- smoothing_equivalence.csv: for each model, the iterations on each
  dataset's meshes whose sigma matches that of the model's curvature
  smoothing on the meshes of `--reference-dataset` (default: the first
  dataset), from the median c of each dataset.
- smooth_mm.csv (with `--smooth-mm FWHM`): iterations that give this FWHM
  on each dataset (from c of each hemisphere). This is a report only; the
  models still use iterations.
- plots/: curvature_densities.png (area-weighted densities of k1, k2, H at
  prediction time, per smoothing level), edge_length_hist.png,
  sigma_vs_niter.png, fraction_vs_H.png.
- config.json: parameters, datasets, hemispheres, cortech commit.

The final printout compares each dataset with the reference dataset per
model and flags datasets whose k1 or k2 IQR (at the model's smoothing, at
prediction time) differs by more than `--flag-threshold` (20%).
"""

import argparse
import csv
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import numpy.typing as npt

from common import (
    border_fraction,
    check_source_models,
    load_source_model,
    load_subject_hemisphere,
    model_source,
    predict_border,
    prepare_dir,
    source_models,
    source_smoothing,
    source_sphere_reg,
    source_surf_smooth,
    write_config,
)
from run_invivo_profiles import find_subjects, freesurfer_dir

PERCENTILES = (1, 5, 25, 50, 75, 95, 99)
# Clip ranges (percentiles) of the curvature predictors at prediction time
# (Hemisphere._predict_linear_model) and when fitting
# (fit_layer_models.PREDICTOR_CLIP_RANGE)
CLIP_RANGES = {"pred": (0.01, 99.9), "train": (0.1, 99.9)}
FWHM_PER_SIGMA = 2 * np.sqrt(2 * np.log(2))  # 2.355
N_BINS = 20
CURV_HIST_EDGES = np.linspace(-2.0, 2.0, 801)  # 1/mm
EDGE_HIST_EDGES = np.linspace(0.0, 2.5, 126)  # mm
# Categorical colors in a fixed order (as in group_profiles.py), assigned to
# datasets in the order they are given; the true border is drawn in ink
DATASET_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, MUTED, GRID = "#2c2c2a", "#73726c", "#e0dfda"


# ---------------------------------------------------------------------------
# Weighted statistics
# ---------------------------------------------------------------------------


def weighted_percentiles(x: npt.NDArray, w: npt.NDArray, q) -> npt.NDArray:
    """Percentiles `q` (0-100) of `x` weighted by `w` (NaNs ignored)."""
    valid = np.isfinite(x) & (w > 0)
    x, w = x[valid], w[valid]
    if not len(x):
        return np.full(len(np.atleast_1d(q)), np.nan)
    order = np.argsort(x)
    x, w = x[order], w[order]
    cw = np.cumsum(w) - 0.5 * w
    return np.interp(np.asarray(q, float) / 100 * w.sum(), cw, x)


def weighted_stats(x: npt.NDArray, w: npt.NDArray) -> dict[str, float]:
    valid = np.isfinite(x) & (w > 0)
    x, w = x[valid], w[valid]
    p = weighted_percentiles(x, w, PERCENTILES)
    out = {f"p{q}": v for q, v in zip(PERCENTILES, p)}
    mean = float((w * x).sum() / w.sum()) if len(x) else np.nan
    out.update(
        mean=mean,
        sd=float(np.sqrt((w * (x - mean) ** 2).sum() / w.sum())) if len(x) else np.nan,
        iqr=out["p75"] - out["p25"],
    )
    return out


def weighted_slope(x: npt.NDArray, y: npt.NDArray, w: npt.NDArray) -> float:
    """Weighted least squares slope of y against x."""
    valid = np.isfinite(x) & np.isfinite(y) & (w > 0)
    x, y, w = x[valid], y[valid], w[valid]
    if len(x) < 3:
        return np.nan
    xc = x - (w * x).sum() / w.sum()
    den = (w * xc**2).sum()
    return float((w * xc * y).sum() / den) if den > 0 else np.nan


def binned_curve(x: npt.NDArray, y: npt.NDArray, w: npt.NDArray, n_bins: int = N_BINS):
    """Weighted mean of x and y in `n_bins` area-weighted quantile bins of x."""
    edges = weighted_percentiles(x, w, np.linspace(0, 100, n_bins + 1))
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, n_bins - 1)
    valid = np.isfinite(x) & np.isfinite(y) & (w > 0)
    xm, ym = np.full(n_bins, np.nan), np.full(n_bins, np.nan)
    for b in range(n_bins):
        s = valid & (idx == b)
        if s.any():
            xm[b] = (w[s] * x[s]).sum() / w[s].sum()
            ym[b] = (w[s] * y[s]).sum() / w[s].sum()
    return xm, ym


def weighted_hist(x: npt.NDArray, w: npt.NDArray, edges: npt.NDArray) -> npt.NDArray:
    """Area-weighted density on `edges` (values outside are put in the end bins)."""
    valid = np.isfinite(x) & (w > 0)
    h, _ = np.histogram(np.clip(x[valid], edges[0], edges[-1]), edges, weights=w[valid])
    return h / (h.sum() * np.diff(edges)) if h.sum() > 0 else h


# ---------------------------------------------------------------------------
# Smoothing scale
# ---------------------------------------------------------------------------


def spread_sources(vertices: npt.NDArray, candidates: npt.NDArray, n: int, spacing: float, rng) -> npt.NDArray:
    """Up to `n` random vertices of `candidates` at least `spacing` apart."""
    chosen = []
    for i in rng.permutation(candidates):
        if not chosen or np.min(np.linalg.norm(vertices[chosen] - vertices[i], axis=1)) >= spacing:
            chosen.append(i)
            if len(chosen) == n:
                break
    return np.array(chosen, dtype=int)


def impulse_kernel_rms(surf, sources: npt.NDArray, n_iters, area: npt.NDArray, batch: int = 25) -> npt.NDArray:
    """Area-weighted RMS distance (mm) of the Laplacian smoothing kernel from
    each source vertex after each number of iterations in `n_iters`.

    The impulses are smoothed with `surf.smooth_laplacian` with its default
    arguments, as used by `Surface.curvature`. Returns (len(n_iters),
    len(sources)).
    """
    n_iters = np.asarray(n_iters)
    if np.any(np.diff(n_iters) <= 0) or n_iters[0] < 1:
        raise ValueError("n_iters must be positive and increasing")
    v = surf.vertices
    vv = (v**2).sum(1)
    rms = np.zeros((len(n_iters), len(sources)))
    for b in range(0, len(sources), batch):
        src = sources[b : b + batch]
        x = np.zeros((surf.n_vertices, len(src)))
        x[src, np.arange(len(src))] = 1.0
        d2 = np.maximum(vv[:, None] + vv[src][None] - 2 * v @ v[src].T, 0)
        done = 0
        for j, n in enumerate(n_iters):
            x = surf.smooth_laplacian(array=x, n_iter=int(n - done))
            done = n
            w = x * area[:, None]
            rms[j, b : b + len(src)] = np.sqrt((w * d2).sum(0) / w.sum(0))
    return rms


def fit_sqrt(n_iters, sigma) -> float:
    """c in sigma = c sqrt(n) (least squares)."""
    n, s = np.asarray(n_iters, float), np.asarray(sigma, float)
    valid = np.isfinite(s)
    return float((s[valid] * np.sqrt(n[valid])).sum() / n[valid].sum())


# ---------------------------------------------------------------------------
# Curvature predictors
# ---------------------------------------------------------------------------


def clip_and_centre(k: npt.NDArray, clip_range) -> tuple[npt.NDArray, float]:
    """As Hemisphere._predict_linear_model: clip at percentiles over all
    vertices and subtract the (unweighted) mean. Returns the result and the
    mean."""
    lo, hi = np.percentile(k, clip_range)
    k = np.clip(k, lo, hi)
    mean = float(k.mean())
    return k - mean, mean


def curvature_quantities(curv, mask, area, to_fsaverage=None):
    """Statistics of the curvature predictors (see the module docstring).
    Returns {quantity: value} and the prediction-time k1, k2, H."""
    out = {}
    w = np.where(mask, area, 0.0)
    for k in ("k1", "k2", "H"):
        for stat, v in weighted_stats(getattr(curv, k), w).items():
            out[f"avg.{k}.{stat}"] = v
    pred = None
    for name, clip_range in CLIP_RANGES.items():
        k1, m1 = clip_and_centre(curv.k1, clip_range)
        k2, m2 = clip_and_centre(curv.k2, clip_range)
        values = dict(k1=k1, k2=k2, H=0.5 * (k1 + k2))
        for k, x in values.items():
            for stat, v in weighted_stats(x, w).items():
                out[f"{name}.{k}.{stat}"] = v
        out[f"{name}.k1.offset"], out[f"{name}.k2.offset"] = m1, m2
        if name == "pred":
            pred = values
    if to_fsaverage is not None:
        for k in ("k1", "k2"):
            x = np.asarray(to_fsaverage(getattr(curv, k))).squeeze()
            lo, hi = np.percentile(x, CLIP_RANGES["train"])
            out[f"train_fsaverage.{k}.offset"] = float(np.clip(x, lo, hi).mean())
    return out, pred


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


def read_subjects_file(filename: Path) -> list[tuple[str, str | None]]:
    out = []
    with open(filename) as f:
        for line in f:
            parts = line.split("#")[0].split()
            if parts:
                out.append((parts[0], parts[1] if len(parts) > 1 else None))
    return out


def dataset_hemispheres(dataset: dict, sphere_reg: str, max_subjects: int | None) -> list[dict]:
    """Hemispheres of a dataset: dicts with subject, hemi, fs_dir."""
    root = Path(dataset["dir"]).resolve()
    hcp = dataset["hcp"]
    if dataset["subjects_file"] is not None:
        entries = read_subjects_file(Path(dataset["subjects_file"]))
        if not hcp and entries:  # detect the HCP layout from the first subject
            s = entries[0][0]
            hcp = not (root / s / "surf").exists() and (freesurfer_dir(root, s, True) / "surf").exists()
    else:
        subjects = find_subjects(root, hcp=hcp)
        if not subjects and not hcp:
            hcp = True
            subjects = find_subjects(root, hcp=True)
        entries = [(s, None) for s in subjects]
    dataset["hcp"] = hcp

    subjects = sorted({s for s, _ in entries})
    if max_subjects is not None and len(subjects) > max_subjects:
        rng = np.random.default_rng(0)
        subjects = sorted(rng.choice(subjects, max_subjects, replace=False).tolist())
    hemis = []
    for s, h in entries:
        if s not in subjects:
            continue
        fs_dir = freesurfer_dir(root, s, hcp)
        for hemi in (h,) if h is not None else ("lh", "rh"):
            files = [fs_dir / "surf" / f"{hemi}.{n}" for n in ("white", "pial", sphere_reg)]
            if all(f.exists() for f in files):
                hemis.append(dict(subject=s, hemi=hemi, fs_dir=str(fs_dir)))
            elif h is not None or files[0].exists():
                print(f"  {dataset['label']}: skipping {s} {hemi} (missing {[f.name for f in files if not f.exists()]})")
    return hemis


# ---------------------------------------------------------------------------
# Per hemisphere
# ---------------------------------------------------------------------------


def cortex_mask(fs_dir: Path, hemi: str, n: int) -> npt.NDArray:
    label = fs_dir / "label" / f"{hemi}.cortex.label"
    if not label.exists():
        return np.ones(n, bool)
    mask = np.zeros(n, bool)
    mask[nib.freesurfer.read_label(label)] = True
    return mask


def process_hemisphere(job: dict) -> dict:
    """All quantities of one hemisphere (see the module docstring)."""
    args, source, models = job["args"], job["source"], job["models"]
    fs_dir, hemi, subject = Path(job["fs_dir"]), job["hemi"], job["subject"]
    has_inf = (fs_dir / "surf" / f"{hemi}.inf").exists()
    surf, fsavg = load_subject_hemisphere(
        fs_dir,
        hemi,
        source_sphere_reg(source),
        source_surf_smooth(source, models),
        fsaverage_reg="sphere.reg",
        inf="inf" if has_inf else None,
    )
    q = {}  # quantity: value
    mask = cortex_mask(fs_dir, hemi, surf.white.n_vertices)
    area_white, area_pial = surf.white.voronoi_area(), surf.pial.voronoi_area()
    area = np.where(mask, 0.5 * (area_white + area_pial), 0.0)

    # Mesh scale
    hists = {}
    q["n_vertices"] = surf.white.n_vertices
    for name, s, a in (("white", surf.white, area_white), ("pial", surf.pial, area_pial)):
        lengths = s.edges_norm(s.edges(unique=True))
        q[f"area.{name}"] = float(a.sum())
        q[f"edge_length_median.{name}"] = float(np.median(lengths))
        q[f"edge_length_mean.{name}"] = float(lengths.mean())
        h, _ = np.histogram(np.clip(lengths, EDGE_HIST_EDGES[0], EDGE_HIST_EDGES[-1]), EDGE_HIST_EDGES)
        hists[f"edge_length.{name}"] = h / (h.sum() * np.diff(EDGE_HIST_EDGES))
    thickness = surf.compute_thickness()
    q["thickness_median"] = float(np.median(thickness[mask]))

    # Smoothing scale (white surface, as smoothed for the models)
    rng = np.random.default_rng(args.seed)
    sources = spread_sources(surf.white.vertices, np.flatnonzero(mask), args.n_impulses, args.impulse_spacing, rng)
    rms = impulse_kernel_rms(surf.white, sources, args.calib_iters, area_white)
    sigma = np.median(rms, 1) / np.sqrt(2)
    for n, r, s in zip(args.calib_iters, np.median(rms, 1), sigma):
        q[f"kernel_rms.n{n}"] = float(r)
        q[f"sigma.n{n}"] = float(s)
        q[f"fwhm.n{n}"] = float(FWHM_PER_SIGMA * s)
    q["sigma_c"] = fit_sqrt(args.calib_iters, sigma)
    q["n_impulses"] = len(sources)

    # Curvature predictors
    levels = sorted(set(args.smooth_levels) | {source_smoothing(source, m)[1] for m in models})
    H, pred = {}, {}
    for s in levels:
        curv = surf.compute_average_curvature(curv_kwargs={"smooth_iter": s})
        quantities, pred[s] = curvature_quantities(curv, mask, area, surf.registration.resample)
        for key, v in quantities.items():  # e.g., pred.k1.iqr -> pred.k1.s20.iqr
            kind, k, stat = key.split(".", 2)
            q[f"{kind}.{k}.s{s}.{stat}"] = v
        H[s] = curv.H
        if s in args.smooth_levels:
            for k, x in pred[s].items():
                hists[f"pred.{k}.s{s}"] = weighted_hist(x, area, CURV_HIST_EDGES)

    # Predicted (and true) borders
    curves = []
    white, pial = surf.white.vertices, surf.pial.vertices

    def border_quantities(name, frac, s):
        for stat, v in weighted_stats(frac, area).items():
            if stat != "mean":
                q[f"frac.{name}.{stat}"] = v
        q[f"frac.{name}.slope_vs_H"] = weighted_slope(H[s], frac, area)
        hm, fm = binned_curve(H[s], frac, area)
        curves.extend(dict(border=name, curv_smooth=s, bin=b, H=h, fraction=f) for b, (h, f) in enumerate(zip(hm, fm)))

    for m in models:
        params, s, _ = load_source_model(source, m, hemi, subject)
        vertices = predict_border(surf, fsavg, params, m, s)
        border_quantities(m, border_fraction(white, vertices, pial)[0], s)
    if has_inf:
        frac_true = border_fraction(white, surf.inf.vertices, pial)[0]
        for s in sorted({source_smoothing(source, m)[1] for m in models}):
            border_quantities(f"true.s{s}", frac_true, s)
    return dict(quantities=q, hists=hists, curves=curves)


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


def summarize(rows: list[dict]) -> list[dict]:
    values = defaultdict(list)
    for r in rows:
        values[(r["dataset"], r["quantity"])].append(r["value"])
    out = []
    for (dataset, quantity), v in values.items():
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        p25, p50, p75 = np.percentile(v, (25, 50, 75)) if len(v) else (np.nan,) * 3
        out.append(dict(dataset=dataset, quantity=quantity, n=len(v), median=p50, p25=p25, p75=p75, iqr=p75 - p25))
    return out


def smoothing_equivalence(medians, datasets, reference, models, source) -> list[dict]:
    """Iterations on each dataset whose sigma matches that of the model's
    curvature smoothing on the reference dataset."""
    rows = []
    c_ref = medians[(reference, "sigma_c")]
    for m in models:
        s = source_smoothing(source, m)[1]
        sigma_ref = c_ref * np.sqrt(s)
        for d in datasets:
            c = medians[(d, "sigma_c")]
            n = (sigma_ref / c) ** 2 if c > 0 else np.nan
            rows.append(
                dict(
                    model=m,
                    curv_smooth=s,
                    reference=reference,
                    sigma_reference_mm=sigma_ref,
                    fwhm_reference_mm=FWHM_PER_SIGMA * sigma_ref,
                    dataset=d,
                    c_mm=c,
                    sigma_dataset_mm=c * np.sqrt(s),
                    n_iter_equivalent=n,
                    n_iter_rounded=int(round(n)) if np.isfinite(n) else -1,
                )
            )
    return rows


def smooth_mm_rows(rows: list[dict], fwhm: float) -> list[dict]:
    """Iterations per hemisphere that give a FWHM of `fwhm` mm."""
    sigma = fwhm / FWHM_PER_SIGMA
    per_dataset = defaultdict(list)
    for r in rows:
        if r["quantity"] == "sigma_c" and r["value"] > 0:
            per_dataset[r["dataset"]].append((sigma / r["value"]) ** 2)
    out = []
    for d, n in per_dataset.items():
        p25, p50, p75 = np.percentile(n, (25, 50, 75))
        out.append(dict(dataset=d, fwhm_mm=fwhm, n_hemispheres=len(n), n_iter_median=p50, n_iter_p25=p25, n_iter_p75=p75))
    return out


def print_report(medians, datasets, reference, models, source, threshold) -> list[str]:
    """Per model: each dataset vs the reference. Returns the flagged
    (model, dataset) descriptions."""
    flagged = []
    print(f"\nReference dataset: {reference}. Medians over hemispheres.")
    for m in models:
        s = source_smoothing(source, m)[1]
        print(f"\n{m} (curvature smoothing {s} iterations)")
        header = f"  {'dataset':<14}{'edge (mm)':>10}{'sigma (mm)':>12}{'IQR k1':>9}{'ratio':>7}{'IQR k2':>9}{'ratio':>7}{'slope':>9}{'d slope':>9}"
        print(header)
        get = lambda d, k: medians.get((d, k), np.nan)  # noqa: E731
        slope_ref = get(reference, f"frac.{m}.slope_vs_H")
        for d in datasets:
            ratios = [get(d, f"pred.{k}.s{s}.iqr") / get(reference, f"pred.{k}.s{s}.iqr") for k in ("k1", "k2")]
            slope = get(d, f"frac.{m}.slope_vs_H")
            flag = d != reference and any(abs(r - 1) > threshold for r in ratios if np.isfinite(r))
            if flag:
                flagged.append(f"{m}: {d} (IQR ratio k1 {ratios[0]:.2f}, k2 {ratios[1]:.2f})")
            print(
                f"  {d:<14}{get(d, 'edge_length_median.white'):>10.3f}{get(d, 'sigma_c') * np.sqrt(s):>12.3f}"
                f"{get(d, f'pred.k1.s{s}.iqr'):>9.4f}{ratios[0]:>7.2f}{get(d, f'pred.k2.s{s}.iqr'):>9.4f}{ratios[1]:>7.2f}"
                f"{slope:>9.4f}{slope - slope_ref:>+9.4f}" + ("  <-- IQR differs" if flag else "")
            )
        true_slope = get(reference, f"frac.true.s{s}.slope_vs_H")
        if np.isfinite(true_slope):
            print(f"  true border on {reference}: slope {true_slope:.4f}")
    print(f"\nk1/k2 IQR differs from {reference} by more than {threshold:.0%}: " + ("; ".join(flagged) if flagged else "none"))
    return flagged


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def _style(ax):
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _mean_hist(hists, datasets, key):
    out = {}
    for d in datasets:
        h = [x[key] for x in hists[d] if key in x]
        if h:
            out[d] = np.mean(h, 0)
    return out


def plot_all(plot_dir: Path, hists, curves, rows, datasets, args, models, source, colors):
    centers = 0.5 * (CURV_HIST_EDGES[1:] + CURV_HIST_EDGES[:-1])
    levels = sorted(args.smooth_levels)
    fig, axes = plt.subplots(len(levels), 3, figsize=(13, 2.8 * len(levels)), squeeze=False)
    for i, s in enumerate(levels):
        for j, k in enumerate(("k1", "k2", "H")):
            ax = axes[i, j]
            densities = _mean_hist(hists, datasets, f"pred.{k}.s{s}")
            for d, h in densities.items():
                ax.plot(centers, h, color=colors[d], linewidth=2, label=d)
            if densities:  # central 99% of the pooled densities
                cdf = np.cumsum(np.mean(list(densities.values()), 0) * np.diff(CURV_HIST_EDGES))
                lo, hi = np.interp([0.005, 0.995], cdf / cdf[-1], centers)
                pad = 0.1 * (hi - lo) + 1e-6
                ax.set_xlim(lo - pad, hi + pad)
            ax.set_title(f"{k}, {s} iterations", fontsize=10)
            _style(ax)
        axes[i, 0].set_ylabel("density")
    for ax in axes[-1]:
        ax.set_xlabel("clipped, centred curvature (1/mm)")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Curvature predictors (area-weighted, mean over hemispheres)")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()))
    fig.savefig(plot_dir / "curvature_densities.png", dpi=150)
    plt.close(fig)

    centers = 0.5 * (EDGE_HIST_EDGES[1:] + EDGE_HIST_EDGES[:-1])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, name in zip(axes, ("white", "pial")):
        for d, h in _mean_hist(hists, datasets, f"edge_length.{name}").items():
            ax.plot(centers, h, color=colors[d], linewidth=2, label=d)
        ax.set_title(f"{name} (after Taubin smoothing)", fontsize=10)
        ax.set_xlabel("edge length (mm)")
        _style(ax)
    axes[0].set_ylabel("density")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(plot_dir / "edge_length_hist.png", dpi=150)
    plt.close(fig)

    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per[r["dataset"]][r["quantity"]].append(r["value"])
    n = np.asarray(args.calib_iters)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    nn = np.linspace(0, n.max(), 100)
    for d in datasets:
        sig = np.array([per[d][f"sigma.n{k}"] for k in n])  # (n_iters, n_hemis)
        if not sig.size:
            continue
        lo, med, hi = np.percentile(sig, (25, 50, 75), axis=1)
        ax.fill_between(n, lo, hi, color=colors[d], alpha=0.2, linewidth=0)
        ax.plot(n, med, "o", color=colors[d], markersize=6, label=d)
        ax.plot(nn, np.median(per[d]["sigma_c"]) * np.sqrt(nn), color=colors[d], linewidth=1.5, linestyle="--")
    ax.set_xlabel("Laplacian smoothing iterations")
    ax.set_ylabel("kernel sigma (mm)")
    ax.set_title("Smoothing scale (median and IQR over hemispheres; dashed: c sqrt(n))", fontsize=10)
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(plot_dir / "sigma_vs_niter.png", dpi=150)
    plt.close(fig)

    n_cols = min(3, len(models))
    n_rows = int(np.ceil(len(models) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.8 * n_rows), squeeze=False)
    for ax in axes.ravel()[len(models) :]:
        ax.set_visible(False)
    for ax, m in zip(axes.ravel(), models):
        s = source_smoothing(source, m)[1]
        for border, color_of, style in ((m, lambda d: colors[d], "-"), (f"true.s{s}", lambda d: INK, "--")):
            for d in datasets:
                c = [x for x in curves if x["dataset"] == d and x["border"] == border]
                if not c:
                    continue
                hemis = sorted({(x["subject"], x["hemi"]) for x in c})
                h = np.full((len(hemis), N_BINS), np.nan)
                f = np.full((len(hemis), N_BINS), np.nan)
                for x in c:
                    i = hemis.index((x["subject"], x["hemi"]))
                    h[i, x["bin"]], f[i, x["bin"]] = x["H"], x["fraction"]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    label = d if border == m else f"true border ({d})"
                    ax.plot(np.nanmean(h, 0), np.nanmean(f, 0), style, color=color_of(d), linewidth=2, label=label)
        ax.set_title(f"{m} (curvature smoothing {s})", fontsize=10)
        ax.set_xlabel("H (1/mm, positive in sulci)")
        ax.set_ylabel("infra fraction")
        ax.legend(frameon=False, fontsize=8)
        _style(ax)
    fig.suptitle("Border fraction vs mean curvature (20 area-weighted H bins, mean over hemispheres)")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()))
    fig.savefig(plot_dir / "fraction_vs_H.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def write_rows(filename: Path, rows: list[dict]) -> None:
    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(args):
    if not args.datasets:
        raise ValueError("Give at least one --dataset LABEL SUBJECTS_DIR")
    labels = [d["label"] for d in args.datasets]
    if len(set(labels)) != len(labels):
        raise ValueError(f"Dataset labels must be unique: {labels}")
    reference = args.reference_dataset or labels[0]
    if reference not in labels:
        raise ValueError(f"--reference-dataset {reference} is not one of {labels}")
    args.calib_iters = sorted(set(args.calib_iters))
    source = model_source(args.models_dir, args.best_models, registration=args.registration)
    models = args.models or source_models(source)
    check_source_models(source, models)
    models = [m for m in models if m != "inf"]

    jobs = []
    for d in args.datasets:
        hemis = dataset_hemispheres(d, source_sphere_reg(source), args.max_subjects)
        print(f"{d['label']}: {len(hemis)} hemispheres of {len({h['subject'] for h in hemis})} subjects")
        d["hemispheres"] = hemis
        jobs += [dict(h, dataset=d["label"], args=args, source=source, models=models) for h in hemis]
    if not jobs:
        raise FileNotFoundError("No hemispheres found")

    out = prepare_dir(args.out, args.overwrite)
    (out / "plots").mkdir()
    write_config(
        out / "config.json",
        dict(
            {k: v for k, v in vars(args).items() if k != "datasets"},
            datasets=args.datasets,
            reference_dataset=reference,
            models=models,
            model_smoothing={m: source_smoothing(source, m) for m in models},
            source=source,
        ),
    )

    rows, curves, hists, failed = [], [], defaultdict(list), []

    def collect(job, result):
        key = dict(dataset=job["dataset"], subject=job["subject"], hemi=job["hemi"])
        rows.extend(dict(key, quantity=k, value=v) for k, v in result["quantities"].items())
        curves.extend(dict(key, **c) for c in result["curves"])
        hists[job["dataset"]].append(result["hists"])

    def label(job):
        return f"{job['dataset']} {job['subject']} {job['hemi']}"

    if args.n_jobs > 1:
        with ProcessPoolExecutor(args.n_jobs) as pool:
            futures = {pool.submit(process_hemisphere, j): j for j in jobs}
            for i, fut in enumerate(as_completed(futures), 1):
                job = futures[fut]
                try:
                    collect(job, fut.result())
                    print(f"[{i}/{len(jobs)}] {label(job)} done")
                except Exception as e:  # keep going, report at the end
                    failed.append(f"{label(job)}: {e}")
                    print(f"[{i}/{len(jobs)}] {label(job)} failed: {e}")
    else:
        for i, job in enumerate(jobs, 1):
            try:
                collect(job, process_hemisphere(job))
                print(f"[{i}/{len(jobs)}] {label(job)} done")
            except Exception as e:
                if args.fail_fast:
                    raise
                failed.append(f"{label(job)}: {e}")
                print(f"[{i}/{len(jobs)}] {label(job)} failed: {e}")
    if not rows:
        raise RuntimeError("All hemispheres failed:\n" + "\n".join(failed))
    datasets = [d for d in labels if d in hists]
    if reference not in datasets:
        raise RuntimeError(f"All hemispheres of the reference dataset {reference} failed")

    order = {(j["dataset"], j["subject"], j["hemi"]): i for i, j in enumerate(jobs)}
    rows.sort(key=lambda r: order[(r["dataset"], r["subject"], r["hemi"])])
    write_rows(out / "hemisphere_stats.csv", rows)
    summary = summarize(rows)
    write_rows(out / "dataset_summary.csv", summary)
    write_rows(out / "fraction_vs_H.csv", curves)
    medians = {(r["dataset"], r["quantity"]): r["median"] for r in summary}
    write_rows(out / "smoothing_equivalence.csv", smoothing_equivalence(medians, datasets, reference, models, source))
    np.savez_compressed(
        out / "densities.npz",
        curvature_edges=CURV_HIST_EDGES,
        edge_length_edges=EDGE_HIST_EDGES,
        **{f"{d}.{k}": v for d in datasets for k, v in _mean_hist_all(hists[d]).items()},
    )

    colors = {d: DATASET_COLORS[i % len(DATASET_COLORS)] for i, d in enumerate(labels)}
    plot_all(out / "plots", hists, curves, rows, datasets, args, models, source, colors)

    print_report(medians, datasets, reference, models, source, args.flag_threshold)
    print(f"\nIterations with the same sigma as the models' curvature smoothing on {reference}:")
    equivalence = smoothing_equivalence(medians, datasets, reference, models, source)
    for s in sorted({r["curv_smooth"] for r in equivalence}):
        rs = [r for r in equivalence if r["curv_smooth"] == s]
        names = sorted({r["model"] for r in rs}, key=models.index)
        n = {r["dataset"]: r["n_iter_equivalent"] for r in rs}
        print(
            f"  {s:>3} on {reference} (sigma {rs[0]['sigma_reference_mm']:.2f} mm): "
            + ", ".join(f"{n[d]:.1f} on {d}" for d in datasets if d != reference)
            + f"  [{', '.join(names)}]"
        )
    if args.smooth_mm is not None:
        mm = smooth_mm_rows(rows, args.smooth_mm)
        write_rows(out / "smooth_mm.csv", mm)
        print(f"\nIterations for FWHM {args.smooth_mm} mm (median [IQR] over hemispheres):")
        for r in mm:
            print(f"  {r['dataset']:<14}{r['n_iter_median']:7.1f} [{r['n_iter_p25']:.1f}, {r['n_iter_p75']:.1f}]")
    if failed:
        print(f"\n{len(failed)} hemispheres failed:\n  " + "\n  ".join(failed))
    print(f"\nDone. Results are in {out}")


def _mean_hist_all(hist_list: list[dict]) -> dict:
    keys = set().union(*hist_list) if hist_list else set()
    return {k: np.mean([h[k] for h in hist_list if k in h], 0) for k in keys}


class _DatasetAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        datasets = getattr(namespace, "datasets", None) or []
        datasets.append(dict(label=values[0], dir=values[1], subjects_file=None, hcp=False))
        namespace.datasets = datasets


class _LastDatasetAction(argparse.Action):
    """Set an option of the preceding --dataset."""

    def __call__(self, parser, namespace, values, option_string=None):
        datasets = getattr(namespace, "datasets", None)
        if not datasets:
            parser.error(f"{option_string} must follow a --dataset")
        datasets[-1][self.dest] = True if self.nargs == 0 else values


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="Output folder.")
    parser.add_argument("--dataset", nargs=2, metavar=("LABEL", "SUBJECTS_DIR"), action=_DatasetAction, dest="datasets", default=[], help="A dataset (repeatable).")
    parser.add_argument("--subjects-file", action=_LastDatasetAction, dest="subjects_file", help="Subjects (or 'subject hemi') of the preceding --dataset, one per line.")
    parser.add_argument("--hcp", action=_LastDatasetAction, nargs=0, dest="hcp", help="The preceding --dataset has the HCP layout (<dir>/<subject>/T1w/<subject>).")
    parser.add_argument("--reference-dataset", help="Dataset the others are compared with (default: the first).")
    parser.add_argument("--max-subjects", type=int, help="Random subset (seed 0) of at most this many subjects per dataset.")
    parser.add_argument("--registration", default="spherical", choices=("spherical", "josa"), help="Packaged models to use (default: %(default)s).")
    parser.add_argument("--models-dir", type=Path, help="Output folder of fit_layer_models.py (instead of the packaged models).")
    parser.add_argument("--best-models", type=Path, help="best_models.csv of sweep_smoothing.py (instead of the packaged models).")
    parser.add_argument("--models", nargs="+", help="Models to apply (default: all of the source).")
    parser.add_argument("--smooth-levels", type=int, nargs="+", default=[0, 5, 10, 15, 20], help="Curvature smoothing iterations to compare (default: %(default)s). Each model's own smoothing is always included.")
    parser.add_argument("--calib-iters", type=int, nargs="+", default=[1, 5, 10, 20, 40], help="Iterations for the smoothing calibration (default: %(default)s).")
    parser.add_argument("--n-impulses", type=int, default=200, help="Impulses for the smoothing calibration (default: %(default)s).")
    parser.add_argument("--impulse-spacing", type=float, default=10.0, help="Minimum distance between impulses in mm (default: %(default)s).")
    parser.add_argument("--smooth-mm", type=float, metavar="FWHM", help="Report the iterations that give this FWHM (mm) on each dataset.")
    parser.add_argument("--flag-threshold", type=float, default=0.2, help="Flag k1/k2 IQR ratios that differ from 1 by more than this (default: %(default)s).")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the impulse locations (default: %(default)s).")
    parser.add_argument("--n-jobs", type=int, default=1, help="Hemispheres processed in parallel (default: %(default)s).")
    parser.add_argument("--fail-fast", action="store_true", help="With --n-jobs 1, stop at the first failing hemisphere.")
    parser.add_argument("--overwrite", action="store_true", help="Replace the output folder if it exists.")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
