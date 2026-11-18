"""Group analysis of border_aligned_profiles.py outputs (e.g., HCP T1w/T2w).

The input folder holds one output folder of border_aligned_profiles.py per
subject (folders without metrics.csv are ignored). All subjects must have
been run with the same methods.

Statistics
----------
Metrics of the whole cortex and each parcel are averaged over the
hemispheres of a subject, so subjects are the unit of analysis. For every
method, axis, region, and metric the group mean, SD, and median are
reported, and each method is compared with `--reference` (paired over
subjects): mean difference, Wilcoxon signed-rank p-value, and the
Benjamini-Hochberg FDR corrected p-value (over the regions of each method,
axis, and metric). `abs_gyral_sulcal_shift` and `abs_gyral_sulcal_shift_shape`
(the absolute shifts) are added as metrics, since a shift of zero is ideal.
`better` gives the direction in which a metric indicates a border that
follows the laminar features better; metrics without a direction
(gyral_sulcal_offset, n_gyral, n_sulcal, n_vertices) are not tested.

shift_at_bound and shift_at_bound_shape are 1 for a hemisphere whose shift
is at the bound of the search (see border_aligned_profiles.py). A subject
counts as at the bound if any of its hemispheres is, so their group mean is
the fraction of subjects at the bound. Shifts that are not identifiable
(NaN) are left out, so `n` can be smaller than the number of subjects.

Maps on fsaverage
-----------------
The per-vertex maps on lh of fsaverage (lh and rh-on-lh) are averaged over
the hemispheres of each subject, and the mean and SD over subjects are
computed. For each method other than the reference, the mean paired
difference from the reference and the paired t-statistic are computed.
For border_z and border_z_shape, the correlation over hemispheres with the
curvature (curv) is also computed at each vertex: a border that follows
the layers has intensity at the border that does not depend on the folding
(border_z_shape has the curvature dependent offset removed, see
border_aligned_profiles.py).
Vertices outside the fsaverage cortex label are NaN.

Outputs (in --out)
------------------
- all_metrics.csv: metrics of all subjects (long format, with subject).
- summary.csv: group statistics (see above).
- metrics_<axis>.png: whole cortex metrics per method (lines connect the
  methods of a subject). metrics_<axis>_shape.png: the same for the
  offset-free (shape), derivative, and shift-bound metrics.
- mean_profiles.png: group mean (+/- SEM over subjects) gyral and sulcal
  profiles of each method on both axes, the across-vertex SD, and (if
  available) the shape profiles (offset removed) on the distance axis.
- fsaverage/lh.<map>.<mean|sd>.mgh, lh.<map>-minus-<reference>.<diff|t>.mgh,
  lh.<border_z|border_z_shape>.<method>.curv_corr.mgh, and plots/*.png of the same name
  (unless --skip-plots).
- group_config.json: the inputs.
"""

import argparse
import csv
import json
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import numpy.typing as npt
from scipy.stats import wilcoxon

from common import RH_ON_LH, fsaverage_dir, load_overlay, prepare_dir, save_overlay, write_config

# Direction in which a metric is better (border follows laminar features).
# Metrics that are not listed (or listed with "") have no direction and are
# not compared between methods.
BETTER = {
    "abs_gyral_sulcal_shift": "lower",
    "gyral_sulcal_shift": "closer to 0",
    "gyral_sulcal_corr": "higher",
    "gyral_sulcal_rms": "lower",
    "within_sd": "lower",
    "border_curv_slope": "lower",
    "profile_curv_slope": "lower",
    "shift_at_bound": "lower",
    "abs_gyral_sulcal_shift_shape": "lower",
    "gyral_sulcal_shift_shape": "closer to 0",
    "shift_at_bound_shape": "lower",
    "gyral_sulcal_corr_shape": "higher",
    "gyral_sulcal_rms_shape": "lower",
    "border_curv_slope_shape": "lower",
    "profile_curv_slope_shape": "lower",
    "gyral_sulcal_rms_deriv": "lower",
    "border_curv_slope_deriv": "lower",
    "profile_curv_slope_deriv": "lower",
    "gyral_sulcal_offset": "",
    "n_gyral": "",
    "n_sulcal": "",
    "n_vertices": "",
}
# Shift metrics and their absolute value (added as a metric)
ABS_METRICS = {"gyral_sulcal_shift": "abs_gyral_sulcal_shift", "gyral_sulcal_shift_shape": "abs_gyral_sulcal_shift_shape"}
# Flags that are combined over hemispheres with max (a subject is at the
# bound if any hemisphere is), and the shift they belong to
BOUND_METRICS = {"shift_at_bound": "gyral_sulcal_shift", "shift_at_bound_shape": "gyral_sulcal_shift_shape"}
PLOT_METRICS = [
    "abs_gyral_sulcal_shift",
    "gyral_sulcal_rms",
    "within_sd",
    "border_curv_slope",
    "profile_curv_slope",
    "gyral_sulcal_corr",
]
SHAPE_PLOT_METRICS = [
    "abs_gyral_sulcal_shift_shape",
    "shift_at_bound",
    "shift_at_bound_shape",
    "gyral_sulcal_rms_shape",
    "border_curv_slope_shape",
    "profile_curv_slope_shape",
    "gyral_sulcal_rms_deriv",
    "border_curv_slope_deriv",
    "profile_curv_slope_deriv",
    "gyral_sulcal_corr_shape",
    "gyral_sulcal_offset",
    "n_gyral",
]
# Categorical colors, assigned to methods in a fixed order
METHOD_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
GYRAL_SULCAL_COLORS = {"gyral": "#2a78d6", "sulcal": "#eb6834"}
# Maps written by border_aligned_profiles.py (per method, and independent of it)
METHOD_MAPS = [
    "border_intensity",
    "border_z",
    "border_z_shape",
    "border_dz",
    "infra_mean_z",
    "supra_mean_z",
    "infra_fraction",
]
# Maps whose correlation with curvature over hemispheres is computed
CURV_CORR_MAPS = ["border_z", "border_z_shape"]
COMMON_MAPS = ["cortex_mean", "curv"]


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------


def find_subjects(profiles_dir: Path, subjects: list[str] | None) -> dict[str, Path]:
    if subjects is None:
        dirs = sorted(d for d in profiles_dir.iterdir() if (d / "metrics.csv").exists())
    else:
        dirs = [profiles_dir / s for s in subjects]
        missing = [str(d) for d in dirs if not (d / "metrics.csv").exists()]
        if missing:
            raise FileNotFoundError(f"No metrics.csv in {missing}")
    if not dirs:
        raise FileNotFoundError(f"No subject folders with metrics.csv in {profiles_dir}")
    return {d.name: d for d in dirs}


def read_methods(subject_dirs: dict[str, Path]) -> list[str]:
    methods = None
    for subject, d in subject_dirs.items():
        with open(d / "profiles_config.json") as f:
            m = json.load(f)["methods"]
        if methods is None:
            methods = m
        elif m != methods:
            raise ValueError(f"{subject} was run with methods {m}, others with {methods}")
    return methods


def read_metrics(subject_dirs: dict[str, Path]) -> list[dict]:
    rows = []
    for subject, d in subject_dirs.items():
        with open(d / "metrics.csv") as f:
            for r in csv.DictReader(f):
                r = dict(subject=subject, **r)
                r["value"] = float(r["value"])
                rows.append(r)
                if r["metric"] in ABS_METRICS:
                    rows.append(dict(r, metric=ABS_METRICS[r["metric"]], value=abs(r["value"])))
    return rows


def subject_means(rows: list[dict]) -> dict[tuple, dict[str, float]]:
    """{(method, axis, region, metric): {subject: mean over hemispheres}}
    (the maximum for BOUND_METRICS)."""
    values = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if np.isfinite(r["value"]):
            values[(r["method"], r["axis"], r["region"], r["metric"])][r["subject"]].append(r["value"])
    return {
        k: {s: float(np.max(v) if k[3] in BOUND_METRICS else np.mean(v)) for s, v in d.items()}
        for k, d in values.items()
    }


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def fdr_bh(p: npt.NDArray) -> npt.NDArray:
    """Benjamini-Hochberg adjusted p-values (NaNs are ignored)."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return q
    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / np.arange(1, len(pv) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(pv)
    out[order] = np.minimum(ranked, 1)
    q[valid] = out
    return q


def paired_test(x: dict[str, float], y: dict[str, float]):
    """Mean difference x - y over common subjects and Wilcoxon p-value."""
    common = sorted(set(x) & set(y))
    d = np.array([x[s] - y[s] for s in common])
    if len(d) == 0:
        return 0, np.nan, np.nan
    p = np.nan
    if len(d) >= 5 and np.any(d != 0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = float(wilcoxon(d).pvalue)
    return len(d), float(d.mean()), p


def summarize(means: dict, methods: list[str], reference: str) -> list[dict]:
    rows = []
    for (method, axis, region, metric), values in means.items():
        v = np.array(list(values.values()))
        row = dict(
            method=method,
            axis=axis,
            region=region,
            metric=metric,
            better=BETTER.get(metric, ""),
            n=len(v),
            mean=v.mean(),
            sd=v.std(ddof=1) if len(v) > 1 else np.nan,
            median=np.median(v),
            reference=reference,
            n_paired=np.nan,
            diff_vs_reference=np.nan,
            p_wilcoxon=np.nan,
        )
        ref = means.get((reference, axis, region, metric))
        if method != reference and ref is not None and BETTER.get(metric):
            row["n_paired"], row["diff_vs_reference"], row["p_wilcoxon"] = paired_test(values, ref)
        rows.append(row)

    # FDR over regions for each method, axis, and metric
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["method"], r["axis"], r["metric"])].append(i)
    for idx in groups.values():
        q = fdr_bh([rows[i]["p_wilcoxon"] for i in idx])
        for i, qi in zip(idx, q):
            rows[i]["p_fdr"] = qi

    order = {m: i for i, m in enumerate(methods)}
    rows.sort(key=lambda r: (r["region"] != "cortex", r["region"], r["axis"], r["metric"], order.get(r["method"], 99)))
    return rows


def write_rows(filename: Path, rows: list[dict]) -> None:
    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


PRINT_METRICS = PLOT_METRICS + [
    "abs_gyral_sulcal_shift_shape",
    "gyral_sulcal_rms_shape",
    "border_curv_slope_shape",
    "profile_curv_slope_shape",
    "border_curv_slope_deriv",
    "gyral_sulcal_offset",
]


def print_summary(summary: list[dict], axis: str = "distance") -> None:
    lookup = {(r["method"], r["axis"], r["region"], r["metric"]): r for r in summary}
    print(f"Whole cortex ({axis} axis), mean over subjects (difference from {summary[0]['reference']}, FDR p):")
    for metric in PRINT_METRICS:
        better = BETTER.get(metric)
        print(f"  {metric}" + (f" ({better} is better)" if better else ""))
        for r in summary:
            if r["region"] == "cortex" and r["axis"] == axis and r["metric"] == metric:
                diff = "" if np.isnan(r["diff_vs_reference"]) else f"  ({r['diff_vs_reference']:+.4f}, p={r['p_fdr']:.2g})"
                bound = ""
                shift = metric.removeprefix("abs_")
                flag = next((b for b, s in BOUND_METRICS.items() if s == shift), None)
                if flag is not None:
                    b = lookup.get((r["method"], axis, "cortex", flag))
                    bound = f"  [at bound: {b['mean']:.0%} of {b['n']}]" if b is not None else ""
                print(f"    {r['method']:<22}{r['mean']:.4f}{diff}{bound}")


# ---------------------------------------------------------------------------
# Plots of metrics and profiles
# ---------------------------------------------------------------------------


def method_colors(methods: list[str]) -> dict[str, str]:
    return {m: METHOD_COLORS[i % len(METHOD_COLORS)] for i, m in enumerate(methods)}


def plot_metrics(filename: Path, means: dict, methods: list[str], axis: str, metrics: list[str] = PLOT_METRICS) -> None:
    colors = method_colors(methods)
    n_cols = min(3, len(metrics))
    n_rows = int(np.ceil(len(metrics) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False)
    for ax in axes.ravel()[len(metrics) :]:
        ax.set_visible(False)
    x = np.arange(len(methods))
    subjects = []
    for ax, metric in zip(axes.ravel(), metrics):
        per_method = [means.get((m, axis, "cortex", metric), {}) for m in methods]
        subjects = sorted(set().union(*per_method))
        values = np.array([[pm.get(s, np.nan) for pm in per_method] for s in subjects])
        if len(subjects):
            ax.plot(x, values.T, color="#b4b2a9", linewidth=0.6, alpha=0.5, zorder=1)
        for i, m in enumerate(methods):
            v = values[:, i] if len(subjects) else np.array([])
            v = v[np.isfinite(v)]
            if len(v) == 0:
                continue
            ax.boxplot(
                v,
                positions=[i],
                widths=0.5,
                showfliers=False,
                patch_artist=True,
                boxprops=dict(facecolor=colors[m], alpha=0.35, edgecolor=colors[m]),
                medianprops=dict(color=colors[m], linewidth=2),
                whiskerprops=dict(color=colors[m]),
                capprops=dict(color=colors[m]),
                zorder=2,
            )
        ax.set_xticks(x, methods, rotation=30, ha="right")
        better = BETTER.get(metric)
        ax.set_title(f"{metric} ({better} is better)" if better else metric, fontsize=10)
        ax.grid(axis="y", color="#e0dfda", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(f"Whole cortex, {axis} axis (n = {len(subjects)} subjects)")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()))
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def read_mean_profiles(subject_dirs: dict[str, Path], methods: list[str]):
    """Mean profiles of each subject (averaged over hemispheres). Returns the
    axes and {(method, axis, group): (n_subjects, n_depths)}."""
    axes, profiles = None, defaultdict(list)
    for d in subject_dirs.values():
        files = sorted(d.glob("?h.mean_profiles.npz"))
        if not files:
            continue
        data = [np.load(f) for f in files]
        if axes is None:
            axes = {a: data[0][f"{a}_axis"] for a in ("normalised", "distance")}
        for m in methods:
            for a in axes:
                for g in ("gyral", "sulcal", "all", "sd", "gyral_shape", "sulcal_shape"):
                    if not all(f"{m}.{a}.{g}" in x for x in data):  # older outputs have no shape profiles
                        continue
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        profiles[(m, a, g)].append(np.nanmean([x[f"{m}.{a}.{g}"] for x in data], 0))
    return axes, {k: np.array(v) for k, v in profiles.items()}


def plot_mean_profiles(filename: Path, axes: dict, profiles: dict, methods: list[str]) -> None:
    """Rows: gyral/sulcal profiles on the normalised and distance axes,
    across-vertex SD, and (if every method has them) gyral/sulcal shape
    profiles on the distance axis."""
    labels = {"normalised": "normalised depth (WM -1, border 0, pial 1)", "distance": "distance from border (mm)"}
    shape = all(len(profiles.get((m, "distance", f"{g}_shape"), [])) for m in methods for g in GYRAL_SULCAL_COLORS)
    n_rows = 4 if shape else 3
    fig, ax = plt.subplots(
        n_rows, len(methods), figsize=(4 * len(methods), 3.3 * n_rows), squeeze=False, sharey="row"
    )

    def gyral_sulcal(a, axis_name, suffix=""):
        for g, color in GYRAL_SULCAL_COLORS.items():
            p = profiles[(m, axis_name, g + suffix)]
            mean = np.nanmean(p, 0)
            sem = np.nanstd(p, 0, ddof=1) / np.sqrt(np.isfinite(p).sum(0)) if len(p) > 1 else 0 * mean
            a.fill_between(axes[axis_name], mean - sem, mean + sem, color=color, alpha=0.25, linewidth=0)
            a.plot(axes[axis_name], mean, color=color, linewidth=2, label=g)
        a.set_xlabel(labels[axis_name])
        a.set_xlim(axes[axis_name][0], axes[axis_name][-1])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for col, m in enumerate(methods):
            for row, a in enumerate(("normalised", "distance")):
                gyral_sulcal(ax[row, col], a)
            sd = np.nanmean(profiles[(m, "distance", "sd")], 0)
            ax[2, col].plot(axes["distance"], sd, color="#2c2c2a", linewidth=2)
            ax[2, col].set_xlabel(labels["distance"])
            ax[2, col].set_xlim(axes["distance"][0], axes["distance"][-1])
            if shape:
                gyral_sulcal(ax[3, col], "distance", "_shape")
            ax[0, col].set_title(m)
            for a in ax[:, col]:
                a.axvline(0, color="#73726c", linestyle="--", linewidth=0.8)
                a.grid(color="#e0dfda", linewidth=0.6)
                for side in ("top", "right"):
                    a.spines[side].set_visible(False)
    ax[0, 0].set_ylabel("z-scored intensity")
    ax[1, 0].set_ylabel("z-scored intensity")
    ax[2, 0].set_ylabel("across-vertex SD")
    if shape:
        ax[3, 0].set_ylabel("z minus WM-pial line mean")
    ax[0, 0].legend(frameon=False)
    n = len(profiles[(methods[0], "distance", "gyral")])
    fig.suptitle(f"Group mean profiles (+/- SEM, n = {n} subjects)")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# fsaverage maps
# ---------------------------------------------------------------------------


def fsaverage_cortex() -> npt.NDArray:
    label = fsaverage_dir() / "label" / "lh.cortex.label"
    n = nib.freesurfer.read_geometry(fsaverage_dir() / "surf" / "lh.white")[0].shape[0]
    mask = np.zeros(n, bool)
    mask[nib.freesurfer.read_label(label)] = True
    return mask


def load_map(subject_dirs: dict[str, Path], name: str, mask: npt.NDArray):
    """Return (subjects, subject means (n_subjects, n_vertices), hemispheres
    (n_hemispheres, n_vertices), subject of each hemisphere) of a map on lh
    of fsaverage. Subjects without the map are skipped."""
    subjects, subject_means, hemis, hemi_subjects = [], [], [], []
    for subject, d in subject_dirs.items():
        files = [d / "fsaverage" / f"{h}.{name}.fsaverage.mgh" for h in ("lh", RH_ON_LH)]
        data = [load_overlay(f).astype(np.float32) for f in files if f.exists()]
        if not data:
            continue
        for x in data:
            x[~mask] = np.nan
        subjects.append(subject)
        hemis += data
        hemi_subjects += [subject] * len(data)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            subject_means.append(np.nanmean(data, 0))
    return subjects, np.array(subject_means), np.array(hemis), hemi_subjects


def mean_sd(x: npt.NDArray):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(x, 0), np.nanstd(x, 0, ddof=1)


def paired_t(diff: npt.NDArray) -> npt.NDArray:
    mean, sd = mean_sd(diff)
    n = np.isfinite(diff).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return mean / (sd / np.sqrt(n))


def row_correlation(x: npt.NDArray, y: npt.NDArray) -> npt.NDArray:
    """Correlation over rows at each column, ignoring NaNs."""
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = np.where(valid, x, 0.0), np.where(valid, y, 0.0)
    n = valid.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        xm, ym = x.sum(0) / n, y.sum(0) / n
        xc, yc = np.where(valid, x - xm, 0), np.where(valid, y - ym, 0)
        r = (xc * yc).sum(0) / np.sqrt((xc**2).sum(0) * (yc**2).sum(0))
    r[n < 3] = np.nan
    return r


def group_maps(subject_dirs, methods, reference, out_dir: Path) -> dict[str, npt.NDArray]:
    """Compute and save the group maps. Returns {filename stem: map}."""
    mask = fsaverage_cortex()
    maps = {}
    _, _, curv_hemis, curv_subjects = load_map(subject_dirs, "curv", mask)
    for name in COMMON_MAPS:
        _, x, _, _ = load_map(subject_dirs, name, mask)
        if len(x):
            maps[f"{name}.mean"], maps[f"{name}.sd"] = mean_sd(x)

    for measure in METHOD_MAPS:
        print(f"  {measure}")
        ref_subjects, ref_means, _, _ = load_map(subject_dirs, f"{measure}.{reference}", mask)
        for method in methods:
            name = f"{measure}.{method}"
            subjects, x, hemis, hemi_subjects = load_map(subject_dirs, name, mask)
            if not len(x):
                continue
            maps[f"{name}.mean"], maps[f"{name}.sd"] = mean_sd(x)
            if method != reference and subjects == ref_subjects:
                diff = x - ref_means
                maps[f"{name}-minus-{reference}.diff"] = mean_sd(diff)[0]
                maps[f"{name}-minus-{reference}.t"] = paired_t(diff)
            if measure in CURV_CORR_MAPS and hemi_subjects == curv_subjects:
                maps[f"{name}.curv_corr"] = row_correlation(hemis, curv_hemis)

    for stem, data in maps.items():
        save_overlay(data, out_dir / f"lh.{stem}.mgh")
    return maps


def plot_group_maps(maps: dict[str, npt.NDArray], methods: list[str], reference: str, plot_dir: Path) -> None:
    from plotting import percentile_clim, plot_overlay  # requires pyvista

    def plot(stem, clim, cmap=None, label=None):
        data = maps[stem]
        if np.isfinite(data).any():
            plot_overlay(data, stem, plot_dir / f"{stem}.png", clim, hist_data=data, hist_label=label or stem, cmap=cmap)

    def symmetric(stems, pct=98):
        values = np.concatenate([np.abs(maps[s][np.isfinite(maps[s])]) for s in stems if s in maps])
        v = float(np.percentile(values, pct)) if len(values) else 1.0
        return (-v, v)

    for name in COMMON_MAPS:
        if f"{name}.mean" in maps:
            plot(f"{name}.mean", percentile_clim(maps[f"{name}.mean"], 2, 98))
    for measure in METHOD_MAPS:
        # Same color limits for all methods of a measure, so they are comparable
        stems = [f"{measure}.{m}.mean" for m in methods if f"{measure}.{m}.mean" in maps]
        if not stems:
            continue
        clim = percentile_clim(np.concatenate([maps[s] for s in stems]), 2, 98)
        for s in stems:
            plot(s, clim)
        for kind in ("diff", "t"):
            stems = [f"{measure}.{m}-minus-{reference}.{kind}" for m in methods]
            stems = [s for s in stems if s in maps]
            if stems:
                clim = symmetric(stems)
                for s in stems:
                    plot(s, clim, cmap="RdBu")  # reversed by plot_overlay: red is positive
    for measure in CURV_CORR_MAPS:
        stems = [f"{measure}.{m}.curv_corr" for m in methods if f"{measure}.{m}.curv_corr" in maps]
        if stems:
            clim = symmetric(stems)
            for s in stems:
                plot(s, clim, cmap="RdBu")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(args):
    subject_dirs = find_subjects(args.profiles_dir, args.subjects)
    methods = read_methods(subject_dirs)
    reference = args.reference if args.reference is not None else methods[0]
    if reference not in methods:
        raise ValueError(f"Reference {reference} is not one of the methods {methods}")
    out = prepare_dir(args.out if args.out is not None else args.profiles_dir / "group", args.overwrite)
    print(f"{len(subject_dirs)} subjects, methods {methods}, reference {reference}")
    write_config(
        out / "group_config.json",
        dict(
            profiles_dir=str(args.profiles_dir),
            subjects=list(subject_dirs),
            methods=methods,
            reference=reference,
        ),
    )

    rows = read_metrics(subject_dirs)
    write_rows(out / "all_metrics.csv", rows)
    means = subject_means(rows)
    summary = summarize(means, methods, reference)
    write_rows(out / "summary.csv", summary)
    print_summary(summary)

    if not args.skip_plots:
        for axis in ("normalised", "distance"):
            plot_metrics(out / f"metrics_{axis}.png", means, methods, axis)
            shape_metrics = [m for m in SHAPE_PLOT_METRICS if any(k[3] == m for k in means)]
            if shape_metrics:  # not for outputs of older versions
                plot_metrics(out / f"metrics_{axis}_shape.png", means, methods, axis, shape_metrics)
        axes, profiles = read_mean_profiles(subject_dirs, methods)
        if axes is not None:
            plot_mean_profiles(out / "mean_profiles.png", axes, profiles, methods)

    if not args.skip_fsaverage:
        if not any((d / "fsaverage").exists() for d in subject_dirs.values()):
            print("No fsaverage maps found (border_aligned_profiles.py was run with --skip-fsaverage)")
        else:
            print("Group maps on fsaverage")
            (out / "fsaverage").mkdir()
            maps = group_maps(subject_dirs, methods, reference, out / "fsaverage")
            if not args.skip_plots:
                (out / "fsaverage" / "plots").mkdir()
                plot_group_maps(maps, methods, reference, out / "fsaverage" / "plots")
    print(f"Done. Results are in {out}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("profiles_dir", type=Path, help="Folder with one border_aligned_profiles.py output folder per subject.")
    parser.add_argument("--out", type=Path, help="Output folder (default: <profiles_dir>/group).")
    parser.add_argument("--subjects", nargs="+", help="Subset of the subjects (default: all).")
    parser.add_argument("--reference", help="Method the others are compared with (default: the first method, i.e., equidistance.global for the default models).")
    parser.add_argument("--skip-fsaverage", action="store_true", help="Skip the maps on fsaverage.")
    parser.add_argument("--skip-plots", action="store_true", help="Skip all plots.")
    parser.add_argument("--overwrite", action="store_true", help="Replace the output folder if it exists.")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
