"""Compute a bias-corrected T1w/T2w ratio volume of a FreeSurfer subject, in
the scanner space of its surfaces (for border_aligned_profiles.py).

Requires FreeSurfer (mri_vol2vol, and bbregister if the T2w has to be
registered).

Inputs
------
The T1w and T2w images are found in this order:

1. `--t1` and `--t2`. The T2w is registered to the subject with bbregister
   (`--t2-reg` to give a registration instead, or `--t2-aligned` if it is
   already aligned with the T1w in scanner space).
2. HCP layout: `<subject_dir>/../T1w_acpc_dc_restore.nii.gz` and
   `T2w_acpc_dc_restore.nii.gz` (the FreeSurfer subject folder of HCP is
   `<study>/<subject>/T1w/<subject>`). These are aligned and corrected for
   the receive bias field by the HCP pipelines.
3. A FreeSurfer run with `-T2`: `mri/rawavg.mgz` and `mri/orig/T2raw.mgz`
   with the registration `mri/transforms/T2raw.lta` (or `T2raw.auto.lta`).

The ratio is computed on the voxel grid of the T1w image (e.g., 0.7 mm for
HCP). The surfaces' scanner RAS coordinates match it because FreeSurfer was
run on (a version of) this image.

Bias correction
---------------
Multiplicative intensity bias that is shared by the T1w and T2w images
(mainly the receive field) cancels in the ratio (Glasser & Van Essen,
2011), so the images are not bias corrected individually (the HCP
sqrt(T1w*T2w) bias field, for example, does not change the ratio).
The residual bias of the ratio (mainly from the transmit field, which
affects the two contrasts differently) is estimated from the white matter,
where the ratio is assumed to be approximately constant: a polynomial of
degree `--bias-order` in the scanner coordinates is fitted (least squares)
to the log of the ratio within an eroded cerebral white matter mask (aseg
labels 2 and 41, eroded by `--wm-erode` mm, excluding ratios outside the
2nd-98th percentiles), and the ratio is divided by the exponential of the
fit, relative to its median in the mask. A polynomial (rather than, e.g.,
smoothing within the mask) extrapolates the field from the white matter to
the cortex, which lies at the boundary of the mask. A low degree removes
only head-scale variations (such as those of the transmit field), but these
can include genuine large-scale variations of myelination; use
`--bias-order 1` or 2 to be more conservative, or `--no-bias-correction` to
skip the correction. HCP's MyelinMap_BC correction, which uses a group
reference on the surface, is not available for volumes.

Voxels where the T2w is below `--t2-threshold` times its median in the
brain are set to 0.

Outputs (in --out)
------------------
- T1wDividedByT2w.nii.gz: the ratio (no residual bias correction).
- T1wDividedByT2w_bc.nii.gz: the bias-corrected ratio (unless
  --no-bias-correction). Use this as --volume of border_aligned_profiles.py.
- T1wDividedByT2w_bias.nii.gz: the estimated residual bias field.
- T2w_in_T1w.nii.gz, aseg_in_T1w.nii.gz, wm_mask.nii.gz, and
  T2w_to_T1w.lta (if bbregister was run).
- t1w_t2w_config.json: inputs, parameters, the commands that were run, and
  the final volume (`volume`).
"""

import argparse
import os
import shlex
import shutil
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
import numpy.typing as npt
from scipy import ndimage

from common import prepare_dir, write_config

HCP_T1 = "T1w_acpc_dc_restore.nii.gz"
HCP_T2 = "T2w_acpc_dc_restore.nii.gz"
WM_LABELS = (2, 41)  # left and right cerebral white matter in aseg

COMMANDS: list[str] = []  # commands that were run (for the config)


def run(cmd: list[str], env: dict | None = None) -> None:
    """Run a FreeSurfer command."""
    if shutil.which(cmd[0]) is None:
        raise RuntimeError(f"{cmd[0]} not found. Is FreeSurfer set up (FREESURFER_HOME, PATH)?")
    COMMANDS.append(shlex.join(cmd))
    print(f"  {COMMANDS[-1]}")
    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if result.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed:\n{result.stdout}\n{result.stderr}")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def find_inputs(subject_dir: Path, args) -> dict:
    """Return the T1w and T2w images and how to align the T2w: `reg` (an
    LTA), `aligned` (scanner RAS of the two match), or `bbregister`."""
    if args.t1 is not None or args.t2 is not None:
        if args.t2 is None:
            raise ValueError("--t2 is required with --t1")
        t1 = args.t1 if args.t1 is not None else subject_dir / "mri" / "rawavg.mgz"
        if args.t2_aligned:
            return dict(t1=t1, t2=args.t2, align="aligned", source="arguments")
        if args.t2_reg is not None:
            return dict(t1=t1, t2=args.t2, align="reg", reg=args.t2_reg, source="arguments")
        return dict(t1=t1, t2=args.t2, align="bbregister", source="arguments")

    hcp = subject_dir.parent
    if (hcp / HCP_T1).exists() and (hcp / HCP_T2).exists():
        return dict(t1=hcp / HCP_T1, t2=hcp / HCP_T2, align="aligned", source="HCP")

    mri = subject_dir / "mri"
    t2raw = mri / "orig" / "T2raw.mgz"
    if t2raw.exists():
        for name in ("T2raw.lta", "T2raw.auto.lta"):
            reg = mri / "transforms" / name
            if reg.exists():
                return dict(t1=mri / "rawavg.mgz", t2=t2raw, align="reg", reg=reg, source="FreeSurfer -T2")

    raise FileNotFoundError(
        f"No T2w found for {subject_dir}: give --t2 (and --t1), or use the HCP layout "
        f"({hcp / HCP_T2}) or a FreeSurfer run with -T2 (mri/orig/T2raw.mgz)"
    )


def align_t2(subject_dir: Path, inputs: dict, out: Path, init: str) -> Path:
    """Resample the T2w to the T1w grid (registering it first if needed)."""
    t2_in_t1 = out / "T2w_in_T1w.nii.gz"
    cmd = ["mri_vol2vol", "--mov", str(inputs["t2"]), "--targ", str(inputs["t1"]), "--o", str(t2_in_t1), "--cubic"]
    if inputs["align"] == "aligned":
        cmd.append("--regheader")
    else:
        reg = inputs.get("reg")
        if inputs["align"] == "bbregister":
            reg = out / "T2w_to_T1w.lta"
            env = dict(os.environ, SUBJECTS_DIR=str(subject_dir.parent))
            run(
                ["bbregister", "--s", subject_dir.name, "--mov", str(inputs["t2"]), "--T2", f"--init-{init}", "--reg", str(reg)],
                env=env,
            )
        cmd += ["--lta", str(reg)]
    run(cmd)
    return t2_in_t1


def resample_aseg(subject_dir: Path, t1: Path, out: Path) -> Path:
    aseg = out / "aseg_in_T1w.nii.gz"
    run(["mri_vol2vol", "--mov", str(subject_dir / "mri" / "aseg.mgz"), "--targ", str(t1), "--o", str(aseg), "--regheader", "--nearest"])
    return aseg


# ---------------------------------------------------------------------------
# Ratio and bias correction
# ---------------------------------------------------------------------------


def t1w_t2w_ratio(t1: npt.NDArray, t2: npt.NDArray, brain: npt.NDArray, t2_threshold: float) -> npt.NDArray:
    """T1w/T2w, with 0 where the T2w is below `t2_threshold` times its
    median in `brain` (or non-positive)."""
    t2_min = max(t2_threshold * float(np.median(t2[brain])), 0.0) if brain.any() else 0.0
    valid = (t2 > t2_min) & (t2 > 0) & np.isfinite(t1) & np.isfinite(t2)
    ratio = np.zeros(t1.shape, dtype=np.float32)
    ratio[valid] = t1[valid] / t2[valid]
    return ratio


def wm_mask(aseg: npt.NDArray, ratio: npt.NDArray, voxel_size: npt.NDArray, erode_mm: float) -> npt.NDArray:
    """Cerebral white matter eroded by `erode_mm`, without outlying ratios."""
    mask = np.isin(aseg, WM_LABELS)
    n_erode = int(np.ceil(erode_mm / float(np.min(voxel_size)))) if erode_mm > 0 else 0
    if n_erode:
        mask = ndimage.binary_erosion(mask, iterations=n_erode)
    mask &= ratio > 0
    if mask.any():
        lo, hi = np.percentile(ratio[mask], [2, 98])
        mask &= (ratio >= lo) & (ratio <= hi)
    return mask


def polynomial_terms(xyz: npt.NDArray, order: int) -> npt.NDArray:
    """All monomials of the columns of `xyz` (n, 3) up to degree `order`."""
    terms = [
        xyz[:, 0] ** i * xyz[:, 1] ** j * xyz[:, 2] ** k
        for i in range(order + 1)
        for j in range(order + 1 - i)
        for k in range(order + 1 - i - j)
    ]
    return np.stack(terms, 1)


def bias_field(
    ratio: npt.NDArray, mask: npt.NDArray, affine: npt.NDArray, order: int, max_samples: int = 200_000, seed: int = 0
) -> npt.NDArray:
    """Fit a polynomial of degree `order` in scanner coordinates to the log
    of `ratio` in `mask` and return its exponential relative to its median
    in the mask. At most `max_samples` voxels of the mask are used for the
    fit."""
    if not mask.any():
        raise ValueError("The white matter mask is empty")
    idx = np.flatnonzero(mask)
    if len(idx) > max_samples:
        idx = np.sort(np.random.default_rng(seed).choice(idx, max_samples, replace=False))
    ijk = np.stack(np.unravel_index(idx, mask.shape), 1)
    # Coordinates centered and scaled with the extent of the mask
    xyz = ijk @ affine[:3, :3].T + affine[:3, 3]
    center, scale = xyz.mean(0), np.abs(xyz - xyz.mean(0)).max()
    A = polynomial_terms((xyz - center) / scale, order)
    coef, *_ = np.linalg.lstsq(A, np.log(ratio.ravel()[idx]), rcond=None)

    field = np.empty(ratio.shape, dtype=np.float32)
    grid = np.indices(ratio.shape[1:]).reshape(2, -1).T  # one slice at a time
    for i in range(ratio.shape[0]):
        ijk = np.column_stack([np.full(len(grid), i), grid])
        xyz = ijk @ affine[:3, :3].T + affine[:3, 3]
        field[i] = (polynomial_terms((xyz - center) / scale, order) @ coef).reshape(ratio.shape[1:])
    field = np.exp(field - np.median(field[mask]))
    return field


def save_like(data: npt.NDArray, reference: nib.spatialimages.SpatialImage, filename: Path) -> None:
    image = nib.Nifti1Image(np.asarray(data, dtype=np.float32), reference.affine)
    image.set_qform(reference.affine, code=1)
    image.set_sform(reference.affine, code=1)
    nib.save(image, filename)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(args):
    COMMANDS.clear()
    subject_dir = args.subject_dir.resolve()
    if not (subject_dir / "mri" / "aseg.mgz").exists():
        raise FileNotFoundError(f"{subject_dir / 'mri' / 'aseg.mgz'} not found. Is {subject_dir} a FreeSurfer subject folder?")
    out = prepare_dir(args.out, args.overwrite)
    inputs = find_inputs(subject_dir, args)
    print(f"Computing T1w/T2w of {subject_dir.name} (inputs: {inputs['source']}, T2w: {inputs['align']})")

    t2_file = align_t2(subject_dir, inputs, out, args.bbr_init)
    aseg_file = resample_aseg(subject_dir, inputs["t1"], out)

    t1_image = nib.load(inputs["t1"])
    t1 = np.asarray(t1_image.dataobj, dtype=np.float32).squeeze()
    t2 = np.asarray(nib.load(t2_file).dataobj, dtype=np.float32).squeeze()
    aseg = np.asarray(nib.load(aseg_file).dataobj).squeeze().astype(int)
    if not t1.shape == t2.shape == aseg.shape:
        raise ValueError(f"Shapes differ after resampling: T1w {t1.shape}, T2w {t2.shape}, aseg {aseg.shape}")
    voxel_size = np.asarray(t1_image.header.get_zooms()[:3])

    ratio = t1w_t2w_ratio(t1, t2, aseg > 0, args.t2_threshold)
    save_like(ratio, t1_image, out / "T1wDividedByT2w.nii.gz")

    mask = wm_mask(aseg, ratio, voxel_size, args.wm_erode)
    save_like(mask, t1_image, out / "wm_mask.nii.gz")
    stats = dict(n_wm_voxels=int(mask.sum()), median_wm_ratio=float(np.median(ratio[mask])) if mask.any() else None)
    if not args.no_bias_correction:
        field = bias_field(ratio, mask, t1_image.affine, args.bias_order)
        save_like(field, t1_image, out / "T1wDividedByT2w_bias.nii.gz")
        save_like(ratio / field, t1_image, out / "T1wDividedByT2w_bc.nii.gz")
        stats.update(bias_field_p1=float(np.percentile(field[aseg > 0], 1)), bias_field_p99=float(np.percentile(field[aseg > 0], 99)))
        print(f"  Residual bias field in the brain: {stats['bias_field_p1']:.3f}-{stats['bias_field_p99']:.3f} (1st-99th percentile)")

    write_config(
        out / "t1w_t2w_config.json",
        dict(
            subject_dir=str(subject_dir),
            inputs={k: str(v) for k, v in inputs.items()},
            wm_erode=args.wm_erode,
            bias_correction=not args.no_bias_correction,
            bias_order=args.bias_order,
            t2_threshold=args.t2_threshold,
            commands=COMMANDS,
            volume=str(out / ("T1wDividedByT2w.nii.gz" if args.no_bias_correction else "T1wDividedByT2w_bc.nii.gz")),
            **stats,
        ),
    )
    print(f"Done. Results are in {out}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("subject_dir", type=Path, help="FreeSurfer subject folder.")
    parser.add_argument("out", type=Path, help="Output folder.")
    parser.add_argument("--t1", type=Path, help="T1w image (default with --t2: mri/rawavg.mgz).")
    parser.add_argument("--t2", type=Path, help="T2w image.")
    alignment = parser.add_mutually_exclusive_group()
    alignment.add_argument("--t2-reg", type=Path, help="LTA registration of --t2 to the subject (instead of bbregister).")
    alignment.add_argument("--t2-aligned", action="store_true", help="--t2 is already aligned with --t1 in scanner space.")
    parser.add_argument("--bbr-init", default="coreg", choices=("coreg", "fsl", "header"), help="Initialisation of bbregister (default: %(default)s).")
    parser.add_argument("--bias-order", type=int, default=3, help="Degree of the polynomial residual bias field (default: %(default)s).")
    parser.add_argument("--no-bias-correction", action="store_true", help="Skip the residual bias correction.")
    parser.add_argument("--wm-erode", type=float, default=2.0, help="Erosion (mm) of the white matter mask (default: %(default)s).")
    parser.add_argument("--t2-threshold", type=float, default=0.05, help="Relative T2w threshold below which the ratio is 0 (default: %(default)s).")
    parser.add_argument("--overwrite", action="store_true", help="Replace the output folder if it exists.")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
