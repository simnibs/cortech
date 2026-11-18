"""Helpers shared by the scripts in this folder."""

import csv
import datetime
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import numpy.typing as npt

from cortech.cortex import Hemisphere

CONFIG_NAME = "processing_config.json"
SWEEP_METHODS = ("equivolume", "equidistance")

# Taubin step sizes used for all surface smoothing in these scripts (these
# were the defaults of `smooth_taubin` when the models were first fitted).
TAUBIN_A = 0.6
TAUBIN_B = -0.61

# Prefix of fsaverage overlays from right hemispheres mapped to the left
# hemisphere (all model fitting happens on lh of fsaverage).
RH_ON_LH = "rh-on-lh"

# Parameters of the linear border model (in the order of its predictors
# [1, k1, k2, k1*k2])
LINEAR_MODEL_PARAMETERS = ["intercept", "beta_k1", "beta_k2", "beta_k1k2"]


# ---------------------------------------------------------------------------
# Files and naming
# ---------------------------------------------------------------------------


def fsaverage_dir() -> Path:
    home = os.environ.get("FREESURFER_HOME")
    if not home:
        raise RuntimeError("FREESURFER_HOME is not set")
    return Path(home) / "subjects" / "fsaverage"


def frac_label(frac: float) -> str:
    """String used for a layer fraction in filenames, e.g., 0.21 -> '0.21'."""
    return f"{round(float(frac), 6):g}"


def frac_grid(config: dict) -> npt.NDArray:
    return np.linspace(config["frac_min"], config["frac_max"], config["n_fracs"])


def fsaverage_name(hemi: str, name: str) -> str:
    """Filename of an overlay on fsaverage `hemi`."""
    return f"{hemi}.{name}.fsaverage.mgh"


def lh_fsaverage_name(hemi: str, name: str) -> str:
    """Filename of the version of an overlay that lives on lh of fsaverage."""
    return fsaverage_name("lh" if hemi == "lh" else RH_ON_LH, name)


def save_overlay(data: npt.NDArray, filename: os.PathLike) -> None:
    image = nib.freesurfer.mghformat.MGHImage(
        np.asarray(data, dtype="float32"), np.eye(4)
    )
    nib.save(image, filename)


def load_overlay(filename: os.PathLike) -> npt.NDArray:
    return nib.load(filename).get_fdata().squeeze()


def read_aparc(annot_file: os.PathLike):
    """Return the per-vertex aparc label and the unique (valid) labels."""
    labels, _, _ = nib.freesurfer.io.read_annot(annot_file)
    regions = np.unique(labels)
    return labels, regions[regions > 0]


def aseg_label_codes(regions: npt.NDArray, hemi: str) -> npt.NDArray:
    """Map aparc annotation labels to the aparc+aseg label codes."""
    return regions + (1000 if hemi == "lh" else 2000)


def write_csv(filename: os.PathLike, columns: dict[str, npt.NDArray]) -> None:
    names = list(columns)
    data = np.column_stack([np.asarray(columns[n], dtype=float) for n in names])
    np.savetxt(filename, data, delimiter=",", header=",".join(names), comments="")


def prepare_dir(path: Path, overwrite: bool) -> Path:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} exists (use --overwrite to replace it)")
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


# ---------------------------------------------------------------------------
# Mapping between hemispheres (requires FreeSurfer's mris_apply_reg)
# ---------------------------------------------------------------------------


def map_hemi_file(src: os.PathLike, trg: os.PathLike, to_hemi: str) -> None:
    """Map an fsaverage overlay to the other hemisphere via fsaverage_sym.
    Multi-frame overlays are mapped frame by frame.
    """
    fsav = fsaverage_dir()
    cmd = [
        "mris_apply_reg",
        "--src", str(src),
        "--trg", str(trg),
        "--streg",
        str(fsav / "xhemi" / "surf" / f"{to_hemi}.fsaverage_sym.sphere.reg"),
        str(fsav / "surf" / f"{to_hemi}.fsaverage_sym.sphere.reg"),
    ]  # fmt: skip
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"mris_apply_reg failed for {src}:\n{result.stdout}\n{result.stderr}"
        )


def map_hemi_array(data: npt.NDArray, to_hemi: str) -> npt.NDArray:
    """Map an fsaverage overlay array, (n_vertices,) or (n_vertices, n_frames),
    to the other hemisphere.
    """
    data = np.asarray(data)
    with tempfile.TemporaryDirectory() as d:
        src, trg = Path(d) / "src.mgh", Path(d) / "trg.mgh"
        frames = data.reshape(data.shape[0], 1, 1, -1) if data.ndim > 1 else data
        save_overlay(frames, src)
        map_hemi_file(src, trg, to_hemi)
        return nib.load(trg).get_fdata().reshape(data.shape)


class FsaverageOverlayWriter:
    """Save overlays that live on fsaverage of `hemi`. For right hemispheres,
    `finalize` additionally maps every saved overlay to the left hemisphere
    (as RH_ON_LH files, see `lh_fsaverage_name`).
    """

    def __init__(self, hemi: str, chunk_size: int = 50):
        self.hemi = hemi
        self.chunk_size = chunk_size
        self._saved = []

    def save(self, data: npt.NDArray, out_dir: Path, name: str) -> None:
        save_overlay(data, out_dir / fsaverage_name(self.hemi, name))
        self._saved.append((out_dir, name))

    def finalize(self) -> None:
        if self.hemi == "lh":
            return
        print(f"  Mapping {len(self._saved)} overlays from rh to lh")
        for i in range(0, len(self._saved), self.chunk_size):
            chunk = self._saved[i : i + self.chunk_size]
            data = np.stack(
                [load_overlay(d / fsaverage_name(self.hemi, n)) for d, n in chunk], 1
            )
            data = map_hemi_array(data, "lh")
            for (d, n), x in zip(chunk, data.T):
                save_overlay(x, d / lh_fsaverage_name(self.hemi, n))
        self._saved = []


# ---------------------------------------------------------------------------
# Surfaces
# ---------------------------------------------------------------------------


def load_subject_hemisphere(
    subject_dir: os.PathLike,
    hemi: str,
    sphere_reg: str,
    surf_smooth: int,
    fsaverage_reg: str,
    inf: str | None = "inf",
) -> tuple[Hemisphere, Hemisphere]:
    """Load white, pial and infra-supra (`inf`, if not None) surfaces of a
    subject, Taubin smooth them, and set up resampling from subject to
    fsaverage (`surf.registration.resample`).

    If `sphere_reg` is None, the registration is not loaded and the fsaverage
    hemisphere is None. Returns the subject and fsaverage hemispheres.
    """
    surf = Hemisphere.from_freesurfer_subject_dir(
        subject_dir, hemi, inf=inf, registration=sphere_reg
    )
    for s in (surf.white, surf.pial, surf.inf):
        if s is None or surf_smooth == 0:
            continue
        s.smooth_taubin(a=TAUBIN_A, b=TAUBIN_B, n_iter=surf_smooth, inplace=True)

    if sphere_reg is None:  # no mapping to fsaverage
        return surf, None
    fsavg = Hemisphere.from_freesurfer_subject_dir(
        "fsaverage", hemi, registration=fsaverage_reg
    )
    surf.registration.set_projection(fsavg.registration.vertices)
    return surf, fsavg


def predict_border(
    surf: Hemisphere, fsavg: Hemisphere, params: npt.NDArray, model: str, curv_smooth: int
) -> npt.NDArray:
    """Place the infra-supra border on `surf` using a border model.

    `params` is either a scalar (global fraction) or defined per vertex of
    `fsavg` (the fsaverage hemisphere with the same `name` as `surf`), in
    which case it is resampled to `surf` via the spherical registrations.
    `model` is a cortech infra-supra model name, i.e., it contains
    `equivolume`, `equidistance` or `linear`. Returns the border vertices.
    """
    fsavg.registration.set_projection(surf.registration.vertices)
    params = np.asarray(params)
    if params.size > 1:  # parameters per fsaverage vertex
        params = fsavg.registration.resample(params).squeeze()
    surf.infra_supra_model = {model: params}
    return surf.fit_infra_supra_border(curv_args={"smooth_iter": curv_smooth})[model]


def load_fitted_model(models_dir: Path, model: str, hemi: str) -> npt.NDArray:
    """Load a final model written by fit_layer_models.py on fsaverage `hemi`.

    `model` is `linear_model`, `<equivolume|equidistance>` (the local,
    neighborhood model), or `<equivolume|equidistance>.global`.
    """
    method, _, variant = model.partition(".")
    d = models_dir / method
    if method == "linear_model" and not variant:
        return np.stack(
            [load_overlay(d / f"{hemi}.{p}.linear_model.mgh") for p in LINEAR_MODEL_PARAMETERS], 1
        )
    if method in SWEEP_METHODS and not variant:
        return load_overlay(d / f"{hemi}.{method}.neighbor.frac.mgh")
    if method in SWEEP_METHODS and variant == "global":
        return np.loadtxt(d / "global_fraction.csv")
    raise ValueError(f"Unknown model {model}")


# Model names (as used by load_fitted_model) that have a packaged model
PACKAGED_MODELS = (
    "equidistance.global",
    "equivolume.global",
    "equidistance",
    "equivolume",
    "linear_model",
)


def _packaged_model_key(model: str) -> tuple[str, str]:
    method, _, variant = model.partition(".")
    if model not in PACKAGED_MODELS:
        raise ValueError(f"No packaged model {model} (available: {', '.join(PACKAGED_MODELS)})")
    return method, "global" if variant == "global" else "local"


def load_packaged_model(model: str, hemi: str, registration: str) -> npt.NDArray:
    """Load a model shipped with cortech (cortech/models/<method>/<registration>)
    on fsaverage `hemi`, in the same form as `load_fitted_model`.

    `model` is named as in `load_fitted_model` and `registration` is
    `spherical` (sphere.reg) or `josa` (josa.sphere.reg).
    """
    from cortech.models.model_utils import load_model

    method, local = _packaged_model_key(model)
    params = load_model(method, local, hemi, registration=registration)[f"{method}_{local}"]
    return np.asarray(params).squeeze()  # global fraction as a scalar


def packaged_model_smoothing(model: str, registration: str) -> tuple[int, int]:
    """Surface (Taubin iterations) and curvature smoothing that a packaged
    model has to be applied with (from cortech/bin/fit_layers.py)."""
    from cortech.bin.fit_layers import CURVATURE_SMOOTHING, SURFACE_SMOOTHING

    if (SURFACE_SMOOTHING["a"], SURFACE_SMOOTHING["b"]) != (TAUBIN_A, TAUBIN_B):
        raise ValueError("Taubin step sizes in cortech/bin/fit_layers.py differ from common.py")
    method, local = _packaged_model_key(model)
    return SURFACE_SMOOTHING["n_iter"], CURVATURE_SMOOTHING[(method, local, registration)]


# ---------------------------------------------------------------------------
# Model sources: where border models and their smoothing come from
# ---------------------------------------------------------------------------

REGISTRATION_FILES = {"spherical": "sphere.reg", "josa": "josa.sphere.reg"}
# Model names in best_models.csv (sweep_smoothing.py) of the names used here
BEST_MODELS_NAMES = {
    "linear_model": "linear_model",
    **{m: f"{m}.local" for m in SWEEP_METHODS},
    **{f"{m}.global": f"{m}.global" for m in SWEEP_METHODS},
}


def _read_fit_config(models_dir: Path) -> dict:
    filename = Path(models_dir) / "fit_config.json"
    if not filename.exists():
        raise FileNotFoundError(f"{filename} not found. Is {models_dir} the output of fit_layer_models.py?")
    with open(filename) as f:
        return json.load(f)


def model_source(
    models_dir: os.PathLike | None = None,
    best_models: os.PathLike | None = None,
    loo_models_dir: os.PathLike | None = None,
    registration: str = "spherical",
) -> dict:
    """Describe where border models (and the smoothing they are applied with)
    come from. At most one of the arguments other than `registration` may be
    given:

    - nothing: the models shipped with cortech (`registration`), with the
      smoothing in cortech/bin/fit_layers.py.
    - `models_dir`: final models of fit_layer_models.py, with the smoothing
      of its processing run.
    - `best_models`: best_models.csv of sweep_smoothing.py, i.e., each model
      from its selected run, with that run's smoothing.
    - `loo_models_dir`: as `models_dir`, but a subject that was used in the
      fit gets the model fitted without it where fit_layer_models.py saved
      one (see `load_source_model`).

    Returns a dict that is passed to the other `*source*` functions.
    """
    given = [x is not None for x in (models_dir, best_models, loo_models_dir)]
    if sum(given) > 1:
        raise ValueError("Specify at most one of models_dir, best_models, and loo_models_dir")
    if models_dir is not None or loo_models_dir is not None:
        d = Path(models_dir if models_dir is not None else loo_models_dir).resolve()
        fit_config = _read_fit_config(d)
        return dict(
            kind="fitted",
            dir=d,
            config=fit_config["processing"],
            loo=loo_models_dir is not None,
            samples=[(s["subject"], s["hemi"]) for s in fit_config.get("samples", [])],
        )
    if best_models is not None:
        best_models = Path(best_models).resolve()
        with open(best_models) as f:
            rows = list(csv.DictReader(f))
        models = {}
        for r in rows:
            d = Path(r["models_dir"])
            if not d.is_absolute():
                d = best_models.parent / d
            models[r["model"]] = dict(
                dir=d, surf_smooth=int(float(r["surf_smooth"])), curv_smooth=int(float(r["curv_smooth"]))
            )
        processing = [_read_fit_config(m["dir"])["processing"] for m in models.values()]
        sphere_regs = {p["sphere_reg"] for p in processing}
        if len(sphere_regs) != 1:
            raise ValueError(f"The models in {best_models} use different registrations: {sphere_regs}")
        return dict(
            kind="best",
            file=best_models,
            models=models,
            sphere_reg=sphere_regs.pop(),
            subjects_dir=processing[0]["subjects_dir"] if processing else None,
        )
    if registration not in REGISTRATION_FILES:
        raise ValueError(f"Unknown registration {registration} (available: {list(REGISTRATION_FILES)})")
    return dict(kind="packaged", registration=registration)


def source_models(source: dict) -> list[str]:
    """Models available from a source (named as in `load_fitted_model`)."""
    if source["kind"] == "best":
        return [m for m, b in BEST_MODELS_NAMES.items() if b in source["models"]]
    return list(PACKAGED_MODELS)


def check_source_models(source: dict, models: list[str]) -> None:
    unknown = [m for m in models if m != "inf" and m not in source_models(source)]
    if unknown:
        raise ValueError(
            f"No {source['kind']} model for {unknown} (available: {source_models(source)} and inf)"
        )


def source_sphere_reg(source: dict) -> str:
    """Registration file (surf/?h.<sphere_reg>) the models are applied with."""
    if source["kind"] == "fitted":
        return source["config"]["sphere_reg"]
    if source["kind"] == "best":
        return source["sphere_reg"]
    return REGISTRATION_FILES[source["registration"]]


def source_smoothing(source: dict, model: str) -> tuple[int, int]:
    """Surface (Taubin iterations) and curvature smoothing that `model` has
    to be applied with."""
    if source["kind"] == "fitted":
        return source["config"]["surf_smooth"], source["config"]["curv_smooth"]
    if source["kind"] == "best":
        m = source["models"][BEST_MODELS_NAMES[model]]
        return m["surf_smooth"], m["curv_smooth"]
    return packaged_model_smoothing(model, source["registration"])


def source_surf_smooth(source: dict, models: list[str]) -> int:
    """The surface smoothing shared by `models` (an error if they differ, as
    all borders of a hemisphere are placed on the same surfaces)."""
    models = [m for m in models if m != "inf"] or [source_models(source)[0]]
    values = {source_smoothing(source, m)[0] for m in models}
    if len(values) != 1:
        raise ValueError(
            f"The models {models} were fitted with different surface smoothing ({sorted(values)}); "
            "run them separately"
        )
    return values.pop()


def load_source_model(
    source: dict, model: str, hemi: str, subject: str | None = None
) -> tuple[npt.NDArray, int, bool]:
    """Parameters of `model` on fsaverage `hemi` and the curvature smoothing
    it is applied with. The last value is True if the model was fitted
    without `subject` (leave-one-out), which only happens for
    `kind == "fitted"` sources created with `loo_models_dir`.

    fit_layer_models.py saves leave-one-out models of `linear_model`
    (lh.<parameter>.loo.<subject>.<hemi>.mgh, on lh of fsaverage, so rh is
    mapped back with mris_apply_reg) and of the global models
    (global_fraction_loo.csv), but not of the local equivolume and
    equidistance models, which are therefore always the final (in-sample)
    models.
    """
    curv_smooth = source_smoothing(source, model)[1]
    if source["kind"] == "packaged":
        return load_packaged_model(model, hemi, source["registration"]), curv_smooth, False
    if source["kind"] == "best":
        d = source["models"][BEST_MODELS_NAMES[model]]["dir"]
        return load_fitted_model(d, model, hemi), curv_smooth, False

    d = source["dir"]
    if source["loo"] and subject is not None and (subject, hemi) in source["samples"]:
        method, _, variant = model.partition(".")
        if method == "linear_model":
            files = [d / method / f"lh.{p}.loo.{subject}.{hemi}.mgh" for p in LINEAR_MODEL_PARAMETERS]
            if all(f.exists() for f in files):
                params = np.stack([load_overlay(f) for f in files], 1)
                if hemi == "rh":
                    params = map_hemi_array(params, "rh")
                return params, curv_smooth, True
        elif variant == "global" and (d / method / "global_fraction_loo.csv").exists():
            with open(d / method / "global_fraction_loo.csv") as f:
                for r in csv.DictReader(f):
                    if (r["left_out_subject"], r["hemi"]) == (subject, hemi):
                        return np.asarray(float(r["fraction"])), curv_smooth, True
    return load_fitted_model(d, model, hemi), curv_smooth, False


def border_fraction(white: npt.NDArray, border: npt.NDArray, pial: npt.NDArray):
    """Fraction of the border projected onto the WM-pial line (per vertex)
    and the distance of the border from the line."""
    line = pial - white
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = ((border - white) * line).sum(1) / (line**2).sum(1)
    off_line = np.linalg.norm(border - (white + frac[:, None] * line), axis=1)
    return frac, off_line


def freesurfer_thickness(
    surf: Hemisphere, inner: npt.NDArray, outer: npt.NDArray
) -> npt.NDArray:
    """FreeSurfer-style thickness between two sets of vertices sharing the
    topology of `surf` (e.g., white -> inf)."""
    h = Hemisphere(surf.name, surf.white.new(inner), surf.pial.new(outer))
    return h.compute_freesurfer_thickness()


# ---------------------------------------------------------------------------
# Run configuration
# ---------------------------------------------------------------------------


def cortech_version() -> str:
    """Git commit of the cortech checkout these scripts live in."""
    repo = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return commit + ("-dirty" if dirty else "")


def to_json(x):
    """Make `x` JSON serialisable (paths to strings, tuples to lists)."""
    if isinstance(x, dict):
        return {str(k): to_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_json(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, np.generic):
        return x.item()
    return x


def write_config(filename: os.PathLike, config: dict) -> None:
    config = dict(
        config,
        cortech_version=cortech_version(),
        created=datetime.datetime.now().isoformat(timespec="seconds"),
    )
    with open(filename, "w") as f:
        json.dump(to_json(config), f, indent=2)


def read_config(processed_dir: Path) -> dict:
    filename = processed_dir / CONFIG_NAME
    if not filename.exists():
        raise FileNotFoundError(
            f"{filename} not found. Is {processed_dir} the output of "
            "process_exvivo_data.py (and did it finish)?"
        )
    with open(filename) as f:
        return json.load(f)
