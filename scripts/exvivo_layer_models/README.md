# Ex vivo layer models

Scripts for fitting the infra-supragranular border models in `cortech/models`
from ex vivo FreeSurfer runs.

1. `process_exvivo_data.py` maps surface measures of each subject to fsaverage
   and sweeps equivolume/equidistance layer fractions.
2. `fit_layer_models.py` fits the linear, equivolume, and equidistance models
   on the processed data, cross-validates them (leave-one-out), and writes the
   final models.
3. `plot_fsaverage_results.py` plots group thickness, curvature, gradients,
   and the model fits on the inflated fsaverage (optional).
4. `compute_thickness_cov.py` computes and plots the coefficient of variation
   across hemispheres of the layer thicknesses, with and without curvature
   correction (optional).
5. `sweep_smoothing.py` runs 1. and 2. for several amounts of smoothing and
   selects the best setting of each model.
6. `border_aligned_profiles.py` compares border placement methods by
   sampling an intensity volume along WM-border-pial trajectories (optional).
7. In vivo comparison of the models (e.g., HCP), see
   [In vivo model comparison](#in-vivo-model-comparison-t1wt2w-profiles):
   `compute_t1w_t2w.py`, `border_aligned_profiles.py`, `group_profiles.py`,
   and the driver `run_invivo_profiles.py`.
8. `curvature_scale_check.py` compares mesh scale, smoothing scale, and the
   curvature predictors of the models across datasets, see
   [Curvature scale across datasets](#curvature-scale-across-datasets).

## Requirements

- cortech installed (e.g., the `cortex` environment). The plotting scripts
  also need `pyvista` and `matplotlib`.
- FreeSurfer: `FREESURFER_HOME` set and `mris_apply_reg` on `PATH`. It is
  used to map between hemispheres via `fsaverage_sym`. All models are fitted
  on lh of fsaverage, with right hemispheres mapped to lh.

Each subject folder in the input folder needs

```
<subject>/surf/?h.{white,pial,inf}      # inf = infra-supragranular border
<subject>/surf/?h.sphere.reg            # or the file given by --sphere-reg
<subject>/surf/?h.{thickness,thickness.inf.pial,thickness.wm.inf}   # --quantities
<subject>/label/?h.aparc.annot
```

Subjects can have one or both hemispheres. Folders whose name contains
`fsaverage` are skipped.

## Usage

Run the scripts from this folder (or give their full path):

```bash
SUBJECTS=/mnt/projects/CORTECH/nobackup/exvivo/derivatives/final_surfaces
OUT=/mnt/projects/CORTECH/nobackup/exvivo/derivatives/exvivo_surface_analysis/surf5_curv20

python process_exvivo_data.py $SUBJECTS $OUT --surf-smooth 5 --curv-smooth 20
python fit_layer_models.py $OUT
python plot_fsaverage_results.py $OUT          # plots in $OUT/plots
python compute_thickness_cov.py $OUT           # results in $OUT/thickness_cov
```

Use `--help` on either script to see all options. The defaults reproduce the
settings the scripts were previously hard-coded with:

| option (process) | default | |
|---|---|---|
| `--surf-smooth` | 5 | Taubin smoothing iterations (a=0.6, b=-0.61) of white, pial, inf |
| `--curv-smooth` | 20 | smoothing iterations of the curvature estimates |
| `--sphere-reg` | `sphere.reg` | registration to fsaverage, e.g. `josa.sphere.reg` |
| `--frac-min/--frac-max/--n-fracs` | 0.2/0.8/61 | layer fractions in the sweep |
| `--quantities` | thickness thickness.inf.pial thickness.wm.inf | morphometry mapped to fsaverage |
| `--skip-gradients` | off | skip surface gradients (not used by the fits, slow) |

| option (fit) | default | |
|---|---|---|
| `--neighborhood-size` | 1 | k-ring neighborhood for the local fits (0 = vertex only) |
| `--models` | all | any of `linear_model equivolume equidistance` |
| `--subjects` | all | subset of the processed subjects |
| `--target` | `thickness.wm.inf` | linear model: thickness below the border |
| `--thickness` | `thickness_cortex` | linear model: total thickness |
| `--curvature-surface` | `avg` | linear model: curvatures used as predictors |

| option (plot) | default | |
|---|---|---|
| `--models-dir` | `<processed>/models_neighborhood_1` | fit to plot (skipped if missing) |
| `--out-dir` | `<processed>/plots` | |
| `--subjects` | all | subset of the processed subjects |

| option (CoV) | default | |
|---|---|---|
| `--curvature-surface` | `inf` | surface whose mean curvature is regressed out |
| `--curv-smooth` | 10 | smoothing iterations of that mean curvature |
| `--out-dir` | `<processed>/thickness_cov` | |
| `--subjects` | all | subset of the processed subjects |

The other scripts read the subjects folder, smoothing, registration, and
fraction grid from the processing output, so these only need to be set once.
`compute_thickness_cov.py` recomputes the thicknesses in subject space (the
curvature correction is done per hemisphere before mapping to fsaverage) with
the same surface smoothing and registration, so its uncorrected maps equal
`group/all.on.lh.thickness_<cortex|inf|sup>.mean.mgh`.

### Parameter sweeps

`sweep_smoothing.py` runs processing and fitting for several amounts of
smoothing (by default surface smoothing 5 and curvature smoothing 0, 5, 10,
15, 20, neighborhood size 1) and selects the setting with the lowest
cross-validation error for each model (linear model, local and global
equivolume, local and global equidistance):

```bash
python sweep_smoothing.py $SUBJECTS $ANALYSIS
python sweep_smoothing.py $SUBJECTS $ANALYSIS --surf-smooth 0 5 10 --curv-smooth 0 20 --neighborhood-sizes 1 2
```

Each processing run goes in `$ANALYSIS/surf<S>_curv<C>` and each fit in its
`models_neighborhood_<k>` subfolder. Finished runs are skipped, so an
interrupted sweep is resumed by rerunning the command (`--overwrite` redoes
everything). Other options of the two scripts can be passed with
`--process-args` and `--fit-args`, e.g., `--process-args "--n-fracs 31"`.
Outputs:

- `sweep_summary.csv`: cross-validation error of every model and setting.
- `best_models.csv`: the selected setting of each model. A model must be
  applied with the curvature smoothing it was fitted with (`curv_smooth`).
  The cross-validation error of the selected setting is slightly
  optimistic, as the same errors are used for the selection, so
  `selection_corrected_error` gives an approximately corrected error (the
  setting is selected for each left out hemisphere without its own error;
  see the script's docstring). `selection_agreement` is how often that
  per-hemisphere selection agrees with the overall one.
- `best_models/<method>/`: the final models of the selected settings, in the
  layout of `cortech/models/<method>/<spherical|josa>/`.

Gradients are skipped in the sweep unless `--gradients` is given. Single runs
of the other scripts do not overwrite existing output folders unless
`--overwrite` is given.

## Reproducibility

- `<out>/processing_config.json` stores all processing parameters, the
  subjects/hemispheres that were processed, and the cortech git commit
  (`-dirty` if there were uncommitted changes).
- `<out>/models_neighborhood_<k>/fit_config.json` stores the fitting
  parameters together with the processing config.

To reproduce a run, check out the recorded commit and rerun with the recorded
parameters.

## Outputs

### Processing (`<out>/`)

Per subject, `<out>/<subject>/`:

- `?h.<name>.fsaverage.mgh`: morphometry (`thickness`, ...), curvatures
  (`<k1|k2|H|K>.<white|pial|inf|avg>`), and FreeSurfer-style thicknesses
  (`thickness_cortex` white-pial, `thickness_inf` white-inf, `thickness_sup`
  inf-pial) on fsaverage.
- `?h.cortical_measures.csv`: mean/std of the morphometry per aparc region.
- `<equivolume|equidistance>/`: the sweep. For each fraction `f`:
  the layer surface `?h.inf.<method>.<f>`, and
  `?h.<infsup_distance_error|inf_thickness|sup_thickness>.<method>.<f>[.fsaverage].mgh`
  (distance from the predicted to the true border, and the thicknesses below
  and above the predicted border). `?h.<method>_errors.csv` gives the best
  fraction per aparc region.
- `?h.<measure>.gradient.<magnitude|0|1>[.<surface>][.fsaverage].mgh`:
  surface gradients (unless `--skip-gradients`).
- For right hemispheres, every fsaverage overlay also has an
  `rh-on-lh.<name>.fsaverage.mgh` version mapped to lh.

`<out>/group/`: mean and std over subjects of each fsaverage overlay, per
hemisphere (`lh.`, `rh.`) and for all subjects on lh (`all.on.lh.`).

### Fitting (`<out>/models_neighborhood_<k>/`)

- `cv_summary.csv`: mean absolute cross-validation error (mm) of the infra
  thickness for every model. `cv_errors.csv` gives the error of each left
  out hemisphere (mean over fsaverage vertices); its mean over hemispheres is
  the error in `cv_summary.csv`.
- `linear_model/`: final model `?h.<intercept|beta_k1|beta_k2|beta_k1k2>.linear_model.mgh`.
- `equivolume/`, `equidistance/`: final local model `?h.<method>.neighbor.frac.mgh`
  and global model `global_fraction.csv`. `global_fraction_loo.csv` gives the
  global fraction in each cross-validation fold.
- Cross-validation, per left-out subject: `?h.error.<subject>.<model>.mgh`
  (subject space) and `<lh|rh-on-lh>.error.<subject>.<model>.fsaverage.mgh`, and
  `lh.abs.average.error.<model>.mgh` (mean absolute error over subjects).
  `<model>` is `linear_model` or `<method>.<neighbors|per.vertex|regions|global>`.
  `lh.abs.average.error.linear_model.fsaverage_prediction.mgh` is the error
  when the linear model is evaluated directly on fsaverage. Leave-one-out
  coefficients are saved as `lh.<parameter>.loo.<subject>.<hemi>.mgh`.

### Plots (`<out>/plots/`)

PNGs of the inflated lh of fsaverage with a histogram, named
`<mean|std>_<quantity>.png` for group maps over hemispheres (thickness,
infra/supra fraction, curvatures `<H|K|k1|k2|shape_index>_<inf|wm_pial>`,
gradient magnitudes), `corr_<infra|supra>_thickness_<curvature>_inf.png`
(correlation over hemispheres of layer thickness and absolute curvature),
`<equidistance|equivolume>_<global|neighbors>_abs_error.png`,
`<method>_neighbor_fraction.png`, `linear_model_<abs_error|parameter>.png`,
and `fsaverage_avg_<sulc|curv>.png`. `plot_config.json` records the inputs.

### Thickness CoV (`<out>/thickness_cov/`)

`lh.<mean|cov>_<cortical|infra|supra>_thickness[_corrected].mgh` and PNGs of
the same name, `cov_histograms.png`, and `summary.csv` (mean over cortex
vertices of every map and median CoV). `cov_config.json` records the inputs.

### Border-aligned intensity profiles

`border_aligned_profiles.py` samples an intensity volume (qT1, R1, T2*, ...,
registered to the scanner space of the surfaces) of one subject along
WM-border-pial trajectories for each border method, and measures how well
each border keeps laminar intensity features aligned across gyri and sulci
(see the script's docstring for the method). By default, the borders are
predicted with the models shipped with cortech (`cortech/models`,
`--registration spherical|josa`, with the smoothing in
`cortech/bin/fit_layers.py`). With `--models-dir`, they are predicted with
fitted models (as in the cross-validation, including the surface
smoothing), and with `--from-files` they are read from
`surf/?h.inf.<method>`. `--best-models <sweep>/best_models.csv` applies the
models selected by `sweep_smoothing.py`, each with its own curvature
smoothing (they must share the surface smoothing):

```bash
python border_aligned_profiles.py --subject <sub> --volume <sub>/mri/qT1.nii.gz \
    --models-dir $OUT/models_neighborhood_1 \
    --methods inf equidistance equivolume linear_model --out $OUT/profiles/<sub>
```

`inf` is the true border (`surf/?h.inf`). The model methods are
`equidistance.global`, `equivolume.global`, `equidistance`, `equivolume`
(local), and `linear_model` (default: all).

**Ex vivo ground truth.** With `--models-dir`, subjects that were used to fit
the models are evaluated in-sample (all 15 ex vivo hemispheres for the
final models). `--loo-models-dir <fit>` instead uses, for these subjects,
the leave-one-out models that `fit_layer_models.py` saves during
cross-validation. These exist for `linear_model`
(`linear_model/lh.<parameter>.loo.<subject>.<hemi>.mgh`) and the global
models (`global_fraction_loo.csv`), but not for the local `equivolume` and
`equidistance` models, which therefore stay in-sample (a message is
printed, and `leave_one_out` in `border_diagnostics.csv` records it per
method). Any intensity volume in the subject's scanner space can be used:

```bash
python border_aligned_profiles.py --subject <sub> --volume <volume in scanner space> \
    --loo-models-dir $OUT/models_neighborhood_1 \
    --methods inf equidistance.global equivolume.global equidistance equivolume linear_model \
    --out $OUT/profiles/<sub>
```

Options of the metrics (see `--help` and the docstring):

| option | default | |
|---|---|---|
| `--max-shift-normalised` | 0.5 | largest shift searched on the normalised axis |
| `--max-shift-distance` | 1.0 | largest shift searched on the distance axis (mm) |
| `--min-overlap` | 0.6 | only search shifts at which the gyral and sulcal profiles overlap on at least this fraction of the depths valid without a shift |
| `--min-peak-contrast` | 0.001 | the shift is NaN if the correlation varies less than this over the searched shifts (featureless profiles) |
| `--curv-quantile-scope` | `cortex` | gyral/sulcal quantiles over the whole cortex or (`region`) within each region |

Before these options, shifts up to half the profile length (1.5 mm, 0.9)
were searched with no overlap requirement; `--max-shift-distance 1.5
--max-shift-normalised 1 --min-overlap 0 --min-peak-contrast 0` reproduces
that. Outputs in `--out`:

- `metrics.csv`: long format (hemi, method, axis, region, metric, value) for
  the normalised and distance axes and the whole cortex and each parcel of
  `--annot`:
  - `gyral_sulcal_shift` (positive = features deeper in gyri),
    `gyral_sulcal_corr`, `gyral_sulcal_rms`, `within_sd`,
    `border_curv_slope`, `profile_curv_slope`, `n_vertices` (as before);
  - `shift_at_bound`: 1 if the shift is at the edge of the searched shifts,
    i.e., a bound rather than an optimum;
  - offset-free (shape) metrics: `gyral_sulcal_shift_shape`,
    `shift_at_bound_shape`, `gyral_sulcal_corr_shape`,
    `gyral_sulcal_rms_shape`, `border_curv_slope_shape`,
    `profile_curv_slope_shape`, computed on the profiles minus each vertex's
    mean on the straight WM-pial line (border independent). The plain
    metrics also reward a border that cancels a depth-uniform,
    curvature-dependent intensity offset (myelin, partial volume, bias);
    these do not;
  - derivative metrics: `gyral_sulcal_rms_deriv`, `border_curv_slope_deriv`,
    `profile_curv_slope_deriv`, on the depth derivative of the profiles
    (also offset-free; units per mm or per normalised unit);
  - `gyral_sulcal_offset`: gyral minus sulcal mean of the WM-pial line
    means, the size of the offset (the same for all methods);
  - `n_gyral`, `n_sulcal`: area fractions of the region in each group.
- `border_diagnostics.csv`: median border fraction on the WM-pial line,
  median/95th percentile distance from the line, and `leave_one_out` (True:
  leave-one-out model, False: in-sample, empty: the subject was not in the
  fit or the source does not say).
- `?h.border_intensity.<method>.mgh`: intensity at the border (subject space).
- `?h.profiles.png`: mean gyral and sulcal profiles on both axes and the
  across-vertex SD for each method.
- `?h.profiles.npz` (with `--save-profiles`): z-scored profiles of the
  vertices in the mask, the axes, curvature, area, gyral/sulcal masks.
- `?h.mean_profiles.npz`: area-weighted mean gyral, sulcal, and all-vertex
  profiles, mean gyral and sulcal shape profiles (`*_shape`), and the
  across-vertex SD of each method (for group averages).
- `fsaverage/` (unless `--skip-fsaverage`; needs FreeSurfer):
  `<lh|rh|rh-on-lh>.<map>.fsaverage.mgh` with the per-vertex maps
  `border_intensity`, `border_z`, `border_z_shape` (border_z minus the
  WM-pial line mean), `border_dz` (depth derivative at the border, distance
  axis, per mm), `infra_mean_z`, `supra_mean_z`, `infra_fraction` (each
  `.<method>`), `cortex_mean`, and `curv`.
- `profiles_config.json`: the parameters of the run.

## In vivo model comparison (T1w/T2w profiles)

In vivo there is no manually placed border, so the models cannot be
cross-validated. Instead, they are compared by how well the border keeps
features of the T1w/T2w (myelin) profiles aligned across gyri and sulci
(`border_aligned_profiles.py`), over a group of subjects. This tests
plausibility and generalisation from ex vivo to in vivo, not accuracy.

```bash
HCP=/path/to/HCP          # <subject>/T1w/<subject> are the FreeSurfer runs
OUT=/path/to/invivo_profiles
python run_invivo_profiles.py $HCP $OUT --hcp --n-jobs 8
```

For each subject, this runs

1. `compute_t1w_t2w.py`: the T1w/T2w ratio on the T1w grid
   (`$OUT/t1w_t2w/<subject>`). It uses HCP's `T1w_acpc_dc_restore` and
   `T2w_acpc_dc_restore` if present, else a FreeSurfer `-T2` run, else
   `--t2` (registered with bbregister). Bias shared by T1w and T2w cancels
   in the ratio, and the residual bias is removed with a low-order
   polynomial fitted to the ratio in white matter (`--bias-order`,
   `--no-bias-correction`). To use HCP's own `T1wDividedByT2w.nii.gz`
   instead, pass `--volume "{subjects_dir}/{subject}/T1w/T1wDividedByT2w.nii.gz"`.
2. `border_aligned_profiles.py` with the packaged models
   (`$OUT/profiles/<subject>`). Use `--profile-args "--models-dir <dir>"` for
   fitted models, or `--profile-args "--registration josa"` if the subjects
   have `?h.josa.sphere.reg`.

and then `group_profiles.py` (`$OUT/group`):

- `summary.csv`: group mean/SD/median of each metric per method, axis,
  and region (subjects are the unit of analysis; hemispheres are averaged),
  and the paired difference from `--reference` (default:
  `equidistance.global`) with Wilcoxon and FDR-corrected p-values.
  `better` gives the direction of a better border for each metric; metrics
  without a direction (`gyral_sulcal_offset`, `n_gyral`, `n_sulcal`,
  `n_vertices`) are not tested. `shift_at_bound(_shape)` is 1 for a subject
  if any of its hemispheres is at the bound, so its mean is the fraction of
  subjects at the bound (printed next to the shift). Non-identifiable
  shifts (NaN) are left out, so `n` can be below the number of subjects.
- `metrics_<axis>.png`, `metrics_<axis>_shape.png`, `mean_profiles.png`:
  whole-cortex metrics per method (original and shape/derivative/bound
  metrics) and group mean gyral/sulcal profiles (with a row of shape
  profiles on the distance axis).
- `fsaverage/lh.<map>.<method>.<mean|sd>.mgh`,
  `lh.<map>.<method>-minus-<reference>.<diff|t>.mgh` (paired over
  subjects), `lh.<border_z|border_z_shape>.<method>.curv_corr.mgh`
  (correlation over hemispheres of the border intensity and curvature; near
  0 for a border that follows the layers), and PNGs of all of these in `fsaverage/plots`
  (same color limits for all methods of a map).

Finished steps are skipped when rerunning. Each script can also be run on
its own (see `--help`). To recompute the profiles of finished subjects with
a newer version of `border_aligned_profiles.py` (e.g., for new metrics),
pass `--overwrite` (this also recomputes T1w/T2w unless `--volume` is
given).

## Curvature scale across datasets

All smoothing of the models is set in iterations (Taubin for the surfaces,
Laplacian for the curvature). On meshes with other edge lengths (e.g., in
vivo 0.7 mm vs ex vivo 120 um), the same iterations smooth over another
distance, so the linear model sees curvatures at another scale.
`curvature_scale_check.py` measures this per hemisphere: mesh scale, the
smoothing kernel width in mm (from smoothed unit impulses; sigma, FWHM, and
c in sigma ~ c sqrt(n_iter)), the curvature predictors exactly as at
prediction time (and with the clipping used in the fit), and the predicted
border fraction of every model against H (and the true border ex vivo):

```bash
python curvature_scale_check.py $OUT/curvature_scale \
    --dataset exvivo $SUBJECTS \
    --dataset hcp $HCP --hcp --subjects-file hcp_subset.txt \
    --dataset haenelt $HAENELT \
    --max-subjects 20 --n-jobs 8 [--best-models $SWEEP/best_models.csv] [--smooth-mm 3]
```

`--subjects-file` and `--hcp` apply to the preceding `--dataset`. The
models are the packaged ones unless `--models-dir` or `--best-models` is
given. Outputs: `hemisphere_stats.csv`, `dataset_summary.csv`,
`fraction_vs_H.csv`, `smoothing_equivalence.csv` (iterations on each
dataset matching each model's smoothing on the reference dataset),
`smooth_mm.csv` (with `--smooth-mm`; reported only, the models still use
iterations), `plots/`, and `config.json`. See the script's docstring for
the definitions.

## Known issues

- Clipping of the linear model's predictors: the fit
  (`fit_layer_models.load_linear_model_data`) clips k1 and k2 at the
  (0.1, 99.9) percentiles, prediction
  (`Hemisphere._predict_linear_model`) at (0.01, 99.9).
- Centring of the predictors: the fit subtracts the mean over fsaverage
  vertices (of each hemisphere's curvature resampled to fsaverage),
  prediction the unweighted mean over the native vertices. The two differ
  when the vertex density varies over the cortex (and include the medial
  wall in different proportions). `curvature_scale_check.py` reports both
  (`pred.<k>.s<s>.offset`, `train_fsaverage.<k>.s<s>.offset`).
- `Surface.curvature` clips the principal curvatures at the (0.1, 99.9)
  percentiles before smoothing, so the predictors are clipped twice at
  prediction time.
- All smoothing is in iterations, so its spatial scale depends on the mesh
  (see above).

### Updating the models in cortech

The final model files use the layout of `cortech/models`, so they can be
copied in directly (`spherical` for `sphere.reg`, `josa` for
`josa.sphere.reg`):

```bash
M=$OUT/models_neighborhood_1
cp $M/linear_model/?h.*.linear_model.mgh                 cortech/models/linear_model/spherical/
cp $M/equivolume/?h.equivolume.neighbor.frac.mgh $M/equivolume/global_fraction.csv     cortech/models/equivolume/spherical/
cp $M/equidistance/?h.equidistance.neighbor.frac.mgh $M/equidistance/global_fraction.csv cortech/models/equidistance/spherical/
```

or, after `sweep_smoothing.py`, copy `$SWEEP/best_models/<method>/*` in the
same way. The models must be applied with the smoothing they were fitted
with, so also update `SURFACE_SMOOTHING` and `CURVATURE_SMOOTHING` in
`cortech/bin/fit_layers.py` (`surf_smooth` and `curv_smooth` in
`best_models.csv`).
