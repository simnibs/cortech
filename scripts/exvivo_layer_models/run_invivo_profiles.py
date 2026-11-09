"""Compare the infra-supragranular border models on in vivo data (e.g., HCP)
with T1w/T2w intensity profiles.

For each subject:

1. compute_t1w_t2w.py: bias-corrected T1w/T2w ratio volume
   (in <out>/t1w_t2w/<subject>), unless --volume gives an existing volume.
2. border_aligned_profiles.py: borders predicted by the models (by default
   the models shipped with cortech; --profile-args "--models-dir <dir>" for
   fitted models), profiles, metrics, and maps on fsaverage
   (in <out>/profiles/<subject>).

and finally group_profiles.py on all subjects (in <out>/group).

Finished steps are skipped, so an interrupted run is resumed by rerunning
the command. Logs are written to <out>/logs.

Subjects are FreeSurfer subject folders in `subjects_dir` (folders with
surf/lh.white, except fsaverage*), or with --hcp, HCP subject folders
(<subjects_dir>/<subject>/T1w/<subject>).

Example (HCP, using the T1w/T2w computed by the HCP pipelines instead):

    python run_invivo_profiles.py $HCP $OUT --hcp --n-jobs 8 \\
        --volume "{subjects_dir}/{subject}/T1w/T1wDividedByT2w.nii.gz"
"""

import argparse
import json
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


def find_subjects(subjects_dir: Path, hcp: bool) -> list[str]:
    def is_subject(d: Path) -> bool:
        fs_dir = d / "T1w" / d.name if hcp else d
        return (fs_dir / "surf" / "lh.white").exists() or (fs_dir / "surf" / "rh.white").exists()

    return sorted(d.name for d in subjects_dir.iterdir() if d.is_dir() and "fsaverage" not in d.name and is_subject(d))


def freesurfer_dir(subjects_dir: Path, subject: str, hcp: bool) -> Path:
    return subjects_dir / subject / "T1w" / subject if hcp else subjects_dir / subject


def run_step(cmd: list, log: Path) -> None:
    cmd = [str(c) for c in cmd]
    with open(log, "w") as f:
        f.write(shlex.join(cmd) + "\n\n")
        f.flush()
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=SCRIPT_DIR)
    if result.returncode != 0:
        raise RuntimeError(f"failed, see {log}")


def process_subject(subject: str, args) -> str:
    fs_dir = freesurfer_dir(args.subjects_dir, subject, args.hcp)
    logs = args.out / "logs"

    if args.volume is not None:
        volume = Path(args.volume.format(subjects_dir=args.subjects_dir, subject=subject, fs_dir=fs_dir))
        if not volume.exists():
            raise FileNotFoundError(f"{volume} not found")
    else:
        ratio_dir = args.out / "t1w_t2w" / subject
        config = ratio_dir / "t1w_t2w_config.json"
        if args.overwrite or not config.exists():
            run_step(
                [sys.executable, "compute_t1w_t2w.py", fs_dir, ratio_dir, "--overwrite", *shlex.split(args.ratio_args)],
                logs / f"{subject}.t1w_t2w.log",
            )
        with open(config) as f:
            volume = Path(json.load(f)["volume"])

    profile_dir = args.out / "profiles" / subject
    if args.overwrite or not (profile_dir / "metrics.csv").exists():
        run_step(
            [
                sys.executable, "border_aligned_profiles.py",
                "--subjects-dir", fs_dir.parent,
                "--subject", subject,
                "--volume", volume,
                "--out", profile_dir,
                "--overwrite",
                *shlex.split(args.profile_args),
            ],  # fmt: skip
            logs / f"{subject}.profiles.log",
        )
    return subject


def main(args):
    args.subjects_dir = args.subjects_dir.resolve()
    args.out = args.out.resolve()
    subjects = args.subjects if args.subjects is not None else find_subjects(args.subjects_dir, args.hcp)
    if not subjects:
        raise FileNotFoundError(f"No subjects found in {args.subjects_dir}")
    (args.out / "logs").mkdir(parents=True, exist_ok=True)
    print(f"Processing {len(subjects)} subjects with {args.n_jobs} jobs")

    failed = {}
    with ThreadPoolExecutor(args.n_jobs) as pool:
        futures = {pool.submit(process_subject, s, args): s for s in subjects}
        for i, future in enumerate(as_completed(futures), 1):
            subject = futures[future]
            try:
                future.result()
                print(f"[{i}/{len(subjects)}] {subject} done")
            except Exception as e:
                failed[subject] = str(e)
                print(f"[{i}/{len(subjects)}] {subject} {e}")

    if failed:
        print(f"{len(failed)} subjects failed: {', '.join(failed)}")
    done = [s for s in subjects if s not in failed]
    if not done:
        raise RuntimeError("All subjects failed")
    if args.skip_group:
        return
    print("Group analysis")
    cmd = [
        sys.executable, "group_profiles.py", args.out / "profiles",
        "--out", args.out / "group",
        "--subjects", *done,
        "--overwrite",
        *shlex.split(args.group_args),
    ]  # fmt: skip
    subprocess.run([str(c) for c in cmd], cwd=SCRIPT_DIR, check=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("subjects_dir", type=Path, help="FreeSurfer subjects folder, or HCP study folder with --hcp.")
    parser.add_argument("out", type=Path, help="Output folder.")
    parser.add_argument("--hcp", action="store_true", help="HCP layout: FreeSurfer subject folders are <subjects_dir>/<subject>/T1w/<subject>.")
    parser.add_argument("--subjects", nargs="+", help="Subjects (default: all).")
    parser.add_argument(
        "--volume",
        help="Use an existing intensity volume instead of computing T1w/T2w. A template with {subjects_dir}, {subject}, and {fs_dir}.",
    )
    parser.add_argument("--n-jobs", type=int, default=1, help="Subjects processed in parallel (default: %(default)s).")
    parser.add_argument("--ratio-args", default="", help="Extra arguments of compute_t1w_t2w.py, e.g., \"--bias-order 2\".")
    parser.add_argument("--profile-args", default="", help="Extra arguments of border_aligned_profiles.py, e.g., \"--models-dir <dir>\".")
    parser.add_argument("--group-args", default="", help="Extra arguments of group_profiles.py, e.g., \"--reference equivolume.global\".")
    parser.add_argument("--skip-group", action="store_true", help="Skip the group analysis.")
    parser.add_argument("--overwrite", action="store_true", help="Redo finished steps.")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
