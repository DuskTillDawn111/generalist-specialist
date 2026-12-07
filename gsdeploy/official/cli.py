"""Explicit commands for the two selected algorithms and read-only checks."""

import argparse
import json
import os
import sys

from .registry import ROOT, PACKAGE, read, show, verify


def _environment():
    # Set before importing numerical libraries, as in the sealed launchers.
    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    restart = any(os.environ.get(name) != "1" for name in names)
    os.environ.update({name: "1" for name in names})
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    return restart


def _print(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def main(argv=None):
    restart = _environment()
    parser = argparse.ArgumentParser(
        prog="python -m gsdeploy.official",
        description="GSDeploy: GS-KGS deployment + GS-PGS scheduling",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "info", help="Show selected implementations, parameters and evidence scope"
    )
    v = commands.add_parser(
        "verify", help="Check SHA seals and relocated scientific ASTs; no experiments"
    )
    v.add_argument(
        "--history",
        action="store_true",
        help="Also check complete historical delivery bindings",
    )
    d = commands.add_parser(
        "doctor",
        help="Check execution dependencies without predicting or loading models",
    )
    d.add_argument("--stage", choices=["I", "II"], default="I")
    deploy = commands.add_parser(
        "deploy", help="Run one GS-KGS search (256 full evaluations)"
    )
    deploy.add_argument("--requests", type=int, choices=[400, 800, 1600], required=True)
    deploy.add_argument("--pool", choices=["small", "medium", "large"], required=True)
    deploy.add_argument(
        "--seed", type=int, choices=[26120311, 26120312, 26120313], required=True
    )
    deploy.add_argument("--output", required=True)
    schedule = commands.add_parser(
        "schedule",
        help="Run one native GS-PGS GPU service on the sealed fixed deployment",
    )
    schedule.add_argument("--dataset", choices=["MAF1", "MAF2"], required=True)
    schedule.add_argument("--output", required=True)
    b = commands.add_parser(
        "bundle",
        help="Export sources, sealed inputs and evidence dependencies; no execution",
    )
    b.add_argument("--output", required=True)
    b.add_argument(
        "--history",
        action="store_true",
        help="Include all historically bound result files",
    )
    b.add_argument(
        "--cpu-environment",
        action="store_true",
        help="Include the original Python and CPU packages",
    )
    b.add_argument(
        "--plan",
        action="store_true",
        help="Report file count and sizes without writing an archive",
    )
    args = parser.parse_args(argv)
    if restart and args.command in ("deploy", "schedule", "doctor"):
        # The historical gsdeploy package eagerly imports NumPy. Re-exec before
        # any scientific run so BLAS sees the original one-thread environment.
        command = sys.argv[1:] if argv is None else list(argv)
        os.execv(
            sys.executable, [sys.executable, "-B", "-m", "gsdeploy.official", *command]
        )
    if args.command == "info":
        result = show()
    elif args.command == "verify":
        result = verify(history=args.history)
    elif args.command == "doctor":
        from .environment import doctor

        result = doctor(args.stage)
    elif args.command == "deploy":
        from .stage1 import run

        pool = "full" if args.pool == "large" else args.pool
        inputs = read(PACKAGE / "reproduction/inputs.json")[f"{args.requests}/{pool}"]
        result = run(dict(inputs, seed=args.seed, output=args.output))
    elif args.command == "schedule":
        from .stage2 import run

        result = run(dict(dataset=args.dataset, output=args.output))
    else:
        from .bundle import export

        result = export(
            args.output,
            history=args.history,
            environment=args.cpu_environment,
            plan=args.plan,
        )
    _print(result)
    return 1 if result.get("status") == "FAIL" else 0


def legacy_main(stage=None):
    """Compatibility for the three already published *_current.py scripts."""
    _environment()
    parser = argparse.ArgumentParser(
        description="GSDeploy official package; prefer python -m gsdeploy.official"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--show-config", action="store_true")
    group.add_argument("--verify", action="store_true")
    group.add_argument("--verify-history", action="store_true")
    if stage:
        group.add_argument("--job")
    else:
        group.add_argument("--stage-I-job")
        group.add_argument("--stage-II-job")
    args = parser.parse_args()
    if args.show_config:
        result = show()
    elif args.verify or args.verify_history:
        result = verify(history=args.verify_history)
    else:
        selected = stage or ("I" if args.stage_I_job else "II")
        path = args.job if stage else (args.stage_I_job or args.stage_II_job)
        if selected == "I":
            from .stage1 import run
        else:
            from .stage2 import run
        result = run(read(path))
    _print(result)
    return 0
