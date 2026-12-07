"""Read-only checks of the sealed execution environment."""

import importlib
import json
import platform
import shutil
import sys
from pathlib import Path

from .registry import ROOT, sha, verify

CPU_PYTHON = "/root/autodl-tmp/gsdeploy-assets/envs/pwas-paper-baselines/bin/python"


def doctor(stage="I"):
    checks = []

    def check(name, action):
        try:
            detail = action()
            checks.append(dict(name=name, status="PASS", detail=detail))
        except Exception as exc:
            checks.append(dict(name=name, status="FAIL", detail=str(exc)))

    check("source_and_input_seals", verify)
    check(
        "frozen_v6_environment",
        lambda: importlib.import_module(
            "tools.unified_predictor_20261202.registry"
        ).verify(),
    )
    check(
        "GS-KGS_import",
        lambda: importlib.import_module(
            "gsdeploy.algorithms.gs_kgs.runtime"
        ).run_kgs.__module__,
    )
    check(
        "GS-PGS_import",
        lambda: importlib.import_module(
            "gsdeploy.algorithms.gs_pgs.policy"
        ).Policy.__module__,
    )
    if stage == "II":

        def native():
            admission = json.loads(
                (
                    ROOT
                    / "gsdeploy_gpu_temporal_repeats_20261206/native-admission.json"
                ).read_text()
            )
            missing = []
            for model, definition in admission["definitions"].items():
                for key in ("python", "spec", "cwd"):
                    if not Path(definition[key]).exists():
                        missing.append(f"{model}.{key}: {definition[key]}")
            if missing:
                raise RuntimeError("\n".join(missing))
            # Does not import CUDA/NVML, initialize models or execute workers.
            return "Worker interpreter/spec/cwd paths exist; GPU/model admission still required"

        check("native_worker_paths", native)
        check("native_host_tools", lambda: _host_tools())
    return dict(
        status="FAIL" if any(c["status"] == "FAIL" for c in checks) else "PASS",
        stage=stage,
        python=sys.executable,
        python_version=sys.version,
        platform=platform.platform(),
        expected_cpu_python=CPU_PYTHON,
        checks=checks,
        new_experiments=0,
        new_predictions=0,
        gpu_initialized=False,
    )


def _host_tools():
    tools = {name: shutil.which(name) for name in ("g++", "nvidia-smi")}
    if not all(tools.values()):
        raise RuntimeError("Missing native host tools: " + str(tools))
    return tools
