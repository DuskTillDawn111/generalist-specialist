"""Load the exact GPU Ours policy; native output relocation is I/O only."""

import shutil
from pathlib import Path
from types import FunctionType
from .registry import ROOT, verify, fresh_output

BATCH = ROOT / "gsdeploy_gpu_temporal_repeats_20261206"


def load_policy_class():
    verify()
    from gsdeploy.algorithms.gs_pgs.policy import Policy

    return Policy


def policy(dataset):
    if dataset not in ("MAF1", "MAF2"):
        raise ValueError("This sealed native adapter supports only MAF1 and MAF2")
    return load_policy_class()(dataset, "Ours", horizon=900000)


def run(job):
    if set(job) != {"dataset", "output"} or job["dataset"] not in ("MAF1", "MAF2"):
        raise ValueError("Stage II job requires dataset (MAF1/MAF2) and fresh output")
    before = verify()
    load_policy_class()
    from .gpu import service as module
    from tools.unified_predictor_20261202.registry import verify as verify_v6

    verify_v6()
    dest = fresh_output(job["output"])
    # run() reads these inputs through OUT; Policy/Group retain the sealed input
    # paths. Copy identical bytes so the new service never writes into history.
    for name in (
        "samples.json",
        "protocol.json",
        "native-admission.json",
        "inputs/MAF1.json",
        "inputs/MAF2.json",
        "deployments/MAF1.json",
        "deployments/MAF2.json",
    ):
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(BATCH / name, target)
    temporary = dest / "tmp"
    temporary.mkdir()
    from gsdeploy.profiling.runner import save

    save(dest / "official-selection-before.json", before)

    def check():
        receipt = verify()
        verify_v6()
        if shutil.disk_usage(dest).free <= 2 * 1024**3:
            raise RuntimeError("Native service requires more than 2 GiB free storage")
        return receipt

    def definitions(dataset):
        values = module.definitions(dataset)
        for definition in values.values():
            definition["env"]["TMPDIR"] = str(temporary)
        return values

    # Same code object, unchanged Policy/select/Live/worker/metric functions.
    # Only output root, temporary-file location and selection verification change.
    namespace = dict(
        module.run.__globals__, OUT=dest, verify=check, definitions=definitions
    )
    native_run = FunctionType(
        module.run.__code__,
        namespace,
        module.run.__name__,
        module.run.__defaults__,
        module.run.__closure__,
    )
    native_run(job["dataset"], "Ours", 1)
    return dict(
        status="COMPLETE",
        output=str(dest),
        algorithm="GS-PGS",
        implementation="Path10-FastView",
        new_stage_I=0,
    )
