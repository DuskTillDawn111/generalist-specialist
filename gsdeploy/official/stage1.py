"""Delegate one explicitly requested run to the unchanged sealed GS-KGS."""

from .registry import ROOT, verify, read, fresh_output


def run(job):
    required = {"config", "scene", "seed", "output"}
    if set(job) - required or not required <= set(job):
        raise ValueError("Stage I job requires exactly config, scene, seed, output")
    if type(job["seed"]) is not int:
        raise ValueError("seed must be an integer")
    before = verify()
    from tools.unified_predictor_20261202.registry import verify as verify_v6

    verify_v6()
    from gsdeploy.algorithms.gs_kgs.runtime import run_kgs
    from tools.gs_kgs_candidate_20261203.common import write

    config = read(ROOT / job["config"])
    import gzip, json

    scene_path = ROOT / job["scene"]
    scene = json.loads(
        gzip.decompress(scene_path.read_bytes())
        if scene_path.suffix == ".gz"
        else scene_path.read_bytes()
    )
    dest = fresh_output(job["output"])
    write(dest / "selection-before.json", before)
    # The exact sealed wrapper fixes structure_exploration=True, diversity=False.
    result = run_kgs(config, scene, job["seed"], dest, max_evaluations=256)
    result["official_selection_after"] = verify()
    result["predictor_seal_after"] = verify_v6()
    write(dest / "result.json.gz", result)
    return dict(
        status=result["status"],
        output=str(dest),
        algorithm="GS-KGS",
        full_predictions=result["simulation_calls"],
    )
