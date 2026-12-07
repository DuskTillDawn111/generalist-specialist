"""Load the exact GPU Ours policy; native output relocation is I/O only."""
import importlib
import shutil
import sys
from pathlib import Path
from types import FunctionType
from .registry import ROOT, verify, fresh_output

BATCH = ROOT / 'gsdeploy_gpu_temporal_repeats_20261206'


def load_policy_class():
    verify()
    final = ROOT / 'gsdeploy_final_temporal_comparison'
    modules = {'policies': BATCH / 'scripts/policies.py',
               'common': final / 'scripts/common.py',
               'light': ROOT / 'gsdeploy_gs_aware_scheduling/scripts/light.py',
               'engine': final / 'aggregation_implementations/engine.py',
               'aggregate': final / 'aggregation_implementations/fast/aggregate.py',
               'path_objective': final / 'implementation/path_objective.py',
               'state_view': final / 'state_view_implementation/state_view.py',
               'optimized_calendar.fast': final / 'optimized_calendar/fast.py',
               'algorithms.retained_gs_aware.policy': final / 'algorithms/retained_gs_aware/policy.py'}
    def check_modules():
        for name, expected in modules.items():
            if name in sys.modules and Path(sys.modules[name].__file__).resolve() != expected.resolve():
                raise RuntimeError('Module collision: ' + name + '; use a fresh process')
    check_modules()
    sys.path.insert(0, str(BATCH / 'scripts'))
    module = importlib.import_module('policies')
    check_modules()
    return module.Policy


def policy(dataset):
    if dataset not in ('MAF1', 'MAF2'):
        raise ValueError('This sealed native adapter supports only MAF1 and MAF2')
    return load_policy_class()(dataset, 'Ours', horizon=900000)


def run(job):
    if set(job) != {'dataset', 'output'} or job['dataset'] not in ('MAF1', 'MAF2'):
        raise ValueError('Stage II job requires dataset (MAF1/MAF2) and fresh output')
    before = verify()
    load_policy_class()
    # Frozen modules use short imports. Reject a preloaded unrelated module.
    for name in ('native', 'live', 'metrics'):
        expected = BATCH / f'scripts/{name}.py'
        if name in sys.modules and Path(sys.modules[name].__file__).resolve() != expected:
            raise RuntimeError('Module collision: ' + name + '; use a fresh process')
    import importlib.util
    spec = importlib.util.spec_from_file_location('_official_gpu_native_run', BATCH / 'scripts/run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ('native', 'live', 'metrics'):
        if Path(sys.modules[name].__file__).resolve() != (BATCH / f'scripts/{name}.py').resolve():
            raise RuntimeError('Wrong frozen native module: ' + name)
    from tools.unified_predictor_20261202.registry import verify as verify_v6
    verify_v6()
    dest = fresh_output(job['output'])
    # run() reads these inputs through OUT; Policy/Group retain the sealed input
    # paths. Copy identical bytes so the new service never writes into history.
    for name in ('samples.json', 'protocol.json', 'native-admission.json',
                 'inputs/MAF1.json', 'inputs/MAF2.json',
                 'deployments/MAF1.json', 'deployments/MAF2.json'):
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(BATCH / name, target)
    temporary = dest / 'tmp'
    temporary.mkdir()
    from gsdeploy.profiling.runner import save
    save(dest / 'official-selection-before.json', before)

    def check():
        receipt = verify()
        verify_v6()
        if shutil.disk_usage(dest).free <= 2 * 1024 ** 3:
            raise RuntimeError('Native service requires more than 2 GiB free storage')
        return receipt

    def definitions(dataset):
        values = module.definitions(dataset)
        for definition in values.values():
            definition['env']['TMPDIR'] = str(temporary)
        return values

    # Same code object, unchanged Policy/select/Live/worker/metric functions.
    # Only output root, temporary-file location and selection verification change.
    namespace = dict(module.run.__globals__, OUT=dest, verify=check,
                     definitions=definitions)
    native_run = FunctionType(module.run.__code__, namespace, module.run.__name__,
                              module.run.__defaults__, module.run.__closure__)
    native_run(job['dataset'], 'Ours', 1)
    return dict(status='COMPLETE', output=str(dest), algorithm='GS-PGS',
                implementation='Path10-FastView', new_stage_I=0)
