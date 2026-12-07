"""Selection inspection by default; execution requires an explicit job file."""
import argparse
import json
from .registry import read, show, verify


def main(stage=None):
    parser = argparse.ArgumentParser(description='Official GSDeploy algorithm selection')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--show-config', action='store_true')
    group.add_argument('--verify', action='store_true')
    group.add_argument('--verify-history', action='store_true')
    if stage is None:
        group.add_argument('--stage-I-job')
        group.add_argument('--stage-II-job')
    else:
        group.add_argument('--job')
    args = parser.parse_args()
    if args.show_config:
        result = show()
    elif args.verify or args.verify_history:
        result = verify(history=args.verify_history)
    else:
        selected = stage or ('I' if args.stage_I_job else 'II')
        path = args.job if stage else (args.stage_I_job or args.stage_II_job)
        if selected == 'I':
            from .stage1 import run
        else:
            from .stage2 import run
        result = run(read(path))
    print(json.dumps(result, ensure_ascii=False, indent=2))
