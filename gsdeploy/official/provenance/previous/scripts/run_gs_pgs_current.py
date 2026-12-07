"""Official Stage II: Generalist–Specialist Path-Guided Scheduling."""
import os
import sys
from pathlib import Path
sys.dont_write_bytecode = True
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  PYTHONDONTWRITEBYTECODE='1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from tools.official_algorithms_20261207.cli import main
    main('II')
