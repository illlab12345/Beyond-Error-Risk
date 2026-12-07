"""Run integration tests in an isolated checkout; preserve archived results."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def ignore(directory, names):
    return [n for n in names if n in {'.git','.venv','venv','outputs','__pycache__','.pytest_cache','build','dist'}
            or n.endswith('.egg-info') or n.endswith('.pyc')]


def main():
    env = dict(os.environ, PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8')
    with tempfile.TemporaryDirectory(prefix='r2ctrl-tests-') as temp:
        checkout = Path(temp)/'repository'
        shutil.copytree(ROOT,checkout,ignore=ignore)
        # Editable installations must not redirect imports to the original tree.
        env['PYTHONPATH'] = str(checkout)
        result = subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_*.py'],cwd=checkout,env=env)
        return result.returncode


if __name__=='__main__':
    raise SystemExit(main())
