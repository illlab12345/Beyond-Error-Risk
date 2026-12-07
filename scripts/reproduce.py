"""Isolated wrapper around the original numerical experiment entry points."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from run_tests import ROOT, ignore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick',action='store_true',help='Smoke run: reduced seeds/permutations; not paper estimates')
    parser.add_argument('--output',type=Path,required=True,help='New/empty destination for regenerated data/results')
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error('Output directory must be empty; archived files are never overwritten')
    out.mkdir(parents=True,exist_ok=True)
    jobs = [['scripts/run_reviewer_experiments.py'],['scripts/run_acceptance_checkpoints.py']]
    if args.quick:
        for job in jobs:
            job.append('--quick')
    else:
        jobs[0] += ['--bootstrap-samples','1000']
        jobs[1] += ['--permutations','50','--bootstrap-samples','2000']
    env = dict(os.environ,PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8')
    with tempfile.TemporaryDirectory(prefix='r2ctrl-reproduce-') as temp:
        checkout = Path(temp)/'repository'
        shutil.copytree(ROOT,checkout,ignore=ignore)
        env['PYTHONPATH'] = str(checkout)
        with (out/'run.log').open('w',encoding='utf-8') as log:
            for job in jobs:
                print('Running: python '+' '.join(job),flush=True)
                process = subprocess.Popen([sys.executable,*job],cwd=checkout,env=env,stdout=log,stderr=subprocess.STDOUT)
                code = process.wait()
                if code:
                    raise SystemExit(f'Experiment failed ({code}); see {out / "run.log"}')
        for folder in ['data','results']:
            shutil.copytree(checkout/folder,out/folder)
    (out/'run_metadata.json').write_text(json.dumps({'mode':'smoke' if args.quick else 'full',
        'python':sys.version,'jobs':jobs,'seed_environment':'PYTHONHASHSEED=0',
        'scope':'Numerical experiments; archived SVG publication figures are not rebuilt by this wrapper'},indent=2),encoding='utf-8')
    print(f'Finished. Regenerated data/results: {out}')


if __name__=='__main__':
    main()
