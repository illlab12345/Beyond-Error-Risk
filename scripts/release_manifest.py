"""Create/verify hashes of public source and immutable evidence files."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT/'RELEASE_MANIFEST.json'


def public_files():
    for path in sorted(ROOT.rglob('*'), key=lambda p:p.relative_to(ROOT).as_posix()):
        if not path.is_file() or path==MANIFEST:
            continue
        rel = path.relative_to(ROOT)
        if any(p in {'.git','.venv','venv','outputs','__pycache__','.pytest_cache','build','dist'}
               or p.endswith('.egg-info') for p in rel.parts):
            continue
        if path.suffix=='.pyc' or path.name.startswith('.env'):
            continue
        if len(rel.parts)>1 and rel.parts[0]=='data' and rel.parts[1].startswith('stage'):
            continue
        if rel.parts[0]=='docs' and path.name.startswith('stage'):
            continue
        if rel.parts[:2]==('results','paper_acceptance') and rel.parts[2]!='reviewer_response':
            continue
        yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true',help='Intentionally replace the release hash inventory')
    args = parser.parse_args()
    files = [{'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,
              'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in public_files()]
    if args.write:
        MANIFEST.write_text(json.dumps({'files':files},indent=2)+'\n',encoding='utf-8',newline='\n')
    else:
        original = json.loads(MANIFEST.read_text(encoding='utf-8'))['files']
        if original!=files:
            a,b = ({r['path']:r for r in rows} for rows in [original,files])
            changed = [p for p in sorted(a.keys()|b.keys()) if a.get(p)!=b.get(p)]
            raise SystemExit('Release inventory changed: '+', '.join(changed))
    print(json.dumps({'status':'ok','verified_files':len(files),'bytes':sum(f['bytes'] for f in files)}))


if __name__=='__main__':
    main()
