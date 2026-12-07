"""Validate archived public evidence, portable source and release integrity."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from release_manifest import ROOT, public_files


def main():
    subprocess.run([sys.executable,str(ROOT/'scripts/release_manifest.py')],check=True)
    findings = []
    patterns = {'credential':re.compile(rb'(?i)sk-[A-Za-z0-9_-]{20,}'),
                'aws_access_key':re.compile(rb'AKIA[0-9A-Z]{16}'),
                'private_key':re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
                'personal_local_path':re.compile(rb'(?i)[A-Z]:\\Users\\|/Users/[A-Za-z0-9_-]+/')}
    for path in public_files():
        content = path.read_bytes()
        for name,pattern in patterns.items():
            if pattern.search(content):
                findings.append({'file':path.relative_to(ROOT).as_posix(),'pattern':name})
    if findings:
        raise SystemExit(json.dumps(findings,indent=2))
    base = ROOT/'data/paper_acceptance/reviewer_response'
    actions = [json.loads(l) for l in (base/'replayable_llm_actions.jsonl').open(encoding='utf-8')]
    assert len(actions)==300
    assert set(Counter(r['base_agent_model'] for r in actions).values())=={100}
    groups = defaultdict(list)
    for l in (base/'recoverability_permutation_core_result_rows.jsonl').open(encoding='utf-8'):
        r = json.loads(l)
        groups[r['method']].append(r)
    assert len(groups)==5 and all(len(rs)==4800 for rs in groups.values())
    for method,expected in [('R2',(.076875,.3241666666666667,.1764583333333333)),
                            ('Risk-only',(.0839583333333333,.3347916666666667,.5470833333333334))]:
        actual = tuple(sum(r[c] for r in groups[method])/4800 for c in ['irrecoverable_failure','task_success','reads'])
        assert all(abs(a-b)<1e-12 for a,b in zip(actual,expected)),(method,actual)
    figures = list((ROOT/'results/paper_acceptance/reviewer_response/artifacts/figures').glob('*.svg'))
    assert len(figures)==2
    for path in figures:
        ET.parse(path)
    print(json.dumps({'status':'ok','credential_or_personal_path_findings':0,'LLM_actions':300,
                      'matched_policy_records':sum(map(len,groups.values())),'archived_figures':len(figures),
                      'license_selected':(ROOT/'LICENSE').exists()}))


if __name__=='__main__':
    main()
