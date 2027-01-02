"""Nexus smoke test. Offline unless --online YYYY-MM-DD is explicitly provided."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--online',metavar='YYYY-MM-DD')
    a=p.parse_args()
    root=Path(__file__).resolve().parent
    env=dict(os.environ,MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([sys.executable,'-B','-m','unittest','-v','test_daily'],cwd=root,env=env,check=True)
    if not a.online:
        print('Offline tests passed. No archive requests.');return
    from datetime import date
    day=date.fromisoformat(a.online).isoformat()
    failed=[]
    for src in ('wfi','caom'):
        result=subprocess.run([sys.executable,'-B',str(root/'roman.py'),'archive',day,'--source',src,'--out','Daily_test'],env=env)
        print(src,'exit',result.returncode,flush=True)
        if result.returncode:failed.append(src)
    if failed:sys.exit('Unverified indexes: '+', '.join(failed))


if __name__=='__main__':main()
