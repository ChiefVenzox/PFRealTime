import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

from run_matrix import AUDIT, CONTROL, SOURCE, ROOT

files=sorted(p for p in SOURCE.iterdir() if p.is_file())
def digests():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

before=digests()
results=[]
for index in range(5):
    command=[str(CONTROL),'verify-checkpoint',str(SOURCE)]
    started=time.monotonic()
    measured=['/usr/bin/time','-l']+command
    result=subprocess.run(measured,cwd=ROOT,capture_output=True,text=True)
    match=re.search(r'(\d+)\s+maximum resident set size',result.stderr)
    after=digests()
    row={'index':index+1,'command':command,'exitCode':result.returncode,
         'wallSeconds':time.monotonic()-started,'filesUnchanged':before==after,
         'maxResidentSetBytes':int(match.group(1)) if match else None,
         'verifiedFileCount':len(json.loads(result.stdout)['verifiedFiles']) if result.returncode==0 else None,
         'timeOutput':result.stderr.strip()}
    results.append(row)
    with (AUDIT/'command_log.jsonl').open('a') as handle:
        handle.write(json.dumps({'task':'repeated_verification',**row})+'\n')
    print(index+1,result.returncode,row['wallSeconds'],flush=True)
report={'source':str(SOURCE),'sourceDigestsBefore':before,'sourceDigestsAfter':digests(),
        'runs':results,'allAccepted':all(x['exitCode']==0 for x in results),
        'noFileMutation':all(x['filesUnchanged'] for x in results)}
(AUDIT/'repeated_verification.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
