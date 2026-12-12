import json
import subprocess
import sys
from pathlib import Path

here=Path(__file__).resolve().parent
run=here/'checkpoint_copies/runs'
pairs=[]
for arm in 'WBCD':
    pairs.append((f'A_vs_{arm}_290501',run/'train_A_290501_continuous/latest',
                  run/f'train_{arm}_290501_continuous/latest'))
pairs.append(('A_vs_Arepeat_290501',run/'train_A_290501_continuous/latest',
              run/'train_A_290501_repeat2/latest'))
pairs.append(('A_continuous_vs_resume_290501',run/'train_A_290501_continuous/latest',
              run/'train_A_290501_resumed100/latest'))
for name,left,right in pairs:
    output=here/f'compare_{name}.json'
    command=[sys.executable,str(here/'compare_checkpoints.py'),str(left),str(right),str(output)]
    status=subprocess.run(command,capture_output=True,text=True).returncode
    with (here/'command_log.jsonl').open('a') as handle:
        handle.write(json.dumps({'task':'compare_checkpoints','name':name,'command':command,'exitCode':status})+'\n')
    print(name,status,flush=True)
    if status:raise SystemExit(status)
