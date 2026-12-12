import json
import os
import subprocess
from pathlib import Path

from run_matrix import AUDIT, ROOT, WORKER

env=os.environ.copy();env['MLX_ENABLE_TF32']='0'
cases=[('postQA_historical',290501,AUDIT/'checkpoint_copies/r3_v3')]
for seed in (290501,290502,290503):
    for condition in ('general','repositoryQA','nonRepositoryQA'):
        label=f'A_{seed}_data' if condition=='general' else f'DATA_{condition}_{seed}'
        cases.append((label,seed,AUDIT/'checkpoint_copies/runs'/f'train_{label}/latest'))
for label,seed,checkpoint in cases:
    for task in ('evaluate','infer'):
        result=AUDIT/(f'eval_{label}.json' if task=='evaluate' else f'inference_{label}_seed{seed}.json')
        if result.exists(): continue
        command=[str(WORKER),task,str(checkpoint),str(seed),label]
        log=AUDIT/f'{task}_{label}.log'
        with log.open('wb') as stream:
            status=subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT).returncode
        with (AUDIT/'command_log.jsonl').open('a') as handle:
            handle.write(json.dumps({'task':task,'label':label,'command':command,'exitCode':status,'log':str(log)})+'\n')
        print(label,task,status,flush=True)
        if status: raise SystemExit(log.read_text()[-3000:])
