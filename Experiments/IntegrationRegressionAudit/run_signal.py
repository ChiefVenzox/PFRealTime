import json
import os
import signal
import subprocess
import time
from pathlib import Path

from run_matrix import AUDIT, CONTROL, ROOT, SOURCE, WORKER, WRAPPERS, execute


def interrupted(arm, name, signum):
    seed=290501
    label=f'{arm}_{seed}_{name}'
    output=AUDIT/'checkpoint_copies/runs'/f'train_{label}'
    worker=[str(WORKER),'train',str(SOURCE),str(AUDIT/'tapes/general_290501.json'),
            str(seed),label,'0','100',str(output),'--checkpoint-dir',str(output),'80']
    if arm=='B':
        command=[str(WRAPPERS/'pfregressionstate'),'--source',str(SOURCE),
                 '--output',str(output),'--record',str(AUDIT/f'wrapper_train_{label}.json'),
                 '--state-file',str(AUDIT/f'state_train_{label}.json'),'--']+worker
    else:
        command=[str(CONTROL),'run','--pfcli',str(WORKER),'--']+worker[1:]
    env=os.environ.copy();env['MLX_ENABLE_TF32']='0'
    log=AUDIT/f'train_{label}.log'
    with log.open('wb') as stream:
        process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        sent=False
        deadline=time.monotonic()+60
        while time.monotonic()<deadline and process.poll() is None:
            if b'Step 8 ' in log.read_bytes():
                os.kill(process.pid,signum)
                sent=True
                break
            time.sleep(0.1)
        if not sent and process.poll() is None:
            os.kill(process.pid,signum)
        code=process.wait(timeout=90)
    run=json.loads((AUDIT/f'run_{label}.json').read_text()) if (AUDIT/f'run_{label}.json').exists() else {}
    entry={'arm':arm,'signal':signal.Signals(signum).name,'signalSentAfterStep8':sent,
           'command':command,'exitCode':code,'completed':run.get('completed'),
           'stopReason':run.get('stopReason'),'log':str(log)}
    with (AUDIT/'command_log.jsonl').open('a') as handle:handle.write(json.dumps(entry)+'\n')
    print(entry,flush=True)
    if not sent or code!=0 or run.get('stopReason')!=signal.Signals(signum).name:
        raise SystemExit(f'interruption failed: {label}')
    execute(arm,seed,start=run['completed'],end=100,segment=f'{name}_recovered',source=output/'latest')
    recovered=json.loads((AUDIT/f'run_{arm}_{seed}_{name}_recovered.json').read_text())
    return {'interruption':entry,'recoveryCompleted':recovered['completed'],
            'recoverySourceStep':recovered['sourceGlobalStep'],
            'recoveryScheduler':recovered['restoredScheduler'],
            'recoveryStopReason':recovered['stopReason']}


if __name__=='__main__':
    results=[interrupted('B','SIGINT',signal.SIGINT),
             interrupted('D','SIGTERM',signal.SIGTERM)]
    (AUDIT/'signal_recovery.json').write_text(json.dumps(results,indent=2,sort_keys=True)+'\n')
