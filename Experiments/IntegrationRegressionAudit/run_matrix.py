#!/usr/bin/env python3
"""Run the frozen research arms without touching production paths."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIT = Path(__file__).resolve().parent
WORKER = ROOT / '.build/release/pfregressionaudit'
WRAPPERS = AUDIT / 'Wrappers/.build/release'
CONTROL = ROOT / 'Integrations/PFControlPlane/.build/release/pfcontrol'
SOURCE = AUDIT / 'checkpoint_copies/source_v3'


def execute(arm, seed, condition='general', start=0, end=100, segment='continuous', source=None):
    label = f'{arm}_{seed}_{segment}' if condition == 'general' else f'DATA_{condition}_{seed}'
    out = AUDIT / 'checkpoint_copies/runs' / ('train_' + label)
    source = source or SOURCE
    if out.exists():
        print(f'SKIP existing {label}', flush=True)
        return
    tape = AUDIT / 'tapes' / f'{condition}_{seed}.json'
    worker = [str(WORKER), 'train', str(source), str(tape), str(seed), label,
              str(start), str(end), str(out), '--checkpoint-dir', str(out)]
    if arm == 'A':
        command = worker
    elif arm == 'D':
        command = [str(CONTROL), 'run', '--pfcli', str(WORKER), '--'] + worker[1:]
    else:
        wrapper = {'W': 'pfregressionneutral', 'B': 'pfregressionstate',
                   'C': 'pfregressioncrypto'}[arm]
        command = [str(WRAPPERS / wrapper), '--source', str(source),
                   '--output', str(out), '--record', str(AUDIT / f'wrapper_train_{label}.json')]
        if arm == 'B':
            command += ['--state-file', str(AUDIT / f'state_train_{label}.json')]
        command += ['--'] + worker
    env = os.environ.copy()
    env['MLX_ENABLE_TF32'] = '0'
    log = AUDIT / f'train_{label}.log'
    with log.open('wb') as handle:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    entry = {'arm': arm, 'seed': seed, 'condition': condition, 'segment': segment,
             'start': start, 'end': end, 'source': str(source), 'command': command,
             'exitCode': result.returncode, 'log': str(log)}
    with (AUDIT / 'command_log.jsonl').open('a') as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + '\n')
    print(f'{label}: exit {result.returncode}', flush=True)
    if result.returncode:
        print(log.read_text()[-3000:])
        raise SystemExit(result.returncode)


if __name__ == '__main__':
    task = sys.argv[1]
    if task == 'runtime':
        for seed in map(int, sys.argv[2:]):
            for arm in 'AWBCD':
                execute(arm, seed)
    elif task == 'resume':
        for seed in map(int, sys.argv[2:]):
            for arm in 'AWBCD':
                execute(arm, seed, end=50, segment='split50')
                midpoint = AUDIT / 'checkpoint_copies/runs' / f'train_{arm}_{seed}_split50/latest'
                execute(arm, seed, start=50, segment='resumed100', source=midpoint)
    elif task == 'data':
        for seed in map(int, sys.argv[2:]):
            for condition in ('general', 'repositoryQA', 'nonRepositoryQA'):
                execute('A', seed, condition=condition, segment='data')
    else:
        raise SystemExit('runtime|resume|data <seeds...>')
