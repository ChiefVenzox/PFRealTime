import json
import os
import subprocess
from pathlib import Path

from run_matrix import AUDIT, ROOT

commands=[('root_build',['swift','build','-c','release'])]
commands += [(f'root_full_test_{i}',['swift','test']) for i in range(1,4)]
commands += [(f'depth_equivalence_{i}',['swift','test','--filter',
              'LanguageLearningTests.testFunctionPreservingDepthExpansionEquivalence']) for i in range(1,13)]
commands += [('control_build',['swift','build','--package-path','Integrations/PFControlPlane','-c','release']),
             ('control_test',['swift','test','--package-path','Integrations/PFControlPlane'])]
results=[]
for name,command in commands:
    log=AUDIT/f'{name}.log'
    with log.open('wb') as output:
        status=subprocess.run(command,cwd=ROOT,env=os.environ.copy(),stdout=output,
                              stderr=subprocess.STDOUT).returncode
    record={'name':name,'command':command,'exitCode':status,'log':str(log)}
    results.append(record)
    with (AUDIT/'command_log.jsonl').open('a') as handle:handle.write(json.dumps(record)+'\n')
    print(name,status,flush=True)
(AUDIT/'final_command_results.json').write_text(json.dumps(results,indent=2)+'\n')
