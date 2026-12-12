import json
from pathlib import Path

here=Path(__file__).resolve().parent
rows=[]
for seed in (290501,290502,290503):
    for arm in 'AWBCD':
        a=json.loads((here/f'run_{arm}_{seed}_continuous.json').read_text())
        first=json.loads((here/f'run_{arm}_{seed}_split50.json').read_text())
        second=json.loads((here/f'run_{arm}_{seed}_resumed100.json').read_text())
        at=lambda run,step:next(x for x in run['snapshots'] if x['step']==step)
        ca,fa,sa=at(a,50),at(first,50),at(second,100)
        assert first['completed']==50 and second['completed']==100
        assert a['tapeSHA256']==first['tapeSHA256']==second['tapeSHA256']
        assert a['exampleIDs']==first['exampleIDs']+second['exampleIDs']
        assert second['restoredScheduler']['nextTapeIndex']==50
        rows.append({'seed':seed,'arm':arm,'tapeAndExampleOrderEqual':True,
                     'sourceStepEqual':a['sourceGlobalStep']==first['sourceGlobalStep'],
                     'sourceOptimizerEqual':a['sourceOptimizerSHA256']==first['sourceOptimizerSHA256'],
                     'midpointTrainingLossDifference':fa['trainingLoss']-ca['trainingLoss'],
                     'finalTrainingLossDifference':sa['trainingLoss']-at(a,100)['trainingLoss'],
                     'finalValidationLossDifference':sa['validationLoss']-at(a,100)['validationLoss'],
                     'midpointParameterDigestMismatchCount':sum(ca['parameters'][k]!=fa['parameters'][k] for k in ca['parameters']),
                     'finalParameterDigestMismatchCount':sum(at(a,100)['parameters'][k]!=sa['parameters'][k] for k in sa['parameters']),
                     'finalOptimizerStepEqual':at(a,100)['optimizer']['step']==sa['optimizer']['step'],
                     'restoredOptimizerStep':at(second,50)['optimizer']['step'],
                     'savedOptimizerStep':fa['optimizer']['step'],
                     'firstRunExposure':first['supervisedBytes'],
                     'secondRunExposure':second['supervisedBytes'],
                     'continuousExposure':a['supervisedBytes'],
                     'recurrentStateUsedAcrossExamples':second['recurrentStateUsedAcrossExamples']})
report={'comparison':rows,'exactEqualityAcrossProcesses':all(r['finalParameterDigestMismatchCount']==0 for r in rows),
        'recurrentRestoration':'V3 loadCheckpointBundle does not return recurrent state; this diagnostic resets each example, so exact recurrent resume is untested and unsupported in this path',
        'schedulerRestoration':'Research runner validates nextTapeIndex from saved scheduler_state.json; production V3 CLI does not restore this file.'}
(here/'resume_analysis.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
for row in rows: print(row['seed'],row['arm'],round(row['finalTrainingLossDifference'],7),row['finalParameterDigestMismatchCount'])
