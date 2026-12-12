import json
import statistics
from pathlib import Path

here=Path(__file__).resolve().parent
steps=(0,1,10,50,100)
rows={}
for seed in (290501,290502,290503):
    for arm in 'AWBCD':
        rows[arm,seed]=json.loads((here/f'run_{arm}_{seed}_continuous.json').read_text())

def snap(row, step):
    return next(x for x in row['snapshots'] if x['step']==step)

def changed(left,right,field,subfield=None):
    a=left[field] if subfield is None else left[field][subfield]
    b=right[field] if subfield is None else right[field][subfield]
    return [key for key in a if a[key]!=b[key]]

summary=[]
for seed in (290501,290502,290503):
    a=rows['A',seed]
    for arm in 'WBCD':
        b=rows[arm,seed]
        for step in steps:
            x,y=snap(a,step),snap(b,step)
            summary.append({'seed':seed,'arm':arm,'step':step,
                            'lossDifference':(y['trainingLoss'] or 0)-(x['trainingLoss'] or 0),
                            'validationDifference':y['validationLoss']-x['validationLoss'],
                            'parameterDigestMismatchCount':len(changed(x,y,'parameters')),
                            'firstMomentDigestMismatchCount':len(changed(x,y,'optimizer','firstMomentTensorSHA256')),
                            'secondMomentDigestMismatchCount':len(changed(x,y,'optimizer','secondMomentTensorSHA256')),
                            'gradientDigestMismatchCount':None if step==0 else len(changed(x,y,'gradients','tensorSHA256')),
                            'recurrentDigestMismatchCount':len(changed(x,y,'recurrent')),
                            'optimizerStepEqual':x['optimizer']['step']==y['optimizer']['step'],
                            'tapeSHAEqual':a['tapeSHA256']==b['tapeSHA256'],
                            'exampleIDsEqual':a['exampleIDs']==b['exampleIDs'],
                            'sourceWeightSHAEqual':a['sourceWeightSHA256']==b['sourceWeightSHA256'],
                            'sourceOptimizerSHAEqual':a['sourceOptimizerSHA256']==b['sourceOptimizerSHA256']})

repeats=[]
for seed,name in [(290501,'repeat2'),(290501,'repeat3')]+[(seed,'data') for seed in (290501,290502,290503)]:
    base=rows['A',seed]
    b=json.loads((here/f'run_A_{seed}_{name}.json').read_text())
    for step in steps:
        x,y=snap(base,step),snap(b,step)
        repeats.append({'seed':seed,'repeat':name,'step':step,
                        'lossDifference':(y['trainingLoss'] or 0)-(x['trainingLoss'] or 0),
                        'parameterDigestMismatchCount':len(changed(x,y,'parameters')),
                        'gradientDigestMismatchCount':None if step==0 else len(changed(x,y,'gradients','tensorSHA256'))})

comparison={}
for step in steps:
    cross=[abs(x['lossDifference']) for x in summary if x['step']==step]
    same=[abs(x['lossDifference']) for x in repeats if x['step']==step]
    comparison[str(step)]={'maxCrossArmLossDifference':max(cross),'maxSameArmLossDifference':max(same),
                           'medianCrossArmLossDifference':statistics.median(cross),
                           'medianSameArmLossDifference':statistics.median(same)}
report={'seeds':[290501,290502,290503],'arms':['A','W','B','C','D'],
        'pairings':summary,'sameArmRepeats':repeats,'variationComparison':comparison,
        'limits':'Same-arm repeats include all three predetermined seeds and two extra repetitions of seed 290501; exact equality is not reproducible on the Metal training path.'}
(here/'runtime_training_analysis.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
for step in steps:
    print(step,comparison[str(step)])
