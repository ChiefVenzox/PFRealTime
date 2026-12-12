import json
from pathlib import Path

here=Path(__file__).resolve().parent
comparisons=[]
within=[]
for seed in (290501,290502,290503):
    control=json.loads((here/f'inference_A_seed{seed}.json').read_text())
    for item in control['prompts']:
        within.append({'seed':seed,'category':item['category'],
                       'fullStepMaxAbs':item['fullIncremental']['maxAbsolute'],
                       'fullStepMeanAbs':item['fullIncremental']['meanAbsolute'],
                       'fullStepArgmaxDisagreementCount':item['fullIncremental']['argmaxDisagreementCount'],
                       'futurePrefixMax':item['futurePrefixMaxDifference'],
                       'crossLengthPrefixMax':item['crossLengthPrefixNumericalDifference'],
                       'stateTensorMax':max(item['finalStateMaxDifference'].values())})
    for arm in 'WBCD':
        other=json.loads((here/f'inference_{arm}_seed{seed}.json').read_text())
        rows=[]
        for a,b in zip(control['prompts'],other['prompts']):
            assert a['category']==b['category']
            left,right=a['fullLogits'],b['fullLogits']
            assert len(left)==len(right)
            differences=[abs(x-y) for x,y in zip(left,right)]
            rows.append({'category':a['category'],'positions':len(left)//264,
                         'maxAbs':max(differences),'meanAbs':sum(differences)/len(differences),
                         'generatedBytesEqual':a['generatedBytes']==b['generatedBytes'],
                         'incrementalLogitsEqual':a['incrementalLogits']==b['incrementalLogits'],
                         'finalStateDifferencesEqual':a['finalStateMaxDifference']==b['finalStateMaxDifference']})
        comparisons.append({'seed':seed,'arm':arm,'sameCheckpoint':control['checkpointWeightSHA256']==other['checkpointWeightSHA256'],
                            'rows':rows})
report={'arms':['A','W','B','C','D'],'seeds':[290501,290502,290503],
        'withinControl':within,'versusControl':comparisons,
        'allRuntimeFullLogitsExactlyEqual':all(r['maxAbs']==0 for c in comparisons for r in c['rows']),
        'allRuntimeIncrementalLogitsExactlyEqual':all(r['incrementalLogitsEqual'] for c in comparisons for r in c['rows']),
        'allGeneratedBytesEqual':all(r['generatedBytesEqual'] for c in comparisons for r in c['rows']),
        'maxFullStepDifference':max(r['fullStepMaxAbs'] for r in within),
        'maxFuturePrefixDifference':max(r['futurePrefixMax'] for r in within),
        'maxCrossLengthPrefixDifference':max(r['crossLengthPrefixMax'] for r in within)}
(here/'inference_analysis.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
print(report['allRuntimeFullLogitsExactlyEqual'],report['maxFullStepDifference'],report['maxFuturePrefixDifference'])
