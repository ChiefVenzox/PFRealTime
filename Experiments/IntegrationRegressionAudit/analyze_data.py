import json
import statistics
from pathlib import Path

here=Path(__file__).resolve().parent
records=[]
for seed in (290501,290502,290503):
    cases={}
    for condition in ('general','repositoryQA','nonRepositoryQA'):
        label=f'A_{seed}_data' if condition=='general' else f'DATA_{condition}_{seed}'
        evaluation=json.loads((here/f'eval_{label}.json').read_text())
        generation=json.loads((here/f'inference_{label}_seed{seed}.json').read_text())
        training=json.loads((here/f'run_{label}.json').read_text())
        cases[condition]={'label':label,'testBPB':evaluation['metrics']['test_all']['bpb'],
                          'testEnglishBPB':evaluation['metrics']['test_en']['bpb'],
                          'testTurkishBPB':evaluation['metrics']['test_tr']['bpb'],
                          'validationBPB':evaluation['metrics']['validation_all']['bpb'],
                          'repositoryQAValidationNLL':statistics.mean(x['nll'] for x in evaluation['repositoryQAValidation']),
                          'generated':{r['category']:r['generatedUTF8'] for r in generation['prompts']},
                          'sourceWeightsSHA256':training['sourceWeightSHA256'],
                          'sourceOptimizerSHA256':training['sourceOptimizerSHA256'],
                          'tapeSHA256':training['tapeSHA256'],
                          'supervisedBytes':training['supervisedBytes'],
                          'steps':training['completed'],
                          'exampleIDs':training['exampleIDs']}
    records.append({'seed':seed,'arms':cases,
                    'repositoryMinusGeneralTestBPB':cases['repositoryQA']['testBPB']-cases['general']['testBPB'],
                    'nonRepositoryMinusGeneralTestBPB':cases['nonRepositoryQA']['testBPB']-cases['general']['testBPB'],
                    'repositoryMinusNonRepositoryTestBPB':cases['repositoryQA']['testBPB']-cases['nonRepositoryQA']['testBPB'],
                    'repositoryMinusGeneralQAValidationNLL':cases['repositoryQA']['repositoryQAValidationNLL']-cases['general']['repositoryQAValidationNLL']})
measures=('repositoryMinusGeneralTestBPB','nonRepositoryMinusGeneralTestBPB',
          'repositoryMinusNonRepositoryTestBPB','repositoryMinusGeneralQAValidationNLL')
summary={key:{'mean':statistics.mean(r[key] for r in records),
              'min':min(r[key] for r in records),'max':max(r[key] for r in records),
              'sampleSD':statistics.stdev(r[key] for r in records)} for key in measures}
report={'seeds':[290501,290502,290503],'records':records,'pairedSummary':summary,
        'historicalCausalLimit':'50% QA diagnostic tape with 29-byte truncated fields is not the original repository QA curriculum. The measured data effect cannot be assigned to the historical R3 language regression.',
        'evaluationLimit':'Fixed Phase26 validation/test samples; test used only once after all three tapes were frozen.'}
(here/'data_analysis.json').write_text(json.dumps(report,indent=2,sort_keys=True,ensure_ascii=False)+'\n')
for key,value in summary.items():print(key,value)
