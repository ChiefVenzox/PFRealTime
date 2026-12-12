"""Create reviewable audit artifacts from immutable run records."""
import json
import statistics
from pathlib import Path

here=Path(__file__).resolve().parent

def read(name): return json.loads((here/name).read_text())
def write(name,obj): (here/name).write_text(json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False)+'\n')

runtime=read('runtime_training_analysis.json')
inference=read('inference_analysis.json')
resume=read('resume_analysis.json')
data=read('data_analysis.json')
valid=read('load_valid.json')
mutations=read('checkpoint_mutation_audit.json')
sha=read('sha256_equivalence.json')
pre=read('reset_preQA.json')
post=read('reset_postQA.json')
source=read('source_changes.json')
r4_language=json.loads((here.parent/'Phase29AR4/language_retention.json').read_text())
r4_variability=json.loads((here.parent/'Phase29AR4/test_variability.json').read_text())

write('checkpoint_loading_equivalence.json',{
    'validCheckpoint':valid,
    'corruptWeightLoad':read('load_mutation_v3_weight_flip.json'),
    'missingShapeAccepted':read('load_v3_shapes_missing.json'),
    'missingOptimizerMomentAccepted':read('load_v3_optimizer_missing_moment.json'),
    'validParameterValuesIdentical':valid['allLoadedTensorsIdentical'],
    'invalidWeightRejectedWithoutPartialMutation':not read('load_mutation_v3_weight_flip.json').get('anyParameterMutatedOnRejectedLoad',True),
    'optimizerStepVsGlobalStep':{'optimizer':valid['optimizer']['storedOptimizerStep'],
                                'global':valid['metadataGlobalStep'],
                                'difference':valid['metadataGlobalStep']-valid['optimizer']['storedOptimizerStep'],
                                'predatesIntegration':True},
    'recurrentRestoredByLoader':valid['recurrent']['restoredByLoadCheckpointBundle'],
    'schedulerStatePresentInSource':valid['schedulerStatePresent'],
    'conclusion':'Valid V3 load is exact. Aggregate digest does not ensure all expected tensors/shapes or complete optimizer moments. Recurrent/scheduler restoration absent on this V3 path.'})

state_files=sorted(here.glob('state_train_B_*.json'))+sorted(here.glob('state_infer_B_*.json'))
states=[]
for path in state_files:
    row=json.loads(path.read_text())
    states.append({'file':path.name,'phase':row['phase'],'step':row['step'],
                   'transitions':row.get('transitions',[]),
                   'monotonicProgress':all(b>=a for a,b in zip(
                       [int(x.rsplit(':',1)[1]) for x in row.get('transitions',[])],
                       [int(x.rsplit(':',1)[1]) for x in row.get('transitions',[])][1:])),
                   'stopSignal':row.get('stopSignal')})
d_files=sorted((here/'checkpoint_copies/runs').glob('*/run_state.json'))
d_states=[{'file':str(p.relative_to(here)),'state':json.loads(p.read_text())} for p in d_files]
write('swiftstate_lifecycle_audit.json',{
    'liveSwiftStateRuns':states,'liveControlPlaneRuns':d_states,
    'signalRecovery':read('signal_recovery.json'),
    'allStateProgressMonotonic':all(x['monotonicProgress'] for x in states),
    'invalidDuplicateTransitionEvidence':'PFControlPlane ControlPlaneTests.testLifecycleRejectsOutOfOrderProgress; status in final control test log',
    'concurrentNotificationStress':'not independently executed; Store is MainActor isolated and live process runs use serialized progress dispatch',
    'neuralMutationPath':'none in SwiftState reducer or RunCoordinator; cross-arm parameter equality assessed separately'})

write('inference_equivalence.json',inference)
write('training_equivalence.json',{
    'runtimeComparison':runtime,
    'firstObservedDifference':'Step 1 clipped embedding gradient tensor in seed 290501; seed 290502/290503 have broader step-1 gradient/parameter digest differences, including same-arm A repeats.',
    'causalInterpretation':'Nonexact Metal training occurs with neutral wrapper and direct A same-arm repeats; no consistent library-specific divergence in three seeds.',
    'allFixedConditionsMatched':all(r['tapeSHAEqual'] and r['exampleIDsEqual'] and r['sourceWeightSHAEqual'] and r['sourceOptimizerSHAEqual'] and r['optimizerStepEqual'] for r in runtime['pairings'])})

group_differences=[]
for row in runtime['pairings']:
    if row['step']==0:continue
    control=read(f"run_A_{row['seed']}_continuous.json")
    other=read(f"run_{row['arm']}_{row['seed']}_continuous.json")
    a=next(s for s in control['snapshots'] if s['step']==row['step'])['gradients']
    b=next(s for s in other['snapshots'] if s['step']==row['step'])['gradients']
    group_differences.append({'seed':row['seed'],'arm':row['arm'],'step':row['step'],
                              'digestMismatchCount':row['gradientDigestMismatchCount'],
                              'mismatchingNames':[k for k in a['tensorSHA256'] if a['tensorSHA256'][k]!=b['tensorSHA256'][k]],
                              'groupL2AbsoluteDifferences':{k:abs(a['groupL2'][k]-b['groupL2'][k]) for k in a['groupL2']}})
write('gradient_equivalence.json',{
    'comparisons':group_differences,'sameArmRepeats':runtime['sameArmRepeats'],
    'tensorNumericalDifferenceLimit':'Only per-tensor SHA and group L2 were saved for all runs; full gradient arrays were not persisted. Numerical group differences are reported; tensor-level max/mean difference is unavailable.',
    'earliestOperation':'clipped gradient at step 1; forward training loss identical for all arms at step 1'})

numeric={}
for path in sorted(here.glob('compare_A*.json')):
    row=json.loads(path.read_text())['comparison']
    numeric[path.stem]={'parameterMaxAbs':row['parameters']['weights']['maxAbs'],
                        'parameterMeanAbs':sum(t['meanAbs']*t['count'] for t in row['parameters']['weights']['perTensor'].values())/row['parameters']['weights']['elements'],
                        'firstMomentMaxAbs':row['optimizer']['firstMoment']['maxAbs'],
                        'secondMomentMaxAbs':row['optimizer']['secondMoment']['maxAbs'],
                        'optimizerStepEqual':row['optimizerStepLeft']==row['optimizerStepRight']}
write('optimizer_equivalence.json',{
    'initialOptimizerMomentBytesIdentical':valid['optimizer']['momentBytesEqual'],
    'initialOptimizerStepsEqualAcrossArms':all(r['optimizerStepEqual'] for r in runtime['pairings']),
    'sourceOptimizerStep':valid['optimizer']['storedOptimizerStep'],
    'sourceMetadataGlobalStep':valid['metadataGlobalStep'],
    'numericFinalComparisons':numeric,
    'exactFinalMomentEquality':False,
    'interpretation':'The same-arm control also develops moment differences; final SHA mismatch alone is not evidence of library-specific optimizer mutation.'})

write('save_resume_equivalence.json',{
    'continuousVersusSplit':resume,
    'signalAndRecovery':read('signal_recovery.json'),
    'checkpointRestorationVerdict':'FAIL',
    'reason':'Weights and optimizer moments load exactly; production V3 path does not restore recurrent or dataset scheduler state. Full bitwise continuous/resume equality is not observed under Metal training variability.'})
data_report=dict(data)
drift=read('compare_data_general_repo_290501.json')['comparison']
data_report['parameterDriftSeed290501']={
    'generalVsRepositoryQAMaxAbs':drift['parameters']['weights']['maxAbs'],
    'generalVsRepositoryQAMeanAbs':sum(t['meanAbs']*t['count'] for t in drift['parameters']['weights']['perTensor'].values())/drift['parameters']['weights']['elements'],
    'mismatchingParameterElements':drift['parameters']['weights']['mismatchElementCount']}
data_report['gradientInterference']='not numerically measured; complete per-example gradients were not retained'
write('repository_qa_data_ablation.json',data_report)

historical_eval={'preQACompatibleV3':read('eval_source_preQA.json'),
                 'postQAHistoricalV3':read('eval_postQA_historical.json')}
write('historical_comparison.json',{
    'sourceDiff':source,'checkpointEvaluation':historical_eval,
    'pairedHistoricalSourceExecution':'INCONCLUSIVE',
    'reason':'Read-only source archives are available. A disposable pre-integration build triggered SwiftPM dependency Git cloning; it was terminated to honor the no-Git constraint. No matching historical binary executable was produced.',
    'lineageCaveat':'Pre/post-QA trained checkpoints have different weights and global steps; their performance is not a software-regression pair.',
    'staticFinding':'QA changes CLI/training-data paths; runtime integration changes V3 load guard but not forward/backward source; current root neural source matches integration snapshot.'})
write('general_language_comparison.json',{
    'historicalCompatibleV3':{k:{'testAllBPB':v['metrics']['test_all']['bpb'],
                                  'testEnglishBPB':v['metrics']['test_en']['bpb'],
                                  'testTurkishBPB':v['metrics']['test_tr']['bpb']} for k,v in historical_eval.items()},
    'matchedDataArms':data['pairedSummary'],
    'matchingV2R4ReferenceBPB':r4_language['matchingV2SourceTestBPB'],
    'v2V3NotPaired':True,
    'interpretation':'V3 source/test values are compared only within V3 lineage; V2 2.0613 reference is not an interchangeable V3 baseline.'})
write('reset_numerical_audit.json',{
    'preQACompatibleV3':pre,'postQAHistoricalV3':post,
    'inferenceFullStepMax':inference['maxFullStepDifference'],
    'futurePrefixMax':inference['maxFuturePrefixDifference'],
    'strictResetThreshold':0.0001,
    'strictPostQAResult':'FAIL',
    'interpretation':'Same-length different-prior and independent step/state resets are exact. Cross-length fused execution differs above the strict threshold in post-QA weights in both Metal and reference modes; no retained-state leakage was observed.'})

tests=read('final_command_results.json') if (here/'final_command_results.json').exists() else []
full=[r for r in tests if r['name'].startswith('root_full_test_')]
target=[r for r in tests if r['name'].startswith('depth_equivalence_')]
control=[r for r in tests if r['name']=='control_test']
write('flaky_test_analysis.json',{
    'currentFullRuns':full,'currentTargetedRuns':target,
    'currentFullFailures':sum(r['exitCode']!=0 for r in full),
    'currentTargetedFailures':sum(r['exitCode']!=0 for r in target),
    'priorR4':r4_variability,
    'existingTestUnseeded':True,'stabilityVerdict':'FAIL',
    'interpretation':'A prior complete-suite failure remains real even if focused retests pass. Precise random/Metal/test-order root cause remains unresolved.',
    'controlTest':control})

overhead=[]
for seed in (290501,290502,290503):
    for arm in 'AWBCD':
        result=read(f'run_{arm}_{seed}_continuous.json')
        wrapper=here/f'wrapper_train_{arm}_{seed}_continuous.json'
        entry={'seed':seed,'arm':arm,'workerSeconds':result['wallSeconds'],
               'peakRSSBytes':result['memory']['peakRSSBytes'],
               'metalAllocatedBytes':result['memory']['metalAllocatedBytes'],
               'supervisedBytesPerSecond':result['supervisedBytes']/result['wallSeconds']}
        if wrapper.exists():
            details=json.loads(wrapper.read_text())
            entry['wrapperWallSeconds']=details['wallSeconds']
            entry['postVerificationSeconds']=details['postVerificationSeconds']
        overhead.append(entry)
verification=read('repeated_verification.json') if (here/'repeated_verification.json').exists() else None
write('performance_overhead.json',{
    'runs':overhead,'systemPressureSnapshot':{'command':'memory_pressure -Q','freePercent':65,
                                             'scope':'post-training test period, not contemporaneous with every training run'},
    'repeatedCheckpointVerification':verification,
    'interpretation':'Wrapper and SHA time are process overhead; all neural worker calls use the same operation sequence.'})

write('causal_decision_matrix.json',{
    'caseA_SwiftStateOnlyDiverges':False,
    'caseB_SwiftCryptOnlyDiverges':False,
    'caseC_CompleteOnlyDiverges':False,
    'caseD_DataEffect':True,
    'caseE_SharedSemanticFailures':True,
    'caseF_HistoricalDynamicComparisonIncomplete':True,
    'runtimeInferenceExact':inference['allRuntimeFullLogitsExactlyEqual'],
    'trainingNonexactWithSameArmVariation':True,
    'dataEffect':'Repository QA diagnostic tape increases paired general-language test BPB in all three seeds; matched non-repository QA also increases BPB.',
    'historicalCausality':'INCONCLUSIVE'})

write('final_gate_summary.json',{
    'SwiftState':'NO REGRESSION DETECTED',
    'SwiftCryptEngine':'NO REGRESSION DETECTED',
    'PFControlPlaneInteraction':'NO REGRESSION DETECTED',
    'repositoryQATraining':'INCONCLUSIVE',
    'repositoryQADiagnosticDistributionEffect':'REGRESSION DETECTED',
    'checkpointRestoration':'FAIL',
    'numericalReset':'FAIL',
    'rootTestStability':'FAIL',
    'overallAudit':'BLOCKED',
    'officialPhase29':'BLOCKED',
    'phase29AR5Started':False,
    'runtimeIsolationScope':'Three seeds, 100 fixed steps, matching preverified V3 checkpoint, four requested arms plus neutral wrapper. No integration-specific inference difference. Training numerical differences also occur in same-arm repeats.',
    'limits':['Historical paired executable unavailable under no-Git restriction',
              'Production V3 scheduler/recurrent restoration incomplete',
              'Strict post-QA cross-length reset comparison fails',
              'Existing root depth equivalence test unstable',
              'Diagnostic data tape uses pad token 256 at position 0 and isDocumentStart true; it is not DOC_RESET 258',
              'Full tensor-level gradient numerical differences and concurrent SwiftState stress not measured']})

print('summary artifacts written')
