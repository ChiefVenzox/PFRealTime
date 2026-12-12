"""Make a disposable build copy of the read-only pre-integration source archive."""
import hashlib
import json
import shutil
from pathlib import Path

here=Path(__file__).resolve().parent
source=Path('/tmp/pfr_integration_snapshots/pre')
destination=Path('/tmp/pfr_audit_exec_pre')
if destination.exists():
    raise SystemExit('refusing to modify an existing historical build copy')
shutil.copytree(source,destination)
package=destination/'Package.swift'
contents=package.read_text()
contents=contents.replace('.executable(name: "pfphase28ar1", targets: ["PFPhase28AR1CLI"]),',
                          '.executable(name: "pfphase28ar1", targets: ["PFPhase28AR1CLI"]),\n'
                          '        .executable(name: "pfhistoricalinfer", targets: ["PFHistoricalInferCLI"]),')
contents=contents.replace('        // Unit & Integration Tests',
                          '        .executableTarget(name: "PFHistoricalInferCLI",\n'
                          '            dependencies: ["PFCore", "PFByteEngine", "PFNeural", "PFTraining",\n'
                          '                .product(name: "MLX", package: "mlx-swift"),\n'
                          '                .product(name: "MLXRandom", package: "mlx-swift")],\n'
                          '            path: "Experiments/HistoricalInfer/Sources"),\n\n'
                          '        // Unit & Integration Tests')
package.write_text(contents)
folder=destination/'Experiments/HistoricalInfer/Sources'
folder.mkdir(parents=True)
for filename in ('Common.swift','Inference.swift'):
    shutil.copy2(here/'Sources'/filename,folder/filename)
(folder/'main.swift').write_text('''import Foundation
do {
    let a=CommandLine.arguments
    guard a.count==4,let seed=UInt64(a[2]) else { throw AuditError("checkpoint seed label") }
    try runInference(URL(fileURLWithPath:a[1]),seed:seed,label:a[3])
} catch { fputs("historical inference: \\(error)\\n",stderr); exit(1) }
''')
report={'originalSnapshot':str(source),'buildCopy':str(destination),
        'originalPackageSHA256':hashlib.sha256((source/'Package.swift').read_bytes()).hexdigest(),
        'originalV3SHA256':hashlib.sha256((source/'Sources/PFNeural/PFUnifiedNeuralArchitectureV3_10M_Delta.swift').read_bytes()).hexdigest(),
        'modifiedOnly':'Disposable package manifest and added research inference harness; original source snapshot untouched'}
(here/'historical_runner_provenance.json').write_text(json.dumps(report,indent=2)+'\n')
print(destination)
