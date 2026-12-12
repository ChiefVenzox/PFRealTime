"""Numerical comparison of independently saved research checkpoint copies."""
import json
import plistlib
import sys
from pathlib import Path


def compare_values(left, right):
    if isinstance(left, bytes):
        left, right = memoryview(left).cast('f'), memoryview(right).cast('f')
    if len(left) != len(right):
        return {'shapeMatch': False, 'leftCount': len(left), 'rightCount': len(right)}
    maximum = 0.0
    total = 0.0
    mismatches = 0
    for a, b in zip(left, right):
        diff = abs(a-b)
        total += diff
        if diff > maximum: maximum = diff
        if diff: mismatches += 1
    return {'shapeMatch': True, 'count': len(left), 'maxAbs': maximum,
            'meanAbs': total / max(len(left), 1), 'mismatchCount': mismatches}


def compare(left, right):
    out = {}
    for name, filename in [('parameters', 'weights.bin'), ('optimizer', 'optimizer_state.bin')]:
        a = plistlib.loads((left / filename).read_bytes())
        b = plistlib.loads((right / filename).read_bytes())
        if name == 'parameters':
            groups = {'weights': (a, b)}
        else:
            groups = {'firstMoment': (a['m'], b['m']), 'secondMoment': (a['v'], b['v'])}
            out['optimizerStepLeft'] = a['stepCount']
            out['optimizerStepRight'] = b['stepCount']
        out[name] = {}
        for group, (x, y) in groups.items():
            if set(x) != set(y):
                out[name][group] = {'sameNames': False, 'missing': sorted(set(x)-set(y)),
                                    'unexpected': sorted(set(y)-set(x))}
                continue
            details = {key: compare_values(x[key], y[key]) for key in sorted(x)}
            out[name][group] = {'sameNames': True,
                                'tensorCount': len(details),
                                'maxAbs': max((r.get('maxAbs', 0.0) for r in details.values()), default=0.0),
                                'mismatchElementCount': sum(r.get('mismatchCount', 0) for r in details.values()),
                                'elements': sum(r.get('count', 0) for r in details.values()),
                                'perTensor': details}
    return out


if __name__ == '__main__':
    a, b, output = map(Path, sys.argv[1:4])
    report = {'left': str(a), 'right': str(b), 'comparison': compare(a, b)}
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(output, report['comparison']['parameters']['weights']['maxAbs'],
          report['comparison']['optimizer']['firstMoment']['maxAbs'])
