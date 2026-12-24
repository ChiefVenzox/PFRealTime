#!/usr/bin/env bash
# Run from the repository root after swift build. Add --with-model on a Metal host.
set -euo pipefail
cli="$(swift build --show-bin-path)/pfcli"
test -x "$cli"
sample="$PWD/Datasets/controlled_10kb.txt"
workdir="$(mktemp -d)"
trap 'rm -rf "$workdir"' EXIT
cd "$workdir"

expect_failure() {
    local message="$1" status=0
    shift
    "$cli" "$@" >stdout.log 2>stderr.log || status=$?
    if [[ "$status" != 1 ]] || ! grep -Fq -- "$message" stderr.log; then
        echo "Unexpected result ($status) for pfcli $*" >&2
        cat stdout.log stderr.log >&2
        exit 1
    fi
}

for cmd in train compare-baseline; do
    expect_failure 'missing file.txt' "$cmd" --dataset 'missing file.txt'
    grep -Fq -- '--dataset Datasets/controlled_10kb.txt' stderr.log
    expect_failure '--dataset' "$cmd" --dataset
    printf '\xff' > invalid.txt
    expect_failure 'UTF-8' "$cmd" --dataset invalid.txt
done
"$cli" compare-baseline --dataset "$sample" >stdout.log
grep -Fq 'N-GRAM BASELINE TEST EVALUATION' stdout.log
expect_failure '--chunk' train --chunk 0
expect_failure '--epochs' train --epochs 0
expect_failure '--lr' train --lr inf
expect_failure 'phase24_weights.bin' eval-post-training
expect_failure 'phase24_metadata.json' evaluate-post-training
expect_failure '--checkpoint-dir' eval-phase28 --checkpoint-dir absent
expect_failure 'weights.bin' eval-phase26-completion --checkpoint-dir absent
expect_failure 'train-sustained' chat
grep -Fq -- '--offline' stderr.log
grep -Fq -- 'chat --checkpoint-dir Checkpoints/local_quickstart/latest' stderr.log
expect_failure 'missing-model' chat --checkpoint-dir missing-model
expect_failure '--max-bytes' chat --max-bytes -2
expect_failure '--temp' chat --temp nan
expect_failure '--lang' chat --lang bogus
expect_failure '--initial-checkpoint' train-sustained --offline --dialogue-ratio 0.6 --initial-checkpoint absent --checkpoint-dir output
expect_failure '--resume' train-sustained --offline --dialogue-ratio 0.6 --resume --checkpoint-dir output
mkdir -p invalid-source
touch invalid-source/weights.bin invalid-source/shapes.json
printf '{}' >invalid-source/metadata.json
expect_failure 'metadata' train-sustained --offline --dialogue-ratio 0.6 --initial-checkpoint invalid-source --checkpoint-dir output
test ! -e output
test ! -e Datasets
mkdir -p Checkpoints/phase24_sustained_production
printf '[]' > Checkpoints/phase24_sustained_production/phase24_metadata.json
expect_failure 'metadata' eval-post-training
expect_failure 'metadata' chat --checkpoint-dir Checkpoints/phase24_sustained_production

printf '{"architecture":"PFUnifiedNeuralArchitectureV1","step":12,"processedBytes":123}' >Checkpoints/phase24_sustained_production/phase24_metadata.json
expect_failure 'phase24_weights.bin' eval-post-training
expect_failure 'phase24_weights.bin' chat --checkpoint-dir Checkpoints/phase24_sustained_production

if [[ "$#" -eq 1 ]] && [[ "$1" == --with-model ]]; then
    printf ':temp invalid\n:rollback -1\n:export missing/log.txt\n:bogus\n:topk 8\n:quit\n' |
        "$cli" interactive --profile micro >stdout.log 2>stderr.log
    for msg in ':temp' ':rollback' 'Cannot export' ':bogus'; do grep -Fq -- "$msg" stderr.log; done
    grep -Fq 'Top-K = 8' stdout.log
    if grep -Fq 'Exported session' stdout.log; then exit 1; fi
    "$cli" train-sustained --model PFUnifiedNeuralArchitectureV1 --max-steps 2 --duration-seconds 30 \
        --corpus-dir Datasets/local_quickstart_corpus --checkpoint-dir Checkpoints/local_quickstart --offline
    printf ':lang tr\n:lang invalid\n:temp foo\n:topp 2\n:seed -1\n:mode invalid\n:unknown\n:maxbytes\n:stats\n:quit\n' |
        "$cli" chat >stdout.log 2>stderr.log
    for msg in ':lang' ':temp' ':topp' ':seed' ':mode' ':unknown' ':maxbytes'; do grep -Fq -- "$msg" stderr.log; done
    grep -Fq 'completion / tr (Turns in session: 0)' stdout.log
fi
echo "pfcli recovery checks passed"
