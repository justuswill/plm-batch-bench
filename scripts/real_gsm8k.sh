#!/bin/bash
# real_gsm8k.sh EXPORT TAG OUT_DIR SPEC...: bench.py's real mode on GSM8K, one engine per SPEC, every user count in that engine.
#   k<K>-<relaxed|exact>      PLM at k = K
#   ar, ar-<dtype>            AR sampled as the board's AR run (t = 1, top-k 128), fp16 or <dtype> (the board ran bfloat16)
#   ar-greedy                 AR at temperature 0
#   teach-k<K>, replay-k<K>   PLM at k = K, relaxed, at TEACHER_USERS (default 256), recording / replaying the lockstep teacher
#   synth-k<K>, synth-ar      the synthetic bench on SYNTH_MODEL at SYNTH_USERS, prompt SYNTH_PROMPT (default 100, the GSM8K prompts' mean) and
#                             generate SYNTH_GENERATE; synth-k<K> draws from the k<K>-relaxed run's histogram at SYNTH_HISTOGRAM_USERS (default 256)
#                             SYNTH_GENERATE's default 264 is the board's 1.3B mean answer, not the real runs' (1.3B PLM 271-276, AR 284-289;
#                             3B 312-319): set it per model to match them
# Environment: PROMPTS (a JSON list of prompt strings), USERS (default "64 256 max"), PROMPT_COUNT (default all), BUDGET (default 512).
set -u
export_dir=$1 tag=$2 out=$3
shift 3
prompts=${PROMPTS:-/iopsstor/scratch/cscs/jcwill/plm-models/gsm8k/prompts.json}
users=${USERS:-64 256 max}
count=${PROMPT_COUNT:+--prompt-count $PROMPT_COUNT}
budget=${BUDGET:-512}
teacher_users=${TEACHER_USERS:-256}

real() {
    python bench.py --model "$export_dir" --dataset "$prompts" $count --generate "$budget" "$@"
}

board_13b_mean_answer=264

# --max-num-seqs 1319: the engine real mode builds for all 1319 GSM8K prompts.
synthetic() {
    python bench.py --model "$SYNTH_MODEL" --prompt-length "${SYNTH_PROMPT:-100}" --generate "${SYNTH_GENERATE:-$board_13b_mean_answer}" --users $SYNTH_USERS --max-num-seqs 1319 "$@"
}

mkdir -p "$out"
status=0
for spec in "$@"; do
    echo "=== $tag $spec"
    run="$out/$tag-$spec"
    case $spec in
        ar-greedy) real --ar --ar-temperature 0 --users $users --generations "$run.json" --out "$run-bench.json" ;;
        ar|ar-*) dtype=${spec#ar}; dtype=${dtype#-}
            real --ar --dtype "${dtype:-float16}" --users $users --generations "$run.json" --out "$run-bench.json" ;;
        k*) k=${spec%%-*}; k=${k#k}
            real --k "$k" --match "${spec#*-}" --users $users --generations "$run.json" --histogram-out "$run-histogram.json" --out "$run-bench.json" ;;
        teach-k*) k=${spec#teach-k}
            PLM_TEACHER="record:$out/$tag-k$k-relaxed.teacher" real --k "$k" --match relaxed --users "$teacher_users" --generations "$run.json" \
                --histogram-out "$run-histogram.json" --out "$run-bench.json" ;;
        replay-k*) k=${spec#replay-k}
            PLM_TEACHER="replay:$out/$tag-k$k-relaxed.teacher" real --k "$k" --match relaxed --users "$teacher_users" --out "$run-bench.json" ;;
        synth-ar) synthetic --ar --out "$run.json" ;;
        synth-k*) k=${spec#synth-k}
            synthetic --k "$k" --tokens-per-call "$out/$tag-k$k-relaxed-histogram-u${SYNTH_HISTOGRAM_USERS:-256}.json" --out "$run.json" ;;
        *) echo "unknown spec $spec"; false ;;
    esac
    status=$(( status || $? ))
done
exit $status
