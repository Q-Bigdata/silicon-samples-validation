#!/usr/bin/env bash
# run_ext.sh LIMIT : samples every extension model on every job file (LIMIT jobs per file, or 'all'); resumable.
cd "$(dirname "$0")/.."
LIMIT=${1:-all}
declare -A F=([gpt-6.2-sol]=GPT62Sol [gpt-6.1-terra]=GPT61Terra [gpt-6-luna]=GPT6Luna [gemini-4-neon]=Gemini4Neon [gemini-4-hydrogen]=Gemini4Hydrogen)
declare -A S=([gss]=GSS [persona]=Persona [ml1]=ML1 [framing]=Framing)
for m in "${!F[@]}"; do
  ( for s in gss persona ml1 framing; do
      python3 -I instruments/runner_multi.py "$m" jobs/jobs_$s.jsonl silicon_ext/raw_${F[$m]}_${S[$s]}.jsonl "$LIMIT" 20
    done ) &
done
wait
echo ALL_SAMPLING_DONE
