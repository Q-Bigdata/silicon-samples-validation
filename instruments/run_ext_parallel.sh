#!/usr/bin/env bash
# One process per model and study (resumable): run_ext_parallel.sh CONC MODEL...
cd "$(dirname "$0")/.."
CONC=$1; shift
declare -A F=([gpt-6.2-sol]=GPT62Sol [gpt-6.1-terra]=GPT61Terra [gpt-6-luna]=GPT6Luna [gemini-4-neon]=Gemini4Neon [gemini-4-hydrogen]=Gemini4Hydrogen)
declare -A S=([gss]=GSS [persona]=Persona [ml1]=ML1 [framing]=Framing)
for m in "$@"; do for s in gss persona ml1 framing; do
  python3 -I instruments/runner_multi.py "$m" jobs/jobs_$s.jsonl silicon_ext/raw_${F[$m]}_${S[$s]}.jsonl all "$CONC" &
done; done
wait
echo ALL_SAMPLING_DONE
