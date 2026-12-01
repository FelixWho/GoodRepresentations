#!/usr/bin/env bash
# Run detached from a dedicated pod, after preparing its local datasets.
set -eu
role=${1:?baseline or diffusion}
root=${2:?shared campaign directory}
data=${3:?local dataset directory}
expected=${4:?expected pod id}
[[ "$role" == baseline || "$role" == diffusion ]]
[[ -n "${RUNPOD_API_KEY:-}" && "${RUNPOD_POD_ID:-}" == "$expected" ]]
exec 8>"/tmp/coupled-worker-$expected.lock"
flock -n 8 || exit 1

stop_self() {
    echo "$?" > "$root/${GR_WORKER_LABEL:-$role}.exit"
    while true; do
        if python - <<'PY'
import os
import requests

pod = os.environ["RUNPOD_POD_ID"]
response = requests.post(
    "https://api.runpod.io/graphql",
    headers={"Authorization": "Bearer " + os.environ["RUNPOD_API_KEY"]},
    json={
        "query": "mutation ($id: String!) { podStop(input: {podId: $id}) { id desiredStatus } }",
        "variables": {"id": pod},
    },
    timeout=20,
)
response.raise_for_status()
result = response.json()
if (result.get("data") or {}).get("podStop", {}).get("id") != pod:
    raise RuntimeError(result.get("errors", "Stop request was not acknowledged"))
PY
        then
            return
        fi
        sleep 15
    done
}
trap stop_self EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
echo "Started $role on $expected at $(date -u)"
if [[ "${5:-}" == "--long-images" ]]; then
    bash hypercube/coupled/prepare_long_images.sh "$data" "$root"
fi
python -u -m hypercube.coupled.worker "$role" "$root" "$data" "${@:5}"
