#!/usr/bin/env bash
# One process per GPU. Run from the repository root.
set -e
group=${1:?baseline or diffusion}
domain=${2:?binary, continuous, cifar10, shapes-A or shapes-B}
mode=${3:-full}
out=${OUT:-hypercube/results/coupled}
device=${DEVICE:-cuda}
case "$group" in
    baseline) methods=(M0 M1 M2) ;;
    diffusion) methods=(M3 M4) ;;
    *) exit 2 ;;
esac
case "$domain" in
    binary|continuous) seeds=(0 1 2 3 4); tree="$out" ;;
    cifar10|shapes-A|shapes-B) seeds=(0 1 2); tree="$out/runs" ;;
    *) exit 2 ;;
esac
smoke=()
case "$mode" in
    smoke) [[ "$domain" != binary && "$domain" != continuous ]] || exit 2
           seeds=(0); tree="$out/smoke"; smoke=(--smoke) ;;
    full) ;;
    *) exit 2 ;;
esac
pilot=()
if [[ "$group" == diffusion ]]; then
    pilot=(--pilot "${PILOT:?Set PILOT to the reviewed Phase 0 record for this domain}")
fi
for seed in "${seeds[@]}"; do
    for method in "${methods[@]}"; do
        if [[ "$domain" == binary && ( "$method" == M2 || "$method" == M4 ) ]]; then continue; fi
        folder="$tree/$domain/$method/seed-$seed"
        mkdir -p "$folder"
        log="$folder/attempt-$(date -u +%Y%m%dT%H%M%S)-$$.log"
        args=("$domain" "$method" "$seed" --device "$device" --output "$out")
        if (
            if [[ "$domain" == binary || "$domain" == continuous ]]; then
                python -u -m hypercube.coupled.synthetic "${args[@]}" "${pilot[@]}" --archive "${ARCHIVE:-hypercube/results}"
            else
                args+=(--data "${DATA:?Set DATA to the dataset directory}" "${smoke[@]}")
                python -u -m hypercube.coupled.images train "${args[@]}" "${pilot[@]}" || exit $?
                python -u -m hypercube.coupled.images evaluate "${args[@]}"
            fi
        ) >"$log" 2>&1; then
            echo 0 > "$folder/exit-code"
        else
            code=$?
            echo "$code" > "$folder/exit-code"
            echo "Failed: $folder ($log)" >&2
            exit "$code"
        fi
    done
done
