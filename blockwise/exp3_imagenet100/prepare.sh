#!/usr/bin/env bash
set -eu
# Cache the original shards once. Extract onto the Pod's local disk for training.
cache=${1:?provide a cache directory}
root=${2:?provide the ImageFolder destination}
mkdir -p "$cache" "$root"
revision=6cc705b814f3a19af8e801d25bb55995ef0ce13e
base="https://huggingface.co/datasets/asafaa/imagenet100-cmc/resolve/$revision"
for split in train val; do
    for part in 01 02 03 04 05; do
        file="imagenet100_cmc_${split}_part${part}.zip"
        if [[ ! -f "$cache/$file" ]]; then
            curl --fail --location --silent --show-error --retry 4 "$base/$file" -o "$cache/$file.partial"
            mv "$cache/$file.partial" "$cache/$file"
        fi
        unzip -oq "$cache/$file" -d "$root"
    done
done
