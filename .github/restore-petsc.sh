#!/usr/bin/env bash
# Populate the pinned EONSim cache from the conda-forge build. The standalone
# GitHub asset for the same release has different bytes. Verify both layers
# before running anything and let upstream restore.sh recheck its original pin.
set -euo pipefail
state=${1:?provide a runner-local state directory}
mkdir -p "$state"
archive="$state/micromamba-2.10.0-0.tar.bz2"
binary="$state/micromamba.download"
curl --fail --location --retry 3 --connect-timeout 30 --max-time 300 \
    https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.10.0-0.tar.bz2 \
    --output "$archive"
printf '%s  %s\n' 9a97976244929bbae28fb1fae504e74a3e7e6d1932870e3a03321f01b7fbd07b "$archive" | sha256sum --check
tar -xOjf "$archive" bin/micromamba > "$binary"
printf '%s  %s\n' 701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd "$binary" | sha256sum --check
mv "$binary" "$state/micromamba"
exec bash eonsim-core/scripts/cloud/restore.sh 3.23.7 "$state"
