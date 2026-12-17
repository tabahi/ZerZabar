#!/usr/bin/env bash
# Build the pinned eSpeak NG used to generate training data, into tmp/espeak-ng/.
#
#     bash scripts/build_espeak.sh
#
# Pinned to a development commit, not a release: Pashto (ps, and the
# ps-x-northwest / ps-x-southeast / ps-x-yusufzai voices) exists only after
# 1.52.0 (2024-12-12). Changing the pin changes the generated data: re-run
# training/eval/espeak_agreement.py and training/preprocessing/espeak_generate.py.
#
# Needs git, cmake, a C/C++ compiler. Point phonemizer at the result with
#     export PHONEMIZER_ESPEAK_LIBRARY=tmp/espeak-ng/install/lib/libespeak-ng.so
#     export ESPEAK_DATA_PATH=tmp/espeak-ng/install/share/espeak-ng-data
# (training/preprocessing/espeak_generate.py sets both itself).
set -euo pipefail

COMMIT=d16b1fcc1c24b4dfaed552605d64c4c5d393f64b   # master, 2026-12-13
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$REPO/tmp/espeak-ng"
SRC="$DIR/src"
PREFIX="$DIR/install"

mkdir -p "$DIR"
if [ ! -d "$SRC/.git" ]; then
    git clone -q https://github.com/espeak-ng/espeak-ng.git "$SRC"
fi
git -C "$SRC" fetch -q origin "$COMMIT" 2>/dev/null || git -C "$SRC" fetch -q origin
git -C "$SRC" checkout -q "$COMMIT"

cmake -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
    -DBUILD_SHARED_LIBS=ON -DUSE_MBROLA=OFF -DUSE_LIBSONIC=OFF -DUSE_LIBPCAUDIO=OFF \
    -DUSE_ASYNC=OFF -DESPEAK_COMPAT=OFF > "$DIR/cmake.log"
cmake --build "$SRC/build" -j "$(nproc)" > "$DIR/build.log"
cmake --install "$SRC/build" > "$DIR/install.log"
echo "$COMMIT" > "$PREFIX/COMMIT"
LD_LIBRARY_PATH="$PREFIX/lib" ESPEAK_DATA_PATH="$PREFIX/share/espeak-ng-data" \
    "$PREFIX/bin/espeak-ng" --version
echo "commit $COMMIT -> $PREFIX"
