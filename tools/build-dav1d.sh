#!/bin/sh
# Build the pinned dav1d that the Linux and macOS wheels bundle, into the prefix
# given as the first argument. Needs meson, ninja and, on x86-64, nasm.
set -eu

version=1.5.5
checksum=1bd117c17b6cb0a40278d87c068e76bffef80baa196662b08711b9fa4b10b8ac37fecb2ba00c77cfac9c3d1d94eb3e942663f7bf0fa3e4168723e4d08d937152
prefix=${1:?usage: build-dav1d.sh <prefix>}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

curl --fail --location --retry 3 \
    "https://github.com/videolan/dav1d/archive/$version.tar.gz" -o "$work/dav1d.tar.gz"
# busybox's sha512sum reads the list from a file, not from standard input.
printf '%s  %s\n' "$checksum" "$work/dav1d.tar.gz" > "$work/sums"
if command -v sha512sum > /dev/null; then
    sha512sum -c "$work/sums"
else
    shasum -a 512 -c "$work/sums"
fi
mkdir "$work/source"
tar -xzf "$work/dav1d.tar.gz" --strip-components=1 -C "$work/source"

meson setup "$work/build" "$work/source" --prefix "$prefix" --libdir lib \
    --buildtype release --default-library shared \
    -Denable_tests=false -Denable_tools=false
meson install -C "$work/build"
