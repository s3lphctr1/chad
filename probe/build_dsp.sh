#!/bin/bash
# Builds libgalaxy_skel.so for the Hexagon v79 cDSP with Qualcomm's open-source toolchain (run in WSL).
set -e
B=~/hexagon/clang+llvm-23.1.5-cross-hexagon-unknown-linux-musl/x86_64-linux-gnu/bin
cd "$(dirname "$0")"
$B/clang --target=hexagon-unknown-none-elf -mcpu=hexagonv79 -mhvx -mhvx-length=128b -O2 -fPIC -G0 -ffreestanding -I ~/hexagon-sdk/6.7.0.0/incs -I ~/hexagon-sdk/6.7.0.0/incs/stddef -c galaxy_dsp.c -o galaxy_dsp.o
$B/hexagon-ld.lld -shared --hash-style=sysv -z max-page-size=4096 -z common-page-size=4096 --no-rosegment -z norelro -z separate-loadable-segments -soname libgalaxy_skel.so galaxy_dsp.o -o libgalaxy_skel.so
$B/llvm-readelf -h -l -d --dyn-syms libgalaxy_skel.so | grep -E "LOAD|Machine|Type:|SONAME|galaxy|NEEDED|HASH|Flags"
