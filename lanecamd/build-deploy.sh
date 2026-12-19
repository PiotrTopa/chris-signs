#!/bin/sh
# Bench helper: compile lanecamd on the car phone (compiler + ncnn tree there) and put it on poco2.
set -e
cd "$(dirname "$0")"
scp -q main.cc user@10.42.0.1:/tmp/lanecamd.cc
ssh user@10.42.0.1 'cd /tmp && N=$HOME/vulkan-work/ncnn && B=$N/build && nice g++ -O2 -mcpu=native -std=c++17 -fopenmp -Wall -Wextra -Wno-comment -isystem $N/src -isystem $B/src lanecamd.cc -o lanecamd $B/src/libncnn.a -Wl,--start-group $B/glslang/SPIRV/libSPIRV.a $B/glslang/glslang/libglslang.a $B/glslang/glslang/libMachineIndependent.a $B/glslang/glslang/libGenericCodeGen.a $B/glslang/glslang/OSDependent/Unix/libOSDependent.a $B/glslang/glslang/libglslang-default-resource-limits.a -Wl,--end-group -ljpeg -ldl -lpthread'
T=$(mktemp); scp -q user@10.42.0.1:/tmp/lanecamd $T; scp -q $T user@10.42.0.94:lanecam/lanecamd; rm -f $T; echo deployed
