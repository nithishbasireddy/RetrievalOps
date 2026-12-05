#!/usr/bin/env bash
# User-space workaround for "Failed to initialize NVML: Driver/library version mismatch" (driver
# packages updated, machine not rebooted). Downloads the userspace libraries matching the LOADED
# kernel module into /scratch/$USER/nvml-<version>/lib (apt verifies the package hash); no root,
# nothing on the system changes. serve_judge.sh then uses them automatically.
set -euo pipefail
V=$(sed -n 's/.*Kernel Module.*  \([0-9.]*\)  .*/\1/p' /proc/driver/nvidia/version)
D=/scratch/$USER/nvml-$V; mkdir -p "$D/lib"; cd "$D"
PKG=$(apt-cache madison libnvidia-compute-${V%%.*} | awk -v v="$V" '$3 ~ "^"v {print $3; exit}')
[ -n "$PKG" ] || { echo "no libnvidia-compute package for driver $V in apt sources" >&2; exit 1; }
apt-get download "libnvidia-compute-${V%%.*}=$PKG"
dpkg-deb -x libnvidia-compute-*_"$PKG"_amd64.deb x
cp -a x/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.$V x/usr/lib/x86_64-linux-gnu/libcuda.so.$V lib/
cd lib && ln -sf libnvidia-ml.so.$V libnvidia-ml.so.1 && ln -sf libcuda.so.$V libcuda.so.1
LD_LIBRARY_PATH=$D/lib nvidia-smi -L
