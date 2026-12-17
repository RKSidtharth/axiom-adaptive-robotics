#!/bin/bash
cat /etc/os-release
uname -rm
nproc
free -h
df -h .
which -a python3 git ros2 nvcc nvidia-smi
python3 -V
git --version
if command -v nvidia-smi >/dev/null; then
  nvidia-smi
else
  echo "NVIDIA driver and VRAM unavailable"
fi
for p in /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max; do
  if test -r "$p"; then cat "$p"; fi
done
echo "Selected build: CPU"
