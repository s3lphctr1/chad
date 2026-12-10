#!/bin/bash
# Unpacks only the header folders of the public Hexagon SDK archive into ~/hexagon-sdk (run in WSL).
set -e
A=/mnt/e/Galaxy/tools/hexagon/hexagon-sdk-v6.7.0.0-amd64-lnx.tar.xz
mkdir -p ~/hexagon-sdk
tar -tJf "$A" | grep -E '/(incs|rtos/qurt/computev79/include)/' | grep -E '\.h$' > /tmp/sdk_headers.txt
wc -l < /tmp/sdk_headers.txt
tar -xJf "$A" -C ~/hexagon-sdk -T /tmp/sdk_headers.txt
find ~/hexagon-sdk -name 'HAP_power.h' -o -name 'qurt_thread.h' -o -name 'HAP_compute_res.h' | head
