#!/system/bin/sh
# Starts Galaxy chat on the phone. Extra options are passed on, e.g.: sh chat.sh -r off
# NO_COLOR=1 sh chat.sh : plain text, for old Windows consoles
cd /data/local/tmp/galaxy
export GALAXY_CACHE_KEEP=${GALAXY_CACHE_KEEP:-4} GALAXY_CACHE_BIAS=${GALAXY_CACHE_BIAS:-1}  # cache-aware routing, see SPEC
exec ./engine --chat Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf "$@"
