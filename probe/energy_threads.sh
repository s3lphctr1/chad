#!/system/bin/sh
# Energy per generated token with 8, 4 and 2 CPU threads (run on the phone, survives unplugging).
# Waits 60 s for the cable to be unplugged; stops if the battery is above 40.0 C.
cd /data/local/tmp/galaxy
LOG=energy.log
G=Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
P='Write a long, detailed story about a young dragon who travels the world to learn how to cook. Describe every city, every teacher and every dish.'
echo "start $(date +%s)" > $LOG
sleep 60
sample() {
    while [ -f run.flag ]; do
        b=$(dumpsys battery)
        echo "S $1 $(date +%s) $(echo "$b" | grep 'current now' | grep -o -- '-*[0-9]*') $(echo "$b" | grep '^  voltage' | grep -o '[0-9]*') $(echo "$b" | grep '^  temperature' | grep -o '[0-9]*') $(echo "$b" | grep 'Charge counter' | grep -o '[0-9]*')" >> $LOG
        sleep 1
    done
}
phase() {
    t=$(dumpsys battery | grep '^  temperature' | grep -o '[0-9]*')
    if [ "$t" -gt 400 ]; then echo "STOP temperature $t" >> $LOG; exit 1; fi
    touch run.flag
    sample $1 &
    echo "PHASE $1 begin $(date +%s)" >> $LOG
    eval "$2" >> $LOG 2>&1
    echo "PHASE $1 end $(date +%s)" >> $LOG
    rm -f run.flag
    wait
    sleep 10
}
gen() { echo "OMP_NUM_THREADS=$1 ./engine --qwen $G -n 400 -i \"$P\" > /dev/null"; }
phase idle1 "sleep 60"
phase t8 "$(gen 8)"
phase t4 "$(gen 4)"
phase t2 "$(gen 2)"
phase idle2 "sleep 60"
echo "done $(date +%s)" >> $LOG
