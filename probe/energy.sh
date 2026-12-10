#!/system/bin/sh
# Energy test (run on the phone, survives unplugging). Waits 60 s for the USB cable to be unplugged, then runs
# idle / CPU / DSP phases of 90 s each and logs the battery every second. Stops if the battery is above 40.0 C.
cd /data/local/tmp/galaxy
LOG=energy.log
export ADSP_LIBRARY_PATH='/data/local/tmp/galaxy;/vendor/dsp/cdsp;/vendor/dsp'
export GALAXY_CORNER=9
echo "start $(date +%s)" > $LOG
sleep 60
sample() {  # phase name; logs: phase epoch current_now voltage_mV temperature
    while [ -f run.flag ]; do
        b=$(dumpsys battery)
        echo "S $1 $(date +%s) $(echo "$b" | grep 'current now' | grep -o -- '-*[0-9]*') $(echo "$b" | grep '^  voltage' | grep -o '[0-9]*') $(echo "$b" | grep '^  temperature' | grep -o '[0-9]*') $(echo "$b" | grep 'Charge counter' | grep -o '[0-9]*')" >> $LOG
        sleep 1
    done
}
phase() {  # name, command
    t=$(dumpsys battery | grep '^  temperature' | grep -o '[0-9]*')
    if [ "$t" -gt 400 ]; then echo "STOP temperature $t" >> $LOG; exit 1; fi
    touch run.flag
    sample $1 &
    eval "$2" >> $LOG 2>&1
    rm -f run.flag
    wait
    sleep 10  # cool down a little between phases
}
phase idle1 "sleep 90"
phase cpu "./dsp_bench 12288 2048 burn cpu 90"
phase dsp "./dsp_bench 12288 2048 burn dsp 90"
phase idle2 "sleep 90"
echo "done $(date +%s)" >> $LOG
