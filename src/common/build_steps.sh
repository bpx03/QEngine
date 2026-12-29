# Sourced by the build.sh of the engines: compilers side by side, with a line for each one that ends and a stop at the first that fails.
#   steps_begin <number of steps> <title>;  step <name> <command...> (starts it);  steps_wait (until all started steps have ended)
STEPS_PID=(); STEPS_NAME=(); STEPS_AT=(); STEPS_DONE=0; STEPS_TOTAL=0; STEPS_T0=$SECONDS; STEPS_DIR=""
steps_time() { local s=$1; if [ "$s" -ge 60 ]; then printf '%dm%02ds' $((s / 60)) $((s % 60)); else printf '%ds' "$s"; fi; }
steps_stop() {   # what still runs: each step is a process group of its own
    local p; for p in "${STEPS_PID[@]}"; do if [ -n "$p" ]; then kill -TERM -- "-$p" 2> /dev/null || true; fi; done   # (one may have ended by itself)
    if [ -n "$STEPS_DIR" ]; then rm -rf "$STEPS_DIR"; fi
    STEPS_PID=(); STEPS_DIR=""
}
steps_begin() {
    STEPS_TOTAL=$1; STEPS_DIR=$(mktemp -d)
    trap steps_stop EXIT; trap 'exit 130' INT; trap 'exit 143' TERM; trap 'exit 129' HUP
    echo "$2: $1 steps"
}
step() {
    local name=$1; shift
    set -m; "$@" > "$STEPS_DIR/${#STEPS_PID[@]}" 2>&1 < /dev/null & STEPS_PID+=($!); set +m
    STEPS_NAME+=("$name"); STEPS_AT+=($SECONDS)
}
steps_wait() {
    local i rc left names said=$SECONDS clear="" back=""
    if [ -t 1 ]; then clear=$'\r\033[K'; fi
    local wide; wide=$(tput cols 2> /dev/null || echo 80); wide=$((wide > 54 ? wide - 34 : 20))   # a line longer than the window could not be taken back
    while :; do
        left=0; names=""
        for i in "${!STEPS_PID[@]}"; do
            [ -n "${STEPS_PID[i]}" ] || continue
            if kill -0 "${STEPS_PID[i]}" 2> /dev/null; then left=$((left + 1)); names="$names${names:+, }${STEPS_NAME[i]}"; continue; fi
            rc=0; wait "${STEPS_PID[i]}" || rc=$?
            STEPS_PID[i]=""
            printf '%s' "$back"; back=""
            if [ $rc != 0 ]; then
                echo "FAILED: ${STEPS_NAME[i]} (exit code $rc)"; cat "$STEPS_DIR/$i"
                exit 1
            fi
            STEPS_DONE=$((STEPS_DONE + 1))
            printf '[%2d/%d] %s (%s)\n' $STEPS_DONE $STEPS_TOTAL "${STEPS_NAME[i]}" "$(steps_time $((SECONDS - STEPS_AT[i])))"
            cat "$STEPS_DIR/$i"; said=$SECONDS
        done
        [ $left = 0 ] && break
        if [ -n "$clear" ] && [ ${#names} -gt "$wide" ]; then names="${names:0:$wide}.."; fi
        if [ -n "$clear" ]; then printf '%s        compiling %s ... %s' "$clear" "$names" "$(steps_time $((SECONDS - STEPS_T0)))"; back=$clear
        elif [ $((SECONDS - said)) -ge 30 ]; then echo "        compiling $names ... $(steps_time $((SECONDS - STEPS_T0)))"; said=$SECONDS; fi
        sleep 0.2
    done
}
