#!/usr/bin/env bash


# ============================================================
# Configuration
# ============================================================
N_PPOOL=1 #Number of processes at the same time
SCRIPT="/home/malberti/Unix_Folders/SWEEP2/Script/DEWEY_v6"

# Define your vps and sessions
VPS=(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 33 34 35 36 37 38 39 40 41 42 43) #(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24) # ## 36 37 38 39 40 41 42 43)          # <-- e.g. vp numbers (zero-padded or not)
SESSIONS=(ses-01 ses-02) # <-- e.g. session names

# ============================================================
# Build job list
# ============================================================
jobs_list=()
for vp in "${VPS[@]}"; do
    for session in "${SESSIONS[@]}"; do
        jobs_list+=("${vp}|${session}")
    done
done

echo ""
echo " Starting | ${#jobs_list[@]} jobs | ${N_PPOOL} parallel"
echo ""

# ============================================================
# Run in parallel (capped at N_PPOOL)
# ============================================================
STATUS_DIR=$(mktemp -d)
trap 'rm -rf "$STATUS_DIR"' EXIT

run_job() {
    local vp="$1" session="$2"
    local subjid
    subjid="sub-$(printf '%02d' "$vp")_${session}"
    local bash_script="${SCRIPT}/bash/${subjid}_SignalDrift_2Metrics.sh"

    bash "$bash_script"
    local rc=$?

    # Each job records its own result and reports it immediately
    echo "$rc" > "${STATUS_DIR}/${subjid}"
    if (( rc == 0 )); then
        echo "  ✅ Done:   ${subjid}"
    else
        echo "  ❌ Failed: ${subjid} (exit code ${rc})"
    fi
}

for job in "${jobs_list[@]}"; do
    vp="${job%%|*}"
    session="${job##*|}"

    # Block while N_PPOOL jobs are running
    while (( $(jobs -rp | wc -l) >= N_PPOOL )); do
        wait -n 2>/dev/null || sleep 0.5
    done

    run_job "$vp" "$session" &
done

# Wait for the last jobs
wait

# ============================================================
# Summary
# ============================================================
n_done=0; n_failed=0
echo -e "\n========== SUMMARY =========="
for f in $(ls "$STATUS_DIR" | sort); do
    rc=$(<"${STATUS_DIR}/${f}")
    if (( rc == 0 )); then
        echo "  ✅  ${f}: done"
        n_done=$((n_done + 1))
    else
        echo "  ❌  ${f}: failed (exit code ${rc})"
        n_failed=$((n_failed + 1))
    fi
done
echo "  ----------------------------"
echo "  ${n_done} done | ${n_failed} failed | ${#jobs_list[@]} total"
echo "=============================="
