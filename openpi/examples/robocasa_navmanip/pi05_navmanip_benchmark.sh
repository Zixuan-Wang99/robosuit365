#!/bin/bash
# ============================================================
# Nav + Manip benchmark launcher (tmux mode)
#
# Auto-deploys BOTH models for the navigate-then-manipulate benchmark:
#   - pi0.5 manipulation servers : tmux sessions nm_policy_0 .. nm_policy_1  (ports 8000-8001)
#   - LoGoPlanner nav servers    : tmux sessions nm_nav_0   .. nm_nav_1      (ports 9000-9001)
#   - Sim workers                : tmux sessions nm_worker_0 .. nm_worker_1
#   - Separate LOG_DIR; does NOT touch the original eval sessions/logs.
#
# Resource layout (all on GPU 0 by default):
#   2 x pi0.5  @ 0.2 mem each  +  2 x logoplanner @ 0.2 mem each  = 0.8 of the GPU.
#
# Phase-1 (navigation) is driven by NAV_BACKEND:
#   logoplanner : each worker talks to its OWN LoGoPlanner server (the server is a
#                 global singleton, so it CANNOT be shared across workers -> 1:1,
#                 hence NUM_WORKERS == number of nav servers).
#   pi05        : navigation also uses the pi0.5 VLA (no nav servers started).
#
# Usage:
#   bash pi05_navmanip_benchmark.sh            # launch everything (pi0.5 + logoplanner)
#   bash pi05_navmanip_benchmark.sh stop       # kill all nm_* sessions
#
#   REUSE_POLICY=1 bash pi05_navmanip_benchmark.sh   # reuse pi0.5 servers on 8000-8001
#   REUSE_NAV=1    bash pi05_navmanip_benchmark.sh   # reuse logoplanner servers on 9000+
#   NAV_BACKEND=pi05 bash pi05_navmanip_benchmark.sh # nav with pi0.5 (skip nav servers)
# ============================================================

OPENPI_DIR="/data/oss_bucket_2/wangzixuan/robosuite/openpi"
CHECKPOINT_DIR="/data/oss_bucket_2/wangzixuan/robocasa_checkpoint/pi05_pretrain_human300/multitask_learning/75000"
LOG_DIR="/data/oss_bucket_2/wangzixuan/robocasa_logs/navmanip_benchmark_v2"
NAVMANIP_DIR="${OPENPI_DIR}/examples/robocasa_navmanip"

ENV_VARS="export __EGL_VENDOR_LIBRARY_DIRS=/data/oss_bucket_2/wangzixuan/egl_vendor; \
export MUJOCO_GL=egl; \
export PYTHONPATH=${NAVMANIP_DIR}:\$PYTHONPATH"

# Benchmark config
TASK_SET="navmanip"
SPLIT="target"
NUM_TRIALS=10
SEED=42
SWITCH_MODE="both"        # gt | model | both
NAV_BUDGET=800
MANIP_BUDGET=3000

# Navigation backend (SAME spawn/setting for both, so they are directly comparable):
#   "logoplanner" -> NavDP point-goal nav model for the nav phase (needs nav servers).
#   "pi05"        -> the pi0.5 manipulation VLA ALSO drives navigation, using the
#                    natural-language nav instruction ("find the fridge"). No nav
#                    servers. This is the "pi0.5 does nav+manip" baseline:
#                        NAV_BACKEND=pi05 bash pi05_navmanip_benchmark.sh
NAV_BACKEND="${NAV_BACKEND:-logoplanner}"

# pi0.5 manipulation policy server config (2 servers, 0.2 GPU mem each)
NUM_POLICIES=2
PORTS=(8000 8001)
GPU_MEM_FRACTION="0.2"
REUSE_POLICY="${REUSE_POLICY:-0}"

# Worker config: 1 worker per (policy, nav) server -> 2 workers.
# The 6 navmanip tasks are sharded across workers (worker_index % num_workers).
NUM_WORKERS=2
WORKERS_PER_POLICY=1

# LoGoPlanner navigation server config (one server per worker; ports LOGO_BASE_PORT+idx)
LOGO_DIR="/data/oss_bucket_2/wangzixuan/NavDP/baselines/logoplanner"
LOGO_CKPT="/data/oss_bucket_2/wangzixuan/NavDP/logoplanner_checkpoint/logoplanner_policy.ckpt"
LOGO_PYTHON="/home/wzx536126/.conda/envs/navdp/bin/python"
LOGO_BASE_PORT=9000
# Two "when to stop" knobs for the nav model (see README / step explanation):
#  - stop_threshold: stop+rotate when the best trajectory's critic < this value.
#    MORE NEGATIVE => stops less readily => keeps going. Sent to the server per reset.
LOGO_STOP_THRESHOLD="-3.0"
#  - min_traj_length (m): if the predicted path is shorter than this the model zeroes
#    its forward motion (this is what makes it halt ~0.5m short of the goal). LOWER it
#    to let the robot approach the goal more closely. Server CLI arg.
LOGO_MIN_TRAJ_LENGTH="0.2"
LOGO_MEM_FRACTION="0.2"     # cap each logoplanner process to 0.2 of the GPU
# GPUs to round-robin the nav servers over. Both share GPU 0 by default (2x0.2 nav +
# 2x0.2 pi0.5 = 0.8). If you hit CUDA OOM, spread them, e.g. NAV_GPUS=(0 1).
NAV_GPUS=(0)
REUSE_NAV="${REUSE_NAV:-0}"

CONDA_ACTIVATE="source activate robocasa_opt_new 2>/dev/null || conda activate robocasa_opt_new 2>/dev/null || true"
NAV_CONDA_ACTIVATE="source activate navdp 2>/dev/null || conda activate navdp 2>/dev/null || true"

# ------------------------------------------------------------
# Stop mode
# ------------------------------------------------------------
if [ "${1:-}" = "stop" ]; then
    echo "Stopping all nm_* sessions..."
    for i in $(seq 0 $((NUM_POLICIES - 1))); do
        tmux kill-session -t "nm_policy_${i}" 2>/dev/null && echo "  Killed nm_policy_${i}" || true
    done
    for i in $(seq 0 $((NUM_WORKERS - 1))); do
        tmux kill-session -t "nm_nav_${i}" 2>/dev/null && echo "  Killed nm_nav_${i}" || true
    done
    for i in $(seq 0 $((NUM_WORKERS - 1))); do
        tmux kill-session -t "nm_worker_${i}" 2>/dev/null && echo "  Killed nm_worker_${i}" || true
    done
    echo "Done."
    exit 0
fi

echo "============================================================"
echo "  Nav+Manip benchmark"
echo "  manip=pi0.5 (${NUM_POLICIES} servers @ ${GPU_MEM_FRACTION})  nav=${NAV_BACKEND}  workers=${NUM_WORKERS}"
echo "  task_set=${TASK_SET} split=${SPLIT} switch_mode=${SWITCH_MODE}"
echo "============================================================"

# ------------------------------------------------------------
# Phase 1: pi0.5 manipulation policy servers (skipped if REUSE_POLICY=1)
# ------------------------------------------------------------
if [ "${REUSE_POLICY}" != "1" ]; then
    echo "[Phase 1] Starting pi0.5 policy servers..."
    for i in $(seq 0 $((NUM_POLICIES - 1))); do
        PORT=${PORTS[$i]}
        SESSION_NAME="nm_policy_${i}"
        tmux kill-session -t "${SESSION_NAME}" 2>/dev/null || true
        POLICY_CMD="${CONDA_ACTIVATE}; ${ENV_VARS}; \
export XLA_PYTHON_CLIENT_MEM_FRACTION=${GPU_MEM_FRACTION}; \
export CUDA_VISIBLE_DEVICES=0; \
cd ${OPENPI_DIR}; \
echo '[Policy ${i}] port ${PORT}'; \
python scripts/serve_policy.py \
    --port=${PORT} policy:checkpoint \
    --policy.config=pi05_pretrain_human300 \
    --policy.dir=${CHECKPOINT_DIR}"
        tmux new-session -d -s "${SESSION_NAME}" "${POLICY_CMD}"
        echo "  [Policy ${i}] tmux '${SESSION_NAME}' -> port ${PORT}"
    done

    echo "[Phase 2] Waiting for pi0.5 policy servers..."
    for i in $(seq 0 $((NUM_POLICIES - 1))); do
        PORT=${PORTS[$i]}
        RETRIES=0; MAX_RETRIES=120
        while ! curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:${PORT}/healthz" 2>/dev/null | grep -q "200"; do
            RETRIES=$((RETRIES + 1))
            if [ "${RETRIES}" -ge "${MAX_RETRIES}" ]; then
                echo "  [Policy ${i}] ERROR: port ${PORT} not ready. tmux attach -t nm_policy_${i}"
                exit 1
            fi
            sleep 5
        done
        echo "  [Policy ${i}] Ready on port ${PORT}"
    done
else
    echo "[Phase 1/2] REUSE_POLICY=1 -> using existing pi0.5 servers on ports ${PORTS[*]}"
fi

# ------------------------------------------------------------
# Phase 2b: LoGoPlanner navigation servers (one per worker; skipped unless nav=logoplanner)
# ------------------------------------------------------------
if [ "${NAV_BACKEND}" = "logoplanner" ]; then
    if [ "${REUSE_NAV}" != "1" ]; then
        echo "[Phase 2b] Starting LoGoPlanner nav servers (one per worker)..."
        for WORKER_IDX in $(seq 0 $((NUM_WORKERS - 1))); do
            LOGO_PORT=$((LOGO_BASE_PORT + WORKER_IDX))
            NAV_GPU=${NAV_GPUS[$((WORKER_IDX % ${#NAV_GPUS[@]}))]}
            SESSION_NAME="nm_nav_${WORKER_IDX}"
            tmux kill-session -t "${SESSION_NAME}" 2>/dev/null || true
            NAV_CMD="${NAV_CONDA_ACTIVATE}; \
export CUDA_VISIBLE_DEVICES=${NAV_GPU}; \
cd ${LOGO_DIR}; \
echo '[Nav ${WORKER_IDX}] logoplanner port ${LOGO_PORT} gpu ${NAV_GPU} mem ${LOGO_MEM_FRACTION}'; \
${LOGO_PYTHON} logoplanner_server.py \
    --port ${LOGO_PORT} \
    --checkpoint ${LOGO_CKPT} \
    --gpu_mem_fraction ${LOGO_MEM_FRACTION} \
    --min_traj_length ${LOGO_MIN_TRAJ_LENGTH}; \
echo '[Nav ${WORKER_IDX}] Exited:' \$?; exec bash"
            tmux new-session -d -s "${SESSION_NAME}" "${NAV_CMD}"
            echo "  [Nav ${WORKER_IDX}] tmux '${SESSION_NAME}' -> port ${LOGO_PORT} (gpu ${NAV_GPU})"
        done

        echo "[Phase 2b] Waiting for LoGoPlanner nav servers..."
        for WORKER_IDX in $(seq 0 $((NUM_WORKERS - 1))); do
            LOGO_PORT=$((LOGO_BASE_PORT + WORKER_IDX))
            RETRIES=0; MAX_RETRIES=120
            # Flask answers any HTTP request once it is up (404/405 on unknown/GET
            # routes); a non-000 status code means the port is listening.
            while [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "http://127.0.0.1:${LOGO_PORT}/" 2>/dev/null)" = "000" ]; do
                RETRIES=$((RETRIES + 1))
                if [ "${RETRIES}" -ge "${MAX_RETRIES}" ]; then
                    echo "  [Nav ${WORKER_IDX}] ERROR: port ${LOGO_PORT} not ready. tmux attach -t nm_nav_${WORKER_IDX}"
                    exit 1
                fi
                sleep 5
            done
            echo "  [Nav ${WORKER_IDX}] Ready on port ${LOGO_PORT}"
        done
    else
        echo "[Phase 2b] REUSE_NAV=1 -> using existing LoGoPlanner servers on ports ${LOGO_BASE_PORT}+"
    fi
else
    echo "[Phase 2b] NAV_BACKEND=pi05 -> navigation uses pi0.5 (no nav servers started)"
fi

# ------------------------------------------------------------
# Phase 3: simulation workers
# ------------------------------------------------------------
echo "[Phase 3] Starting workers..."
for WORKER_IDX in $(seq 0 $((NUM_WORKERS - 1))); do
    POLICY_IDX=$((WORKER_IDX / WORKERS_PER_POLICY))
    if [ "${POLICY_IDX}" -ge "${NUM_POLICIES}" ]; then POLICY_IDX=$((NUM_POLICIES - 1)); fi
    PORT=${PORTS[$POLICY_IDX]}
    SESSION_NAME="nm_worker_${WORKER_IDX}"

    # Navigation backend args
    NAV_ARGS="--args.nav_backend ${NAV_BACKEND}"
    if [ "${NAV_BACKEND}" = "logoplanner" ]; then
        LOGO_PORT=$((LOGO_BASE_PORT + WORKER_IDX))
        NAV_ARGS="${NAV_ARGS} --args.logo_host 127.0.0.1 --args.logo_port ${LOGO_PORT} --args.logo_stop_threshold ${LOGO_STOP_THRESHOLD}"
    fi

    tmux kill-session -t "${SESSION_NAME}" 2>/dev/null || true
    WORKER_CMD="${CONDA_ACTIVATE}; ${ENV_VARS}; \
cd ${NAVMANIP_DIR}; \
echo '[Worker ${WORKER_IDX}] Policy ${POLICY_IDX} (port ${PORT}) nav=${NAV_BACKEND}'; \
python navmanip_main.py \
    --args.host 127.0.0.1 \
    --args.port ${PORT} \
    ${NAV_ARGS} \
    --args.task_set ${TASK_SET} \
    --args.split ${SPLIT} \
    --args.num_trials ${NUM_TRIALS} \
    --args.seed ${SEED} \
    --args.switch_mode ${SWITCH_MODE} \
    --args.nav_budget ${NAV_BUDGET} \
    --args.manip_budget ${MANIP_BUDGET} \
    --args.log_dir ${LOG_DIR} \
    --args.num_workers ${NUM_WORKERS} \
    --args.worker_index ${WORKER_IDX}; \
echo '[Worker ${WORKER_IDX}] Exited:' \$?; exec bash"
    tmux new-session -d -s "${SESSION_NAME}" "${WORKER_CMD}"
    echo "  [Worker ${WORKER_IDX}] tmux '${SESSION_NAME}' -> Policy ${POLICY_IDX} (port ${PORT})"
done

echo ""
echo "============================================================"
echo "  Launched."
echo "    pi0.5 manip : nm_policy_0..$((NUM_POLICIES-1))  (ports ${PORTS[*]})"
if [ "${NAV_BACKEND}" = "logoplanner" ]; then
echo "    logoplanner : nm_nav_0..$((NUM_WORKERS-1))     (ports ${LOGO_BASE_PORT}..$((LOGO_BASE_PORT+NUM_WORKERS-1)))"
fi
echo "    workers     : nm_worker_0..$((NUM_WORKERS-1))"
echo "  Logs: ${LOG_DIR}"
echo "  Attach:  tmux attach -t nm_worker_0   (or nm_nav_0 / nm_policy_0)"
echo "  Stop:    bash $0 stop"
echo "============================================================"
