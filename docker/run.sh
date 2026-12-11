#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Manage the COMPASS docker dev container.
#
# Usage:
#   ./docker/run.sh build [tag]               # build; COMPASS_BASE_IMAGE overrides the base image
#   ./docker/run.sh assets [--hf-token TOK]   # download USDs + X-Mobility ckpt to ./assets
#                         [--nurec-scene SCENE]  # also download a NuRec scene folder
#   ./docker/run.sh up                        # idempotent: start daemon container if not running
#   ./docker/run.sh down                      # docker rm -f the container
#   ./docker/run.sh exec <cmd> [...]          # one-shot exec inside the running container
#   ./docker/run.sh shell                     # escape hatch: drop into bash inside the container
#   ./docker/run.sh status                    # show container + image state
#
# Companion: `source ./docker/activate` for a Python-venv-like dev experience.

set -eu

# Repo root: the dir containing this script's parent (docker/run.sh → COMPASS/).
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Image tag. Override via `./docker/run.sh build mytag` then `COMPASS_IMAGE_TAG=mytag ./docker/run.sh up`.
IMAGE_TAG="${COMPASS_IMAGE_TAG:-latest}"
IMAGE_NAME="compass-rl:${IMAGE_TAG}"

# Container name = "compass-<user>-<8-hex of repo path>". Hashing the absolute repo
# path means multiple checkouts of COMPASS coexist without colliding, and the same
# checkout always lands on the same container across shells / reboots.
_REPO_HASH="$(printf '%s' "${REPO_ROOT}" | sha1sum | cut -c1-8)"
CONTAINER_NAME="compass-$(id -un)-${_REPO_HASH}"

# Writable shader cache lives outside the repo so a `git clean` doesn't nuke it.
KIT_CACHE_DIR="${HOME}/.cache/compass/kit"
# Kit's persistent-state dir (pip-extension venv, user.config.json, screenshots).
# /isaac-sim/kit/data in the image is mode 750 root:isaac-sim — readable but not
# writable by our host-uid user, so Kit spams PermissionError on every launch.
# Mounting a host-uid-owned dir over it silences the noise.
KIT_DATA_DIR="${HOME}/.cache/compass/kit-data"
# Newer Isaac Lab images enable Omniverse Hub with an image-owned cache.
HUB_CACHE_DIR="${HOME}/.cache/compass/hub"

# ──────────────────────────────────────────────────────────────────────────────
# Output helpers (lifted from ros2_deployment/prepare_assets.sh).
# ──────────────────────────────────────────────────────────────────────────────
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; BLUE='\033[0;34m'; NC='\033[0m'
info()    { echo -e "${GREEN}[INFO]${NC} $*"; }
warn()    { echo -e "${YELLOW}[WARNING]${NC} $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*" >&2; }
step()    { echo -e "${BLUE}[STEP]${NC} $*"; }

# ──────────────────────────────────────────────────────────────────────────────
# Single source of truth for `docker run` flags. Used by `up`.
# Keep the mount list minimal — the repo bind-mount covers code + configs +
# assets, so we only add X11 socket forwarding and the kit shader cache.
# ──────────────────────────────────────────────────────────────────────────────
CONT_REPO_DIR="/workspace/COMPASS"
# Isaac Lab mirrors remote assets under tempfile.gettempdir(); image /tmp caches
# may be root-owned. Keep each host user's downloads writable and persistent.
REPO_TMP_DIR=".cache/compass/tmp-$(id -u)"

_compass_run_args() {
    mkdir -p "${KIT_CACHE_DIR}" "${KIT_DATA_DIR}" "${HUB_CACHE_DIR}" "${REPO_ROOT}/${REPO_TMP_DIR}"
    local args=(
        --name "${CONTAINER_NAME}"
        --gpus all
        --net=host
        # NCCL's host-memory transport exceeds Docker's 64 MB shm default.
        --shm-size "${COMPASS_SHM_SIZE:-1g}"
        --ulimit memlock=-1
        # RTX shared-memory handles and video recording also consume file descriptors.
        --ulimit nofile=65536:65536
        --user "$(id -u):$(id -g)"
        # Isaac Sim's install at /isaac-sim is mode drwxr-x--- with group
        # `isaac-sim` (GID 1234 in the base image). Adding our host user to
        # that group at runtime is the minimal way to grant access without
        # modifying the base image.
        --group-add 1234
        # Repo bind-mount overrides the COPY in Dockerfile.rl so host edits hot-reload.
        # Path is /workspace/COMPASS to leave /workspace/isaaclab (Isaac Lab installation,
        # from the base image) intact and accessible.
        -v "${REPO_ROOT}:${CONT_REPO_DIR}"
        -v "/tmp/.X11-unix:/tmp/.X11-unix:rw"
        -v "${KIT_CACHE_DIR}:/isaac-sim/kit/cache"
        -v "${KIT_DATA_DIR}:/isaac-sim/kit/data"
        -v "${HUB_CACHE_DIR}:/var/cache/hub"
        # HOME=/workspace/COMPASS puts pip / pre-commit / huggingface caches under
        # the bind-mount so they survive `down` + `up`. Caches land in ./.cache/
        # which is gitignored.
        -e "HOME=${CONT_REPO_DIR}"
        -e "TMPDIR=${CONT_REPO_DIR}/${REPO_TMP_DIR}"
        # Host users supplied by LDAP/SSSD may be absent from /etc/passwd.
        # getpass.getuser() checks these before attempting a passwd lookup.
        -e "USER=$(id -un)"
        -e "LOGNAME=$(id -un)"
        # DISPLAY is intentionally NOT set here: a headless run must not depend on the
        # host X server (Kit fails with GLXBadFBConfig when DISPLAY=:0). It is forwarded
        # per-exec only when a viewport is requested (--viz/--visualizer) or for `shell`.
        -e "WANDB_API_KEY=${WANDB_API_KEY:-}"
        -e "HF_TOKEN=${HF_TOKEN:-}"
        # Already ENV in Dockerfile.rl; redundant flags are harmless and explicit.
        -e "ACCEPT_EULA=Y"
        -e "OMNI_KIT_ALLOW_ROOT=1"
        # Resolve local host accounts inside the container. Directory-service
        # accounts may not appear in these files; USER/LOGNAME above cover
        # environment-based username lookups such as getpass.getuser().
        -v "/etc/passwd:/etc/passwd:ro"
        -v "/etc/group:/etc/group:ro"
        --workdir "${CONT_REPO_DIR}"
        --detach
    )
    # Host-specific NCCL workaround; keep direct GPU transfers enabled by default.
    if [[ -n "${NCCL_P2P_DISABLE:-}" ]]; then
        args+=(-e "NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE}")
    fi
    printf '%s\n' "${args[@]}"
}

# ──────────────────────────────────────────────────────────────────────────────
# Subcommands.
# ──────────────────────────────────────────────────────────────────────────────
cmd_build() {
    local tag="${1:-${IMAGE_TAG}}"
    local build_args=()
    # Leave the default in Dockerfile.rl so direct Docker builds use it too.
    if [[ -n "${COMPASS_BASE_IMAGE:-}" ]]; then
        build_args+=(--build-arg "COMPASS_BASE_IMAGE=${COMPASS_BASE_IMAGE}")
    fi
    step "Building ${IMAGE_NAME/:*/:${tag}} from docker/Dockerfile.rl"
    cd "${REPO_ROOT}"
    docker build --network=host -f docker/Dockerfile.rl "${build_args[@]}" -t "compass-rl:${tag}" .
    info "Build complete: compass-rl:${tag}"
}

cmd_assets() {
    "${REPO_ROOT}/docker/prepare_assets.sh" "$@"
}

_compass_log_nccl() {
    # Read the container's setting, since `up` may reuse an existing container.
    local p2p_disable
    if ! p2p_disable=$(docker exec "${CONTAINER_NAME}" sh -c 'printf "%s" "${NCCL_P2P_DISABLE:-unset}"'); then
        warn "Could not read the container's NCCL_P2P_DISABLE setting."
        return 0
    fi
    if [[ "${p2p_disable}" == "1" ]]; then
        info "NCCL P2P: disabled (NCCL_P2P_DISABLE=1)"
    else
        info "NCCL P2P: not disabled by environment (NCCL_P2P_DISABLE=${p2p_disable})"
    fi
}

cmd_up() {
    if docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
        info "Container already running: ${CONTAINER_NAME}"
        _compass_log_nccl
        return 0
    fi
    if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
        # Stopped container with the same name — start it back up.
        step "Restarting existing container: ${CONTAINER_NAME}"
        docker start "${CONTAINER_NAME}" >/dev/null
        info "Container running: ${CONTAINER_NAME}"
        _compass_log_nccl
        return 0
    fi

    if ! docker image inspect "${IMAGE_NAME}" >/dev/null 2>&1; then
        error "Image ${IMAGE_NAME} not found. Run: ./docker/run.sh build"
        exit 1
    fi

    step "Starting container: ${CONTAINER_NAME} (image: ${IMAGE_NAME})"
    # Allow X11 connections from the docker user (no-op if no X server / xhost).
    xhost +SI:localuser:"$(id -un)" >/dev/null 2>&1 || true

    # Override the image's entrypoint (Isaac Sim's runheadless.sh) with `sleep
    # infinity` so the container stays alive as a passive shell host. We exec
    # actual commands via `docker exec`. `--entrypoint` accepts only the
    # executable; the image arg becomes the first positional argument.
    local args=()
    while IFS= read -r line; do args+=("$line"); done < <(_compass_run_args)
    args+=(--entrypoint /bin/sleep)
    docker run "${args[@]}" "${IMAGE_NAME}" infinity >/dev/null
    info "Container running: ${CONTAINER_NAME}"
    _compass_log_nccl
}

cmd_down() {
    if ! docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
        info "No container to stop: ${CONTAINER_NAME}"
        return 0
    fi
    step "Removing container: ${CONTAINER_NAME}"
    docker rm -f "${CONTAINER_NAME}" >/dev/null
    info "Container removed."
}

cmd_exec() {
    if [ "$#" -eq 0 ]; then
        error "Usage: ./docker/run.sh exec <cmd> [args...]"
        exit 2
    fi
    cmd_up >/dev/null    # Lazy up: don't make the user remember.
    # CWD translation: if the host CWD is inside the repo, mirror the same
    # subdirectory inside the container so relative paths work.
    local host_pwd cont_pwd
    host_pwd="$(pwd)"
    case "${host_pwd}" in
        "${REPO_ROOT}"|"${REPO_ROOT}"/*)
            cont_pwd="${CONT_REPO_DIR}${host_pwd#${REPO_ROOT}}"
            ;;
        *)
            cont_pwd="${CONT_REPO_DIR}"
            ;;
    esac
    # Add -t only when stdin AND stdout are a terminal — `docker exec -t`
    # against a non-tty stdin errors with "cannot attach stdin to a TTY-enabled".
    local exec_flags="-i"
    if [ -t 0 ] && [ -t 1 ]; then exec_flags="-it"; fi
    local display_flags=()
    local a
    for a in "$@"; do
        if [[ "$a" == --viz || "$a" == --viz=* || "$a" == --visualizer || "$a" == --visualizer=* ]]; then display_flags=(-e "DISPLAY=${DISPLAY:-}"); break; fi
    done
    exec docker exec ${exec_flags} -w "${cont_pwd}" "${display_flags[@]}" \
        -e "USER=$(id -un)" -e "LOGNAME=$(id -un)" "${CONTAINER_NAME}" "$@"
}

cmd_shell() {
    cmd_up >/dev/null
    local exec_flags="-i"
    if [ -t 0 ] && [ -t 1 ]; then exec_flags="-it"; fi
    exec docker exec ${exec_flags} -w "${CONT_REPO_DIR}" \
        -e "DISPLAY=${DISPLAY:-}" \
        -e "USER=$(id -un)" -e "LOGNAME=$(id -un)" "${CONTAINER_NAME}" bash
}

cmd_status() {
    echo "Image:     ${IMAGE_NAME}"
    echo "Dockerfile:docker/Dockerfile.rl"
    if docker image inspect "${IMAGE_NAME}" >/dev/null 2>&1; then
        echo "Image OK:  $(docker image inspect "${IMAGE_NAME}" --format '{{.Id}} ({{.Created}})')"
    else
        echo "Image OK:  (not built — run ./docker/run.sh build)"
    fi
    echo "Container: ${CONTAINER_NAME}"
    if docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
        echo "State:     running"
    elif docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
        echo "State:     stopped"
    else
        echo "State:     absent"
    fi
    echo "Repo root: ${REPO_ROOT}"
    echo "Kit cache: ${KIT_CACHE_DIR}"
    echo "Kit data:  ${KIT_DATA_DIR}"
}

usage() {
    sed -n '5,18p' "${BASH_SOURCE[0]}" | sed 's/^# \?//'
    exit "${1:-0}"
}

# ──────────────────────────────────────────────────────────────────────────────
# Dispatch.
# ──────────────────────────────────────────────────────────────────────────────
if [ "$#" -eq 0 ]; then usage 2; fi
SUB="$1"; shift
case "${SUB}" in
    build)   cmd_build "$@"  ;;
    assets)  cmd_assets "$@" ;;
    up)      cmd_up "$@"     ;;
    down)    cmd_down "$@"   ;;
    exec)    cmd_exec "$@"   ;;
    shell)   cmd_shell "$@"  ;;
    status)  cmd_status "$@" ;;
    -h|--help|help) usage 0 ;;
    *)
        error "Unknown subcommand: ${SUB}"
        usage 2
        ;;
esac
