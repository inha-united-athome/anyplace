#!/bin/bash
# =============================================================================
# AnyPlace Docker Build & Run Script for Jetson AGX Thor
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

IMAGE_NAME="anyplace:jetson-thor"
CONTAINER_NAME="anyplace"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

usage() {
    echo "Usage: $0 {build|run|shell|infer|stop|clean}"
    echo ""
    echo "Commands:"
    echo "  build       Build the Docker image"
    echo "  run         Start interactive shell in container"
    echo "  shell       Attach to running container"
    echo "  infer       Run inference (pass additional args after --)"
    echo "  stop        Stop the running container"
    echo "  clean       Remove container and image"
    echo ""
    echo "Examples:"
    echo "  $0 build"
    echo "  $0 run"
    echo "  $0 infer -- --prompt 'place it on rubiks cube'"
    exit 1
}

check_prereqs() {
    if ! command -v docker &> /dev/null; then
        echo -e "${RED}Error: Docker not installed${NC}"
        exit 1
    fi
    if ! docker info 2>/dev/null | grep -q "Runtimes.*nvidia"; then
        echo -e "${YELLOW}Warning: NVIDIA runtime may not be configured${NC}"
    fi
}

do_build() {
    echo -e "${GREEN}Building AnyPlace Docker image for Jetson Thor...${NC}"
    docker build -t "$IMAGE_NAME" .
    echo -e "${GREEN}Build complete: $IMAGE_NAME${NC}"
}

do_run() {
    # Allow X11 forwarding
    xhost +local:docker 2>/dev/null || true

    echo -e "${GREEN}Starting AnyPlace container...${NC}"
    docker run -it --rm \
        --name "$CONTAINER_NAME" \
        --runtime nvidia \
        -e NVIDIA_VISIBLE_DEVICES=all \
        -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
        -e DISPLAY="$DISPLAY" \
        -e QT_X11_NO_MITSHM=1 \
        --shm-size=8g \
        --privileged \
        --net=host \
        -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
        -v "$HOME/.Xauthority:/root/.Xauthority:rw" \
        -v "$SCRIPT_DIR/sam_weights:/app/sam_weights:ro" \
        -v "$SCRIPT_DIR/data:/app/data" \
        -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
        -v /usr/local/lib/python3.12/dist-packages/pyrealsense2:/usr/local/lib/python3.12/dist-packages/pyrealsense2:ro \
        -v /usr/local/lib/librealsense2.so.2.56:/usr/local/lib/librealsense2.so.2.56:ro \
        -v /usr/local/lib/librealsense2.so.2.56.4:/usr/local/lib/librealsense2.so.2.56.4:ro \
        -v /dev/bus/usb:/dev/bus/usb \
        "$IMAGE_NAME"
}

do_shell() {
    echo -e "${GREEN}Attaching to running container...${NC}"
    docker exec -it "$CONTAINER_NAME" bash
}

do_infer() {
    shift  # remove 'infer'
    # Remove '--' separator if present
    if [ "$1" = "--" ]; then shift; fi

    xhost +local:docker 2>/dev/null || true

    echo -e "${GREEN}Running inference...${NC}"
    docker run -it --rm \
        --name "${CONTAINER_NAME}-infer" \
        --runtime nvidia \
        -e NVIDIA_VISIBLE_DEVICES=all \
        -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
        -e DISPLAY="$DISPLAY" \
        -e QT_X11_NO_MITSHM=1 \
        --shm-size=8g \
        --privileged \
        --net=host \
        -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
        -v "$HOME/.Xauthority:/root/.Xauthority:rw" \
        -v "$SCRIPT_DIR/sam_weights:/app/sam_weights:ro" \
        -v "$SCRIPT_DIR/data:/app/data" \
        -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
        -v /usr/local/lib/python3.12/dist-packages/pyrealsense2:/usr/local/lib/python3.12/dist-packages/pyrealsense2:ro \
        -v /usr/local/lib/librealsense2.so.2.56:/usr/local/lib/librealsense2.so.2.56:ro \
        -v /usr/local/lib/librealsense2.so.2.56.4:/usr/local/lib/librealsense2.so.2.56.4:ro \
        -v /dev/bus/usb:/dev/bus/usb \
        "$IMAGE_NAME" \
        -c "source anyplace_env.sh && python3 inference_nlc_realsense.py $*"
}

do_stop() {
    echo -e "${YELLOW}Stopping container...${NC}"
    docker stop "$CONTAINER_NAME" 2>/dev/null || echo "Container not running"
}

do_clean() {
    echo -e "${RED}Removing container and image...${NC}"
    docker rm -f "$CONTAINER_NAME" 2>/dev/null || true
    docker rmi "$IMAGE_NAME" 2>/dev/null || true
    echo "Done"
}

# ---- Main ----
check_prereqs

case "${1:-}" in
    build) do_build ;;
    run)   do_run ;;
    shell) do_shell ;;
    infer) do_infer "$@" ;;
    stop)  do_stop ;;
    clean) do_clean ;;
    *)     usage ;;
esac
