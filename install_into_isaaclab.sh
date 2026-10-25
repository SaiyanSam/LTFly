#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OVERLAY_DIR="${SCRIPT_DIR}/overlay"
COMMIT_FILE="${SCRIPT_DIR}/environment/isaaclab_commit.txt"

ISAACLAB_DIR="${HOME}/IsaacLab"

DRY_RUN=0
DO_BACKUP=1

TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
BACKUP_DIR="${ISAACLAB_DIR}/ltf_install_backups/${TIMESTAMP}"


usage() {
    echo "Usage:"
    echo "  ./install_into_isaaclab.sh"
    echo "  ./install_into_isaaclab.sh --dry-run"
    echo "  ./install_into_isaaclab.sh --no-backup"
}


for arg in "$@"; do
    case "$arg" in
        --dry-run)
            DRY_RUN=1
            ;;
        --no-backup)
            DO_BACKUP=0
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown option: $arg"
            usage
            exit 1
            ;;
    esac
done


echo
echo "============================================================"
echo " Learning to Fly -> IsaacLab installer"
echo "============================================================"
echo

echo "[INFO] LTFly repository:"
echo "       ${SCRIPT_DIR}"

echo
echo "[INFO] IsaacLab destination:"
echo "       ${ISAACLAB_DIR}"

echo


if [[ ! -d "${ISAACLAB_DIR}" ]]; then
    echo "[ERROR] IsaacLab directory does not exist:"
    echo "        ${ISAACLAB_DIR}"
    exit 1
fi


if [[ ! -f "${ISAACLAB_DIR}/isaaclab.sh" ]]; then
    echo "[ERROR] ${ISAACLAB_DIR} does not appear to be IsaacLab."
    echo "        Missing isaaclab.sh"
    exit 1
fi


if [[ ! -d "${OVERLAY_DIR}" ]]; then
    echo "[ERROR] Missing overlay:"
    echo "        ${OVERLAY_DIR}"
    exit 1
fi


if [[ ! -f "${COMMIT_FILE}" ]]; then
    echo "[ERROR] Missing:"
    echo "        ${COMMIT_FILE}"
    exit 1
fi


EXPECTED_COMMIT="$(tr -d '[:space:]' < "${COMMIT_FILE}")"

CURRENT_COMMIT="$(git -C "${ISAACLAB_DIR}" rev-parse HEAD 2>/dev/null || true)"

if [[ -z "${CURRENT_COMMIT}" ]]; then
    echo "[ERROR] ~/IsaacLab is not a valid Git checkout."
    exit 1
fi


echo "[INFO] Expected IsaacLab commit:"
echo "       ${EXPECTED_COMMIT}"

echo "[INFO] Current IsaacLab commit:"
echo "       ${CURRENT_COMMIT}"

echo


if [[ "${CURRENT_COMMIT}" != "${EXPECTED_COMMIT}" ]]; then
    echo "[ERROR] IsaacLab commit mismatch."
    echo
    echo "Expected:"
    echo "  ${EXPECTED_COMMIT}"
    echo
    echo "Found:"
    echo "  ${CURRENT_COMMIT}"
    echo
    echo "Run:"
    echo
    echo "  cd ~/IsaacLab"
    echo "  git checkout ${EXPECTED_COMMIT}"
    echo
    exit 1
fi


mapfile -t FILES < <(
    cd "${OVERLAY_DIR}"
    find . -type f -print | sort
)


if [[ "${#FILES[@]}" -eq 0 ]]; then
    echo "[ERROR] Overlay is empty."
    exit 1
fi


echo "[INFO] Overlay files: ${#FILES[@]}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[INFO] DRY RUN: no files will be modified."
fi

echo


COPIED=0
REPLACED=0
NEW_FILES=0


for relative in "${FILES[@]}"; do

    relative="${relative#./}"

    SRC="${OVERLAY_DIR}/${relative}"
    DST="${ISAACLAB_DIR}/${relative}"

    echo "------------------------------------------------------------"
    echo "${relative}"

    if [[ -f "${DST}" ]]; then

        ((REPLACED+=1))

        if [[ "${DO_BACKUP}" -eq 1 ]]; then

            BACKUP="${BACKUP_DIR}/${relative}"

            echo "  existing -> backup"

            if [[ "${DRY_RUN}" -eq 0 ]]; then
                mkdir -p "$(dirname "${BACKUP}")"
                cp -a "${DST}" "${BACKUP}"
            fi
        fi

    else

        ((NEW_FILES+=1))
        echo "  new file"

    fi


    echo "  install -> ${DST}"

    if [[ "${DRY_RUN}" -eq 0 ]]; then

        mkdir -p "$(dirname "${DST}")"
        cp -a "${SRC}" "${DST}"

    fi

    ((COPIED+=1))

done


echo
echo "============================================================"
echo " Summary"
echo "============================================================"
echo
echo "Processed : ${COPIED}"
echo "Replaced  : ${REPLACED}"
echo "New files : ${NEW_FILES}"

if [[ "${DRY_RUN}" -eq 1 ]]; then

    echo
    echo "DRY RUN complete. No files modified."

else

    if [[ "${DO_BACKUP}" -eq 1 && "${REPLACED}" -gt 0 ]]; then
        echo
        echo "Backup:"
        echo "  ${BACKUP_DIR}"
    fi

    echo
    echo "Learning to Fly overlay installed successfully."

fi

echo
