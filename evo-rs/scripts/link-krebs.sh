#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVO_RS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
LINK_PATH="${EVO_RS_DIR}/.krebs"

if [[ -n "${KREBS_ROOT:-}" ]]; then
  if [[ ! -d "${KREBS_ROOT}/crates/engine" ]]; then
    echo "error: KREBS_ROOT=${KREBS_ROOT} does not contain crates/engine" >&2
    exit 1
  fi
  TARGET="${KREBS_ROOT}"
else
  TARGET=""
  for rel in "../../krebs" "../../../krebs" "../krebs"; do
    if [[ -d "${EVO_RS_DIR}/${rel}/crates/engine" ]]; then
      TARGET="${rel}"
      break
    fi
  done
  if [[ -z "${TARGET}" ]]; then
    echo "error: could not locate krebs repository; set KREBS_ROOT or place krebs at ../../krebs or ../../../krebs" >&2
    exit 1
  fi
fi

ln -sfn "${TARGET}" "${LINK_PATH}"
echo "linked ${LINK_PATH} -> ${TARGET}"
