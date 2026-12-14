#!/bin/bash
# Full run of the classification-set pipeline; stops at the first error. Every stage resumes from its checkpoints.
set -euo pipefail
cd "$(dirname "$0")"
unset SMOKE
PY=${PYTHON:-python}
for e in e0_audit_labels e1_certificates e2_dataset e3_experiments; do
  echo "### $e $(date +%T)"
  $PY $e.py
done
echo "### END $(date +%T)"
