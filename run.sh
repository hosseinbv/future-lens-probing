#!/usr/bin/env bash
# Wrapper that fixes the cuBLAS/cuBLASLt version split in this environment.
#
# The shell exports LD_LIBRARY_PATH=/usr/local/cuda/lib64 (system CUDA 12.9),
# whose libcublasLt 12.9 shadows torch's bundled cuBLAS 12.8. The mismatch makes
# every fp16/bf16 tensor-core GEMM fail with CUBLAS_STATUS_INVALID_VALUE (fp32 is
# unaffected). Clearing LD_LIBRARY_PATH lets torch load its own matching libs.
#
# Usage:
#   ./run.sh python train_probes.py
#   CUDA_VISIBLE_DEVICES=1 ./run.sh python eval_cache_length.py
set -euo pipefail
export LD_LIBRARY_PATH=""
exec "$@"
