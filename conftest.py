"""Shared pytest configuration.

On a many-core host PyTorch defaults to one thread per core, which makes the small CPU
tests here 10-50x slower (thread start-up dominates tiny matmuls). Cap it; override with
NANO_THREADS=<n>.
"""
import os

import torch

torch.set_num_threads(max(1, min(int(os.environ.get("NANO_THREADS", "8")), os.cpu_count() or 8)))
