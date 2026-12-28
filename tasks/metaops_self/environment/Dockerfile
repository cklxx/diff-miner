# Declarative Zero-GPU pure-CPU sandbox for Harbor v1.0 compatibility.
# Status: declarative_ready (default Diff Miner runs host-direct / multi-node SSH to reuse MetaOps & PyTorch).
FROM python:3.11-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends gcc git bash && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir pytest pyyaml
