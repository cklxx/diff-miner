"""Real Zero-GPU workload runners supporting single-node & multi-node parallel simulation."""

from diff_miner.runners.local_runners import LocalScenarioRunner, probe_worker_node

__all__ = ["LocalScenarioRunner", "probe_worker_node"]
