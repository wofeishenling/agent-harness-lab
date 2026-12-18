"""Lightweight ReAct Agent Harness with PIT filtering, closed-set citations,
4-layer calibrated context budgeting, deterministic replay, and SFT/DPO export.
"""

from .budget import CalibratedTokenEstimator, FourLayerContextBuilder
from .engine import HarnessConfig, ReActHarnessEngine
from .exporter import ProcessVerifiedExporter
from .guardrails import (
    ClosedSetCitationRegistry,
    ContractValidator,
    PITFilter,
    ToolCallGuard,
)
from .replay import SQLiteTraceStore, compute_batch_hash
from .tools import PITCorpusStore, ToolExecutor

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CalibratedTokenEstimator",
    "ClosedSetCitationRegistry",
    "ContractValidator",
    "FourLayerContextBuilder",
    "HarnessConfig",
    "PITCorpusStore",
    "PITFilter",
    "ProcessVerifiedExporter",
    "ReActHarnessEngine",
    "SQLiteTraceStore",
    "ToolCallGuard",
    "ToolExecutor",
    "compute_batch_hash",
]
