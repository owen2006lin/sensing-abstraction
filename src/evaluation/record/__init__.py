"""
Test records : every evaluation run stored the same way, with context, spec, results and analysis.
See src/evaluation/record/store.py for the folder layout and `python -m src.evaluation.record --help` for the CLI.
"""
from src.evaluation.record.documents import Document, DRAFT, VERIFIED, NEEDS_CHANGES
from src.evaluation.record.record import TestRecord, ContextNotVerified, context_path, load_context
from src.evaluation.record.store import RunStore

__all__ = ["TestRecord", "RunStore", "Document", "ContextNotVerified", "context_path", "load_context",
           "DRAFT", "VERIFIED", "NEEDS_CHANGES"]
