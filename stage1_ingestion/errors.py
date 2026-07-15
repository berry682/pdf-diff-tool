"""Domain-specific exceptions raised by the ingestion pipeline.

Wrapping the heterogeneous PyMuPDF error types in a small, stable hierarchy
gives callers a clean ``except`` surface and isolates them from churn in the
underlying library's exception names.
"""

from __future__ import annotations


class IngestError(Exception):
    """Base class for all ingestion failures.

    Catch this to handle any pipeline failure without depending on PyMuPDF
    internals.  The original PyMuPDF exception (if any) is available via
    ``__cause__``.
    """


class EmptyDocumentError(IngestError):
    """The source PDF is zero bytes or contains no openable content."""


class CorruptDocumentError(IngestError):
    """The source PDF is malformed and cannot be parsed."""


class EncryptedDocumentError(IngestError):
    """The source PDF is password-protected and no password was supplied."""
