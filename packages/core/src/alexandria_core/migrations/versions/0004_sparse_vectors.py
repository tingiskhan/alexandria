"""Learned sparse vectors: a nullable sparsevec column on chunks and an HNSW index for inner-product search.

Existing chunks keep NULL until they are re-embedded (the `reindex` flow); until then they are found by vector and
full-text search only.

Revision ID: 0004_sparse_vectors
Revises: 0003_duplicate_detection
Create Date: 2026-12-14 10:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import SPARSEVEC

revision: str = "0004_sparse_vectors"
down_revision: str | None = "0003_duplicate_detection"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

SPARSE_DIMENSION = 250002  # copied, not imported: a migration must not change when the code does


def upgrade() -> None:
    """Apply this revision."""
    op.add_column("chunks", sa.Column("sparse", SPARSEVEC(SPARSE_DIMENSION), nullable=True))
    op.create_index(
        "chunks_sparse_hnsw",
        "chunks",
        ["sparse"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_ops={"sparse": "sparsevec_ip_ops"},
    )


def downgrade() -> None:
    """Revert this revision."""
    op.drop_index(
        "chunks_sparse_hnsw",
        table_name="chunks",
        postgresql_using="hnsw",
        postgresql_ops={"sparse": "sparsevec_ip_ops"},
    )
    op.drop_column("chunks", "sparse")
