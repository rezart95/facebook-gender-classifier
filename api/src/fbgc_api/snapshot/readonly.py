"""The read-only check: the API's role must not be able to change any table (PostgreSQL).

`has_table_privilege` follows role membership, so a login role in `fbgc_api_read`
(infra/sql/api_readonly_role.sql) passes and the owner role fails.
"""

from __future__ import annotations

from sqlalchemy import Connection, text

from fbgc_api.snapshot.errors import SnapshotError

PRIVILEGES = ("INSERT", "UPDATE", "DELETE", "TRUNCATE")
WRITABLE_TABLES = text(
    "SELECT count(*) FROM pg_catalog.pg_tables WHERE schemaname = 'public' AND ("
    + " OR ".join(
        f"has_table_privilege(format('%I.%I', schemaname, tablename), '{privilege}')"
        for privilege in PRIVILEGES
    )
    + ")"
)


def check_readonly(connection: Connection) -> None:
    if connection.dialect.name != "postgresql":
        raise SnapshotError(
            "a read-only role can only be verified on PostgreSQL; "
            "set FBGC_API_REQUIRE_READONLY=false for a local SQLite file"
        )
    writable = int(connection.execute(WRITABLE_TABLES).scalar_one())
    if writable:
        raise SnapshotError(
            f"the database role can change {writable} tables; the API needs a SELECT-only role"
        )
