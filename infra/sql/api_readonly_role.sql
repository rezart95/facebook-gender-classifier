-- The API's read-only group role: SELECT on every table of the public schema, nothing else.
-- Run it as the owner of the tables (the role that runs the migrations), after `alembic upgrade`.
-- It is idempotent. A login role joins it with its own password, which never lives here:
--   CREATE ROLE <login> LOGIN PASSWORD '<secret>' IN ROLE fbgc_api_read;
-- (CI creates a throwaway login; Part 4 creates the production one on the homeserver.)
DO $$
BEGIN
  IF NOT EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = 'fbgc_api_read') THEN
    CREATE ROLE fbgc_api_read NOLOGIN;
  END IF;
END
$$;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM fbgc_api_read;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM fbgc_api_read;
REVOKE CREATE ON SCHEMA public FROM fbgc_api_read;
GRANT USAGE ON SCHEMA public TO fbgc_api_read;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO fbgc_api_read;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO fbgc_api_read;
