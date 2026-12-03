# facebook-gender-classifier

A remake of my 2019 bachelor thesis in Statistics (University of Padova, relatore Prof. Livio Finos):
classifying the gender of Facebook users from their activity and personality scales, using data from
the DPSS study by Marino, Finos et al. (2017).

Status: part 1a, foundation and faithful extraction. See `docs/extraction-golden-report.md` for how
the recomputed features compare with the 2019 table.

## Privacy

The original Facebook exports contain private messages, including those of friends who never consented.
They never enter this repository. The pipeline runs only on the owner's machine, against a private folder
outside the repo, and this repository holds code, invented test profiles and aggregate reports only.

## Credits

- Marino, Finos, Vieno, Lenzi, Spada (2017), *Objective Facebook behaviour: Differences between problematic
  and non-problematic users*, Computers in Human Behavior 73, 541–546.
- myFBr (Finos, Marino, Meneghetti, Righetto, Rebecchi) and TextWiller (Finos et al.), both GPL ≥ 2.

## Licence

GPL-3.0-or-later.

## Running the extraction (owner's machine only)

```bash
export FBGC_RAW_DIR=/path/outside/the/repo/with/wave1-and-wave2
export FBGC_PRIVATE_DIR=/another/path/outside/the/repo
uv run fbgc inventory
uv run fbgc extract
```

Outputs keyed by real folder codes stay in `FBGC_PRIVATE_DIR`. Only aggregate reports
(`docs/extraction-*.md`) are committed. See `docs/extraction-golden-report.md` for how the
faithful features compare with the 2019 table.

## Anonymization (owner's machine only)

The anonymized tables use pseudonymous IDs keyed by a secret of at least 32 characters. The
secret never leaves the machine and is never written to any file.

```bash
# Paste the secret (32+ characters) when asked: it is not echoed and stays out of shell history.
read -rs FBGC_ID_SECRET && export FBGC_ID_SECRET
uv run fbgc anonymize --survey /path/outside/the/repo/datiScale_w1w2.Rdata
```

This writes `participants.parquet` and `features_long.parquet` under
`$FBGC_PRIVATE_DIR/anonymized/` and prints aggregate counts only.

## Database (local)

```bash
docker compose -f infra/docker-compose.yml up -d
export DATABASE_URL=postgresql+psycopg://fbgc:fbgc-local-only@127.0.0.1:5433/fbgc
uv run alembic -c core/alembic.ini upgrade head
uv run fbgc load --synthetic   # or --private, on the owner's machine and a local database only
```

`fbgc load` replaces the catalogue, the participants, their feature values and the demo traces in
one transaction, so it can be run again safely.

## Analysis and models

```bash
uv run fbgc ml split-2019                              # the 2019 test rows, both sampling kinds
uv run fbgc ml replicate --source synthetic --no-mlflow
uv run fbgc ml group-tests --source synthetic --no-mlflow
uv run fbgc ml publish --from data/results             # after fbgc load; idempotent
```

`fbgc_ml` ports R's `sample()`, `glm.fit` and `step()` (checked against fixtures from a pinned R,
`bash tools/r_fixtures.sh`), reruns the 2019 stepwise model, and compares men and women on every
feature. Results go to a folder per run (`data/results/` for synthetic runs); real runs write only
to `FBGC_PRIVATE_DIR/results` and publish only to a local database. MLflow tracking is local
(SQLite), with usage telemetry switched off; `--no-mlflow` skips it.

## API (local)

```bash
# after `fbgc load --synthetic` and `fbgc ml publish --from data/results`
export DATABASE_URL=postgresql+psycopg://fbgc:fbgc-local-only@127.0.0.1:5433/fbgc
export FBGC_API_REQUIRE_READONLY=false FBGC_API_ALLOWED_ORIGINS=http://localhost:4321
uv run uvicorn fbgc_api.app:create_app --factory --workers 1 --no-access-log \
  --log-config api/logging.json
uv run fbgc api openapi                                # regenerate api/openapi.json, then commit it
```

`fbgc_api` reads every table once at startup into memory (restart it after a publish) and serves
read-only JSON under `/v1`, plus three live computations (`/v1/compute/group-test`, `threshold`,
`logit`) in a small process pool with timeouts and rate limits. `/docs` shows the schema. It
refuses to start on mixed or unexpected participant ids, and serves private (P-ID) data only from
a local database and only to clients on this machine: it refuses to start with
`FBGC_API_TRUST_CLOUDFLARE` or a non-local allowed origin, and answers 403 to any request from a
non-loopback address or carrying a proxy header (until the Part 4 launch gate). Outside local use it connects as a SELECT-only role
(`infra/sql/api_readonly_role.sql`) and checks that the role cannot write. Its log has one line
per request (method, route template, status, duration); uvicorn's own access line, which holds
the client address and the query string, is always dropped.

## Documents and the R reference

- [Model card](docs/model-card.md), [data card](docs/data-card.md) and
  [limitations and ethics](docs/limitations-and-ethics.md): rendered by
  `uv run fbgc ml cards --source synthetic` from templates in `ml/src/fbgc_ml/cards/`, every number
  with a footnote naming its source. While they carry the "synthetic placeholder" banner, CI checks
  that they are current; the owner renders them from the private results.
- `r-reference/tidy/`: the thesis analysis in plain R. `bash tools/r_tidy.sh` runs it on the
  synthetic data in the pinned R container and compares it with the Python results; the
  `r-reference` workflow runs it, and checks that the R fixtures have not drifted.
