# Using the Bay of Bengal dashboard

Start the private server as described in [Deployment](DEPLOYMENT.md). Choose Historical, then a fold, issue day, model, lead, target and view. The issue selector is the final input date. The seven-day interval and target day are shown in UTC. An actual historical publication timestamp and remaining future lead are unavailable.

Hover or touch the map for the nearest supported node and its coordinates. Blank areas have no supported node. Each selection has its own scale. Current components use a symmetric scale around zero. Heading uses a cyclic scale. Pressure is mean sea-level pressure. Compare numeric values when switching dates or models.

Raw preserves the scientific output. Adjusted floors only negative wave height and wind speed. Expand the flag list for totals over all leads and the selected checkpoint digest. A flagged preview is experimental. Invalid fields can be withheld. Retry after a transient error. An unresolved integrity error requires checking the bundle.

Experimental current data shows acquisition evidence, age and withholding reason. It cannot issue a map from an unverified snapshot. Operational stays disabled. Switch explicitly to Historical for the permanent fallback.

## HTTP access

GET /registry lists available model IDs. GET /origins?fold=F3 provides dates and targets. Example replay follows.

~~~text
/forecast?fold=F3&issue=2024-10-23&model=pigt_v3&lead=5&target=swh&view=raw
~~~

Use /diagnostics or /provenance with fold, issue, model and lead. Both return replay metadata without spatial arrays. /status, /sources, /ingestion and /freshness expose the same withheld acquisition summary. /health is process liveness. Visit /docs for schemas. Unknown, duplicate and unsupported forecast parameters fail validation.
