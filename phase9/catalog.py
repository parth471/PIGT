"""Read only file-level metadata. Never fetch global files."""
import logging
import json
from datetime import datetime, timezone
from .marine import PRODUCTS,ROOT


def inventory():
    logging.disable(logging.CRITICAL)
    import copernicusmarine as cm
    for dataset in PRODUCTS:
        try:
            response = cm.get(dataset_id=dataset,filter="*2026122[0-6]*",dry_run=True,
                              disable_progress_bar=True)
            rows = [dict(url=f.https_url.split("?")[0],etag=f.etag,modified=f.last_modified_datetime)
                    for f in response.files]
            print(dataset,len(rows),flush=True)
            (ROOT/(dataset+".json")).write_text(json.dumps(dict(
                checked=datetime.now(timezone.utc).isoformat(),files=rows)))
        except Exception as exc:
            print(dataset,type(exc).__name__,flush=True)


if __name__=="__main__":
    inventory()
