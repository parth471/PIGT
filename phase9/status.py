"""Conservative daily lead convention. Validity starts at UTC midnight."""
from datetime import date, datetime, time, timedelta, timezone
import json
from pathlib import Path

EVIDENCE = Path(__file__).parent/"evidence"


def clock(day,lead,issue=None):
    end = date.fromisoformat(day)
    valid = datetime.combine(end+timedelta(days=lead),time.min,timezone.utc)
    if issue is not None and (issue.tzinfo!=timezone.utc or issue.date()<=end):
        raise ValueError("Expected UTC issue after completed input day")
    hours = (valid-issue).total_seconds()/3600 if issue else None
    return dict(history_start=str(end-timedelta(days=6)),history_end=day,
                issued_at=issue,valid_at=valid,remaining_hours=hours,
                status="historical" if issue is None else
                "stale" if hours<=0 else "experimental",approved=False)


def availability():
    path = EVIDENCE/"recent.json"
    snapshot = json.loads(path.read_text()) if path.exists() else {}
    last = snapshot.get("history_end")
    age = None
    if last:
        age = (datetime.now(timezone.utc)-datetime.combine(
            date.fromisoformat(last)+timedelta(days=1),time.min,timezone.utc)).total_seconds()/3600
    now = datetime.now(timezone.utc)
    targets = []
    if last and age is not None and age>=0:
        for lead in (1,3,5,7):
            valid = datetime.combine(date.fromisoformat(last)+timedelta(days=lead),time.min,timezone.utc)
            targets.append(dict(lead=lead,valid_at=valid,status="stale" if valid<=now else "unavailable"))
    return dict(checked_at=now,targets=targets,status="stale" if age is not None and age>=144 else "unavailable",
                approved=False,issued_at=None,remaining_hours=None,age_hours=age,
                reason="Ocean analysis lineage and release times unverified",
                snapshot=snapshot)
