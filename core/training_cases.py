"""Conservative, dataset-independent labelled slate construction.

This is an offline contract, not a Mindplex database reader. Source systems must
supply actual displayed slates, pre-display snapshots and verified coverage.
"""
from dataclasses import dataclass, replace
from datetime import datetime, timedelta


@dataclass(frozen=True)
class OpenEvent:
    occurred_at: datetime
    recorded_at: datetime


@dataclass(frozen=True)
class Coverage:
    start: datetime
    end: datetime
    certified_at: datetime


@dataclass(frozen=True)
class Exposure:
    post_id: str
    visible_at: datetime | None
    content_version: str | None = None
    content_captured_at: datetime | None = None
    opens: tuple[OpenEvent, ...] = ()
    visible_recorded_at: datetime | None = None


@dataclass(frozen=True)
class Slate:
    slate_id: str
    user_id: str
    displayed_at: datetime
    snapshot_at: datetime
    history: tuple[str, ...]
    exposures: tuple[Exposure, ...]


@dataclass(frozen=True)
class LabelledExposure:
    post_id: str
    label: str  # opened, not_opened, or unknown
    label_at: datetime | None


@dataclass(frozen=True)
class LabelledSlate:
    slate: Slate
    cases: tuple[LabelledExposure, ...]


def _utc(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("timestamps must be timezone-aware")
    return value


def label_slate(slate: Slate, *, as_of: datetime, coverage: Coverage | None,
                window: timedelta = timedelta(hours=24)) -> LabelledSlate:
    """Label visible cards; absent opens are negative only with certified coverage.

    Coverage is a source guarantee about delivered opens, not merely a query's
    successful execution. `as_of` limits information available for a split.
    """
    cutoff = _utc(as_of)
    displayed, snapshot = _utc(slate.displayed_at), _utc(slate.snapshot_at)
    if not slate.slate_id or not slate.user_id or snapshot > displayed or displayed > cutoff:
        raise ValueError("slate identity or pre-display snapshot is invalid")
    if window <= timedelta(0):
        raise ValueError("outcome window must be positive")
    if coverage is not None:
        start, end, certified = map(_utc, (coverage.start, coverage.end, coverage.certified_at))
        if start > end or certified < end:
            raise ValueError("invalid coverage interval")
    ids = [item.post_id for item in slate.exposures]
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("slate post IDs must be present and unique")
    cases = []
    for item in slate.exposures:
        if (item.visible_at is None or item.visible_recorded_at is None
                or not item.content_version or item.content_captured_at is None):
            cases.append(LabelledExposure(item.post_id, "unknown", None))
            continue
        visible = _utc(item.visible_at)
        if _utc(item.visible_recorded_at) > cutoff:
            cases.append(LabelledExposure(item.post_id, "unknown", None))
            continue
        if _utc(item.content_captured_at) > displayed:
            raise ValueError("content snapshot must precede display")
        if visible < displayed or visible > cutoff:
            raise ValueError("visibility must occur between display and the cutoff")
        deadline = visible + window
        opens = sorted((_utc(event.occurred_at), _utc(event.recorded_at)) for event in item.opens)
        first = next((occurred for occurred, recorded in opens
                      if visible <= occurred < deadline and occurred <= cutoff and recorded <= cutoff), None)
        if first is not None:
            cases.append(LabelledExposure(item.post_id, "opened", first))
        elif (coverage is not None and start <= visible and end >= deadline
              and certified <= cutoff and cutoff >= deadline):
            cases.append(LabelledExposure(item.post_id, "not_opened", deadline))
        else:
            cases.append(LabelledExposure(item.post_id, "unknown", None))
    return LabelledSlate(slate, tuple(cases))


def comparable_pairs(labelled: LabelledSlate) -> tuple[tuple[str, str], ...]:
    """Each pair contains an opened and a certified non-opened visible card."""
    opened = [case.post_id for case in labelled.cases if case.label == "opened"]
    negative = [case.post_id for case in labelled.cases if case.label == "not_opened"]
    return tuple((positive, other) for positive in opened for other in negative)


def chronological_split(slates: list[Slate], *, train_end: datetime,
                        calibration_end: datetime, test_end: datetime,
                        coverage: Coverage | None,
                        window: timedelta = timedelta(hours=24)) -> dict[str, list[LabelledSlate]]:
    """Freeze each partition's labels at its end; later outcomes never leak back."""
    train_end, calibration_end, test_end = map(_utc, (train_end, calibration_end, test_end))
    if not train_end < calibration_end < test_end:
        raise ValueError("split boundaries must be strictly increasing")
    output: dict[str, list[LabelledSlate]] = {"train": [], "calibration": [], "test": []}
    seen = set()
    for slate in slates:
        if slate.slate_id in seen:
            raise ValueError("duplicate slate ID")
        seen.add(slate.slate_id)
        timestamp = _utc(slate.displayed_at)
        if timestamp < train_end:
            partition, cutoff = "train", train_end
        elif timestamp < calibration_end:
            partition, cutoff = "calibration", calibration_end
        elif timestamp < test_end:
            partition, cutoff = "test", test_end
        else:
            continue
        # An event visible after the split boundary is not usable in that split.
        visible = tuple(e if e.visible_at is None or _utc(e.visible_at) <= cutoff
                        else replace(e, visible_at=None) for e in slate.exposures)
        frozen = Slate(slate.slate_id, slate.user_id, slate.displayed_at,
                       slate.snapshot_at, slate.history, visible)
        output[partition].append(label_slate(frozen, as_of=cutoff,
            coverage=coverage, window=window))
    return output
