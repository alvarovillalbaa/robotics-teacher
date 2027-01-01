"""Synchronize declared clocks without interpolation or future context."""
from decimal import Decimal
from .common import decode, finite, identifier, require, string
from .adapters import text_rows, window_size

SCALE = {"ms": Decimal(".001"), "s": Decimal("1")}


def _clock(t, unit, offset=0):
    require(finite(t) and t >= 0 and unit in SCALE and finite(offset),
            "expected nonnegative time, s or ms, and an explicit offset")
    seconds = Decimal(str(t)) * SCALE[unit] + Decimal(str(offset))
    require(abs(seconds) <= 10**12, "invalid normalized clock")
    return seconds


def timeline(raw: bytes, spec: dict):
    """Emit complete disjoint forecast windows and separately authorized event text."""
    require(len(raw) <= 8 * 1024**2, "timeline exceeds 8 MiB")
    data = decode(raw)
    require(type(data) is dict and data.get("schema") == "robotics-teacher/timeline-v1",
            "expected timeline-v1")
    channels, values, events = (data.get(k) for k in ("channels", "samples", "events"))
    require(type(channels) is list and 1 <= len(channels) <= 32
            and all(type(c) is dict for c in channels), "expected 1–32 channels")
    names = ["t"] + [identifier(c.get("name"), "channel") for c in channels]
    require(len(names) == len(set(names)), "duplicate channel")
    units = ["s"] + [string(c.get("unit"), "unit", 24) for c in channels]
    require(type(values) is list and 0 < len(values) <= 65536, "expected 1–65536 samples")
    require(type(events) is list and 0 < len(events) <= 65536, "expected events")
    width, horizon = window_size(spec)
    times = {}
    for i, row in enumerate(values):
        require(type(row) is list and len(row) == len(names)
                and all(finite(v) for v in row), "missing or invalid channel")
        t = _clock(row[0], data.get("sample_unit"))
        require(not i or float(t) > values[i-1][0], "sample times must increase")
        times[t] = i
        row[0] = float(t)
    observed, ids, last = [], set(), None
    for i, event in enumerate(events):
        require(type(event) is dict, "invalid event")
        key = identifier(event.get("id"), "event id")
        require(key not in ids, "duplicate event")
        ids.add(key)
        t = _clock(event.get("t"), data.get("event_unit"), data.get("event_offset_s"))
        require(t in times and (last is None or t >= last), "unmatched or unordered event")
        last = t
        text = string(event.get("text"), "event text", 4096)
        anchor = {"event_id": key, "sample": times[t]}
        observed.append({**anchor, "text": text})
        for method, record in text_rows([text]):
            yield method, {**record, **anchor, "document": i}
    cursor = 0
    for start in range(0, len(values) - width - horizon + 1, width + horizon):
        stop = start + width
        context_events = []
        while cursor < len(observed) and observed[cursor]["sample"] < stop:
            if observed[cursor]["sample"] >= start:
                context_events.append(observed[cursor])
            cursor += 1
        yield "forecast", {"columns": names, "units": units, "start_sample": start,
                            "context": values[start:stop], "events": context_events,
                            "target": values[stop:stop+horizon]}
