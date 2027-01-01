"""Audit two releases independently of their directory names."""
from pathlib import Path

from .common import decode, local
from .compiler import verify
from .splits import links_for, source_links


def _events(root, index):
    for source_id, source in index["sources"].items():
        yield source_id, ("source_id", source_id)
        for link in source_links(source):
            yield source_id, link
    for table in sorted(index["rows"]):
        with local(root, table).open("rb") as stream:
            for line in stream:
                row = decode(line)
                for link in links_for(row):
                    yield row["source_id"], link


def compare(previous, current, *, previous_pin=None, current_pin=None):
    """Report source changes and fail closed on cross-version partition drift."""
    previous, current = Path(previous), Path(current)
    before = verify(previous, previous_pin)
    after = verify(current, current_pin)
    old = decode(local(previous, "index.json").read_bytes())
    new = decode(local(current, "index.json").read_bytes())
    left, right = old["sources"], new["sources"]
    prior = {link: key for key, link in _events(previous, old)}
    drift = set()
    for key, link in _events(current, new):
        original = prior.get(link)
        if original is not None and left[original]["split"] != right[key]["split"]:
            drift.add((original, key, link[0]))
    changes = {}
    for key in sorted(left.keys() & right.keys()):
        fields = sorted(field for field in left[key].keys() | right[key].keys()
                        if left[key].get(field) != right[key].get(field))
        if fields:
            changes[key] = fields
    return {
        "ok": not drift, "previous": before["index_sha256"], "current": after["index_sha256"],
        "added": sorted(right.keys() - left.keys()), "removed": sorted(left.keys() - right.keys()),
        "changed": changes,
        "rows_delta": {path: new["rows"].get(path, 0) - old["rows"].get(path, 0)
                       for path in sorted(old["rows"].keys() | new["rows"].keys())},
        "partition_drift": [{"old_id": a, "new_id": b, "match": kind,
                             "from": left[a]["split"], "to": right[b]["split"]}
                            for a, b, kind in sorted(drift)],
    }
