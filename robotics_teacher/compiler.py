"""Offline compilation. Materialize approved methods only, publish atomically."""
from collections import defaultdict
from dataclasses import dataclass
import shutil
from contextlib import ExitStack
import tempfile
from pathlib import Path
import re

from . import adapters
from .common import decode, digest, encode, file_digest, identifier, local, pinned, require, string
from .contracts import Candidate, RECIPES, PHASE, ORIGINS, TextAdapter, placements
from .splits import SPLITS, split_for, frames, links_for, source_links, check_links
from .timeline import timeline
from .records import records


TEXT = ("text", "code", "docx", "pdf", "toml", "csv", "tsv", "json", "jsonl")
MEDIA = ("image", "audio", "video", "binary")
ANNOTATED = {"chat": adapters.chat, "preference": adapters.preference, "episode": adapters.episode}


def _asset(out, raw, name, kind, needed):
    asset = adapters.inspect_media(raw, name, kind)
    dest = "assets/" + asset["sha256"]
    asset["path"] = dest
    if needed and not (out / dest).exists():
        (out / "assets").mkdir(exist_ok=True)
        (out / dest).write_bytes(raw)
    return asset


def _transitions(root, out, source, item):
    """Resolve just the observed frames needed by admitted training methods."""
    declared = source.get("frames", {})
    require(isinstance(declared, dict), "expected a map of frame pins")
    resolved = {}
    for method, row in adapters.episode(item):
        if method not in source["methods"]:
            continue
        for key in ("observation", "next_observation"):
            obs = row.get(key)
            if not isinstance(obs, dict) or "frame_ref" not in obs:
                continue
            alias = identifier(obs["frame_ref"], "frame_ref")
            require(alias in declared, "undeclared episode frame")
            if alias not in resolved:
                ref = declared[alias]
                raw = pinned(root, ref)
                require(ref.get("kind") in MEDIA, "invalid episode frame kind")
                resolved[alias] = _asset(out, raw, ref["path"], ref["kind"], True)
            row[key] = {**obs, "frame_ref": {"id": alias, **resolved[alias]}}
        yield method, row
    require(set(declared) == resolved.keys(), "unused episode frame declaration")


def _adapt(root, out, source, raw, extra):
    kind, allowed = source["kind"], source["methods"]
    if kind in TEXT:
        yield from adapters.text_rows(adapters.documents(kind, raw))
    elif kind == "records":
        yield from records(raw, source)
    elif kind == "timeline":
        yield from timeline(raw, source)
    elif kind == "signals":
        yield from adapters.signals(raw, source)
    elif kind in MEDIA:
        notes = source.get("annotations", {})
        require(isinstance(notes, dict) and notes.keys() <= {"caption", "transcript", "question", "answer", "intervals"},
                "unknown media annotation")
        asset = _asset(out, raw, source["path"], kind, True)
        yield from adapters.media_rows(asset, notes)
        if "intervals" in notes:
            yield from adapters.intervals(notes["intervals"], asset)
    elif kind == "wearable":
        item = decode(raw)
        asset = None
        if "attachment" in source:
            ref = source["attachment"]
            asset_raw = pinned(root, ref)
            require(type(item) is dict and item.get("asset") == ref["path"],
                    "event asset differs from release")
            require(ref.get("kind") in MEDIA, "invalid asset type")
            needs_bytes = bool({"alignment", "media"}.intersection(allowed))
            asset = _asset(out, asset_raw, ref["path"], ref["kind"], needs_bytes)
        yield from adapters.wearable(item, asset)
    elif kind in ANNOTATED:
        item = decode(raw)
        require(type(item) is dict, "expected object")
        if kind == "episode":
            yield from _transitions(root, out, source, item)
        else:
            yield from ANNOTATED[kind](item)
    elif kind in extra:
        # A caller supplies trusted local functions mapping bytes to text documents.
        adapter = extra[kind]
        decoder = adapter.decode if isinstance(adapter, TextAdapter) else adapter
        yield from adapters.text_rows(decoder(raw))
    else:
        raise ValueError(f"unknown kind {kind}")


def read_manifest(manifest):
    require(not manifest.is_symlink() and manifest.is_file()
            and 0 < manifest.stat().st_size <= 8 * 1024**2, "expected release manifest up to 8 MiB")
    raw = manifest.read_bytes()
    cfg = decode(raw)
    require(isinstance(cfg, dict) and cfg.get("schema") == "robotics-teacher/release-v1",
            "unknown manifest schema")
    licenses = cfg.get("approved_licenses")
    require(type(licenses) is list and licenses, "license allowlist required")
    for value in licenses:
        identifier(value, "license")
    sources = cfg.get("sources")
    require(type(sources) is list and 1 <= len(sources) <= 4096 and all(type(s) is dict for s in sources),
            "expected 1–4096 sources")
    ids = set()
    for item in sources:
        name = identifier(item.get("id"))
        require(name not in ids, "duplicate source id")
        ids.add(name)
    return cfg, digest(raw)


def _compile(manifest, out, extra, *, config=None):
    cfg, release_digest = read_manifest(manifest) if config is None else config
    with ExitStack() as stack:
        return _materialize(manifest, out, extra, cfg, release_digest, stack)


def _materialize(manifest, out, extra, cfg, release_digest, stack):
    sources, licenses = cfg["sources"], cfg["approved_licenses"]
    streams = {}
    builtin = set(TEXT) | set(MEDIA) | set(ANNOTATED) | {"signals", "timeline", "wearable", "records"}
    require(not builtin.intersection(extra), "cannot replace a built-in adapter")
    owners, ledger, counts = {}, {}, defaultdict(int)
    total_bytes = 0
    for src in sorted(sources, key=lambda x: x["id"]):
        name = src["id"]
        kind = identifier(src.get("kind"), "kind")
        require(src.get("consent") is True and src.get("license") in licenses,
                f"source not approved: {name}")
        require(src.get("license").lower() not in ("unknown", "none", "unlicensed"),
                "unknown license")
        uri = string(src.get("source_uri"), "source URI", 512)
        require(not any(ord(c) < 32 or ord(c) == 127 for c in uri), "invalid source URI")
        require("frames" not in src or kind == "episode", "unrelated frames")
        require("attachment" not in src or kind == "wearable", "unrelated attachment")
        require("annotations" not in src or kind in MEDIA, "unrelated annotations")
        require("projection" not in src or kind == "records", "unrelated projection")
        methods = src.get("methods")
        require(type(methods) is list and methods and all(type(m) is str and m in PHASE for m in methods)
                and len(set(methods)) == len(methods), f"invalid method release: {name}")
        split = split_for(src)
        phases = placements(src)
        origin = src.get("origin", "unspecified")
        require(origin in ORIGINS, "invalid origin category")
        if "parent_sha256" in src:
            require(re.fullmatch(r"[a-f0-9]{64}", src["parent_sha256"]), "invalid parent pin")
        content = pinned(manifest.parent, src)
        links = set(source_links(src))
        emitted = set()
        for method, record in _adapt(manifest.parent, out, src, content, extra):
            if method not in methods:
                continue
            Candidate(method, record).validate()
            links.update(links_for(record))
            emitted.add(method)
            path = f"{split}/{phases[method]}/{method}.jsonl"
            sample = {"source_id": name, "ordinal": counts[path], **record}
            if path not in streams:
                (out / path).parent.mkdir(parents=True, exist_ok=True)
                streams[path] = stack.enter_context((out / path).open("xb"))
            serialized = encode(sample)
            total_bytes += len(serialized)
            require(total_bytes <= 128 * 1024**2 and len(serialized) <= 16 * 1024**2,
                    "release exceeds 128 MiB of rows or 16 MiB per row")
            streams[path].write(serialized)
            counts[path] += 1
        require(set(methods) == emitted, f"{name}: incompatible or missing data for {sorted(set(methods)-emitted)}")
        check_links(owners, name, split, sorted(links))
        ledger[name] = {k: src[k] for k in ("kind", "group", "license", "consent", "source_uri", "sha256", "methods")}
        version = getattr(extra.get(kind), "version", "legacy" if kind in extra else "v1")
        if kind == "pdf":
            version = "v1-pypdf-6.14.2"
        ledger[name].update(split=split, declaration_sha256=digest(encode(src)), phases=phases,
                            origin=origin, adapter_version=version,
                            decoded=kind not in MEDIA, recipes={m: RECIPES[m].version for m in methods})
        for key in ("episode_id", "parent_sha256"):
            if key in src:
                ledger[name][key] = src[key]
        if "frames" in src:
            ledger[name]["frames"] = {key: ref["sha256"] for key, ref in src["frames"].items()}
        if "attachment" in src:
            ledger[name]["attachment_sha256"] = src["attachment"]["sha256"]
            ledger[name]["attachment_kind"] = src["attachment"]["kind"]
    stack.close()
    files = {path.relative_to(out).as_posix(): file_digest(path)
             for path in sorted(out.rglob("*")) if path.is_file()}
    return {"schema": "robotics-teacher/bundle-v1", "release_sha256": release_digest,
            "sources": ledger, "rows": dict(counts), "files": files}


def build(manifest, destination, *, text_adapters=None):
    """Create a new bundle from an explicit, reviewed local manifest."""
    source = Path(manifest)
    dest = Path(destination)
    require(not dest.exists() and not dest.is_symlink(), "destination exists")
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=dest.parent, prefix=".teacher-"))
    try:
        index = _compile(source, stage, text_adapters or {})
        (stage / "index.json").write_bytes(encode(index))
        result = verify(stage)
        require(not dest.exists() and not dest.is_symlink(), "destination exists")
        stage.rename(dest)
        return result
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def _table_rows(path, expected_count):
    require(type(expected_count) is int and expected_count > 0, "count mismatch")
    number = 0
    with path.open("rb") as stream:
        while line := stream.readline(16 * 1024**2 + 1):
            require(len(line) <= 16 * 1024**2, "oversized row")
            require(number < expected_count, "count mismatch")
            yield number, decode(line)
            number += 1
    require(number == expected_count, "count mismatch")


@dataclass
class _EpisodeCheck:
    """Bounded state for verifying the ordered projections of one episode."""
    count: int = 0
    clock: float = -1
    terminal: bool = False
    next_state: str | None = None
    projection: str = ""

    def consume(self, row, method):
        require(not self.terminal and row["step"] == self.count and row["t"] > self.clock,
                "episode step out of sequence")
        if self.next_state is not None:
            require(self.next_state == digest(encode(row["observation"])), "discontinuous episode")
        if method == "offline_rl":
            self.next_state = digest(encode(row["next_observation"]))
            self.terminal = row["done"]
        self.clock = row["t"]
        self.count += 1
        # Compare BC and RL even when the tables occur in different file order.
        self.projection = digest(encode([self.projection, self.clock, row["observation"], row["action"]]))


def verify(directory, expected_sha256=None):
    """Check all bytes, counts, splits, method admissions and embedded references."""
    root = Path(directory)
    index_file = local(root, "index.json")
    require(index_file.stat().st_size <= 16 * 1024**2, "index too large")
    raw = index_file.read_bytes()
    pin = digest(raw)
    require(expected_sha256 is None or pin == expected_sha256, "index pin mismatch")
    index = decode(raw)
    require(type(index) is dict and index.get("schema") == "robotics-teacher/bundle-v1",
            "invalid bundle")
    require(all(type(index.get(k)) is dict and index[k] for k in ("sources", "files", "rows")),
            "invalid index")
    actual = set()
    for path in root.rglob("*"):
        require(not path.is_symlink(), "symlink in output")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    require(actual == set(index["files"]) | {"index.json"}, "unexpected or missing files")
    require(set(index["rows"]) == {p for p in index["files"] if not p.startswith("assets/")},
            "invalid table inventory")
    seen, attached, owners = set(), set(), {}
    episodes = defaultdict(_EpisodeCheck)
    for key, entry in index["sources"].items():
        identifier(key)
        require(type(entry) is dict and type(entry.get("methods")) is list
                and entry["methods"] and all(m in PHASE for m in entry["methods"]), "invalid source")
        require(entry["consent"] is True and entry["split"] in SPLITS and
                identifier(entry["license"], "license").lower() not in ("unknown", "none", "unlicensed")
                and entry.get("origin", "unspecified") in ORIGINS, "invalid source permissions")
        if "recipes" in entry:
            require(entry["recipes"] == {m: RECIPES[m].version for m in entry["methods"]},
                    "unexpected recipe version")
        check_links(owners, key, entry["split"], source_links(entry))
    for name, value in index["files"].items():
        path = local(root, name)
        require(path.stat().st_size <= 128 * 1024**2, "file too large")
        require(file_digest(path) == value, f"content mismatch: {name}")
        if name.startswith("assets/"):
            require(name == "assets/" + value, "wrong asset name")
            continue
        split, phase, filename = name.split("/")
        method = filename.removesuffix(".jsonl")
        require(split in SPLITS and method in RECIPES and phase in RECIPES[method].phases and filename.endswith(".jsonl"),
                "unexpected table")
        for number, row in _table_rows(path, index["rows"].get(name)):
            require(type(row) is dict and type(row.get("ordinal")) is int, "invalid row")
            entry = index["sources"][row["source_id"]]
            require(entry["split"] == split and entry["consent"] is True and
                    method in entry["methods"] and row["ordinal"] == number and
                    placements(entry)[method] == phase, "lineage mismatch")
            Candidate(method, row).validate()
            if method in {"behavior_cloning", "offline_rl"}:
                episodes[row["source_id"], method].consume(row, method)
            check_links(owners, row["source_id"], split, links_for(row))
            seen.add((row["source_id"], method))
            for frame in frames(row):
                require(frame["sha256"] == entry["frames"][frame["id"]] and
                        frame["sha256"] == index["files"].get(frame["path"]), "frame mismatch")
                attached.add(frame["path"])
            if "asset" in row:
                obj = row["asset"]
                require(obj["sha256"] == entry.get("attachment_sha256", entry["sha256"]) and
                        obj["sha256"] == index["files"].get(obj["path"]), "asset mismatch")
                attached.add(obj["path"])
    require(seen == {(k, m) for k, v in index["sources"].items() for m in v["methods"]},
            "source coverage mismatch")
    for (source_id, method), sequence in episodes.items():
        if method == "offline_rl":
            require(sequence.terminal, "missing terminal episode step")
            bc = episodes.get((source_id, "behavior_cloning"))
            require(bc is None or bc.projection == sequence.projection, "inconsistent episode projections")
    require(set(index["files"]) == attached | set(index["rows"]), "file coverage mismatch")
    return {"index_sha256": pin, "sources": len(index["sources"]), "rows": index["rows"]}


def export_model_data(directory, destination, *, expected_sha256=None):
    """Bridge the training text only to model_data.ingest's bounded JSONL input."""
    root = Path(directory)
    verified = verify(root, expected_sha256)
    sources = decode(local(root, "index.json").read_bytes())["sources"]
    result, origins = [], set()
    table = "train/pretraining/causal.jsonl"
    count = verified["rows"].get(table, 0)
    require(2 <= count <= 128, "outside model-data limits")
    for _, row in _table_rows(local(root, table), count):
        key = row["source_id"]
        source = sources[key]
        origins.add(source.get("origin", "unspecified"))
        require(len(origins) == 1, "project one origin per model-data export")
        result.append(encode({"record_id": f"{key}:{row['ordinal']}", "group_id": source["group"],
                              "source_uri": source["source_uri"], "source_revision": source["sha256"],
                              "text": row["text"], "license": source["license"]}))
    data = b"".join(result)
    require(2 <= len(result) <= 128 and len(data) <= 2 * 1024**2, "outside model-data limits")
    with Path(destination).open("xb") as target:
        target.write(data)
    return {"records": len(result), "sha256": digest(data)}


def samples(directory, method, *, split="train", phase=None, origin=None, expected_sha256=None):
    """Yield one verified view. A caller must explicitly request evaluation data."""
    require(split in SPLITS and method in PHASE, "unknown view")
    root = Path(directory)
    verify(root, expected_sha256)
    phase = PHASE[method] if phase is None else phase
    require(phase in RECIPES[method].phases, "unknown phase")
    require(origin is None or origin in ORIGINS, "unknown origin")
    table = local(root, f"{split}/{phase}/{method}.jsonl")
    sources = decode(local(root, "index.json").read_bytes())["sources"]
    with table.open("rb") as stream:
        for line in stream:
            row = decode(line)
            if origin is None or sources[row["source_id"]].get("origin", "unspecified") == origin:
                yield row
