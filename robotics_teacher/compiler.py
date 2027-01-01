"""Offline compilation. Materialize approved methods only, publish atomically."""
from collections import defaultdict
import shutil
import tempfile
from pathlib import Path
import unicodedata

from . import adapters
from .common import decode, digest, encode, identifier, local, pinned, require, string


PHASE = {
    "causal": "pretraining", "media": "pretraining",
    "forecast": "midtraining", "temporal_alignment": "midtraining",
    "continuation": "midtraining", "alignment": "midtraining",
    "sft": "posttraining", "visual_sft": "posttraining", "dpo": "posttraining",
    "behavior_cloning": "posttraining", "offline_rl": "posttraining",
}
SPLITS = ("train", "validation", "test")
TEXT = ("text", "code", "docx", "csv", "tsv", "json", "jsonl")
MEDIA = ("image", "audio", "video", "binary")
ANNOTATED = {"chat": adapters.chat, "preference": adapters.preference, "episode": adapters.episode}


def _split(source):
    group = identifier(source.get("group"), "origin group")
    choice = source.get("split")
    if choice is not None:
        require(choice in SPLITS, "unknown split")
        return choice
    bucket = int(digest(group.encode())[:8], 16) % 100
    return "train" if bucket < 80 else ("validation" if bucket < 90 else "test")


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


def _frames(row):
    for key in ("observation", "next_observation"):
        obs = row.get(key)
        if isinstance(obs, dict) and "frame_ref" in obs:
            yield obs["frame_ref"]


def _adapt(root, out, source, raw, extra):
    kind, allowed = source["kind"], source["methods"]
    if kind in TEXT:
        yield from adapters.text_rows(adapters.documents(kind, raw))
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
        yield from adapters.text_rows(extra[kind](raw))
    else:
        raise ValueError(f"unknown kind {kind}")


def _links(record):
    """Fingerprint observations and prompts across task views before publication."""
    key = {k: v for k, v in record.items() if k not in ("document", "offset", "step")}
    yield "example", digest(encode(key))
    if "asset" in record:
        yield "asset", record["asset"]["sha256"]
    for frame in _frames(record):
        yield "asset", frame["sha256"]
    texts = []
    if "text" in record:
        texts.append(record["text"])
    if "prompt" in record:
        texts.append(record["prompt"])
    if "completion" in record:
        texts.append(record["prompt"] + record["completion"])
    if "messages" in record:
        texts.extend(m["content"] for m in record["messages"] if m["role"] == "user")
    for value in texts:
        normalized = " ".join(unicodedata.normalize("NFC", value).casefold().split())
        yield "text", digest(normalized.encode())


def _compile(manifest, out, extra):
    raw = manifest.read_bytes()
    cfg = decode(raw)
    require(isinstance(cfg, dict) and cfg.get("schema") == "robotics-teacher/release-v1",
            "unknown manifest schema")
    licenses = cfg.get("approved_licenses")
    require(type(licenses) is list and licenses, "license allowlist required")
    for value in licenses:
        identifier(value, "license")
    sources = cfg.get("sources")
    require(type(sources) is list and sources and all(type(s) is dict for s in sources),
            "expected one or more sources")
    ids = set()
    for item in sources:
        name = identifier(item.get("id"))
        require(name not in ids, "duplicate source id")
        ids.add(name)
    owners, ledger, counts = {}, {}, defaultdict(int)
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
        methods = src.get("methods")
        require(type(methods) is list and methods and all(type(m) is str and m in PHASE for m in methods)
                and len(set(methods)) == len(methods), f"invalid method release: {name}")
        split = _split(src)
        content = pinned(manifest.parent, src)
        links = {("group", src["group"]), ("origin", uri), ("asset", src["sha256"])}
        emitted = set()
        for method, record in _adapt(manifest.parent, out, src, content, extra):
            if method not in methods:
                continue
            links.update(_links(record))
            emitted.add(method)
            path = f"{split}/{PHASE[method]}/{method}.jsonl"
            sample = {"source_id": name, "ordinal": counts[path], **record}
            (out / path).parent.mkdir(parents=True, exist_ok=True)
            with (out / path).open("ab") as stream:
                stream.write(encode(sample))
            counts[path] += 1
        require(set(methods) == emitted, f"{name}: incompatible or missing data for {sorted(set(methods)-emitted)}")
        for key in sorted(links):
            other, owner = owners.setdefault(key, (split, name))
            require(other == split, f"{key[0]} leakage between {owner} and {name}")
        ledger[name] = {k: src[k] for k in ("kind", "group", "license", "consent", "source_uri", "sha256", "methods")}
        ledger[name].update(split=split, declaration_sha256=digest(encode(src)))
        if "frames" in src:
            ledger[name]["frames"] = {key: ref["sha256"] for key, ref in src["frames"].items()}
        if "attachment" in src:
            ledger[name]["attachment_sha256"] = src["attachment"]["sha256"]
    files = {path.relative_to(out).as_posix(): digest(path.read_bytes())
             for path in sorted(out.rglob("*")) if path.is_file()}
    return {"schema": "robotics-teacher/bundle-v1", "release_sha256": digest(raw),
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


def verify(directory, expected_sha256=None):
    """Check all bytes, counts, splits, method admissions and embedded references."""
    root = Path(directory)
    raw = local(root, "index.json").read_bytes()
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
    seen, attached = set(), set()
    for name, value in index["files"].items():
        contents = local(root, name).read_bytes()
        require(digest(contents) == value, f"content mismatch: {name}")
        if name.startswith("assets/"):
            require(name == "assets/" + value, "wrong asset name")
            continue
        split, phase, filename = name.split("/")
        method = filename.removesuffix(".jsonl")
        require(split in SPLITS and phase == PHASE.get(method) and filename.endswith(".jsonl"),
                "unexpected table")
        lines = contents.splitlines()
        require(lines and len(lines) == index["rows"].get(name), "count mismatch")
        for number, line in enumerate(lines):
            row = decode(line)
            entry = index["sources"][row["source_id"]]
            require(entry["split"] == split and entry["consent"] is True and
                    method in entry["methods"] and row["ordinal"] == number, "lineage mismatch")
            seen.add((row["source_id"], method))
            for frame in _frames(row):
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
    require(set(index["files"]) == attached | set(index["rows"]), "file coverage mismatch")
    return {"index_sha256": pin, "sources": len(index["sources"]), "rows": index["rows"]}


def export_model_data(directory, destination):
    """Bridge the training text only to model_data.ingest's bounded JSONL input."""
    root = Path(directory)
    verify(root)
    sources = decode(local(root, "index.json").read_bytes())["sources"]
    result = []
    for line in local(root, "train/pretraining/causal.jsonl").read_bytes().splitlines():
        row = decode(line)
        key = row["source_id"]
        source = sources[key]
        result.append(encode({"record_id": f"{key}:{row['ordinal']}", "group_id": source["group"],
                              "source_uri": source["source_uri"], "source_revision": source["sha256"],
                              "text": row["text"], "license": source["license"]}))
    data = b"".join(result)
    require(2 <= len(result) <= 128 and len(data) <= 2 * 1024**2, "outside model-data limits")
    with Path(destination).open("xb") as target:
        target.write(data)
    return {"records": len(result), "sha256": digest(data)}


def samples(directory, method, *, split="train", expected_sha256=None):
    """Yield one verified view. A caller must explicitly request evaluation data."""
    require(split in SPLITS and method in PHASE, "unknown view")
    root = Path(directory)
    verify(root, expected_sha256)
    table = local(root, f"{split}/{PHASE[method]}/{method}.jsonl")
    with table.open("rb") as stream:
        for line in stream:
            yield decode(line)
