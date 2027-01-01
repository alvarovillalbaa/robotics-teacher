"""One deterministic partition per independent observation family."""
import unicodedata
from .common import digest, encode, identifier, require

SPLITS = ("train", "validation", "test")


def split_for(source):
    group = identifier(source.get("group"), "origin group")
    choice = source.get("split")
    if choice is not None:
        require(choice in SPLITS, "unknown split")
        return choice
    bucket = int(digest(group.encode())[:8], 16) % 100
    return "train" if bucket < 80 else ("validation" if bucket < 90 else "test")


def frames(row):
    for key in ("observation", "next_observation"):
        obs = row.get(key)
        if isinstance(obs, dict) and "frame_ref" in obs:
            yield obs["frame_ref"]


def _numeric_key(value):
    """Unify integral floats and integers for comparisons only, without rounding large integers."""
    if isinstance(value, list):
        return [_numeric_key(v) for v in value]
    if isinstance(value, dict):
        return {k: _numeric_key(v) for k, v in value.items()}
    if type(value) is float and value.is_integer():
        return int(value)
    return value


def links_for(record):
    """Fingerprint observations and prompts across task views before publication."""
    key = {k: v for k, v in record.items() if k not in ("document", "offset", "step", "ordinal", "source_id", "source_row")}
    yield "example", digest(encode(key))
    if "asset" in record:
        yield "asset", record["asset"]["sha256"]
    for frame in frames(record):
        yield "asset", frame["sha256"]
    if "action" in record and "observation" in record:
        # A BC projection and an RL transition may originate from the same episode.
        yield "demonstration", digest(encode(_numeric_key([record["observation"], record["action"]])))
    if "target" in record and "context" in record:
        yield "window", digest(encode(_numeric_key([record["context"], record["target"]])))
    texts = [event["text"] for event in record.get("events", [])]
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


def source_links(source):
    yield "group", source["group"]
    yield "origin", source["source_uri"]
    yield "asset", source["sha256"]
    if "episode_id" in source:
        yield "episode", identifier(source["episode_id"], "episode id")
    if "parent_sha256" in source:
        yield "asset", source["parent_sha256"]


def check_links(owners, source_id, split, links):
    for key in links:
        other, owner = owners.setdefault(key, (split, source_id))
        require(other == split, f"{key[0]} leakage between {owner} and {source_id}")
