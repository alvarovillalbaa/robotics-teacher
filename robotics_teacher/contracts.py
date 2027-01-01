"""Versioned contracts. Only application code can register additional decoders."""
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from .common import finite, identifier, require, string


@dataclass(frozen=True)
class TextAdapter:
    version: str
    decode: Callable[[bytes], Iterable[str]]

    def __post_init__(self):
        identifier(self.version, "adapter version")
        require(callable(self.decode), "expected a local decoder")


@dataclass(frozen=True)
class Recipe:
    phases: tuple[str, ...]  # First entry is the release-v1 default.
    required: tuple[str, ...]
    version: str = "v1"


RECIPES = {
    "causal": Recipe(("pretraining", "midtraining"), ("text", "document", "offset")),
    "media": Recipe(("pretraining", "midtraining"), ("asset",)),
    "continuation": Recipe(("midtraining", "posttraining"), ("prompt", "completion")),
    "alignment": Recipe(("midtraining", "pretraining"), ("asset", "text", "target_type")),
    "temporal_alignment": Recipe(("midtraining",), ("asset", "start_s", "stop_s", "text")),
    "forecast": Recipe(("midtraining", "posttraining"), ("columns", "context", "target")),
    "sft": Recipe(("posttraining", "midtraining"), ("messages",)),
    "visual_sft": Recipe(("posttraining",), ("messages", "asset")),
    "dpo": Recipe(("posttraining",), ("prompt", "chosen", "rejected")),
    "behavior_cloning": Recipe(("posttraining",), ("observation", "action", "step", "t")),
    "offline_rl": Recipe(("posttraining",), ("observation", "action", "step", "t",
                                           "next_observation", "reward", "done")),
}
PHASE = {method: recipe.phases[0] for method, recipe in RECIPES.items()}
ORIGINS = ("observed", "synthetic", "inferred", "unspecified")


def placements(source):
    overrides = source.get("phases", {})
    require(type(overrides) is dict and overrides.keys() <= set(source["methods"]),
            "phase for unapproved method")
    phases = {m: overrides.get(m, PHASE[m]) for m in source["methods"]}
    for method, phase in phases.items():
        require(phase in RECIPES[method].phases, f"incompatible phase for {method}")
    return phases


@dataclass(frozen=True)
class Candidate:
    """One decoded record before adding its source, partition and ordinal."""
    method: str
    record: Mapping[str, object]

    def validate(self):
        require(self.method in RECIPES and isinstance(self.record, Mapping), "unknown recipe")
        row = self.record
        for key in RECIPES[self.method].required:
            require(row.get(key) is not None, f"{self.method}: missing {key}")
        for key in ("text", "prompt", "completion", "chosen", "rejected"):
            if key in row:
                string(row[key], key)
        if self.method == "forecast":
            columns = row["columns"]
            require(isinstance(columns, list) and len(columns) > 1 and columns[0] == "t",
                    "invalid columns")
            require(type(row["context"]) is list and row["context"]
                    and type(row["target"]) is list and row["target"], "empty forecast")
            previous = None
            for sample in row["context"] + row["target"]:
                require(type(sample) is list and len(sample) == len(columns)
                        and all(finite(v) for v in sample)
                        and (previous is None or sample[0] > previous), "invalid forecast")
                previous = sample[0]
            if "events" in row or "start_sample" in row:
                start = row.get("start_sample")
                require(type(start) is int and start >= 0 and type(row.get("events")) is list,
                        "invalid forecast event window")
                last = start
                for event in row["events"]:
                    require(type(event) is dict and type(event.get("sample")) is int
                            and last <= event["sample"] < start + len(row["context"]),
                            "forecast event outside ordered context")
                    identifier(event.get("event_id"), "event id")
                    string(event.get("text"), "event text", 4096)
                    last = event["sample"]
        if self.method in {"sft", "visual_sft"}:
            from .adapters import chat
            list(chat({"messages": row["messages"]}))
        if self.method == "dpo":
            require(row["chosen"].strip() != row["rejected"].strip(), "identical preference pair")
        if self.method in {"behavior_cloning", "offline_rl"}:
            require(type(row["step"]) is int and row["step"] >= 0 and finite(row["t"]) and row["t"] >= 0,
                    "invalid episode step or time")
        if self.method == "offline_rl":
            require(finite(row["reward"]) and type(row["done"]) is bool, "invalid RL target")
        if self.method == "visual_sft":
            require(row["asset"]["modality"] == "image", "visual_sft needs an image")
