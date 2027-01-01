"""Field allowlists for structured files. No interpolation or executable selectors."""
from collections.abc import Iterator
from dataclasses import dataclass
import io
from typing import Mapping

from .adapters import chat, documents, preference, text_rows
from .common import decode, require, string


@dataclass(frozen=True)
class Projection:
    method: str
    columns: Mapping[str, str]

    def project(self, row: dict, number: int) -> Iterator[tuple[str, dict]]:
        require(all(name in row for name in self.columns.values()),
                f"record {number}: missing selected field")
        values = {key: row[column] for key, column in self.columns.items()}
        if self.method in {"causal", "continuation"}:
            for method, result in text_rows([values["text"]]):
                if method == self.method:
                    yield method, {**result, "document": number}
        elif self.method == "sft":
            if "messages" not in values:
                values = {"messages": [{"role": "user", "content": values["question"]},
                                       {"role": "assistant", "content": values["answer"]}]}
            yield from chat(values)
        else:
            yield from preference(values)


SHAPES = {
    "causal": ({"text"},),
    "continuation": ({"text"},),
    "sft": ({"question", "answer"}, {"messages"}),
    "dpo": ({"prompt", "chosen", "rejected"},),
}


def records(raw, source):
    spec = source.get("projection")
    require(type(spec) is dict and spec.keys() == {"schema", "format", "fields"}
            and spec["schema"] == "robotics-teacher/projection-v1", "expected projection-v1")
    fields, fmt = spec["fields"], spec["format"]
    require(type(fields) is dict and fields.keys() == set(source["methods"]),
            "select fields for exactly the approved methods")
    plan = []
    for method, mapping in fields.items():
        require(type(mapping) is dict and mapping.keys() in SHAPES.get(method, ()),
                f"unsupported projection for {method}")
        for column in mapping.values():
            string(column, "column name", 256)
        require(len(set(mapping.values())) == len(mapping), "repeated target column")
        plan.append(Projection(method, mapping))
    if fmt == "jsonl":
        rows = (decode(line) for line in io.BytesIO(raw))
    else:
        require(fmt in ("csv", "tsv"), "unsupported record format")
        rows = (decode(line) for line in documents(fmt, raw))
    for number, row in enumerate(rows):
        require(type(row) is dict, f"record {number}: expected object")
        for projection in plan:
            emitted = False
            for method, values in projection.project(row, number):
                yield method, {**values, "source_row": number}
                emitted = True
            require(emitted, f"record {number}: no usable {projection.method} data")
