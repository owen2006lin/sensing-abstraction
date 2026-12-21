"""
Markdown documents that agents write: the context template, data.md and analysis.md.
The user signs off on the context and analysis.md. data.md is finished once the agent marks it drafted.

    ---
    status: draft
    author: claude-opus-5-5
    ---
    # Title
    ## Heading
    text

Front matter is flat `key: value` lines (no nesting), so no YAML parser is needed.
Every kind of document has a fixed list of `##` headings, so all records read the same way.
"""
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re

DRAFT, VERIFIED, NEEDS_CHANGES = "draft", "verified", "needs_changes"
REVIEW_STATES = (DRAFT, VERIFIED, NEEDS_CHANGES)

PLACEHOLDER = "_To be written._"
REVIEW_HEADING = "Review notes"
REVIEW_PLACEHOLDER = "_Reviewer notes go here._"

# Required ## headings per kind of document, in order
HEADINGS = {
    "context" : ["What", "How", "Expectation", "Caveats"],
    "data" : ["Dataset", "Split", "Groups and seeds", "Scenario breakdown", "Models", "Notes"],
    "analysis" : ["Summary", "Against expectation", "Effect size vs significance", "Change since last run",
                  "Concerns and anomalies", "Next steps"],
}

# Front matter keys per kind, in the order they are written
META_KEYS = {
    "context" : ["suite", "test", "script", "status", "author", "written", "reviewed"],
    "data" : ["run_id", "status", "author", "written", "reviewed"],
    "analysis" : ["run_id", "status", "author", "written", "reviewed"],
}

TITLES = {"context" : "Context", "data" : "Data and split", "analysis" : "Analysis"}

# Kinds of document the user signs off on; the rest are done once drafted
SIGNED_OFF = ("context", "analysis")

FRONT = re.compile(r"\A---\n(.*?)\n---\n?", re.S)
NAME = re.compile(r"^[a-z0-9_]+$")


def now():
    return datetime.now().isoformat(timespec = "seconds")


def check_name(name : str, what : str):
    if not NAME.match(name):
        raise ValueError(f"{what} '{name}' must be lower case letters, digits and underscores")


def kind_of(path) -> str:
    "data.md and analysis.md are run documents, anything else is a context template"
    stem = Path(path).stem
    return stem if stem in ("data", "analysis") else "context"


@dataclass
class Document:
    kind : str
    meta : dict
    body : str

    # ---- Reading and writing ----
    @classmethod
    def parse(cls, text : str, kind : str):
        meta, body = {}, text
        m = FRONT.match(text)
        if m:
            for line in m.group(1).splitlines():
                if ":" in line:
                    key, value = line.split(":", 1)
                    meta[key.strip()] = value.strip()
            body = text[m.end():]
        return cls(kind, meta, body.strip("\n") + "\n")

    @classmethod
    def read(cls, path, kind : str = None):
        return cls.parse(Path(path).read_text(), kind or kind_of(path))

    def text(self) -> str:
        keys = META_KEYS[self.kind] + [k for k in self.meta if k not in META_KEYS[self.kind]]
        front = "\n".join(f"{k}: {self.meta.get(k, '')}" for k in keys)
        return f"---\n{front}\n---\n\n{self.body}"

    def write(self, path):
        Path(path).write_text(self.text())

    # ---- New empty document with every heading and a placeholder ----
    @classmethod
    def skeleton(cls, kind : str, title : str, **meta):
        meta = {"status" : DRAFT, "author" : "", "written" : "", "reviewed" : "", **meta}
        parts = [f"# {title}", ""]
        for heading in HEADINGS[kind]:
            parts += [f"## {heading}", "", PLACEHOLDER, ""]
        if kind in SIGNED_OFF:
            parts += [f"## {REVIEW_HEADING}", "", REVIEW_PLACEHOLDER, ""]
        return cls(kind, meta, "\n".join(parts))

    # ---- Content ----
    def sections(self) -> dict:
        "## heading -> text under it"
        out, current = {}, None
        for line in self.body.splitlines():
            if line.startswith("## "):
                current = line[3:].strip()
                out[current] = []
            elif current is not None:
                out[current].append(line)
        return {k : "\n".join(v).strip() for k, v in out.items()}

    def content(self, demote : int = 1) -> str:
        "Body without the # title line, headings pushed down `demote` levels, for embedding in the report"
        lines = [l for l in self.body.splitlines() if not re.match(r"^# ", l)]
        lines = [("#" * demote + l) if l.startswith("#") else l for l in lines]
        return "\n".join(lines).strip()

    @property
    def status(self) -> str:
        return self.meta.get("status", DRAFT) or DRAFT

    @property
    def written(self) -> bool:
        return bool(self.meta.get("author"))

    @property
    def signed_off(self) -> bool:
        "Whether the user signs this kind of document off"
        return self.kind in SIGNED_OFF

    # ---- Validation ----
    def problems(self) -> list[str]:
        out = []
        sections = self.sections()
        for heading in HEADINGS[self.kind]:
            if heading not in sections:
                out.append(f"missing heading '## {heading}'")
            elif not sections[heading] or PLACEHOLDER in sections[heading]:
                out.append(f"'## {heading}' is empty")
        if self.status not in REVIEW_STATES:
            out.append(f"status '{self.status}' is not one of {REVIEW_STATES}")
        if not self.written:
            out.append("no author in the front matter")
        for key in ("suite", "test") if self.kind == "context" else ():
            if not self.meta.get(key):
                out.append(f"no {key} in the front matter")
        return out

    # ---- Review state changes ----
    def mark_drafted(self, author : str):
        "Agent finished writing (or revising): back to draft, waiting for review if the user signs this kind off"
        self.meta.update(status = DRAFT, author = author, written = now(), reviewed = "")

    def mark_reviewed(self, state : str):
        if not self.signed_off:
            raise ValueError(f"{self.kind} documents are not signed off, they are finished once drafted")
        if state not in (VERIFIED, NEEDS_CHANGES):
            raise ValueError(f"review state must be '{VERIFIED}' or '{NEEDS_CHANGES}'")
        if state == VERIFIED and self.problems():
            raise ValueError("cannot verify, document has problems: " + "; ".join(self.problems()))
        self.meta.update(status = state, reviewed = now())
