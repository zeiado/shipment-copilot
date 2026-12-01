"""Versioned prompt files.

Layout: prompts/<name>/v<N>.toml with three keys: `description`, `system`, `user`.
`user` is a string.Template ($question, $context, ...): `$` placeholders, so the literal `{ }`
of JSON examples inside a prompt need no escaping, and a missing variable raises KeyError
instead of rendering a prompt with a hole in it.

Every prompt has an ID such as "answer@v1+3f9a1c2e": name, version and the first 8 hex digits
of the file's SHA-256. The ID is recorded on every LLM call (usage table, audit log, traces),
so any answer can be traced to the exact prompt text that produced it.

prompts/prompts.lock.json stores the hash of each released version. A test fails if a locked
file changes: to change a prompt, add v<N+1> and lock it, so results recorded against v1 stay
reproducible.

    uv run python -m app.prompts lock     # add hashes for new versions (never rewrites old ones)
"""

import argparse
import hashlib
import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from string import Template

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
LOCK_FILE = PROMPTS_DIR / "prompts.lock.json"
VERSION_FILE = re.compile(r"^v(\d+)\.toml$")


@dataclass(frozen=True)
class Prompt:
    name: str
    version: int
    sha256: str
    description: str
    system: str
    user_template: str
    # How retrieved text and tool results are inserted into the prompt:
    # "plain" (v1 baseline) or "untrusted_tags" (wrapped and escaped; see app/agent/graph.py).
    context_format: str = "plain"

    @property
    def id(self) -> str:
        return f"{self.name}@v{self.version}+{self.sha256[:8]}"

    def render_user(self, **variables: str) -> str:
        return Template(self.user_template).substitute(**variables)


def available_versions(name: str, prompts_dir: Path = PROMPTS_DIR) -> list[int]:
    """Sorted numerically, so v10 comes after v9 (a plain string sort would not)."""
    folder = prompts_dir / name
    found = (VERSION_FILE.match(p.name) for p in folder.glob("v*.toml"))
    return sorted(int(m.group(1)) for m in found if m)


def load_prompt(
    name: str, version: int | str = "latest", prompts_dir: Path = PROMPTS_DIR
) -> Prompt:
    versions = available_versions(name, prompts_dir)
    if not versions:
        raise FileNotFoundError(f"no prompt versions in {prompts_dir / name}")
    if version == "latest":
        number = versions[-1]
    else:
        number = int(str(version).lstrip("v"))
        if number not in versions:
            raise FileNotFoundError(f"{name} has no v{number}; available: {versions}")
    path = prompts_dir / name / f"v{number}.toml"
    # Normalise line endings before hashing: Git may check a file out with CRLF on Windows
    # and LF on Linux, and the same prompt must get the same ID on both.
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    data = tomllib.loads(raw.decode("utf-8"))
    return Prompt(
        name=name,
        version=number,
        sha256=hashlib.sha256(raw).hexdigest(),
        description=data["description"],
        system=data["system"].strip(),
        user_template=data["user"].strip(),
        context_format=data.get("context_format", "plain"),
    )


def all_prompts(prompts_dir: Path = PROMPTS_DIR) -> list[Prompt]:
    return [
        load_prompt(folder.name, v, prompts_dir)
        for folder in sorted(p for p in prompts_dir.iterdir() if p.is_dir())
        for v in available_versions(folder.name, prompts_dir)
    ]


def lock_new_versions(prompts_dir: Path = PROMPTS_DIR) -> list[str]:
    lock_path = prompts_dir / LOCK_FILE.name
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else {}
    added = []
    for p in all_prompts(prompts_dir):
        key = f"{p.name}@v{p.version}"
        if key not in lock:
            lock[key] = p.sha256
            added.append(key)
    lock_path.write_text(json.dumps(dict(sorted(lock.items())), indent=2) + "\n", encoding="utf-8")
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description="Prompt registry")
    parser.add_argument("command", choices=["lock", "list"])
    args = parser.parse_args()
    if args.command == "lock":
        added = lock_new_versions()
        print("locked: " + (", ".join(added) if added else "nothing new"))
    else:
        for p in all_prompts():
            print(f"{p.id:40} {p.description}")


if __name__ == "__main__":
    main()
