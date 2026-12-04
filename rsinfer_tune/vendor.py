"""Explicit, reviewable updates of the RSInfer Git link; campaigns never auto-update."""
from __future__ import annotations

import re
from pathlib import Path

from .common import TuneError
from .source import git

PATH = "third_party/RSInfer"
REMOTE = "https://github.com/open-agent-infra/RSInfer.git"
SHA = re.compile(r"[0-9a-f]{40}")


def project_root(hint):
    """Find this superproject even when the CLI lives in site-packages."""
    package_parent = Path(__file__).resolve().parents[1]
    for candidate in dict.fromkeys((package_parent, Path(hint).resolve(), *Path(hint).resolve().parents,
                                    Path.cwd(), *Path.cwd().parents)):
        manifest = candidate / ".gitmodules"
        if not manifest.is_file():
            continue
        try:
            path = git(candidate, "config", "--file", manifest, "--get", "submodule.rsinfer.path").strip()
            if path == PATH:
                return candidate
        except TuneError:
            continue
    return package_parent


def pinned(root):
    try:
        line = git(root, "ls-tree", "HEAD", "--", PATH).strip()
        if not line.startswith("160000 commit "):
            raise TuneError("missing RSInfer Git link")
        sha = line.split()[2]
        if not SHA.fullmatch(sha):
            raise TuneError("invalid RSInfer Git link")
        return sha
    except (IndexError, TuneError) as error:
        raise TuneError("cannot resolve RSInfer pin: use or work inside the Git project, or supply source_repo "
                        "and a full source_commit for an explicit checkout") from error


def status(root):
    sha = pinned(root)
    child = root / PATH
    checked = git(child, "rev-parse", "HEAD").strip() if (child / ".git").exists() else None
    staged = git(root, "ls-files", "--stage", "--", PATH).split()
    return {"path": str(child), "remote": REMOTE, "committed": sha, "checked_out": checked,
            "staged": staged[1] if staged and staged[0] == "160000" else None}


def update(root, target, *, apply=False):
    if not (SHA.fullmatch(target) or (re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./-]{0,160}", target)
                                      and ".." not in target and "//" not in target)):
        raise TuneError("upstream ref must be a branch/tag name or a full commit SHA")
    child = root / PATH
    old = status(root)
    if old["staged"] != old["committed"]:
        raise TuneError("commit or unstage the existing RSInfer gitlink update first")
    if old["checked_out"] is None:
        git(root, "submodule", "update", "--init", "--", PATH, timeout=600)
    elif old["checked_out"] != old["committed"]:
        raise TuneError("submodule checkout differs from the committed pin; preserve your work before syncing")
    if git(child, "status", "--porcelain", "--untracked-files=all").strip():
        raise TuneError("RSInfer submodule is dirty; preserve changes before updating")
    git(child, "fetch", "--no-tags", REMOTE, target, timeout=600)
    found = git(child, "rev-parse", "FETCH_HEAD^{commit}").strip()
    shortlog = git(child, "log", "-1", "--format=%h %cs %s", found).strip()
    if apply and found != old["committed"]:
        for contract in ("deploy/rsinfer.py", "engine/framework.toml", "engine/core/control/client.py"):
            git(child, "cat-file", "-e", f"{found}:{contract}")
        git(child, "checkout", "--detach", found)
        git(root, "add", "--", PATH)
    return {**status(root), "target": target, "upstream": found, "summary": shortlog,
            "pin_changed": found != old["committed"], "staged_update": apply and found != old["committed"]}
