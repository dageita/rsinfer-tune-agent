from __future__ import annotations

import os
import re
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .common import TuneError, obj, seq, stop_group, string

MARKER = re.compile(r"tune_[a-z][a-z0-9_]{4,47}\Z")


@dataclass(frozen=True)
class Revision:
    id: str
    path: Path
    commit: str


def git(cwd, *args, timeout=120, check=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_TERMINAL_PROMPT="0", GIT_LFS_SKIP_SMUDGE="1")
    argv = ["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false",
            "-c", "core.autocrlf=false", "-C", str(cwd), *map(str, args)]
    if check:
        check()
    try:
        with subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, start_new_session=True) as p:
            end = time.monotonic() + timeout
            try:
                while True:
                    if check:
                        check()
                    remaining = end - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(argv, timeout)
                    try:
                        out, err = p.communicate(timeout=min(0.25, remaining) if check else remaining)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            except BaseException:
                stop_group(p)
                raise
            status = p.returncode
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise TuneError(f"git {args[0]} failed: {exc}") from exc
    if status:
        raise TuneError(f"git {args[0]} failed: {err.decode(errors='replace')[-1800:].strip()}")
    return out.decode("utf-8", errors="strict")


def normalize_trace_marker(raw, assigned):
    """Repair an identifier alias only where it is a suffix in replacement code."""
    if not isinstance(raw, dict) or raw.get("kind") != "patch":
        return raw
    alias = raw.get("trace_marker")
    if not isinstance(alias, str) or alias == assigned:
        return raw
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,255}", alias):
        return raw
    edits = raw.get("edits")
    if not isinstance(edits, list) or not all(
            isinstance(e, dict) and isinstance(e.get("new"), str) for e in edits):
        return raw
    pattern = re.compile(r"(?<=_)" + re.escape(alias) + r"(?![A-Za-z0-9_])")
    rewritten = [{**e, "new": pattern.sub(assigned, e["new"])} for e in edits]
    if rewritten == edits:
        return raw
    return {**raw, "trace_marker": assigned, "edits": rewritten}


def validate_action(raw, task):
    obj(raw, "kernel candidate", ("kind", "hypothesis", "trace_marker", "edits"), ("kind", "hypothesis"))
    string(raw["hypothesis"], "hypothesis", 1600)
    if raw["kind"] == "stop":
        obj(raw, "stop", ("kind", "hypothesis"))
        return raw
    if raw["kind"] != "patch":
        raise TuneError("only patch or stop actions are permitted")
    if not isinstance(raw.get("trace_marker"), str) or not MARKER.fullmatch(raw["trace_marker"]):
        raise TuneError("trace_marker must be a unique tune_<lowercase_identifier>")
    edits = seq(raw.get("edits"), "edits", minimum=1, maximum=16)
    if len(str(edits)) > 65_000:
        raise TuneError("candidate edit budget exceeded")
    for edit in edits:
        obj(edit, "edit", ("path", "old", "new"), ("path", "old", "new"))
        if edit["path"] not in task.files:
            raise TuneError("edit path is not allowed by the selected task contract")
        string(edit["old"], "old source fragment", 16000)
        if (not isinstance(edit["new"], str) or len(edit["new"]) > 16000
                or re.search(r"[\x00\ud800-\udfff]", edit["new"])):
            raise TuneError("invalid new source fragment")
        if edit["old"] == edit["new"]:
            raise TuneError("source edit does not change anything")
    return raw


class Sources:
    """Run-private Git object store/worktrees; never checks out or commits in the input repo."""

    def __init__(self, cfg, root, check=None):
        self.root = root
        self.repo = root / "repo"
        self.trees = root / "trees"
        self.check = check
        self.product = cfg.gpu_product
        self.prefix = f"refs/heads/tune/{self.product}/"
        self.active = {}
        self.trees.mkdir(exist_ok=True)
        if not (self.repo / ".git").is_dir():
            self._clone_base(cfg.source_repo, cfg.source_commit)
        try:
            found = git(self.repo, "rev-parse", "--verify", f"{cfg.source_commit}^{{commit}}",
                        check=check).strip()
        except TuneError as error:
            raise TuneError(f"run repository {self.repo} is missing pinned commit "
                            f"{cfg.source_commit}: {error}") from error
        if found != cfg.source_commit:
            raise TuneError("workspace object store no longer has its immutable base")
        self.pin("base", found)
        # Discard only run-owned registered worktrees from a previous interrupted controller.
        for entry in git(self.repo, "worktree", "list", "--porcelain", "-z").split("\0"):
            if entry.startswith("worktree "):
                p = Path(entry[9:])
                if p.parent == self.trees:
                    git(self.repo, "worktree", "remove", "--force", p)
        self.base = self.checkout("base", found)

    def _clone_base(self, source, commit):
        revision = f"{commit}^{{commit}}"
        try:
            found = git(source, "rev-parse", "--verify", revision, check=self.check).strip()
        except TuneError as error:
            raise TuneError(f"source_repo {source} is missing pinned commit {commit}: {error}") from error
        if found != commit:
            raise TuneError("source_commit must name the commit itself, not a tag object")
        # A shallow source can have the pinned object locally without advertising
        # any ref that reaches it. Publish only after the private clone has the pin.
        with TemporaryDirectory(prefix=".repo-clone-", dir=self.root) as temp:
            staged = Path(temp) / "repo"
            git(self.root, "clone", "--no-hardlinks", "--dissociate", "--no-checkout", "--quiet", "--",
                source, staged, timeout=600, check=self.check)
            ref = self.prefix + "base"
            try:
                git(staged, "cat-file", "-e", revision, check=self.check)
            except TuneError:
                gitdir = git(source, "rev-parse", "--absolute-git-dir", check=self.check).strip()
                # The local upload process opens the submodule Git directory
                # directly. Scope trust to that already-validated directory.
                upload = shlex.join(["git", "-c", f"safe.directory={gitdir}", "upload-pack"])
                git(staged, "fetch", f"--upload-pack={upload}", "--no-tags", "--update-shallow",
                    "--quiet", "--", gitdir, f"{commit}:{ref}", timeout=600, check=self.check)
            else:
                git(staged, "update-ref", ref, commit, check=self.check)
            if self.check:
                self.check()
            staged.rename(self.repo)

    def pin(self, label, commit):
        git(self.repo, "update-ref", self.prefix + label, commit)

    def attempt(self, name, parent, action, task):
        ref = self.prefix + f"attempts/{name}"
        raw = git(self.repo, "for-each-ref", "--format=%(objectname)", ref).strip()
        if not raw:
            return self.apply(parent, name, action, task)
        if git(self.repo, "rev-parse", f"{raw}^1").strip() != parent.commit:
            raise TuneError(f"recorded {name} source revision does not descend from recorded parent")
        return self.checkout(name, raw)

    def checkout(self, name, commit):
        path = self.trees / name
        git(self.repo, "worktree", "add", "--quiet", "--detach", path, commit, check=self.check)
        rev = Revision(name, path, commit)
        self.active[name] = rev
        return rev

    def release(self, rev):
        git(self.repo, "worktree", "remove", "--force", rev.path)
        self.active.pop(rev.id, None)

    def close(self):
        errors = []
        for rev in list(self.active.values()):
            try:
                self.release(rev)
            except TuneError as exc:
                errors.append(str(exc))
        return errors

    @staticmethod
    def _file(rev, name):
        path = rev.path / name
        if path.resolve() != path or not path.is_file():
            raise TuneError(f"kernel path missing or has symlink components: {name}")
        mode = git(rev.path, "ls-tree", "HEAD", "--", name).split(maxsplit=1)[0:1]
        if mode not in (["100644"], ["100755"]):
            raise TuneError(f"kernel path is not a tracked regular file: {name}")
        return path

    def snippets(self, rev, task):
        result, remaining = {}, 52_000
        for name in task.files:
            source = self._file(rev, name).read_text(encoding="utf-8")
            limit = min(32_000, remaining)
            result[name] = {"source": source[:limit], "truncated": len(source) > limit}
            remaining -= len(result[name]["source"])
        return result

    def check_clean(self, rev):
        if (git(rev.path, "rev-parse", "HEAD").strip() != rev.commit
                or git(rev.path, "status", "--porcelain", "--untracked-files=no").strip()):
            raise TuneError(f"tracked SGLang state changed after pinning {rev.commit}")

    def apply(self, parent, name, raw, task):
        action = validate_action(raw, task)
        if action["kind"] == "stop":
            raise TuneError("stop is not an applicable patch")
        marker = action["trace_marker"]
        rev = self.checkout(name, parent.commit)
        try:
            originals, changed = {}, {}
            for edit in action["edits"]:
                path = self._file(rev, edit["path"])
                if path not in originals:
                    originals[path] = changed[path] = path.read_bytes().decode("utf-8")
                text = changed[path]
                old = edit["old"]
                first = text.find(old)
                if first < 0 or text.find(old, first + 1) >= 0:
                    raise TuneError(f"old source fragment is not an exact unique match: {edit['path']}")
                changed[path] = text[:first] + edit["new"] + text[first + len(old):]
            if any(marker in text for text in originals.values()) or not any(
                    marker in text for text in changed.values()):
                raise TuneError("trace marker must be introduced by the patch")
            for path, text in changed.items():
                path.write_bytes(text.encode("utf-8"))
            paths = [str(path.relative_to(rev.path)) for path in changed]
            git(rev.path, "add", "--", *paths)
            git(rev.path, "-c", "user.name=SGLang Tune Agent", "-c", "user.email=tune@localhost",
                "commit", "--quiet", "-m", f"tune: {task.id} {marker}")
            rev = Revision(name, rev.path, git(rev.path, "rev-parse", "HEAD").strip())
            self.active[name] = rev
            self.check_clean(rev)
            git(self.repo, "update-ref", f"refs/tune/trials/{name}", rev.commit)
            self.pin(f"attempts/{name}", rev.commit)
            return rev
        except BaseException:
            self.release(rev)
            raise

    def patch(self, anchor, candidate):
        return git(self.repo, "diff", "--no-ext-diff", "--binary", "--full-index", anchor, candidate, "--")

    def retain(self, revision):
        git(self.repo, "update-ref", "refs/tune/winner", revision.commit)
        self.pin("winner", revision.commit)
