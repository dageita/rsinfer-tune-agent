from __future__ import annotations

import ast
import builtins
import os
import re
import shlex
import subprocess
import symtable
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .common import TuneError, obj, seq, stop_group, string
from .config import relative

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


def validate_action(raw, task, edit_scope="task"):
    obj(raw, "kernel candidate", ("kind", "hypothesis", "trace_marker", "edits"), ("kind", "hypothesis"))
    string(raw["hypothesis"], "hypothesis", 1600)
    if raw["kind"] == "stop":
        obj(raw, "stop", ("kind", "hypothesis"))
        return raw
    if raw["kind"] != "patch":
        raise TuneError("only patch or stop actions are permitted")
    if not isinstance(raw.get("trace_marker"), str) or not MARKER.fullmatch(raw["trace_marker"]):
        raise TuneError("trace_marker must be a unique tune_<lowercase_identifier>")
    repository = edit_scope == "repository"
    edits = seq(raw.get("edits"), "edits", minimum=1, maximum=64 if repository else 16)
    if len(str(edits)) > (220_000 if repository else 65_000):
        raise TuneError("candidate edit budget exceeded")
    for edit in edits:
        obj(edit, "edit", ("path", "old", "new"), ("path", "old", "new"))
        if not repository and edit["path"] not in task.files:
            raise TuneError("edit path is not allowed by the selected task contract")
        relative(edit["path"])
        cap = 60_000 if repository else 16_000
        if not (repository and (edit["old"] is None or (edit["old"] == "" and edit["new"] is None))):
            string(edit["old"], "old source fragment", cap)
        if edit["new"] is not None or not repository:
            if (not isinstance(edit["new"], str) or len(edit["new"]) > cap
                    or re.search(r"[\x00\ud800-\udfff]", edit["new"])):
                raise TuneError("invalid new source fragment")
        if edit["old"] == edit["new"]:
            raise TuneError("source edit does not change anything")
    return raw


def crosses_task_scope(action, task):
    unit = getattr(task, "unit", None)
    kernel_root = "engine/" + unit.replace(".", "/") + "/" if unit and unit.startswith("kernels.") else None
    return any(kernel_root is None or not edit["path"].startswith(kernel_root) or edit["path"] not in task.files
               or edit["old"] is None or edit["new"] is None for edit in action["edits"])


def unresolved_globals(source, name):
    tree = ast.parse(source, filename=name)
    symbols = symtable.symtable(source, name, "exec")
    if any(isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names)
           for node in ast.walk(tree)):
        return set()
    bound = set(dir(builtins)) | {"__file__", "__cached__", "__package__", "__loader__", "__builtins__",
                                "__spec__", "__annotations__", "__path__"}
    bound.update(symbol.get_name() for symbol in symbols.get_symbols()
                 if symbol.is_assigned() or symbol.is_imported())
    referenced = set()
    remaining = [symbols]
    while remaining:
        scope = remaining.pop()
        remaining.extend(scope.get_children())
        for symbol in scope.get_symbols():
            if symbol.is_global() and symbol.is_referenced():
                referenced.add(symbol.get_name())
            if symbol.is_declared_global() and symbol.is_assigned():
                bound.add(symbol.get_name())
    return referenced - bound


def linear_contract_errors(source):
    """Recognize invalid BF16 linear edits before allocating a GPU trial."""
    tree = ast.parse(source)
    errors = set()
    plain = {f.name for f in tree.body if isinstance(f, ast.FunctionDef) and not f.decorator_list}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in (
                "engine.kernels.reference", "engine.kernels.reference.ops"):
            errors.add("The checkout puts engine/ on PYTHONPATH. Avoid importing this module "
                       "through engine.kernels.reference. Use module globals directly.")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
            target = node.func.value
            if isinstance(target, ast.Name) and target.id in plain:
                errors.add(f"{target.id}[grid] launches a plain function. Define a @triton.jit "
                           "entrypoint with module-level triton and triton.language imports.")
        if isinstance(node, ast.FunctionDef):
            transposed = set()
            assignments = [stmt for stmt in ast.walk(node)
                           if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1]
            for stmt in sorted(assignments, key=lambda item: item.lineno):
                value = ast.unparse(stmt.value)
                target = ast.unparse(stmt.targets[0])
                if value in ("weight.t()", "weight.t().contiguous()", "weight.T", "weight.T.contiguous()"):
                    transposed.add(target)
                if target == "N" and any(value == f"{var}.shape[0]" for var in transposed):
                    errors.add("weight is [N,K]. After transpose [K,N], N is axis 1. "
                               "Use N=weight.shape[0] and address the weight with matching strides. "
                               "Prefer original [N,K] for tl.dot(a, tl.trans(b)).")
    return errors


def serving_contract_errors(source, name):
    """Check known model and paged-attention invariants in each method."""
    errors = set()
    for method in ast.walk(ast.parse(source)):
        if not isinstance(method, ast.FunctionDef):
            continue
        assignments = [(ast.unparse(node.targets[0]), ast.unparse(node.value))
                       for node in ast.walk(method) if isinstance(node, ast.Assign) and len(node.targets) == 1]
        if name == "engine/models/qwen38/unit.py":
            views = {target for target, value in assignments if re.fullmatch(r"self\._views\[.+\]", value)}
            for node in ast.walk(method):
                if not isinstance(node, ast.Subscript) or not isinstance(node.slice, ast.Constant):
                    continue
                value = ast.unparse(node.value)
                if isinstance(node.slice.value, str) and (value in views or re.fullmatch(r"self\._views\[.+\]", value)):
                    errors.add("Views is not subscriptable. Use self._views[i].buffers() or "
                               "self._layer_weights()[i] after load. Invalidate packed weights on generation changes.")
        elif name == "engine/layers/attn/paged.py":
            totals = {target for target, value in assignments if value == "sum(lengths)"}
            if any(target.endswith("._layout_key") and value in totals | {"sum(lengths)"}
                   for target, value in assignments):
                errors.add("A total length cannot identify the KV layout. [2,3] and [3,2] have different "
                           "indptr. Refresh metadata or include ordered row IDs, per-row lengths and padding.")
    return errors


def check_serving_patch(original, updated, name):
    """Catch broken data paths seen in real serving candidates."""
    if not name.startswith("engine/"):
        return
    for method in ast.walk(ast.parse(updated)):
        if not isinstance(method, ast.FunctionDef) or method.returns is None:
            continue
        if (ast.get_docstring(method) is not None and len(method.body) == 1
                and ast.unparse(method.returns) in ("torch.Tensor", "Tensor")
                and f"def {method.name}(" not in original):
            raise TuneError(f"{name}: {method.name} has only a docstring and returns None. Implement the tensor result.")
    if "torch.frombuffer(bytearray(0)" in updated and "torch.frombuffer(bytearray(0)" not in original:
        raise TuneError(f"{name}: torch.frombuffer cannot read an empty placeholder. Supply the actual input.")
    if name == "engine/worker/batch/unit.py":
        payload = "packet.frombytes(assign.ids.data)"
        if (payload in original and payload not in updated and "torch.frombuffer(packet" in updated
                and "assign_pages(table, packed" in updated and "packet.extend(ids_mv" not in updated):
            raise TuneError("assign_pages reads page IDs after the row descriptors. Preserve the packet payload.")
    if name == "engine/layers/attn/paged.py":
        if (updated.count("self._stage.fill(size,") >= 2 and "self._slots[n]" in updated
                and "non_blocking=True" in updated and "self._stage.fill(size," not in original):
            raise TuneError("One pinned slot per size aliases row IDs and sequence lengths during async H2D. "
                            "Use separate buffers and ensure the copy completes before recycling.")
    if name == "engine/layers/activation/unit.py":
        for node in ast.walk(ast.parse(updated)):
            if (isinstance(node, ast.Call) and ast.unparse(node.func) == "self.catalog.call"
                    and node.args and (len(node.args) > 3 or any(k.arg == "out" for k in node.keywords))
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == "act.silu_and_mul@1" and ast.get_source_segment(updated, node) not in original):
                raise TuneError("act.silu_and_mul@1 dispatch takes shape and x only. Use an existing supported signature.")


def validate_python_edit(original, updated, name):
    try:
        compile(updated, name, "exec", dont_inherit=True)
        added_unresolved = unresolved_globals(updated, name) - unresolved_globals(original, name)
    except SyntaxError as exc:
        raise TuneError(f"{name}:{exc.lineno}: invalid Python source: {exc.msg}") from exc
    check_serving_patch(original, updated, name)
    if name in ("engine/models/qwen38/unit.py", "engine/layers/attn/paged.py"):
        errors = serving_contract_errors(updated, name) - serving_contract_errors(original, name)
        if errors:
            raise TuneError(f"{name}: " + " ".join(sorted(errors)))
    if name == "engine/kernels/reference/ops.py":
        errors = linear_contract_errors(updated) - linear_contract_errors(original)
        if errors:
            raise TuneError(f"{name}: " + " ".join(sorted(errors)))
    if added_unresolved:
        raise TuneError(f"{name}: undefined Python globals after applying all edits: "
                        + ", ".join(sorted(added_unresolved)))


class Sources:
    """Run-private Git object store/worktrees; never checks out or commits in the input repo."""

    def __init__(self, cfg, root, check=None):
        self.root = root
        self.repo = root / "repo"
        self.trees = root / "trees"
        self.check = check
        self.edit_scope = getattr(getattr(cfg, "llm", None), "edit_scope", "task")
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
    def _safe_path(rev, name):
        path = rev.path / relative(name)
        if path.resolve() != path or path.is_symlink():
            raise TuneError(f"symlink path is outside candidate edit contract: {name}")
        return path

    @staticmethod
    def _file(rev, name):
        path = Sources._safe_path(rev, name)
        if not path.is_file():
            raise TuneError(f"kernel path missing or has symlink components: {name}")
        mode = git(rev.path, "ls-tree", "HEAD", "--", name).split(maxsplit=1)[0:1]
        if mode not in (["100644"], ["100755"]):
            raise TuneError(f"kernel path is not a tracked regular file: {name}")
        return path

    def repository_files(self, rev):
        return git(rev.path, "ls-tree", "-r", "--name-only", "-z", "HEAD", check=self.check).split("\0")[:-1]

    def snippets(self, rev, task):
        return self.read_snippets(rev, task.files)

    def read_snippets(self, rev, files):
        result, remaining = {}, 52_000
        for name in files:
            try:
                source = self._file(rev, name).read_text(encoding="utf-8")
            except (OSError, UnicodeError) as error:
                raise TuneError(f"cannot read UTF-8 checkout source: {name}") from error
            limit = min(32_000, remaining)
            result[name] = {"source": source[:limit], "truncated": len(source) > limit}
            remaining -= len(result[name]["source"])
        return result

    def check_clean(self, rev):
        if (git(rev.path, "rev-parse", "HEAD").strip() != rev.commit
                or git(rev.path, "status", "--porcelain", "--untracked-files=no").strip()):
            raise TuneError(f"tracked SGLang state changed after pinning {rev.commit}")

    def edit_preview(self, parent, action, *, require_marker=True):
        originals, changed = {}, {}
        for edit in action["edits"]:
            name, old, new = edit["path"], edit["old"], edit["new"]
            path = self._safe_path(parent, name)
            if old is None:
                if path.exists() or path in changed:
                    raise TuneError(f"new file collides with a candidate path: {name}")
                originals[path], changed[path] = "", new
                continue
            if path not in changed:
                try:
                    originals[path] = changed[path] = self._file(parent, name).read_text(encoding="utf-8")
                except (OSError, UnicodeError) as error:
                    raise TuneError(f"cannot edit UTF-8 checkout source: {name}") from error
            text = changed[path]
            if text is None:
                raise TuneError(f"file was already deleted by this patch: {name}")
            if new is None:
                if text != old or not path.is_file():
                    raise TuneError(f"deletion must match the entire tracked file: {name}")
                changed[path] = None
                continue
            first = text.find(old)
            if first < 0 or text.find(old, first + 1) >= 0:
                raise TuneError(f"old source fragment is not an exact unique match: {name}")
            changed[path] = text[:first] + new + text[first + len(old):]
        marker = action["trace_marker"]
        if require_marker and (any(marker in text for text in originals.values()) or not any(
                marker in text for text in changed.values() if text is not None)):
            raise TuneError("trace marker must be introduced by the patch")
        for path, updated in changed.items():
            if path.suffix == ".py" and updated is not None:
                rel = str(path.relative_to(parent.path))
                if rel == "engine/layers/activation/unit.py":
                    providers = [value for other, value in changed.items() if value
                                 and str(other.relative_to(parent.path)).startswith("engine/kernels/")]
                    if not providers:
                        validate_python_edit(originals[path], updated, rel)
                        if ("act.silu_and_mul_inplace@1" in updated and "act.silu_and_mul_inplace@1" not in originals[path]
                                and not any("act.silu_and_mul_inplace@1" in unit.read_text()
                                            for unit in (parent.path / "engine/kernels").glob("*/unit.py"))):
                            raise TuneError("No registered act.silu_and_mul_inplace@1. Inspect the kernel catalog first.")
                        continue
                validate_python_edit(originals[path], updated, rel)
        return changed

    def apply(self, parent, name, raw, task):
        action = validate_action(raw, task, self.edit_scope)
        if action["kind"] == "stop":
            raise TuneError("stop is not an applicable patch")
        marker = action["trace_marker"]
        require_marker = self.edit_scope != "repository" or not crosses_task_scope(action, task) or getattr(task, "gpu_marker_required", False)
        preview = self.edit_preview(parent, action, require_marker=require_marker)
        rev = self.checkout(name, parent.commit)
        try:
            changed = {rev.path / path.relative_to(parent.path): text for path, text in preview.items()}
            for path, text in changed.items():
                if text is None:
                    path.unlink()
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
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
