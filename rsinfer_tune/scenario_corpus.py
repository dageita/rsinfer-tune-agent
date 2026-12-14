"""Offline ShareGPT corpus preparation in the serving Python environment."""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

from .common import TuneError, strict_json, write_json
from .runner import digest


def sharegpt_prompts(raw):
    if not isinstance(raw, list):
        raise TuneError("ShareGPT must be a JSON array")
    seen = set()
    prompts = []
    for row in raw:
        if not isinstance(row, dict):
            continue
        turns = row.get("conversations", row.get("conversation"))
        if not isinstance(turns, list) or len(turns) < 2 or not isinstance(turns[0], dict):
            continue
        first = turns[0]
        if first.get("from", first.get("role", "human")) not in ("human", "user"):
            continue
        text = first.get("value", first.get("content"))
        if not isinstance(text, str):
            continue
        text = text.strip()
        if text and text not in seen:
            seen.add(text)
            prompts.append(text)
    return prompts


def sized_prompt(codec, raw, target, special):
    # Match the serving fast tokenizer's add_special_tokens=True encode. The
    # HTTP endpoint takes text, not token IDs; decode can merge token boundaries.
    ids = codec.encode(raw, add_special_tokens=False).ids
    ids = [token for token in ids if token not in special]
    if not ids:
        return None
    if len(ids) < target + 16:
        # Tiling token IDs directly lets BPE merge the old terminal and initial
        # tokens on every repetition. For 4096-token inputs this can overshoot
        # by hundreds of tokens. Build a real text stream and tokenize it first.
        clean = codec.decode(ids, skip_special_tokens=False)
        copies = math.ceil((target + 16) / len(ids)) + 1
        for _ in range(3):
            tiled = codec.encode("\n".join([clean] * copies), add_special_tokens=False).ids
            if len(tiled) >= target + 4:
                break
            copies *= 2
        else:
            return None
    else:
        tiled = ids
    n, checked = target, set()
    for _ in range(12):
        if n < 1 or n > len(tiled) or n in checked:
            return None
        checked.add(n)
        prompt = codec.decode(tiled[:n], skip_special_tokens=False)
        if not prompt.strip():
            return None
        length = len(codec.encode(prompt, add_special_tokens=True).ids)
        if length == target:
            return prompt
        n += target - length
    return None


def build_corpora(raw, corpora, codec, special, folder):
    inputs = sharegpt_prompts(raw)
    random.Random(909132).shuffle(inputs)
    # Keep confirmation source rows independent of the search prompts.
    need = {phase: max(spec["count"] for spec in corpora.values() if spec["phase"] == phase)
            for phase in ("search", "double_check")}
    split = len(inputs) * need["search"] // sum(need.values())
    partitions = {"search": inputs[:split], "double_check": inputs[split:]}
    seen_by_length = {}
    descriptors = {}
    for name, spec in sorted(corpora.items(), key=lambda x: (x[1]["phase"] != "search", x[1]["input_len"])):
        target, want, phase = (spec[k] for k in ("input_len", "count", "phase"))
        prompts = []
        if len(partitions[phase]) < want:
            raise TuneError(f"{phase} ShareGPT split has fewer than {want} usable distinct source prompts")
        rendered = seen_by_length.setdefault(target, set())
        for raw_prompt in partitions[phase]:
            prompt = sized_prompt(codec, raw_prompt, target, special)
            if prompt is not None and prompt not in rendered:
                rendered.add(prompt)
                prompts.append(prompt)
                if len(prompts) == want:
                    break
        if len(prompts) != want:
            raise TuneError(f"{phase}/ISL={target} yielded {len(prompts)}/{want} exact, distinct prompts")
        path = folder / name
        # Keep user conversations on the benchmark worker, not in repository logs.
        write_json(path, prompts)
        descriptors[name] = {**spec, "sha256": digest(path)}
    return descriptors


def main():
    from importlib.metadata import version
    from transformers import AutoTokenizer

    source, tokenizer, folder = map(Path, sys.argv[1:])
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True, use_fast=True, trust_remote_code=False)
    if not tok.is_fast:
        raise TuneError("scenario preparation requires a local fast tokenizer")
    path = folder / "scenario_manifest.json"
    manifest = strict_json(path.read_bytes())
    manifest["corpora"] = build_corpora(strict_json(source.read_bytes()), manifest["corpora"], tok.backend_tokenizer,
                                       set(tok.all_special_ids), folder)
    manifest["tokenizer_versions"] = {name: version(name) for name in ("transformers", "tokenizers")}
    write_json(path, manifest)


if __name__ == "__main__":
    main()
