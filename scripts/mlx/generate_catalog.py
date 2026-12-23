#!/usr/bin/env python3
"""Regenerate src-tauri/src/mlx/catalog.json.

The MLX catalog lists the Whisper models Handy can run through mlx-whisper's
Python engine, with every quantization it publishes on the Hub. MLX quants are
separate Hugging Face repos (each repo *is* one quantization), so a quant is
pinned by its repo revision and the files that make up its snapshot.

Run with any Python that can reach the Hub:

    python3 scripts/mlx/generate_catalog.py
"""

import json
import pathlib
import urllib.request

# (family id, name, description, parameters, recommended, [(quant, repo), ...])
MODELS = [
    (
        "whisper-large-v3-turbo",
        "Whisper Large v3 Turbo",
        "Whisper large on Apple's MLX runtime. Fast and accurate on Apple Silicon",
        "809M",
        True,
        [
            ("FP16", "mlx-community/whisper-large-v3-turbo"),
            ("4-bit", "mlx-community/whisper-large-v3-turbo-q4"),
        ],
    ),
    (
        "whisper-large-v3",
        "Whisper Large v3",
        "The most accurate Whisper, on Apple's MLX runtime",
        "1.55B",
        False,
        [
            ("FP16", "mlx-community/whisper-large-v3-mlx"),
            ("4-bit", "mlx-community/whisper-large-v3-mlx-4bit"),
        ],
    ),
    (
        "whisper-medium",
        "Whisper Medium",
        "Whisper medium on Apple's MLX runtime",
        "769M",
        False,
        [
            ("FP16", "mlx-community/whisper-medium-mlx"),
            ("4-bit", "mlx-community/whisper-medium-mlx-q4"),
        ],
    ),
    (
        "whisper-small",
        "Whisper Small",
        "Whisper small on Apple's MLX runtime. Light on memory",
        "244M",
        False,
        [
            ("FP16", "mlx-community/whisper-small-mlx"),
            ("4-bit", "mlx-community/whisper-small-mlx-q4"),
        ],
    ),
    (
        "whisper-base",
        "Whisper Base",
        "Whisper base on Apple's MLX runtime. Very small",
        "74M",
        False,
        [
            ("FP16", "mlx-community/whisper-base-mlx"),
            ("4-bit", "mlx-community/whisper-base-mlx-q4"),
        ],
    ),
    (
        "whisper-tiny",
        "Whisper Tiny",
        "Whisper tiny on Apple's MLX runtime. The smallest model",
        "39M",
        False,
        [
            ("FP16", "mlx-community/whisper-tiny-mlx"),
            ("4-bit", "mlx-community/whisper-tiny-mlx-q4"),
        ],
    ),
]

# Files mlx-whisper never reads. Skipping them keeps a download to what the
# engine actually loads.
SKIP_FILES = {".gitattributes", "README.md"}
# Some repos ship the weights twice; mlx-whisper loads weights.safetensors first
# and falls back to weights.npz, so a bare model.safetensors next to them is dead
# weight.
WEIGHT_FILES = {"weights.safetensors", "weights.npz", "model.safetensors"}


def repo_files(repo: str) -> tuple[str, list[dict], int]:
    url = f"https://huggingface.co/api/models/{repo}?blobs=true"
    with urllib.request.urlopen(url, timeout=60) as r:
        info = json.loads(r.read())

    siblings = info.get("siblings", [])
    names = {s["rfilename"] for s in siblings}
    has_preferred_weights = "weights.safetensors" in names or "weights.npz" in names

    files = []
    for s in siblings:
        name = s["rfilename"]
        if name in SKIP_FILES:
            continue
        if name in WEIGHT_FILES and name != "weights.safetensors" and name != "weights.npz":
            # model.safetensors: only keep it when it is the only weight file.
            if has_preferred_weights or not name.endswith("safetensors"):
                continue
        files.append({"path": name, "size": int(s.get("size") or 0)})
    files.sort(key=lambda f: f["path"])
    return info["sha"], files, sum(f["size"] for f in files)


def main() -> None:
    root = pathlib.Path(__file__).resolve().parents[2]
    out_path = root / "src-tauri" / "src" / "mlx" / "catalog.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # mlx-whisper's own language table is the source of truth for what Whisper
    # can hear; it is baked here so the app knows before its Python engine runs.
    import mlx_whisper.tokenizer  # type: ignore

    languages = list(mlx_whisper.tokenizer.LANGUAGES.keys())

    models = []
    for family, name, description, parameters, recommended, quants in MODELS:
        entries = []
        for quant, repo in quants:
            revision, files, size = repo_files(repo)
            entries.append(
                {
                    "quant": quant,
                    "repository": repo,
                    "revision": revision,
                    "sizeBytes": size,
                    "files": files,
                }
            )
            print(f"{repo} @ {revision[:10]} — {size / 1e6:.1f} MB, {len(files)} file(s)")
        models.append(
            {
                "id": family,
                "name": name,
                "description": description,
                "parameters": parameters,
                "recommended": recommended,
                "languages": languages,
                "quants": entries,
            }
        )

    catalog = {"schema": 1, "models": models}
    out_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
