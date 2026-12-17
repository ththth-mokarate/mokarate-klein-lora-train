#!/usr/bin/env python3
"""Render the ai-toolkit YAML for one baked dataset profile."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--learning-rate", default="1e-4")
    parser.add_argument("--save-every", type=int, default=250)
    args = parser.parse_args()

    if not args.dataset_dir.is_dir():
        raise SystemExit(f"dataset directory does not exist: {args.dataset_dir}")
    image_count = sum(
        1
        for path in args.dataset_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    if image_count < 15:
        raise SystemExit(f"dataset has only {image_count} images; at least 15 are required")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    prompts = manifest.get("sample_prompts") or []
    if not prompts:
        raise SystemExit(f"sample_prompts is empty in {args.manifest}")

    replacements = {
        "__RUN_NAME__": args.run_name,
        "__DATASET_DIR__": str(args.dataset_dir),
        "__TRIGGER_WORD__": manifest.get("trigger_word", "mkrte22"),
        "__RANK__": str(args.rank),
        "__ALPHA__": str(args.alpha),
        "__STEPS__": str(args.steps),
        "__SAVE_EVERY__": str(args.save_every),
        "__LEARNING_RATE__": str(args.learning_rate),
        "__SAMPLE_PROMPTS__": json.dumps(prompts, ensure_ascii=False),
    }
    rendered = args.template.read_text(encoding="utf-8")
    for placeholder, value in replacements.items():
        rendered = rendered.replace(placeholder, value)
    if "__" in rendered:
        raise SystemExit("unresolved placeholder remains in rendered config")

    try:
        import yaml  # type: ignore

        parsed = yaml.safe_load(rendered)
        process = parsed["config"]["process"][0]
        assert process["model"]["arch"] == "flux2_klein_4b"
        assert process["datasets"][0]["folder_path"] == str(args.dataset_dir)
    except ImportError:
        pass

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    print(f"rendered {args.output} for {image_count} images")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
