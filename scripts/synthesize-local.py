"""Synthesize a local WAV through the plugin's configured rendering path."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import logging
import sys
import tempfile
import tomllib
from hashlib import sha256
from pathlib import Path
from types import ModuleType


def load_runtime(root: Path) -> tuple:
    """Load runtime modules without registering the MaiBot plugin entrypoint."""
    package = ModuleType("local_voice_runtime")
    package.__path__ = [str(root)]
    sys.modules[package.__name__] = package
    return tuple(
        importlib.import_module(f"{package.__name__}.{name}")
        for name in ("config_models", "voice_bundle", "voice_service")
    )


async def synthesize(args: argparse.Namespace, root: Path) -> None:
    """Use the same service, references, parameters and SoX path as online replies."""
    models, bundles, services = load_runtime(root)
    config = models.GPTSoVITSVoicePluginConfig.model_validate(
        tomllib.loads(args.config.read_text(encoding="utf-8-sig"))
    )
    if args.reuse_only:
        config.provider.manage_process = False
    if args.no_sox:
        config.postprocess.sox.enabled = False
    bundle = bundles.load_voice_bundle(config.bundle.resolve_manifest_path(), root)
    text = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8-sig")
    output = args.output.expanduser().resolve()
    receipt = output.with_suffix(".rendering.json")
    if output.suffix.lower() != ".wav" or output.exists() or receipt.exists():
        raise ValueError("output must be a new .wav path with no existing rendering receipt")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="local-voice-", dir=output.parent) as temporary:
        service = services.GPTSoVITSService(
            config.provider, bundle, config.inference, config.bundle.verify_hashes,
            Path(temporary), output.parent / "logs", logging.getLogger("local-voice"),
            postprocess=config.postprocess.sox,
        )
        try:
            audio = await service.synthesize(text, config.delivery.max_audio_bytes, args.profile, args.scene)
            audit = service.last_rendering_plan.audit()
            audit["audio_sha256"] = sha256(audio).hexdigest()
            audit["target_text"] = text
            with output.open("xb") as stream:
                stream.write(audio)
            with receipt.open("x", encoding="utf-8") as stream:
                json.dump(audit, stream, ensure_ascii=False, indent=2)
        finally:
            await service.close()
    print(json.dumps({"wav": str(output), "receipt": str(receipt)}, ensure_ascii=False))


def main() -> None:
    """Parse a local synthesis request; no audio is sent to a chat platform."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "config.toml")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--text-file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", default="neutral")
    parser.add_argument("--scene", choices=("speech", "audiobook", "asmr", "stage", "singing"), default="speech")
    parser.add_argument("--reuse-only", action="store_true", help="Require the configured API to be running")
    parser.add_argument("--no-sox", action="store_true", help="Save the unmastered TTS output")
    logging.basicConfig(level=logging.INFO)
    asyncio.run(synthesize(parser.parse_args(), root))


if __name__ == "__main__":
    main()
