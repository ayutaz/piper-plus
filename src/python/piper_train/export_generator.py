#!/usr/bin/env python3
import argparse
import logging
from pathlib import Path

import torch

from .checkpoint_io import load_from_checkpoint_weights_only
from .export_onnx import apply_checkpoint_ema
from .generator_file import save_generator
from .vits.lightning import VitsModel, synthesizer_kwargs


_LOGGER = logging.getLogger("piper_train.export_generator")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        prog="piper_train.export_generator",
        description=(
            "Save the generator of a checkpoint for piper_train.infer_generator: "
            "its state_dict and the arguments that rebuild it, tensors and basic "
            "types only (read with torch.load(weights_only=True))."
        ),
    )
    parser.add_argument("checkpoint", help="Path to model checkpoint (.ckpt)")
    parser.add_argument("output", help="Path to output generator file (.pt)")
    parser.add_argument(
        "--no-ema",
        action="store_true",
        help="Keep the checkpoint's raw generator weights. By default the "
        "checkpoint's EMA weights (decoder and spk_proj) are applied when it "
        "has them, as piper_train.export_onnx does.",
    )

    parser.add_argument(
        "--debug", action="store_true", help="Print DEBUG messages to the console"
    )
    args = parser.parse_args()

    if args.debug:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)

    _LOGGER.debug(args)

    # -------------------------------------------------------------------------

    args.checkpoint = Path(args.checkpoint)
    args.output = Path(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # On the CPU, where the inputs below are built, also for a GPU-saved
    # checkpoint on a machine that sees a GPU (#987).
    model = load_from_checkpoint_weights_only(
        VitsModel, args.checkpoint, dataset=None, map_location="cpu"
    )
    model_g = model.model_g

    # Inference only
    model_g.eval()

    # The checkpoint's EMA weights, as export_onnx applies them. Before
    # remove_weight_norm(): the shadow params use weight_g / weight_v keys.
    if args.no_ema:
        _LOGGER.info("--no-ema: keeping the checkpoint's raw generator weights")
    else:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        apply_checkpoint_ema(model_g, ckpt)
        del ckpt

    with torch.no_grad():
        model_g.dec.remove_weight_norm()

    # State dict and constructor arguments only, not the pickled module:
    # torch 2.6+ loads with weights_only=True and refuses a module (#1512).
    # The sample rate goes with them for infer_generator's WAV files.
    save_generator(
        model_g,
        synthesizer_kwargs(model.hparams),
        args.output,
        sample_rate=int(model.hparams.sample_rate),
    )

    _LOGGER.info("Exported model to %s", args.output)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    main()
