#!/usr/bin/env python3
import argparse
import logging
from pathlib import Path

import torch

from .checkpoint_io import load_from_checkpoint_weights_only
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

    with torch.no_grad():
        model_g.dec.remove_weight_norm()

    # State dict and constructor arguments only, not the pickled module:
    # torch 2.6+ loads with weights_only=True and refuses a module (#1512).
    save_generator(model_g, synthesizer_kwargs(model.hparams), args.output)

    _LOGGER.info("Exported model to %s", args.output)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    main()
