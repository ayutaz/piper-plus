#!/usr/bin/env python3
import argparse
import logging
from pathlib import Path

import torch

from .checkpoint_io import load_from_checkpoint_weights_only
from .export_onnx import apply_checkpoint_ema
from .vits.lightning import VitsModel


_LOGGER = logging.getLogger("piper_train.export_torchscript")


def main():
    """Main entry point"""
    torch.manual_seed(1234)

    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="Path to model checkpoint (.ckpt)")
    parser.add_argument("output", help="Path to output TorchScript model (.ts)")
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

    num_symbols = model_g.n_vocab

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

    model_g.forward = model_g.infer

    dummy_input_length = 50
    sequences = torch.randint(
        low=0, high=num_symbols, size=(1, dummy_input_length), dtype=torch.long
    )
    sequence_lengths = torch.LongTensor([sequences.size(1)])

    sid = torch.LongTensor([0])

    dummy_input = (
        sequences,
        sequence_lengths,
        sid,
        torch.FloatTensor([0.4]),
        torch.FloatTensor([1.0]),
        torch.FloatTensor([0.5]),
    )

    jitted_model = torch.jit.trace(model_g, dummy_input)
    torch.jit.save(jitted_model, str(args.output))

    _LOGGER.info("Saved TorchScript model to %s", args.output)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    main()
