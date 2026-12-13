"""Command-line entry point. Pure CPU commands do not import the CUDA extension."""

from argparse import ArgumentParser

from . import chisel, evaluate, folds, ply, prepare, reconstruct, render, train
from .phone import prepare as phone_prepare
from .phone import weights


def main():
    parser = ArgumentParser(prog="room-to-room")
    commands = parser.add_subparsers(required=True)
    reconstruct.add_parser(commands)
    prepare.add_parser(commands)
    folds.add_parser(commands)
    ply.add_parser(commands)
    render.add_parser(commands)
    phone_prepare.add_parser(commands)
    weights.add_parser(commands)
    train.add_parser(commands)
    chisel.add_parser(commands)
    evaluate.add_parser(commands)
    args = vars(parser.parse_args())
    args.pop("handler")(**args)


if __name__ == "__main__":
    main()
