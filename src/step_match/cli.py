from __future__ import annotations

from typing import Sequence

from step_match.cli_parts.parser import build_parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
