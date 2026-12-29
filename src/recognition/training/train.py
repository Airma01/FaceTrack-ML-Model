"""CLI entry point for the established recognition training implementation."""

from src.recognition.train import build_parser, main, train

__all__ = ["build_parser", "main", "train"]

if __name__ == "__main__":
    main()
