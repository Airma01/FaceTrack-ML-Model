"""Verification benchmark evaluator compatibility entry point."""

from src.recognition.evaluate import evaluate_all, evaluate_bin, main, read_verification_bin

__all__ = ["main", "read_verification_bin", "evaluate_all", "evaluate_bin"]

if __name__ == "__main__":
    main()
