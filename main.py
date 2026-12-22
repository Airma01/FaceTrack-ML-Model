"""
Main entry point
"""

from __future__ import annotations
import argparse
import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def cmd_prepare(args):
    from src.preprocessing.prepare_dataset import main as prepare_main
    prepare_main(subset=args.subset, dataset=args.dataset,
                 wider_train_subset=args.wider_train_subset,
                 full_wider=args.full_wider)


def cmd_test(args):
    import tensorflow as tf
    import config
    from src.models.face_detector import build_face_detector
    from src.losses.detection_loss import get_detection_loss

    print("\n===== Model construction =====")
    model = build_face_detector()
    model.summary()
    out = model(tf.zeros((2, config.INPUT_SIZE, config.INPUT_SIZE, 3)))
    print("Output shape:", out.shape)
    print("PASS\n")

    print("===== Loss test =====")
    loss_fn = get_detection_loss()
    y_true = tf.zeros((2, config.GRID_SIZE, config.GRID_SIZE, 5)).numpy()
    y_true[0, 3, 3, 0] = 1.0
    y_true[0, 3, 3, 1:] = [0.5, 0.5, -1.0, -1.0]
    val = loss_fn(tf.constant(y_true), tf.random.normal(y_true.shape))
    print("Loss:", float(val))
    print("PASS\n")

    print("===== Dataset loader =====")
    try:
        from src.data.dataset_loader import get_training_dataset
        ds = get_training_dataset(batch_size=2, subset_size=4)
        for images, targets in ds.take(1):
            print("images:", images.shape, "targets:", targets.shape)
            print("PASS")
    except FileNotFoundError as e:
        print("SKIPPED – run Stage 1 first")
        print(e)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    p = sub.add_parser("prepare")
    p.add_argument("--subset", type=int, default=None)
    p.add_argument("--dataset", choices=["wider", "aflw2000", "combined"], default="wider")
    p.add_argument("--wider-train-subset", type=int, default=None)
    p.add_argument("--full-wider", action="store_true")
    p.set_defaults(func=cmd_prepare)
    t = sub.add_parser("test")
    t.set_defaults(func=cmd_test)
    args = parser.parse_args()
    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()