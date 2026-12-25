"""CLI: python scripts/train_detector.py --data data --epochs 10"""

import argparse

from hwsd.detector.train import TrainConfig, train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--out", default="checkpoints/detector.pt")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--metrics-out", default="outputs/m4/metrics.json")
    p.add_argument("--photo-grey-aug", type=float, default=0.0, help="prob. of simulated print+photo, kept grey, both classes")
    p.add_argument("--photo-aug", type=float, default=0.0, help="prob. of simulated print+photo+binarise, both classes")
    p.add_argument("--res-aug", type=float, default=0.0, help="prob. of random resolution loss, both classes")
    p.add_argument("--init", default="", help="start from these weights instead of ImageNet's")
    p.add_argument("--ema", type=float, default=0.0, help="running average of the weights, e.g. 0.999 (0 = off)")
    a = p.parse_args()
    metrics = train(TrainConfig(data=a.data, epochs=a.epochs, batch_size=a.batch_size,
                                lr=a.lr, out=a.out, num_workers=a.num_workers,
                                metrics_out=a.metrics_out, res_aug=a.res_aug, photo_aug=a.photo_aug, photo_grey_aug=a.photo_grey_aug, init=a.init, ema=a.ema))
    print("final:", metrics)


if __name__ == "__main__":
    main()
