"""Train one matched-budget model on segmented beats or on held-out records."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from data import augment, dl_input, load

MODELS = ("HiMTAN", "TCN", "ResNet1D", "CNN1D", "BiLSTM", "CNN_BiLSTM", "Transformer1D")
COUNTS = {"sag_uniform": 843925, "fusion_add": 820440, "fusion_concat": 853720,
          "sag_concat": 856469, "no_deriv": 852376, "no_se": 849096,
          "tcn_only": 555480, "tr_only": 323800, "full": 853336}


def oversample(x, y, mode, seed):
    rng = np.random.default_rng(seed)
    additions = []
    for label in np.unique(y):
        indices = np.flatnonzero(y == label)
        if len(indices) < 10000:
            additions.extend(rng.choice(indices, 10000 - len(indices), replace=True))
    extra = x[np.asarray(additions, dtype=int)]
    if mode == "augmented":
        extra = augment(extra, rng)
    return np.concatenate([x, extra]), np.concatenate([y, y[np.asarray(additions, dtype=int)]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=("beat", "records"))
    parser.add_argument("--data", type=Path, required=True, help="CSV directory or ds_data.npz")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--model", choices=MODELS, default="HiMTAN")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss", choices=("focal", "weighted_ce"), default="focal")
    parser.add_argument("--variant", choices=COUNTS, default="full")
    parser.add_argument("--sampling", choices=("original", "oversampled", "augmented"), default="original")
    args = parser.parse_args()
    if args.variant != "full" and (args.model != "HiMTAN" or args.protocol != "beat"):
        parser.error("The reported substitutions use HiMTAN on the official beat split.")
    if args.sampling != "original" and (args.model != "TCN" or args.protocol != "beat" or args.loss != "focal"):
        parser.error("The two sampling experiments use the beat-level TCN and plain cross-entropy. Omit --loss.")
    import tensorflow as tf
    from models import ABL, BUILD, build_himtan_v
    from training import run_job
    tf.keras.utils.set_random_seed(args.seed)
    tf.keras.mixed_precision.set_global_policy("mixed_float16")
    if args.protocol == "beat":
        x, y = load(args.data / "mitbih_train.csv")
        xt, yt = load(args.data / "mitbih_test.csv")
        xf, xv, yf, yv = train_test_split(x, y, test_size=.15, random_state=42, stratify=y)
        classes = 5
    else:
        with np.load(args.data) as records:
            val = np.isin(records["r1"], records["val_records"])
            xf, yf = records["X1"][~val], records["y1"][~val]
            xv, yv = records["X1"][val], records["y1"][val]
            xt, yt = records["X2"], records["y2"]
        classes = 4
    loss = args.loss
    if args.sampling != "original":
        xf, yf = oversample(xf, yf, args.sampling, args.seed)
        loss = "ce"
    xf, xv, xt = map(dl_input, (xf, xv, xt))
    if args.variant == "no_deriv":
        xf, xv, xt = (dataset[..., :1] for dataset in (xf, xv, xt))
    shape = xf.shape[1:]
    if args.variant == "full":
        model = BUILD[args.model](shape, classes)
    else:
        spec = ABL[args.variant].copy()
        spec.pop("deriv", None)
        model = build_himtan_v(shape, classes, **spec)
    if args.model == "HiMTAN":
        expected = COUNTS[args.variant] - (5 - classes) * 129
        if model.count_params() != expected:
            raise ValueError(f"{args.variant}: expected {expected} parameters, found {model.count_params()}")
    names = [args.protocol, args.model, loss]
    if args.variant != "full":
        names.append(args.variant)
    if args.sampling != "original":
        names.append(args.sampling)
    tag = "_".join(names + [f"s{args.seed}"])
    dest = args.output / tag
    dest.mkdir(parents=True, exist_ok=False)
    np.save(dest / "labels.npy", yt)
    run_job(tag, model, xf, yf, xv, yv, xt, yt, classes, loss, args.seed, dest,
            dict(Model=args.model, Loss=loss, Seed=args.seed, Variant=args.variant))


if __name__ == "__main__":
    main()
