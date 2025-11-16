# utils/data_split.py
#
# Utility to split the full endoscopy CSV into train / eval / test splits.
# Stratified by exam_type_id to keep EGD / Colonoscopy balance.

import os
import argparse
import numpy as np
import pandas as pd


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_path", type=str, required=True,
                    help="Path to full dataset CSV (9450 rows).")
    ap.add_argument("--out_dir", type=str, default=None,
                    help="Where to write split CSVs. "
                         "Default: same directory as csv_path.")
    ap.add_argument("--train_ratio", type=float, default=0.8)
    ap.add_argument("--eval_ratio", type=float, default=0.1)
    ap.add_argument("--test_ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def stratified_split(df: pd.DataFrame,
                     label_col: str,
                     train_ratio: float,
                     eval_ratio: float,
                     test_ratio: float,
                     seed: int):
    """
    Stratified split by label_col.

    Returns: (df_train, df_eval, df_test)
    """
    rng = np.random.RandomState(seed)

    train_idx = []
    eval_idx = []
    test_idx = []

    for label, group in df.groupby(label_col):
        idx = group.index.to_numpy()
        perm = rng.permutation(idx)

        n = len(perm)
        # floor for train/eval, remainder to test
        n_train = int(np.floor(train_ratio * n))
        n_eval = int(np.floor(eval_ratio * n))
        # ensure we don't over-allocate
        if n_train + n_eval > n:
            n_eval = max(0, n - n_train)
        n_test = n - n_train - n_eval

        i_train = perm[:n_train]
        i_eval = perm[n_train:n_train + n_eval]
        i_test = perm[n_train + n_eval:]

        train_idx.append(i_train)
        eval_idx.append(i_eval)
        test_idx.append(i_test)

    train_idx = np.concatenate(train_idx) if train_idx else np.array([], dtype=int)
    eval_idx = np.concatenate(eval_idx) if eval_idx else np.array([], dtype=int)
    test_idx = np.concatenate(test_idx) if test_idx else np.array([], dtype=int)

    df_train = df.loc[train_idx].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df_eval = df.loc[eval_idx].sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)
    df_test = df.loc[test_idx].sample(frac=1.0, random_state=seed + 2).reset_index(drop=True)

    return df_train, df_eval, df_test


def main():
    args = parse_args()

    if args.out_dir is None:
        args.out_dir = os.path.dirname(os.path.abspath(args.csv_path)) or "."

    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.csv_path)
    print(f"[split] loaded {args.csv_path} with {len(df)} rows")

    if abs(args.train_ratio + args.eval_ratio + args.test_ratio - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got "
                         f"{args.train_ratio} + {args.eval_ratio} + {args.test_ratio}")

    if "exam_type_id" not in df.columns:
        raise ValueError("CSV must contain 'exam_type_id' for stratified split.")

    df_train, df_eval, df_test = stratified_split(
        df,
        label_col="exam_type_id",
        train_ratio=args.train_ratio,
        eval_ratio=args.eval_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    print(f"[split] train: {len(df_train)}  eval: {len(df_eval)}  test: {len(df_test)} "
          f"(total={len(df_train) + len(df_eval) + len(df_test)})")

    base = os.path.splitext(os.path.basename(args.csv_path))[0]
    train_path = os.path.join(args.out_dir, f"{base}.train.csv")
    eval_path = os.path.join(args.out_dir, f"{base}.eval.csv")
    test_path = os.path.join(args.out_dir, f"{base}.test.csv")

    df_train.to_csv(train_path, index=False)
    df_eval.to_csv(eval_path, index=False)
    df_test.to_csv(test_path, index=False)

    print(f"[split] wrote:\n  {train_path}\n  {eval_path}\n  {test_path}")


if __name__ == "__main__":
    main()
