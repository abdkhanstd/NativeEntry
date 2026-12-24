"""Average the out-of-fold targets of several fold splits (logits, hidden tokens and test probabilities).
python -m lat.average_teachers T0.pt T1.pt T2.pt --out AVG.pt"""
import argparse

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    T = [torch.load(f, weights_only=False) for f in a.files]
    assert all(t["names"] == T[0]["names"] for t in T)
    torch.save({"logit": sum(t["logit"] for t in T) / len(T),
                "hidden": (sum(t["hidden"].float() for t in T) / len(T)).half(),
                "folds": T[0]["folds"], "names": T[0]["names"], "test_p": sum(t["test_p"] for t in T) / len(T)}, a.out)


if __name__ == "__main__":
    main()
