"""Keep a set of GPUs warm by running a trivial dense workload."""

from __future__ import annotations

import sys

try:
    import torch as lib
except ImportError:  # pragma: no cover
    import paddle as lib  # type: ignore


def act(x):
    return 1 / (1 + lib.exp(-x))


def main() -> None:
    gpu_list = [int(g) for g in sys.argv[1].split(",")]
    print(gpu_list)
    features_list = [lib.randn((8000, 8000)).cuda(g) for g in gpu_list]
    weights_list = [lib.randn((8000, 8000)).cuda(g) for g in gpu_list]
    while True:
        for idx in range(len(gpu_list)):
            act(lib.sum(features_list[idx] * weights_list[idx]))


if __name__ == "__main__":
    main()
