import numpy as np

class ElementData(dict):
    def __init__(self, data=None, n: int | None = None):
        self.n = n
        if data is not None:
            for k, v in data.items():
                self[k] = v

    def __setitem__(self, k, v):
        self.n = len(v) if self.n is None else self.n
        assert (
            len(v) == self.n
        ), f"Invalid size of data (expected {self.n} got {len(v)})"
        super().__setitem__(k, np.asarray(v))

    def __str__(self):
        if len(self) > 0:
            size = min(max(len(k) for k in self) + 4, 20)
            return "\n".join(
                f"\033[1m{k:{size}s}\033[0m {v.dtype} {v.shape}"
                for k, v in self.items()
            )
        else:
            return "(empty)"

    def __repr__(self):
        if len(self) > 0:
            size = min(max(len(k) for k in self) + 4, 20)
            return "\n".join(
                f"\033[1m{k:{size}s}\033[0m {v.dtype} {v.shape}"
                for k, v in self.items()
            )
        else:
            return "(empty)"

    def full(self, k, v):
        assert self.n is not None, "Size of ElementData is unknown"
        self.__setitem__(k, np.full(self.n, v))

    def new_from_subset(self, indices):
        return ElementData({k: v[indices] for k, v in self.items()}, len(indices))
