"""Permanent, sortable IDs: a prefix, the creation time and randomness. Never reused."""
import os
import time

_ALPHABET = "0123456789abcdefghjkmnpqrstvwxyz"
PREFIXES = {"run", "stp", "img", "msg", "cnv", "rec", "epi", "les", "att", "ann", "mdl", "ref", "apv", "wfl", "trl"}


def new_id(prefix: str) -> str:
    if prefix not in PREFIXES:
        raise ValueError(f"unknown id prefix {prefix}")
    n = int(time.time() * 1000) << 40 | int.from_bytes(os.urandom(5), "big")
    out = ""
    while n:
        n, r = divmod(n, 32)
        out = _ALPHABET[r] + out
    return f"{prefix}_{out}"
