"""One module per experiment; each exposes run(ctx)."""
from . import baseline, e1a, e1b, e2, e3, e4, e5, e6, e7, e8, e9

MODULES = {"baseline": baseline, "e1a": e1a, "e1b": e1b, "e2": e2, "e3": e3, "e4": e4, "e5": e5, "e6": e6,
           "e7": e7, "e8": e8, "e9": e9}
