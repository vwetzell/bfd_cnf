"""Several bias.py re-solves in ONE process (2026-11-08): the per-process cost (imports from $HOME, JAX init, the three
1M-target catalogs off Lustre) was ~90 s a solve on Perlmutter against seconds of actual solving, so full1m.sbatch's
18 re-solves took ~15 min a node even on selection-cache hits.  Each spec runs `bias.main()` with its own argv and
writes its own solve_<name>.log, byte-for-byte the format the analyses parse.  fitsio.read is memoised (returns
copies, so nothing a solve does in place leaks into the next); bias's module-level settings are reset before each
solve; a solve that raises writes its traceback into its own log and the rest go on.
Usage: python dev/multi_solve.py OUTDIR "name:seed:size_lo:size_hi:flux_lo:flux_hi[:--flag=value]" ... -- <bias.py args>
"""
import contextlib
import copy
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fitsio  # noqa: E402

_read, _memo = fitsio.read, {}


def _cached_read(filename, *args, **kw):
    try:
        key = (os.path.abspath(filename), args, tuple(sorted((k, v if not hasattr(v, "__len__") or isinstance(v, str)
                                                                else tuple(v)) for k, v in kw.items())))
        hash(key)
    except TypeError:                     # array-valued rows= etc.: not memoised
        return _read(filename, *args, **kw)
    if key not in _memo:
        _memo[key] = _read(filename, *args, **kw)
    return copy.deepcopy(_memo[key])


fitsio.read = _cached_read
import bias  # noqa: E402

STATE = {k: copy.deepcopy(v) for k, v in vars(bias).items() if k.isupper() and not callable(v)}


def run(outdir, specs, common):
    ok = 0
    for spec in specs:
        name, sd, a, b, c, d, *extra = spec.split(":")
        argv = ["bias.py", *common, "--seed", sd, "--window-size", a, b, "--window-flux", c, d, *extra]
        for k, v in STATE.items():
            setattr(bias, k, copy.deepcopy(v))
        with open(os.path.join(outdir, f"solve_{name}.log"), "w") as f, contextlib.redirect_stdout(f), \
                contextlib.redirect_stderr(f):
            sys.argv, good = argv, False
            try:
                bias.main()
                good = True
            except BaseException:          # SystemExit included: one bad solve must not take the rest down
                traceback.print_exc()
        ok += good
        print(f"multi_solve: {name} {'done' if good else 'FAILED'}", flush=True)
    print(f"MULTI_SOLVE DONE {ok}/{len(specs)}", flush=True)
    return ok == len(specs)


if __name__ == "__main__":
    i = sys.argv.index("--")
    sys.exit(0 if run(sys.argv[1], sys.argv[2:i], sys.argv[i + 1:]) else 1)
