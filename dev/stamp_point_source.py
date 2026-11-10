"""Stamp the point-source chart constants (PSRC, PSRC_MC) into catalogs written before imsims recorded them (2026-11-06).
The value belongs to the weight the catalog was MEASURED with.  Three windows were used:
  OLD    10-20 window (until bfd's 2026-10-20 16:00 edit)   3.692575 / 6.662089
  NEW    current window                                      3.901137 / 7.100407
  HARRIS BFD_WEIGHT=harris (DES grid-sim tests)              3.976158 / 7.291729
Decided EMPIRICALLY where possible: in every bulgedisc catalog the 99.9th percentile of Mr/Mf over bright rows
(Mf > 20000, >= 1000 of them) sits at 0.953 +/- 0.003 of the ceiling (old 3.51-3.55, new 3.70-3.73, Harris 3.79), so
q999 < 3.62 -> OLD, 3.66-3.76 -> NEW, > 3.76 -> HARRIS.  Otherwise (other populations, few bright rows) by render time
= file mtime (rsync -a keeps it): before the edit OLD, after NEW.  Disagreements are printed; the empirical class wins.
Writes the PRIMARY header in place (no data moves; shear.catalog_point_source reads it there) and restores the mtime.
Files that already carry PSRC are left alone.  Dry run unless --write.
Usage: python dev/stamp_point_source.py [--write] FILE.fits [...]"""
import datetime
import os
import sys

import fitsio
import numpy as np

EDIT = 1792526439.0   # 2026-10-20 20:00:39 UTC (16:00:39 EDT), ../bfd weightfunction.py mtime; absolute, so Perlmutter (Pacific) agrees
CLS = {"OLD": (3.692575, 6.662089), "NEW": (3.901137, 7.100407), "HARRIS": (3.976158, 7.291729)}


def empirical(f):
    ext = "GALAXIES" if "GALAXIES" in f else 1
    if not str(f[ext if ext == 1 else "COPIES"].read_header().get("POPKIND", "")).startswith("bulgedisc") \
            or "moments" not in f[ext].get_colnames():
        return None, np.nan
    m = f[ext].read(columns=["moments"])["moments"].astype(np.float64)
    r = m[m[:, 0] > 20000, 1] / m[m[:, 0] > 20000, 0]
    if len(r) < 1000:
        return None, np.nan
    q = np.quantile(r, 0.999)
    return ("OLD" if q < 3.62 else "NEW" if 3.66 < q < 3.76 else "HARRIS" if q > 3.76 else None), q


write = "--write" in sys.argv
for p in (x for x in sys.argv[1:] if x != "--write"):
    with fitsio.FITS(p) as f:
        have = next((f[e].read_header() for e in range(len(f)) if "PSRC" in f[e].read_header()), None)
        if have is None:
            emp, q = empirical(f)
    if have is not None:
        print(f"keep   {have['PSRC']:.6f} / {have['PSRC_MC']:.6f}  {p}")
        continue
    mt = os.path.getmtime(p)
    rule = "NEW" if mt > EDIT else "OLD"
    cls = emp or rule
    note = "" if emp in (None, rule) else f"  (mtime says {rule}; empirical wins)"
    v = CLS[cls]
    print(f"{'STAMP ' if write else 'would '} {cls:6s} {v[0]:.6f} / {v[1]:.6f}  q999 {q:6.4f}  "
          f"{datetime.datetime.fromtimestamp(mt):%Y-%m-%d %H:%M}  {p}{note}")
    if write:
        with fitsio.FITS(p, "rw") as f:
            f[0].write_keys([{"name": "PSRC", "value": v[0], "comment": "point-source Mr/Mf ceiling of the weight"},
                             {"name": "PSRC_MC", "value": v[1], "comment": "point-source Mc/Mr ceiling of the weight"}])
        os.utime(p, (mt, mt))
