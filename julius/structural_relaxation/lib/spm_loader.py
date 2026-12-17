"""Loader for GXSM NetCDF (.nc) scans from the 2026 SPM hackathon dataset.

Each scan is saved by GXSM as up to three files sharing a common prefix:

    <prefix>-M-Xp-Topo.nc            tip height Z [Å]  (constant-height scans -> ~flat)
    <prefix>-Xp-McBSP-Freq.nc        qPlus frequency shift Δf [Hz]  (the AFM image)
    <prefix>-Xp-MixmIn-0mITunnel.nc  tunneling current I [pA]

e.g. prefix = "Meteorite-02b/Cu111-Ar5x-676".

Usage
-----
    from spm_loader import load_scan, find_scans

    scan = load_scan("path/to/Cu111-Ar5x-676-Xp-McBSP-Freq.nc")   # any channel file or the prefix
    scan.df        # 2D float array, Hz
    scan.current   # 2D float array, pA (as stored; see note below)
    scan.extent    # (0, width_Å, height_Å, 0) for plt.imshow(..., extent=scan.extent)
    scan.meta      # bias, z setpoint, scan size, pixel size, date, oscillator params, ...

    scans = find_scans("2026-SPM-Hackaton/2026-SPM-Hackaton/HRAFM-exp-images/Meteorite-02b")

Command line:
    python spm_loader.py <file|prefix|folder> [--plot out.png]

Scaling notes (checked against the dataset, Dec 2026)
-----------------------------------------------------
* GXSM stores raw values in ``FloatField``. For Topo and Freq the physical value
  is ``FloatField * dz``; for Δf this reproduces the logged
  ``JSON_RedPACPALL_DFREQ_MONITOR`` value across all samples.
* For the Tunnel channel ``FloatField * dz`` gives femtoamps, which is
  implausible, while the raw values are in the tens-to-hundreds of pA range.
  By default the raw value is returned (``current_scale="raw"``). Its absolute
  offset/sign has not been verified, so treat it as relative contrast. Pass
  ``current_scale="dz"`` to apply the GXSM factor instead.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

# channel key -> filename suffix (after the scan prefix)
CHANNEL_SUFFIXES = {
    "topo": "-M-Xp-Topo.nc",
    "df": "-Xp-McBSP-Freq.nc",
    "current": "-Xp-MixmIn-0mITunnel.nc",
}
_SUFFIX_RE = re.compile(r"-(?:M-Xp-Topo|Xp-McBSP-Freq|Xp-MixmIn-0mITunnel)\.nc$")

# scalar metadata copied into Channel.meta: our name -> GXSM variable name
_SCALAR_META = {
    "range_x": "rangex",              # Å
    "range_y": "rangey",              # Å
    "dx": "dx",                       # Å / px
    "dy": "dy",                       # Å / px
    "dz": "dz",                       # raw -> physical factor
    "offset_x": "offsetx",            # Å, scan-frame position
    "offset_y": "offsety",            # Å
    "alpha": "alpha",                 # deg, scan rotation
    "t_start": "t_start",             # unix time
    "t_end": "t_end",
    "bias": "sranger_mk2_hwi_bias",                       # V
    "z_setpoint": "sranger_mk2_hwi_z_setpoint",           # Å
    "current_setpoint": "sranger_mk2_hwi_mix0_set_point",  # nA (approach setpoint)
    "f0": "JSON_RedPACPALL_FREQUENCY_CENTER",             # Hz, qPlus resonance
    "amplitude_setpoint": "JSON_RedPACPALL_AMPLITUDE_FB_SETPOINT",  # oscillation amplitude setpoint
    "df_monitor": "JSON_RedPACPALL_DFREQ_MONITOR",        # Hz, Δf at time of save
}
_STRING_META = {
    "date": "dateofscan",
    "scan_direction": "spm_scancontrol",
}


def _to_str(value) -> str:
    if isinstance(value, bytes):
        return value.decode("latin-1", errors="replace")
    arr = np.asarray(value)
    if arr.dtype.kind in "SU":
        return b"".join(arr.ravel().astype("S1")).decode("latin-1", errors="replace")
    return str(value)


@dataclass
class Channel:
    """A single GXSM image channel in physical units."""

    path: Path
    kind: str           # "topo" | "df" | "current"
    data: np.ndarray    # 2D (ny, nx), float64, physical units
    unit: str
    meta: dict = field(default_factory=dict)

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """(left, right, bottom, top) in Å for imshow with origin='upper'."""
        return (0.0, self.meta["range_x"], self.meta["range_y"], 0.0)


def read_channel(path: str | Path, current_scale: str = "raw") -> Channel:
    """Read one GXSM .nc file and return it calibrated to physical units."""
    path = Path(path)
    kind = next((k for k, s in CHANNEL_SUFFIXES.items() if path.name.endswith(s)), "unknown")

    with netcdf_file(path, "r", mmap=False) as ds:
        v = ds.variables
        ff = v["FloatField"]
        raw = np.asarray(ff.data, dtype=np.float64)
        if raw.ndim == 4:
            if raw.shape[0] != 1 or raw.shape[1] != 1:
                raise ValueError(f"{path.name}: multi-layer FloatField {raw.shape} not supported")
            raw = raw[0, 0]

        meta: dict = {}
        for name, var in _SCALAR_META.items():
            if var in v:
                meta[name] = float(np.asarray(v[var].data).ravel()[0])
        for name, var in _STRING_META.items():
            if var in v:
                meta[name] = _to_str(v[var].data).strip("\x00 ").strip()
        meta["shape"] = raw.shape
        unit = _to_str(getattr(ff, "unit", b"")).strip("\x00 ")

    dz = meta.get("dz", 1.0)
    if kind == "current" and current_scale == "raw":
        data = raw
    else:
        data = raw * dz
    if kind == "topo":
        unit = "Å"  # GXSM stores this as a non-UTF8 'Å' byte

    return Channel(path=path, kind=kind, data=data, unit=unit, meta=meta)


@dataclass
class Scan:
    """All available channels of one GXSM scan (shared prefix)."""

    prefix: Path
    channels: dict[str, Channel]

    @property
    def name(self) -> str:
        return f"{self.prefix.parent.name}/{self.prefix.name}"

    @property
    def df(self) -> np.ndarray | None:
        return self.channels["df"].data if "df" in self.channels else None

    @property
    def current(self) -> np.ndarray | None:
        return self.channels["current"].data if "current" in self.channels else None

    @property
    def topo(self) -> np.ndarray | None:
        return self.channels["topo"].data if "topo" in self.channels else None

    @property
    def meta(self) -> dict:
        # prefer the Δf channel's metadata (identical across channels of a scan)
        for k in ("df", "current", "topo"):
            if k in self.channels:
                return self.channels[k].meta
        return {}

    @property
    def extent(self) -> tuple[float, float, float, float]:
        m = self.meta
        return (0.0, m["range_x"], m["range_y"], 0.0)

    def summary(self) -> str:
        m = self.meta
        lines = [
            f"{self.name}  [{', '.join(self.channels)}]",
            f"  size {m.get('range_x', np.nan):.1f} x {m.get('range_y', np.nan):.1f} Å, "
            f"{m['shape'][1]} x {m['shape'][0]} px, {m.get('dx', np.nan):.3f} Å/px, "
            f"rot {m.get('alpha', 0):.1f}°",
            f"  bias {m.get('bias', np.nan) * 1e3:.0f} mV, z {m.get('z_setpoint', np.nan):.2f} Å, "
            f"f0 {m.get('f0', np.nan):.0f} Hz, {m.get('date', '')}",
        ]
        for k, ch in self.channels.items():
            p = np.percentile(ch.data, [1, 50, 99])
            lines.append(f"  {k:8s} p1/p50/p99 = {p[0]:9.3f} {p[1]:9.3f} {p[2]:9.3f} {ch.unit}")
        return "\n".join(lines)


def scan_prefix(path: str | Path) -> Path:
    """Strip the channel suffix from a GXSM filename (no-op if already a prefix)."""
    path = Path(path)
    return path.with_name(_SUFFIX_RE.sub("", path.name))


def load_scan(path: str | Path, current_scale: str = "raw") -> Scan:
    """Load all channels of a scan given any of its .nc files or its prefix."""
    prefix = scan_prefix(path)
    channels = {}
    for kind, suffix in CHANNEL_SUFFIXES.items():
        f = prefix.with_name(prefix.name + suffix)
        if f.exists():
            channels[kind] = read_channel(f, current_scale=current_scale)
    if not channels:
        raise FileNotFoundError(f"no GXSM channel files found for prefix {prefix}")
    return Scan(prefix=prefix, channels=channels)


def find_scans(root: str | Path, require: tuple[str, ...] = ("df",)) -> list[Path]:
    """Return sorted scan prefixes under ``root`` (recursive) that have all ``require`` channels."""
    root = Path(root)
    prefixes = {scan_prefix(f) for f in root.rglob("*.nc") if _SUFFIX_RE.search(f.name)}
    out = []
    for p in prefixes:
        if all(p.with_name(p.name + CHANNEL_SUFFIXES[k]).exists() for k in require):
            out.append(p)
    return sorted(out)


def plot_scan(scan: Scan, out: str | Path | None = None):
    """Side-by-side Δf and current images (1-99 percentile contrast)."""
    import matplotlib.pyplot as plt

    kinds = [k for k in ("df", "current") if k in scan.channels]
    fig, axes = plt.subplots(1, len(kinds), figsize=(5 * len(kinds), 4.4), squeeze=False)
    labels = {"df": "Δf", "current": "I"}
    for ax, k in zip(axes[0], kinds):
        ch = scan.channels[k]
        lo, hi = np.percentile(ch.data, [1, 99])
        im = ax.imshow(ch.data, cmap="gray", extent=ch.extent, vmin=lo, vmax=hi)
        ax.set_title(f"{labels[k]}  ({scan.name})", fontsize=9)
        ax.set_xlabel("x (Å)")
        ax.set_ylabel("y (Å)")
        fig.colorbar(im, ax=ax, label=f"{labels[k]} ({ch.unit})", shrink=0.85)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=150)
        plt.close(fig)
    return fig


def _main():
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Å / ° on Windows consoles
    ap =argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("target", help="a .nc file, a scan prefix, or a folder")
    ap.add_argument("--plot", metavar="PNG", help="save Δf/current figure (single scan only)")
    args = ap.parse_args()

    target = Path(args.target)
    if target.is_dir():
        prefixes = find_scans(target, require=())
        print(f"{len(prefixes)} scans under {target}")
        for p in prefixes:
            print(load_scan(p).summary())
    else:
        scan = load_scan(target)
        print(scan.summary())
        if args.plot:
            plot_scan(scan, args.plot)
            print(f"saved {args.plot}")


if __name__ == "__main__":
    _main()
