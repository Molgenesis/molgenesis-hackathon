from ._env import configure_runtime_env
configure_runtime_env()

import tempfile
from dataclasses import replace
from pathlib import Path
import numpy as np
import ppafm
import ppafm.HighLevel as hl
from ppafm.common import Fz2df

from .config import SimulationConfig
from .molecule import AdsorbedMolecule

SPECIES_FILE = str(Path(ppafm.__file__).parent / "defaults" / "atomtypes.ini")


def _extract_ff_and_lvec(out):
    items = out if isinstance(out, tuple) else (out,)
    ff = next(np.asarray(x) for x in items if x is not None and np.asarray(x).ndim == 4)
    lvec = next((np.asarray(x) for x in items if x is not None and np.asarray(x).shape == (4, 3)), None)
    return ff, lvec


def _extract_fz(out) -> np.ndarray:
    items = out if isinstance(out, tuple) else (out,)
    return next(x for x in items if isinstance(x, np.ndarray) and x.ndim == 3)


def force_scan_config(cfg: SimulationConfig) -> SimulationConfig:
    """Extend the force scan for valid convolution, preserving old preset shapes."""
    dz = cfg.scan_step[2]
    if cfg.scan_z_reference == "closest":
        extra = int(np.ceil(cfg.amplitude / dz))
    elif cfg.scan_z_reference == "legacy":
        extra = 1
    else:
        raise ValueError(f"Unknown scan_z_reference: {cfg.scan_z_reference}")
    return replace(cfg, scan_max=(*cfg.scan_max[:2], cfg.scan_max[2] + extra * dz))


def run_ppafm_scan(mol: AdsorbedMolecule, cfg: SimulationConfig, tag: str = "sample") -> np.ndarray:
    """Compute LJ + CO-dz2 electrostatic force fields, relax probe, and integrate qPlus df in RAM."""
    with tempfile.TemporaryDirectory(prefix=f"ppafm_{tag}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        ini_path = tmp_path / "params.ini"
        xyz_path = tmp_path / "input.xyz"
        scan_cfg = force_scan_config(cfg)
        ini_path.write_text(scan_cfg.to_params_ini(), encoding="utf-8")
        xyz_path.write_text(mol.to_xyz_string(), encoding="utf-8")

        cls = getattr(hl.PPU, "PpafmParameters", None)
        sim_params = cls.from_file(str(ini_path)) if (cls is not None and hasattr(cls, "from_file")) else cls()

        ff_lj, lvec = _extract_ff_and_lvec(
            hl.computeLJ(str(xyz_path), SPECIES_FILE, save_format=None, parameters=sim_params)
        )
        ff_el, _ = _extract_ff_and_lvec(
            hl.computeELFF_pointCharge(str(xyz_path), tip=cfg.tip_multipole, save_format=None, parameters=sim_params)
        )
        relaxed = hl.perform_relaxation(lvec, ff_lj, FFel=ff_el, parameters=sim_params)
        if not cfg.periodic and cfg.grid_origin[2] > 0:
            probe_z = relaxed[1][..., 2]
            lower = cfg.grid_origin[2]
            upper = lower + cfg.grid_c[2]
            if not (lower + .3 < probe_z.min() and probe_z.max() < upper - .3):
                raise ValueError(f"{tag}: relaxed probe outside the padded force grid")
        fzs = _extract_fz(relaxed)

    dz = float(cfg.scan_step[2])
    df_raw = Fz2df(fzs, dz=dz, k0=cfg.k0, f0=cfg.f0, amplitude=cfg.amplitude)
    return np.transpose(df_raw, (2, 1, 0)).astype(np.float32)
