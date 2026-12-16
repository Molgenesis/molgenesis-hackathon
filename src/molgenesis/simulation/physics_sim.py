import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, Any

# Configurar rutas DLL de Conda en Windows ANTES de importar RDKit o PPAFM
_env_root = Path(sys.executable).parent
_conda_bins = [
    _env_root,
    _env_root / "Scripts",
    _env_root / "Library" / "bin",
    _env_root / "Library" / "usr" / "bin",
]
os.environ["PATH"] = (
    os.pathsep.join(str(p) for p in _conda_bins)
    + os.pathsep
    + os.environ.get("PATH", "")
)
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from scipy.ndimage import gaussian_filter
from rdkit import Chem
from rdkit.Chem import AllChem
import ppafm
import ppafm.HighLevel as hl
from ppafm.common import Fz2df

from .config import SimulationConfig

SPECIES_FILE = str(Path(ppafm.__file__).parent / "defaults" / "atomtypes.ini")


def _extract_ff_and_lvec(out):
    items = out if isinstance(out, tuple) else (out,)
    ff = next(np.asarray(x) for x in items if x is not None and np.asarray(x).ndim == 4)
    lvec = next((np.asarray(x) for x in items if x is not None and np.asarray(x).shape == (4, 3)), None)
    return ff, lvec


def _extract_fz(out) -> np.ndarray:
    items = out if isinstance(out, tuple) else (out,)
    return next(x for x in items if isinstance(x, np.ndarray) and x.ndim == 3)


def build_adsorbed_molecule(smiles: str, cfg: SimulationConfig, seed: int):
    """Genera conformación 3D optimizada, alineada al plano XY, con cargas MMFF94."""
    rng = np.random.default_rng(seed)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"SMILES inválido: {smiles}")

    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    status = AllChem.EmbedMolecule(mol, params)
    if status != 0:
        params.useRandomCoords = True
        params.maxAttempts = 250
        status = AllChem.EmbedMolecule(mol, params)
    if status != 0:
        AllChem.Compute2DCoords(mol)

    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, maxIters=800)
    else:
        AllChem.UFFOptimizeMolecule(mol, maxIters=800)

    mmff_props = AllChem.MMFFGetMoleculeProperties(mol)
    if mmff_props is None:
        AllChem.ComputeGasteigerCharges(mol)

    conf = mol.GetConformer()
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype=np.float64)
    coords -= coords.mean(axis=0)

    _, _, vt = np.linalg.svd(coords)
    coords = coords @ vt.T
    coords[:, 2] *= cfg.z_flatten_factor

    if cfg.random_xy_rotation:
        phi = rng.uniform(0.0, 2.0 * np.pi)
        rot_z = np.array([
            [np.cos(phi), -np.sin(phi), 0.0],
            [np.sin(phi),  np.cos(phi), 0.0],
            [0.0, 0.0, 1.0],
        ])
        coords = coords @ rot_z.T

    if cfg.max_tilt_deg > 0.0:
        theta = np.deg2rad(rng.uniform(0.0, cfg.max_tilt_deg))
        psi = rng.uniform(0.0, 2.0 * np.pi)
        axis = np.array([np.cos(psi), np.sin(psi), 0.0])
        k_mat = np.array([
            [0.0, 0.0, axis[1]],
            [0.0, 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ])
        rot_tilt = np.eye(3) + np.sin(theta) * k_mat + (1.0 - np.cos(theta)) * (k_mat @ k_mat)
        coords = coords @ rot_tilt.T

    symbols = []
    charges = []
    xyz_lines = [str(mol.GetNumAtoms()), f"SMILES: {smiles} (x, y, z, q_MMFF94)"]
    for idx, (atom, (x, y, z)) in enumerate(zip(mol.GetAtoms(), coords)):
        q = float(mmff_props.GetMMFFPartialCharge(idx)) if mmff_props else float(atom.GetProp("_GasteigerCharge"))
        if np.isnan(q) or np.isinf(q):
            q = 0.0
        sym = atom.GetSymbol()
        symbols.append(sym)
        charges.append(q)
        xyz_lines.append(f"{sym:<2s} {x:10.4f} {y:10.4f} {z:10.4f} {q:10.5f}")

    return "\n".join(xyz_lines) + "\n", symbols, coords.astype(np.float32), np.array(charges, dtype=np.float32)


def generate_atomic_disks(
    symbols: list,
    coords: np.ndarray,
    shape_hw: tuple,
    cfg: SimulationConfig,
) -> np.ndarray:
    """Genera el mapa objetivo ASD-AFM Atomic Disks alineado píxel a píxel."""
    ny, nx = shape_hw
    xs = np.linspace(cfg.scan_min[0], cfg.scan_max[0], nx)
    ys = np.linspace(cfg.scan_min[1], cfg.scan_max[1], ny)
    grid_x, grid_y = np.meshgrid(xs, ys)

    disks = np.zeros((ny, nx), dtype=np.float32)
    for sym, (x, y, _z) in zip(symbols, coords):
        if sym not in cfg.disk_params:
            continue
        sigma_a, amp_a = cfg.disk_params[sym]
        dist2 = (grid_x - x) ** 2 + (grid_y - y) ** 2
        disks += amp_a * np.exp(-0.5 * dist2 / (sigma_a ** 2))

    max_val = float(disks.max())
    if max_val > 1e-6:
        disks /= max_val
    return np.clip(disks, 0.0, 1.0)


def apply_experimental_noise(df_clean: np.ndarray, cfg: SimulationConfig, seed: int) -> np.ndarray:
    """Aplica PSF finita, ruido horizontal de barrido y ruido térmico del sensor."""
    rng = np.random.default_rng(seed)
    nz, ny, nx = df_clean.shape
    df_exp = np.empty_like(df_clean)

    for k in range(nz):
        img = gaussian_filter(df_clean[k], sigma=cfg.psf_sigma_px) if cfg.psf_sigma_px > 0 else df_clean[k].copy()
        dyn = max(float(np.percentile(img, 99.5) - np.percentile(img, 0.5)), 0.3)
        row_noise = gaussian_filter(rng.normal(0.0, cfg.row_flicker_ratio * dyn, size=(ny, 1)), sigma=1.0)
        det_noise = rng.normal(0.0, cfg.detector_noise_ratio * dyn, size=(ny, nx))
        df_exp[k] = img + row_noise + det_noise

    return df_exp


def simulate_single_molecule(
    mol_id: str,
    smiles: str,
    cfg: SimulationConfig,
    seed: int = 42,
) -> Dict[str, Any]:
    """Ejecuta toda la simulación HR-AFM (LJ + CO-dz2 + Fz2df) en memoria RAM aislada."""
    xyz_text, symbols, coords, charges = build_adsorbed_molecule(smiles, cfg, seed=seed)

    with tempfile.TemporaryDirectory(prefix=f"ppafm_{mol_id}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        ini_path = tmp_path / "params.ini"
        xyz_path = tmp_path / "input.xyz"
        ini_path.write_text(cfg.to_params_ini(), encoding="utf-8")
        xyz_path.write_text(xyz_text, encoding="utf-8")

        cls = getattr(hl.PPU, "PpafmParameters", None)
        sim_params = cls.from_file(str(ini_path)) if (cls is not None and hasattr(cls, "from_file")) else cls()

        FFLJ, lvec = _extract_ff_and_lvec(
            hl.computeLJ(str(xyz_path), SPECIES_FILE, save_format=None, parameters=sim_params)
        )
        FFel, _ = _extract_ff_and_lvec(
            hl.computeELFF_pointCharge(str(xyz_path), tip=cfg.tip_multipole, save_format=None, parameters=sim_params)
        )
        fzs = _extract_fz(hl.perform_relaxation(lvec, FFLJ, FFel=FFel, parameters=sim_params))

    dz = float(cfg.scan_step[2])
    df_raw = Fz2df(fzs, dz=dz, k0=cfg.k0, f0=cfg.f0, amplitude=cfg.amplitude)
    df_clean = np.transpose(df_raw, (2, 1, 0)).astype(np.float32)

    df_exp = apply_experimental_noise(df_clean, cfg, seed=seed)
    atomic_disks = generate_atomic_disks(symbols, coords, df_clean.shape[1:], cfg)

    return {
        "mol_id": mol_id,
        "smiles": smiles,
        "df_clean": df_clean,
        "df_exp": df_exp,
        "atomic_disks": atomic_disks,
        "symbols": symbols,
        "coords": coords,
        "charges": charges,
    }
