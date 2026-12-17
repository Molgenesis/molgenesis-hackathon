"""Simulate matched geometries with the CPU PPAFM backend. Coordinates in Å."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from rdkit import Chem
from ppafm import common as c, HighLevel as hl

def load(path):
    if path.suffix.lower()=='.sdf':
        mols=list(Chem.SDMolSupplier(str(path),removeHs=False))
        if len(mols)!=1: raise ValueError('Provide a single conformer per file')
        m=mols[0]
    else:
        m=Chem.MolFromMolFile(str(path),removeHs=False)
    if m is None or len(Chem.GetMolFrags(m))!=1 or not m.GetConformer().Is3D():
        raise ValueError('Use one 3D molecule without the metal slab')
    if any(a.GetTotalNumHs() or a.GetSymbol() not in ('C','H','N','O','S','F','Cl','Br') for a in m.GetAtoms()):
        raise ValueError('Require explicit hydrogen atoms and supported elements')
    return m

def identity(m):
    atoms=[(a.GetAtomicNum(),a.GetFormalCharge(),a.GetAtomMapNum(),a.GetIsotope()) for a in m.GetAtoms()]
    bonds=sorted((min(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),max(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),b.GetBondTypeAsDouble()) for b in m.GetBonds())
    return atoms,bonds,Chem.MolToSmiles(m)

def coords(m):
    a=m.GetConformer().GetPositions()
    return a-a[[x.GetSymbol()=='C' for x in m.GetAtoms()]].mean(0)

def simulate(m,xyz,path):
    box=xyz+[15,15,2]
    if not np.isfinite(box).all() or np.any(box<0) or np.any(box>[30,30,6]):
        raise ValueError('Geometry outside supported cell. Check Å units and surface normal.')
    lines=[f'{a.GetSymbol()} {x} {y} {z} 0' for a,(x,y,z) in zip(m.GetAtoms(),box)]
    path.write_text(str(len(lines))+'\nAngstrom\n'+'\n'.join(lines)+'\n')
    p=c.PpafmParameters(PBC=False,gridN=[144,144,70],gridA=[30.,0,0],gridB=[0,30.,0],gridC=[0,0,14.],
        scanMin=[4.,4.,7.9],scanMax=[26.,26.,13.3],scanStep=[.4,.4,.1],probeType='O',klat=.5,krad=20.)
    p.stiffness=np.array([.5,.5,20.])
    p.charge=0.
    lj,_,_,lv=hl.computeLJ(str(path),None,geometry_format='xyz',parameters=p)
    f=hl.perform_relaxation(lv,lj,parameters=p)[0]
    stack=np.array([c.Fz2df(f,.1,1800.,30000.,amplitude=amp).T[:41:4] for amp in (1.,1.2,1.4)],dtype='f')
    if stack.shape!=(3,11,56,56) or not np.isfinite(stack).all() or np.any(stack.std((-1,-2))==0):
        raise ValueError('Invalid simulation')
    return stack

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('gas',type=Path)
    p=parser.add_mutually_exclusive_group(required=True)
    p.add_argument('--flat',action='store_true')
    p.add_argument('--relaxed',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--surface')
    parser.add_argument('--method')
    args=parser.parse_args()
    m=load(args.gas)
    a=coords(m)
    meta=dict(graph=Chem.MolToSmiles(Chem.RemoveHs(m)),gas_sha256=hashlib.sha256(args.gas.read_bytes()).hexdigest(),
              method='flat control',amplitude_pm=[50,60,70],charge=0,klat=.5)
    if args.flat:
        b=a.copy()
        b[:,2]=0
    else:
        if not args.surface or not args.method: parser.error('Supply --surface and --method for relaxed structures')
        other=load(args.relaxed)
        if identity(other)!=identity(m): raise ValueError('Atom order, connectivity, mapping or stereochemistry changed')
        b=coords(other)
        meta.update(method=args.method,surface=args.surface,relaxed_sha256=hashlib.sha256(args.relaxed.read_bytes()).hexdigest())
    meta.update(z_span_A=[float(np.ptp(s[:,2])) for s in (a,b)],xy_rms_A=float(np.mean(np.sum((a[:,:2]-b[:,:2])**2,axis=1))**.5))
    args.out.mkdir(parents=True,exist_ok=True)
    stacks=np.stack([simulate(m,s,args.out/(name+'.xyz')) for name,s in zip(('gas','alternative'),(a,b))])
    np.savez_compressed(args.out/'pair.npz',maps=stacks,meta=json.dumps(meta))
    (args.out/'metadata.json').write_text(json.dumps(meta,indent=2))
    print(meta)

if __name__=='__main__': main()
