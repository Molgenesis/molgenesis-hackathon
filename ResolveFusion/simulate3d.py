"""Optional native generation. Run from Resolve3D."""
from expand import Chem, AllChem, np, Path, c, hl, json
from rdkit.Chem import rdMolTransforms as tr
from copy import deepcopy
from importlib.metadata import version
out=Path('probes')
out.mkdir(exist_ok=True)
(out/'versions.txt').write_text('\n'.join(f'{k}=={version(k)}' for k in ['numpy','rdkit','ppafm']))
graphs={g['id']:g for f in ['catalog','extra'] for g in json.load(open(f+'.json'))}
manifest=[]
for label in ['H','OH','Et','Me','NH2','COOH']:
    key='pentacene_'+label+('_4' if label!='H' else '')
    g=graphs[key]
    n=g['side_atoms']
    original=Chem.MolFromMolFile('library/'+key+'.mol',removeHs=False)
    for delta in ([0,45,-45] if n else [0]):
        name=f'{label}_{delta}'
        m=Chem.Mol(original)
        conf=m.GetConformer()
        if n:
            tail=next(a.GetIdx() for a in m.GetAtomWithIdx(0).GetNeighbors() if a.GetIdx()!=n+4)
            ids=(n+3,n+4,0,tail)
            if delta:
                target=tr.GetDihedralDeg(conf,*ids)+delta
                tr.SetDihedralDeg(conf,*ids,target)
                ff=AllChem.UFFGetMoleculeForceField(m)
                for i in range(n,n+22):ff.AddFixedPoint(i)
                ff.UFFAddTorsionConstraint(*ids,True,-1.,1.,100.)
                ff.Initialize()
                assert ff.Minimize(maxIts=2000)==0
        energy=AllChem.UFFGetMoleculeForceField(m).CalcEnergy()
        AllChem.ComputeGasteigerCharges(m)
        xyz=conf.GetPositions()
        charges=np.array([a.GetDoubleProp('_GasteigerCharge') for a in m.GetAtoms()])
        assert abs(charges.sum())<1e-5
        path=out/(name+'.xyz')
        path.write_text(f'{len(xyz)}\ncell coordinates A, partial charge e\n'+''.join(f'{a.GetSymbol()} {x+15:.7f} {y+15:.7f} {z+2:.7f} {q:.9f}\n' for a,(x,y,z),q in zip(m.GetAtoms(),xyz,charges)))
        Chem.MolToMolFile(m,str(out/(name+'.mol')))
        manifest.append(dict(name=name,label=label,delta=delta,energy=energy,coords=xyz.tolist(),key=key))
        if (out/(name+'.npy')).exists():continue
        p=c.PpafmParameters(PBC=False,gridN=[144,144,60],gridA=[30.,0,0],gridB=[0,30.,0],gridC=[0,0,12.],scanMin=[4.,4.,8.7],scanMax=[26.,26.,11.7],scanStep=[.4,.4,.1],probeType='O',klat=.5,krad=20.)
        lj,_,_,lv=hl.computeLJ(str(path),None,geometry_format='xyz',parameters=p)
        el=hl.computeELFF_pointCharge(str(path),geometry_format='xyz',parameters=p)[0]
        assert np.any(el)
        stack=[]
        for k,q in [(.5,0),(.35,0),(.65,0),(.5,-.05),(.5,.05)]:
            par=deepcopy(p)
            par.klat=k
            par.stiffness=np.array([k,k,20.])
            par.charge=q
            f=hl.perform_relaxation(lv,lj,FFel=el,parameters=par)[0]
            stack.append([c.Fz2df(f,.1,1800.,30000.,amplitude=amp).T[[0,4,8,12,16]] for amp in (1.,1.2,1.4)])
        arr=np.array(stack,dtype='f')
        assert np.isfinite(arr).all() and all(not np.allclose(arr[0],s) for s in arr[1:])
        np.save(out/(name+'.npy'),arr)
        print('DONE',name,flush=True)
(out/'manifest.json').write_text(json.dumps(manifest))
