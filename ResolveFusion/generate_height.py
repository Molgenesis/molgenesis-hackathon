from expand import Chem, AllChem, np, Path, c, hl, json
from copy import deepcopy
out=Path('wide')
out.mkdir(exist_ok=True)
for name in ['PTCDA','H2Pc']+[g['name'] for g in json.load(open('probes/manifest.json'))]:
        path=Path('probes/'+name+'.xyz')
        if name in ['PTCDA','H2Pc']:
            m=Chem.MolFromMolFile('library/'+name+'_ref.mol',removeHs=False)
            AllChem.ComputeGasteigerCharges(m)
            path=out/(name+'.xyz')
            lines=[]
            for a,(x,y,z) in zip(m.GetAtoms(),m.GetConformer().GetPositions()):
                charge=a.GetDoubleProp('_GasteigerCharge')
                assert np.isfinite(charge)
                lines.append(f'{a.GetSymbol()} {x+15} {y+15} {z+2} {charge}')
            path.write_text(str(len(lines))+'\nA and e\n'+'\n'.join(lines)+'\n')
        if (out/(name+'.npy')).exists():continue
        p=c.PpafmParameters(PBC=False,gridN=[144,144,70],gridA=[30.,0,0],gridB=[0,30.,0],gridC=[0,0,14.],scanMin=[4.,4.,7.9],scanMax=[26.,26.,13.3],scanStep=[.4,.4,.1],probeType='O',klat=.5,krad=20.)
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
            stack.append([c.Fz2df(f,.1,1800.,30000.,amplitude=amp).T[0:41:4] for amp in (1.,1.2,1.4)])
        arr=np.array(stack,dtype='f')
        assert np.isfinite(arr).all() and all(not np.allclose(arr[0],s) for s in arr[1:])
        np.save(out/(name+'.npy'),arr)
        print('DONE',name,flush=True)
