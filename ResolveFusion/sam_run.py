"""Install alongside fusion.py, then run python sam_run.py."""
from pathlib import Path
import argparse,sys,hashlib
start=Path.cwd()
from sam_train import (np,json,csv,ROOT,IDS,CAT,FAMILY,HOLD,arrays,fit,train,conditional_export,save,rank_within)
from sam_features import process

def check():
    samples,X,base=arrays('pilot.npz')
    labels={a['sample']:a['graph_id'] for a in csv.DictReader(open(ROOT/'truth.csv'))}
    y=np.array([IDS.index(labels[s]) for s in samples])
    dev=[i for i,t in enumerate(y) if FAMILY[t] not in HOLD]
    model=json.loads((ROOT/'ranker.json').read_text())
    assert len(samples)==20 and len(set(y))==18 and len(IDS)==195
    assert len(dev)==15 and len(set(y[dev]))==13
    assert set(model['train_graphs']).isdisjoint(model['holdout_graphs'])
    assert len(model['holdout_graphs'])==5
    changed=X.copy()
    for i,t in enumerate(y):
        if i not in dev:changed[i]=999
    changed[:,np.isin(FAMILY,list(HOLD)),:]=999
    np.testing.assert_allclose(fit(changed,y,dev)[0],model['coef'],atol=1e-6)
    for k in set(y[dev]):
        changed=X.copy()
        changed[y==k]=888
        changed[:,k]=888
        np.testing.assert_allclose(fit(X,y,dev,k)[0],fit(changed,y,dev,k)[0],atol=1e-6)
    assert len(list(csv.DictReader(open(ROOT/'experimental.csv'))))==16*195
    assert len(list(csv.DictReader(open(ROOT/'evaluation.csv'))))==20
    print('PASS: 195 candidates, 18 unique pilot graphs, 5 reserved graphs, all pose exclusions, 16 fields')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['train','check','rebuild','next'],default='train',nargs='?')
    parser.add_argument('archive',nargs='?',type=Path)
    parser.add_argument('--workers',type=int,default=2)
    a=parser.parse_args()
    if a.action=='check':return check()
    if a.action in ['next','rebuild']:
        if a.archive is None:parser.error('Provide the path to the ZIP')
        path=(start/a.archive).resolve()
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(ROOT/'pilot.npz') as data:pilot=str(data['sha'])
        if a.action=='next':
            key='batch_'+sha[:12]
            rows=process(path,ROOT/(key+'.npz'),a.workers)
            model=json.loads((ROOT/'ranker.json').read_text())
            ranked=conditional_export(key+'.npz',np.array(model['coef']),key+'_ranks.csv')
            # Only inspect labels after the frozen ranker has produced predictions.
            from rdkit import Chem
            def canonical(smiles):
                mol=Chem.MolFromSmiles(smiles)
                if mol is None:raise ValueError('Invalid SMILES')
                return Chem.MolToSmiles(mol)
            table={canonical(g['smiles']):g['id'] for g in CAT}
            summary=[]
            for row in rows:
                known=table.get(canonical(row['smiles']),'OUTSIDE')
                best=next(v for v in ranked if v['sample']==row['sample_id'] and v['physics_leader_core'] and v['conditional_rank']==1)
                summary.append(dict(sample=row['sample_id'],truth=known,physics=best['global_physics_leader'],
                    two_stage=best['candidate'],seen_in_ranker_training=known in model['train_graphs']))
            save(key+'_summary.csv',summary)
            print('Scored',len(rows),'stacks with frozen weights.',sum(v['truth']=='OUTSIDE' for v in summary),'outside library. See sam_extension/'+key+'_summary.csv')
            return
        if sha!=pilot:parser.error('Rebuild requires the original pilot ZIP. Use next for other batches.')
        process(path,ROOT/'pilot.npz',a.workers)
        from sam_fields import run
        run()
    train()
    check()
if __name__=='__main__':main()
