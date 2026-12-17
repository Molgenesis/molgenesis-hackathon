"""Wiring checks only, using spatial ramps and random inputs. No accuracy claims."""
import tempfile
from local_model import *
import sys
torch.set_num_threads(2)
torch.manual_seed(41)
t=audit.load(Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'MolGenesis_batches')
def fixture(split):
    rows=[r for r in t['catalog'] if r['split']==split and (split!='train' or r['variant']=='base')]
    return rows,torch.randn(len(rows),16,28,28),torch.tensor([LABELS.index(r['site_group']) for r in rows])
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    a,b,c=map(fixture,['train','val','test'])
    for mode in ['closest','stack']:
        ck=fit(a,b,mode,1,123)
        torch.save(ck,root/'fixture.pt')
        obj=torch.load(root/'fixture.pt',weights_only=True)
        stats=evaluate(obj,c,root,'fixture_only',t)
        assert [stats[k]['n'] for k in ['base','base_without_pilot','depth_pairs','matched_pairs','swap_pairs']]==[80,76,8,40,2]
print('PASS. Fixture scores above are meaningless. Both networks, checkpoint and split counts verified.')
