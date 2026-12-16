from inputs import *
import sys
batch=np.load('inputs/batch.npz')
ds=AFM()
assert len(ds)==12
seen=set()
for i,w in enumerate(ds.rows):
    r=ds[i]
    for k in r:np.testing.assert_array_equal(batch[k][i],r[k])
    h,m=r['height_mask'],r['spatial_mask']
    assert np.all(r['X'][~h]==0) and np.all(r['X'][:,~m]==0)
    assert r['scan'][h].tolist()==w['scans']
    assert seen.isdisjoint(w['scans'])
    seen.update(w['scans'])
    with np.load('stacks/'+w['run']+'.npz') as q:
        sl=slice(w['start'],w['stop'])
        np.testing.assert_allclose(r['relative_z'][h],q['delta_setpoint'][sl],atol=1e-6)
        np.testing.assert_array_equal(r['scan'][h],q['scan'][sl])
        # Independently interpolate in physical coordinates on a subset.
        from scipy.interpolate import RegularGridInterpolator
        axes=[(np.arange(n)-(n-1)/2)*p for n,p in zip(q['Hz'].shape[1:],q['pitch_yx_A'])]
        coords=(np.argwhere(m)[::37]-127.5)*.137
        for a,b in zip(q['Hz'][sl],r['X'][h]):
            np.testing.assert_allclose(RegularGridInterpolator(axes,a)(coords),b[m][::37]*20,atol=1e-5)
assert len(seen)==42
for g,fold in json.loads(Path('inputs/folds.json').read_text()).items():
    assert set(fold['held_out'])=={w['key'] for w in ds.rows if w['family']==g}
    assert set(fold['remaining'])=={w['key'] for w in ds.rows if w['family']!=g}
aug=AFM(augment=True)
for epoch in range(5):
    aug.epoch=epoch
    for i in range(len(ds)):
        a,b=aug[i],ds[i]
        k,y,x=a['transform']
        for field in ('X','spatial_mask'):
            expected=np.roll(np.rot90(b[field],k,(-2,-1)),(y,x),(-2,-1))
            if field=='X':expected[~a['height_mask']]=0
            np.testing.assert_array_equal(a[field],expected)
        assert np.all(a['X'][:,~a['spatial_mask']]==0) and a['height_mask'].sum()>=2
print('PASS: grids, tensors, masks, group folds and 60 augmented windows')
if '--torch' in sys.argv:
    import torch
    from encoder import Encoder
    torch.manual_seed(7)
    model=Encoder()
    for b in torch.utils.data.DataLoader(ds,batch_size=3):
        model.zero_grad()
        out=model(b)
        mask=b['height_mask'][:,:,None,None]&b['spatial_mask'][:,None]
        altered=dict(b,X=b['X'].masked_fill(~mask,123.),relative_z=b['relative_z'].masked_fill(~b['height_mask'],456.))
        torch.testing.assert_close(out,model(altered))
        out.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print('PASS: CPU PyTorch',torch.__version__,'batching, mask invariance and backpropagation')
