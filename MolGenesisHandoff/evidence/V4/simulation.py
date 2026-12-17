"""Check the proposed simulation exchange format. No physical validation."""
import numpy as np
import sys
def check(q):
    def require(ok,message):
        if not ok: raise ValueError(message)
    for k in ('Hz','pitch_yx_A','height_A','xyz_A','atomic_numbers','bonds'):
        require(np.isfinite(q[k]).all(),k+' must be finite')
    a=q['Hz']
    require(a.ndim==3 and min(a.shape)>=2 and a.dtype.kind=='f','Hz must be a floating Z,Y,X stack')
    z=q['height_A']
    require(z.shape==(len(a),) and np.all(np.diff(z)>0),'supply increasing height_A')
    p=q['pitch_yx_A']
    require(p.shape==(2,) and np.all(p>0),'supply positive y,x pitch')
    n=q['atomic_numbers']
    require(n.ndim==1 and len(n)>0 and n.dtype.kind in 'iu' and np.all((n>0)&(n<=118)),'invalid atomic numbers')
    require(q['xyz_A'].shape==(len(n),3),'expected atom coordinates N by 3')
    b=q['bonds']
    require(b.ndim==2 and b.shape[1]==3 and np.all(b[:,2]>0),'expected bonds i,j,order')
    ij=b[:,:2]
    require(np.all(ij==np.floor(ij)) and np.all((ij>=0)&(ij<len(n))) and np.all(ij[:,0]!=ij[:,1]),'invalid bond indices')
    for k in ['molecule_id','height_reference','axes','tip','oscillation_convention']:
        require(q[k].shape==() and q[k].dtype.kind=='U' and str(q[k]).strip(),k+' must be a Unicode scalar')
    amp=q['oscillation_A']
    require(amp.shape==() and np.isfinite(amp) and amp>0,'positive oscillation amplitude required')
if __name__=='__main__':
    with np.load(sys.argv[1],allow_pickle=False) as q:check(q)
    print('Exchange schema passed. Check physics and sign conventions separately.')
