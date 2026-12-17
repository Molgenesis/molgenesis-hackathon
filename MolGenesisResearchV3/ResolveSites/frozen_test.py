"""Run the original test method once and record rankings from its single forward pass."""
from pathlib import Path
import numpy as np, torch, sys, json, csv, audit, local_model as lm
assert audit.sha(Path('selected.pt'))=='24cf1841f7265a453c17772b254518d0caf2daf22bd9556d6bebfec19226b7cf'
assert audit.sha(audit.one(Path('.'),'MolGenesis_sites_235.zip'))=='491bbfd413cb91d891fd0d4dfd6415ff21b7396068122d2175110fdf852a6b19'
ck=torch.load('selected.pt',weights_only=True,map_location='cpu')
assert ck['epoch']==29 and ck['mode']=='stack' and ck['signal']=='noisy'
original=lm.net
def add_hook(layers):
 m=original(layers)
 def capture(model,input,output):
    assert not model.training and not torch.is_grad_enabled() and input[0].shape==(100,16,28,28)
    assert output.shape==(100,9) and torch.isfinite(output).all()
    with open('logits.npy','xb') as f:np.save(f,output.detach().cpu().numpy(),allow_pickle=False)
 m.register_forward_hook(capture)
 return m
lm.net=add_hook
sys.argv=['local_model.py','test','--root','.','--out','.','--device','cpu']
lm.main()
Path('run.json').write_text(json.dumps({**{k:v for k,v in ck.items() if k!='state'},'device':'cpu','torch':str(torch.__version__),'numpy':np.__version__,'checkpoint_sha256':audit.sha(Path('selected.pt')),'zip_sha256':audit.sha(audit.one(Path('.'),'MolGenesis_sites_235.zip'))},indent=2))
