from benchmark import *
def main():
 graphs=json.loads(Path('catalog.json').read_text())
 t,h=templates(graphs)
 results={}
 for g in ['PTCDA','H2Pc','repeat']+[i for i in r.targets if i not in ('PTCDA','H2Pc')]:
  files=sorted(Path('repeat_maps').glob('*.npz') if g=='repeat' else Path('maps').glob(g+'_*.npz'))
  S=np.stack([evaluate(np.load(p),t,h)[0] for p in files])
  results[g]=S
  print(g,len(files),flush=True)
 np.savez_compressed('physics.npz',**results)
if __name__=='__main__':main()
