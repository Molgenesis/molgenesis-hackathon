"""Integrity checks and a numerical regression against the prior single-map code."""
def check():
    from fusion_data import (frame,generate,bank,np,TRAIN,CAL,TEST,IDS,CACHE,tasks,Path,json)
    from fusion_model import STAGES,OUT,shortlist,rank,read_cases,learn,split
    from benchmark import evaluate
    import csv
    assert not (TRAIN&CAL or TRAIN&TEST or CAL&TEST)
    assert len(set(IDS))==192
    for rep in [0,1]:
        q=generate(12,rep)[1]
        previous=evaluate(dict(q,current=np.zeros_like(q['Hz'])),*bank()[:2])[0]/.95
        np.testing.assert_allclose(previous,frame(q)[0],atol=2e-5)
    cases=read_cases()
    assert len(cases)==len(list(tasks()))==498
    model=json.loads((OUT/'model.json').read_text())
    for k in ['Hard','Adapted']:
        fit=learn([a for a in cases if split(a[0])=='train'],k=='Adapted')
        np.testing.assert_allclose(fit['weights'],model['models'][k]['weights'],rtol=.001,atol=.001)
    for j in range(len(IDS)):
        assert j not in rank(shortlist(np.arange(len(IDS),dtype=float),j))[:5]
    rows=list(csv.DictReader(open(OUT/'predictions.csv')))
    assert len(rows)==270*len(STAGES)
    assert all(r['missing_pick']!=r['truth'] for r in rows)
    for stage in STAGES:
        ca=[float(r['missing_margin']) for r in rows if r['stage']==stage and r['split']=='cal']
        np.testing.assert_allclose(np.quantile(ca,.95,method='higher'),model['thresholds'][stage],atol=1e-6)
    assert len(list(csv.DictReader(open(OUT/'site_test.csv'))))==144
    assert len(list(csv.DictReader(open(OUT/'fields.csv'))))==16
    assert Path('fusion.html').exists()
    print('PASS: independent family splits, cached stacks, baseline parity, training isolation, missing-answer tests, thresholds, sites and fields')
