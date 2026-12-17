"""Decision layer for one site on a REAL scan: element prior, two gates, then answer or abstain.

    from gated_sites import element_prior, at_height_mask, decide

    p = clf.classify(frames, pitch_A, site_rc_px, outward_xy)["p"]          # site_predict.SiteClassifier, 8 classes
    p = element_prior(p, elements="CHN")                                    # what FT-ICR MS says the sample contains
    zok = at_height_mask(topo, z_setpoint)[patch_rows, patch_cols].mean()   # tip really at the nominal height there?
    print(decide(p, pose_r=0.62, zok=zok))

Why each step exists (measured on 275 labelled sites of 16 known molecules, results/real_controls.json):
  element prior   H-vs-substituent AUC 0.71 -> 0.84; bare C-H sites called H 46 % -> 70 %
  pose gate       pose fit r < 0.5: AUC 0.56-0.65 (near chance) for both our model and Julius's detector
  height gate     tip not at the nominal height around the site: AUC 0.46-0.59, bare sites called H 12 %
  both gates      AUC 0.95; calls with confidence >= 0.8: 85 of 149 sites answered, 85 right (H vs substituent)
"""
import numpy as np
CLASSES = ["H", "CH3", "CH2CH3", "OH", "NH2", "CHO", "COOH", "OCH3"]
NEEDS = {"H": "", "CH3": "", "CH2CH3": "", "OH": "O", "NH2": "N", "CHO": "O", "COOH": "O", "OCH3": "O"}      # hetero-element each class needs
POSE_R_MIN, ZOK_MIN, CONF_MIN, TOL_A = 0.5, 0.98, 0.8, 0.02

def element_prior(p, elements):
    """Remove classes whose hetero-element the sample does not contain; renormalise. p: dict class->prob or array[8]."""
    v = np.array([p[c] for c in CLASSES], float) if isinstance(p, dict) else np.asarray(p, float)
    w = np.array([all(ch in elements for ch in NEEDS[c]) for c in CLASSES], float); q = v * w; q = q / q.sum()
    return dict(zip(CLASSES, q.tolist())) if isinstance(p, dict) else q

def at_height_mask(topo, z_setpoint=None, tol_A=TOL_A):
    """True where the recorded Z equals the frame's height (setpoint, or the most common Z if no setpoint is given)."""
    z = np.asarray(topo, float)
    if z_setpoint is None:
        v, n = np.unique(np.round(z, 2), return_counts=True); z_setpoint = float(v[n.argmax()])
    return np.abs(z - z_setpoint) <= tol_A

def decide(p, pose_r, zok, conf_min=CONF_MIN):
    """dict(answer, confidence, reason). answer is a class name or 'abstain'."""
    v = np.array([p[c] for c in CLASSES], float) if isinstance(p, dict) else np.asarray(p, float); k = int(v.argmax())
    if pose_r < POSE_R_MIN: return dict(answer="abstain", confidence=float(v[k]), reason=f"pose fit r {pose_r:.2f} < {POSE_R_MIN}: the site position is not trustworthy")
    if zok < ZOK_MIN: return dict(answer="abstain", confidence=float(v[k]), reason=f"only {zok:.0%} of the patch was scanned at the nominal height")
    if v[k] < conf_min: return dict(answer="abstain", confidence=float(v[k]), reason=f"top class {CLASSES[k]} at {v[k]:.2f} < {conf_min}", runner_up=CLASSES[int(np.argsort(v)[-2])])
    return dict(answer=CLASSES[k], confidence=float(v[k]), reason="passed pose, height and confidence gates")

if __name__ == "__main__":
    p = dict(zip(CLASSES, [0.30, 0.05, 0.05, 0.35, 0.20, 0.02, 0.02, 0.01]))
    print("no prior      ", decide(p, 0.7, 1.0)); q = element_prior(p, "CH"); print("C,H only      ", {k: round(v, 2) for k, v in q.items() if v}, decide(q, 0.7, 1.0))
    print("bad pose      ", decide(q, 0.4, 1.0)); print("tip off height", decide(q, 0.7, 0.6))
