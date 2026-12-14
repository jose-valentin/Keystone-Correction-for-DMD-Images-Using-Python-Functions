"""Held-out evaluation of detector variants on composite scenes. Usage: eval_v2.py <split dev|test> <N per condition> '<variant json>' <out.json>"""
import sys, os, json, time, cv2, numpy as np
sys.path.insert(0,"/tmp/v2"); sys.path.insert(0,"/tmp/comp"); sys.path.insert(0,"/tmp/v699eval")
import composite_eval as ce, composite_stress as cs, eval_video699 as ev
import pc_v2 as pc
split, N, variant, out_path = sys.argv[1], int(sys.argv[2]), json.loads(sys.argv[3]), sys.argv[4]
for k, v in variant.items():
    setattr(pc, k, v if not isinstance(v, list) else tuple(v))
PW, PH = ce.PW, ce.PH
items = ev.load_frames()
folders = sorted(set(os.path.basename(f) for f, n, s in items))
dev_folders = set(folders[: len(folders) // 2 + 1]); 
pool = [it for it in items if (os.path.basename(it[0]) in dev_folders) == (split == "dev")]
CONDS = [("mixed", None), ("width 190", 190), ("width 130", 130), ("width 90", 90), ("width 60", 60),
         ("keystone 0.45", 0.45), ("keystone 0.3", 0.3), ("cut 5%", 0.05), ("cut 12%", 0.12), ("cut 25%", 0.25),
         ("barrel -0.3", (-0.3, 0.0)), ("glare 400", 400)]
seed0 = 101 if split == "dev" else 202
rng = np.random.default_rng(seed0)
def classify(corners, gt, flagged_none=True):
    if corners is None: return "none", None
    e = ce.err(corners, gt)
    if e is None: return "none", None
    return ("ok" if e < 0.02 else "wrong"), e
res = {}
t0 = time.time()
for cname, val in CONDS:
    rows = []
    for i in range(N):
        folder, name, screens = pool[int(rng.integers(len(pool)))]
        bg = cv2.imread(os.path.join(folder, name)); h, w = bg.shape[:2]
        k = (0, 0); glare = 0; level = ["easy", "medium", "hard"][i % 3]
        if cname == "mixed":
            quad = ce.pick_quad(rng, screens[0], w, h)
            if quad is None: quad = cs.base_quad(300)
        else:
            width, keyst = 300, 1.0
            if cname.startswith("width"): width = val
            if cname.startswith("keystone"): keyst = val
            if cname.startswith("barrel"): k = val
            if cname.startswith("glare"): glare = val
            quad = cs.base_quad(width, keyst)
            if cname.startswith("cut"):
                wq = quad[:, 0].max() - quad[:, 0].min(); quad[:, 0] += (cs.W - quad[:, 0].max()) + val * wq
            level = "medium"
        s2 = int(rng.integers(1 << 30))
        gtq = cs.distort_pts(quad, *k) if k != (0, 0) else quad.copy()
        post = lambda o, _k=k, _g=glare, _q=quad, _s=s2: cs.distort_image(cs.glare_post(_g, _q, np.random.default_rng(_s))(o), _k[0], _k[1])
        imA = ce.render(np.random.default_rng(s2), bg, screens, quad, ce.MARK, level, post=post)
        imB = ce.render(np.random.default_rng(s2), bg, screens, quad, ce.CAL, level, post=post)
        gt = pc.order_clockwise(gtq)
        dA = pc.detect_markers(imA, PW, PH); dB = pc.find_screen_blind(imB)
        rows.append((classify(dA.corners, gt), classify(dB.corners, gt)))
    summ = {}
    for mode, idx in (("marker", 0), ("white", 1)):
        c = [r[idx][0] for r in rows]
        summ[mode] = dict(n=len(c), ok=c.count("ok"), wrong=c.count("wrong"), none=c.count("none"))
    res[cname] = summ
    print(cname, summ, "%.0fs" % (time.time() - t0), flush=True)
json.dump(dict(variant=variant, split=split, N=N, results=res), open(out_path, "w"))
