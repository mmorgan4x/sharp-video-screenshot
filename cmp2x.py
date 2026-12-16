"""2x: lanczos / wiener+lanczos / IBP(iters) on data/lr, frame 20. python cmp2x.py [iters,...] [lam]"""
import sys, numpy as np, cv2, sharpvid as sv, eval as ev, os
its=[int(x) for x in (sys.argv[1] if len(sys.argv)>1 else "4,8").split(",")]; lam=float(sys.argv[2]) if len(sys.argv)>2 else 1.0
clips=sorted(f[:-4] for f in os.listdir("data/gt"))
tot={}
for clip in clips:
    gts,_=sv.read_frames(f"data/gt/{clip}.mkv",20,0); gt=gts[0]; H,W=gt.shape[:2]
    fr,ri=sv.read_frames(f"data/{os.environ.get('SET','lr')}/{clip}.mp4",20,4)
    st,sig=sv.align_stack(fr,ri)
    base=sv.merge_wiener(st,sigma=sig)
    res={"lanczos":cv2.resize(fr[ri],(W,H),interpolation=cv2.INTER_LANCZOS4),"wien+lz":cv2.resize(base,(W,H),interpolation=cv2.INTER_LANCZOS4)}
    for n in its: res[f"ibp{n}"]=sv.merge_sr(st,fr[ri],2,iters=n,lam=lam,sigma=sig,base=base)[:H,:W]
    line=f"{clip[:20]:20s} sig {sig*255:4.1f}"
    for k,v in res.items():
        p=ev.psnr(gt,v); tot.setdefault(k,[]).append(p); line+=f"  {k} {p:6.2f}"
    print(line,flush=True)
print("MEAN".ljust(29)+"".join(f"  {k} {np.mean(v):6.2f}" for k,v in tot.items()))
