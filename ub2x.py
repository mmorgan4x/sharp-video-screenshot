"""2x upper bound: uncompressed area-downscaled frames (optionally + noise)."""
import sys, numpy as np, cv2, sharpvid as sv, eval as ev, os
nz=float(sys.argv[1]) if len(sys.argv)>1 else 0
rng=np.random.default_rng(0)
for clip in ["720p5994_stockholm_ter","720p50_mobcal_ter","720p50_shields_ter","Johnny_1280x720_60"]:
    gts,_=sv.read_frames(f"data/gt/{clip}.mkv",20,4); gt=gts[4]; H,W=gt.shape[:2]
    fr=[np.clip(cv2.resize(g,(W//2,H//2),interpolation=cv2.INTER_AREA)+rng.normal(0,nz/255,(H//2,W//2,3)).astype(np.float32),0,1) for g in gts]
    st,sig=sv.align_stack(fr,4)
    lz=cv2.resize(fr[4],(W,H),interpolation=cv2.INTER_LANCZOS4)
    out=f"{clip[:20]:20s} lanczos {ev.psnr(gt,lz):.2f}"
    for n in (5,10,20): out+=f" ibp{n} {ev.psnr(gt,sv.merge_sr(st,fr[4],2,iters=n,sigma=sig)):.2f}"
    print(out,flush=True)
print("-- oracle flow (from full-res truth)")
for clip in ["720p5994_stockholm_ter","720p50_mobcal_ter","720p50_shields_ter"]:
    gts,_=sv.read_frames(f"data/gt/{clip}.mkv",20,4); gt=gts[4]; H,W=gt.shape[:2]
    fr=[cv2.resize(g,(W//2,H//2),interpolation=cv2.INTER_AREA) for g in gts]
    st,sig=sv.align_stack(fr,4)
    gy=sv.luma(gt)
    for s,g in zip(st,gts):
        y=sv.luma(g)
        s["f_rn"]=cv2.resize(sv.flow(gy,y,0),(W//2,H//2),interpolation=cv2.INTER_AREA)/2
        s["f_nr"]=cv2.resize(sv.flow(y,gy,0),(W//2,H//2),interpolation=cv2.INTER_AREA)/2
    out=f"{clip[:20]:20s}"
    for n in (10,20,40): out+=f" ibp{n} {ev.psnr(gt,sv.merge_sr(st,fr[4],2,iters=n,sigma=sig)):.2f}"
    print(out,flush=True)
