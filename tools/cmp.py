"""raw / mean / wiener PSNR on sweep files: python cmp.py [c]"""
import sys, os, subprocess, numpy as np, sharpvid as sv, eval as ev
cases=[("Johnny_1280x720_60","n12_c18"),("720p5994_stockholm_ter","n12_c18"),("720p50_shields_ter","n12_c23"),("crowd_run_1080p50","n0_c23"),
       ("crowd_run_1080p50","n12_c18"),("720p5994_stockholm_ter","n0_c14"),("720p50_shields_ter","n0_c34"),("ducks_take_off_420_720p50","n12_c18"),("720p50_parkrun_ter","n12_c18")]
cs=[None if x=="auto" else float(x) for x in (sys.argv[1] if len(sys.argv)>1 else "auto").split(",")]
for clip,f in cases:
    p=f"data/sweep/{clip}_{f}.mp4"
    if not os.path.exists(p):
        nz=int(f[1:f.index('_')]); crf=f.split('_c')[1]
        vf=["-vf",f"noise=c0s={nz}:c1s={nz}:c2s={nz}:allf=t"] if nz else []
        subprocess.run(["ffmpeg","-nostdin","-loglevel","error","-i",f"data/gt/{clip}.mkv",*vf,"-c:v","libx264","-crf",crf,"-pix_fmt","yuv420p",p],check=True)
    gts,_=sv.read_frames(f"data/gt/{clip}.mkv",20,4); fr,ri=sv.read_frames(p,20,4); gt=gts[4]
    st,_=sv.align_stack(fr,ri); raw=ev.psnr(gt,fr[ri])
    out=f"{clip[:16]:16s} {f:8s} raw {raw:6.2f}  mean {ev.psnr(gt,sv.merge_1x(st))-raw:+5.2f}"
    for c in cs: out+=f"  w{c} {ev.psnr(gt,sv.merge_wiener(st,c=c,sigma=sv.noise_sigma(sv.luma(fr[ri])),mask_pow=float(os.environ.get('MP','1'))))-raw:+5.2f}"
    out+=f"  meanw {np.mean([s['w'].mean() for s in st if s['i']!=ri]):.2f}"
    print(out,flush=True)
