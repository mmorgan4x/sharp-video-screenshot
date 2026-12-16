"""Where does multi-frame merging help? Sweep H.264 CRF (with/without sensor noise)
and report raw vs merged vs oracle-flow PSNR for one frame of a few clips."""
import os, subprocess, sys, numpy as np
import sharpvid as sv, eval as ev
clips = sys.argv[1].split(",") if len(sys.argv) > 1 else ["720p5994_stockholm_ter", "Johnny_1280x720_60", "720p50_shields_ter"]
t, r = 20, 4
METHOD = os.environ.get("METHOD", "wiener")
os.makedirs("data/sweep", exist_ok=True)
print(f"{'clip':24s} {'noise':>5s} {'crf':>4s} {'kbps':>6s} {'raw':>6s} {'ours':>6s} {'gain':>5s} {'oracle':>6s}")
for clip in clips:
    gts, _ = sv.read_frames(f"data/gt/{clip}.mkv", t, r); gt = gts[r]
    for nz in (0, 12):
        for crf in (14, 18, 23, 28, 34):
            out = f"data/sweep/{clip}_n{nz}_c{crf}.mp4"
            if not os.path.exists(out):
                vf = ["-vf", f"noise=c0s={nz}:c1s={nz}:c2s={nz}:allf=t"] if nz else []
                subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", f"data/gt/{clip}.mkv", *vf,
                                "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", out], check=True)
            kbps = os.path.getsize(out) * 8 / 1000 / (40 / 50)
            frames, ri = sv.read_frames(out, t, r)
            ours, _ = sv.enhance(frames, ri, 1, sharpen=0, method=METHOD)
            gy = sv.luma(gt)
            orc = np.mean([sv.warp(f, sv.flow(gy, sv.luma(g))) for g, f in zip(gts, frames)], axis=0)
            pr, po, pq = ev.psnr(gt, frames[ri]), ev.psnr(gt, ours), ev.psnr(gt, orc)
            print(f"{clip[:24]:24s} {nz:5d} {crf:4d} {kbps:6.0f} {pr:6.2f} {po:6.2f} {po-pr:+5.2f} {pq:6.2f}", flush=True)
