"""Per clip: height of points changed by tools/clean_noise_ground.py vs the Drivable road of the
other frames at the same place, in clip (lio_map) coordinates."""
import numpy as np,glob,sys,os
from scipy.spatial import cKDTree
from multiprocessing import Pool
os.chdir('/opt/nvme/qu.chen/01develop/LitePT')
def run(clip):
    F={}
    for sp in ['train','val_frame','test_clip']:
        for f in glob.glob(f'data/rt9/{sp}/{clip}/*'):
            c=np.load(f+'/coord.npy').astype(np.float64);T=np.load(f+'/pose.npy').astype(np.float64)
            a=np.load(f+'/segment.npy').reshape(-1);b=np.load(f.replace('data/rt9/','data/rt9_clean/')+'/segment.npy').reshape(-1)
            F[int(f[-4:])]=(c@T[:3,:3].T+T[:3,3],a,b)
    ref=np.concatenate([w[a==0] for w,a,b in F.values()]);rf=np.concatenate([np.full((a==0).sum(),k) for k,(w,a,b) in F.items()])
    tree=cKDTree(ref[:,:2]);dz=[];dd=[]
    for k,(w,a,b) in F.items():
        for sel,out,st in [(a!=b,dz,10),(a==0,dd,60)]:
            p=w[sel][::st]
            if len(p)==0: continue
            for q,ii in zip(p,tree.query_ball_point(p[:,:2],r=0.3)):
                ii=np.asarray(ii,int);ii=ii[rf[ii]!=k]
                if len(ii): out.append(q[2]-np.median(ref[ii,2]))
    dz=np.array(dz);dd=np.array(dd)
    f=lambda x:np.round(np.percentile(x,[5,50,95])*100,1) if len(x) else '-'
    return clip[:8],len(dz),f(dz),(np.abs(dz)<=0.10).mean()*100 if len(dz) else 0,f(dd)
clips=sorted({os.path.basename(d) for sp in ['train','test_clip'] for d in glob.glob(f'data/rt9/{sp}/*')})
with Pool(40) as p: R=p.map(run,clips)
R.sort(key=lambda r:-r[1])
print('clip  n_sampled  changed_dz(p5/50/95 cm)  %within±10cm   drivable_dz(p5/50/95)')
for r in R: print(r[0],r[1],r[2],'%.0f%%'%r[3],r[4])
