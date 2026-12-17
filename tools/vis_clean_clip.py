import numpy as np,matplotlib,glob,csv,sys,os
matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from multiprocessing import Pool
os.chdir('/opt/nvme/qu.chen/01develop/LitePT')
F4=np.array([2,1,0,1,1,1,1,1,3]);COL=np.array([[0.9,0.25,0.2],[0.6,0.63,0.68],[0.25,0.55,0.95],[0.95,0.72,0.05]])
def lab(s): return np.where(s<0,0,F4[np.maximum(s,0)])
L=list(csv.DictReader(open('exp/results/noise_clean_log.csv')))
best={}
for r in L:
    if int(r['to_drivable'])>best.get(r['clip'],(-1,))[0]: best[r['clip']]=(int(r['to_drivable']),r)
def draw(item):
    clip,(n,r)=item
    p0=f"data/rt9/{r['split']}/{clip}/{r['frame']}";sp=p0.split('/')[-3];p1=p0.replace('data/rt9/','data/rt9_clean/')
    c=np.load(p0+'/coord.npy');a=np.load(p0+'/segment.npy').reshape(-1);b=np.load(p1+'/segment.npy').reshape(-1)
    ch=a!=b;R=40
    xc,yc=np.median(c[ch,0]),np.median(c[ch,1])
    zg=np.percentile(c[ch,2],50)
    fig,ax=plt.subplots(2,4,figsize=(22,9.5),dpi=80,gridspec_kw=dict(width_ratios=[1,1.6,1.6,1]))
    for i,(nm,s) in enumerate([('before',a),('after',b)]):
        g=lab(s)
        k=(np.abs(c[:,0])<R)&(np.abs(c[:,1])<R);o=np.argsort(c[k,2])
        A=ax[i,0];A.scatter(c[k][o,0],c[k][o,1],s=0.25,c=COL[g[k][o]],linewidths=0);A.set_aspect('equal');A.set_xlim(-R,R);A.set_ylim(-R,R)
        A.axvline(xc-1.5,color='k',lw=0.6,ls='--');A.axvline(xc+1.5,color='k',lw=0.6,ls='--')
        A.axhline(yc-1.5,color='m',lw=0.6,ls='--');A.axhline(yc+1.5,color='m',lw=0.6,ls='--')
        A.set_title(f'top view, {nm}',fontsize=10)
        m=(np.abs(c[:,0]-xc)<1.5)&(np.abs(c[:,1])<R);o=np.argsort(g[m]==3)
        A=ax[i,1];A.scatter(c[m][o,1],c[m][o,2],s=2,c=COL[g[m][o]],linewidths=0);A.set_ylim(zg-0.8,zg+2.5);A.set_xlim(-R,R)
        A.set_title(f'side view: 3 m strip x={xc:.1f}±1.5 m (black dashes), {nm}',fontsize=10);A.set_xlabel('y (m)');A.set_ylabel('z (m)')
        m=(np.abs(c[:,1]-yc)<1.5)&(np.abs(c[:,0])<R);o=np.argsort(g[m]==3)
        A=ax[i,2];A.scatter(c[m][o,0],c[m][o,2],s=2,c=COL[g[m][o]],linewidths=0);A.set_ylim(zg-0.8,zg+2.5);A.set_xlim(-R,R)
        A.set_title(f'front view / road slice: 3 m strip y={yc:.1f}±1.5 m (magenta dashes), {nm}',fontsize=10);A.set_xlabel('x (m)');A.set_ylabel('z (m)')
    A=ax[0,3];k=(np.abs(c[:,0])<R)&(np.abs(c[:,1])<R)
    A.scatter(c[k&~ch,0],c[k&~ch,1],s=0.2,c='#cccccc',linewidths=0);A.scatter(c[ch,0],c[ch,1],s=0.4,c='#d0208f',linewidths=0)
    A.set_aspect('equal');A.set_xlim(-R,R);A.set_ylim(-R,R);A.set_title('changed points (noise -> drivable)',fontsize=10)
    A=ax[1,3];A.axis('off')
    A.text(0,0.9,f"clip {clip[:8]} ({sp})\nframe {r['frame']}\n\nnoise before: {int(r['noise_before'])}\nnoise after:  {int(r['noise_after'])}\nchanged (noise->drivable): {int(r['to_drivable'])}\ncandidates kept as noise: {int(r['kept_noise_candidates'])}",va='top',fontsize=12,family='monospace')
    fig.legend(handles=[Patch(color=COL[k],label=n) for k,n in enumerate(['dynamic','static','drivable','noise'])]+[Patch(color='#d0208f',label='changed')],loc='lower center',ncol=5,frameon=False,fontsize=11)
    fig.suptitle(f"{clip[:8]} frame {r['frame']} ({sp}): frame of this clip with the most changes",fontsize=13)
    fig.tight_layout(rect=(0,0.03,1,0.97));fig.savefig(f"exp/vis4/clean_clips/{clip[:8]}.png");plt.close(fig)
    return clip[:8],sp,r['frame'],n
with Pool(20) as p: out=p.map(draw,sorted(best.items()))
with open('exp/vis4/clean_clips/index.csv','w') as f:
    f.write('clip,split,frame,changed_in_frame\n')
    for o in out: f.write(','.join(map(str,o))+'\n')
print(len(out))
