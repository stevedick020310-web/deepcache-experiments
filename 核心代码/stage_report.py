from gate import *
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
best,fixed=choose()
ms=['ref','d3','a2','fixed',best]
labels=['SD 1.5','Interval 3','Drift','Fixed pattern','Stage']
dev=[read(i,m) for m in grid for i in range(8)]
test=[read(i,m) for i in ids for m in ms]
assert len(set(ids))==30
for x in [(np.array(ids)-8)//10,(np.array(ids)-8)%10]:assert all(np.bincount(x)==3)
for r in dev+test:
    m,i=r['method'],r['i']
    assert r['seed']==26000+i and r['prompt']==read(i,'ref')['prompt']
    assert len(r['steps'])==(50 if m=='ref' else 17)
    if m in grid or m=='fixed':
        g=Gate(m,fixed)
        assert len(r['changes'])==50
        for k,d in enumerate(r['changes']):g.update(k,d)
        assert g.steps==r['steps']
    with Image.open((root if m in grid or m=='fixed' else Path('runs'))/f'{i:03}_{m}.png') as im:
        assert im.size==(512,512)
        im.verify()
df=pd.DataFrame(dev+test)
df['full']=df.steps.str.len()
df['speedup']=[read(i,'ref')['seconds']/t for i,t in zip(df.i,df.seconds)]
df.to_csv(root/'detail.csv',index=False)
cols=['seconds','psnr','ssim','lpips']
assert np.isfinite(df[df.method!='ref'][cols]).all().all()
s=df.groupby('method')[cols+['full']].mean()
s.loc[best]=df[(df.i>=8)&(df.method==best)][cols+['full']].mean()
s=s.loc[ms]
s['speedup']=s.seconds.ref/s.seconds
s.to_csv(root/'subset.csv')
t=df[df.i<8].groupby('method')[cols].mean()
t.to_csv(root/'tune.csv')
print(t,s,sep='\n')
data={m:df[(df.i>=8)&(df.method==m)].set_index('i') for m in ms}
rng=np.random.default_rng(42)
pairs=[]
for m in ms[1:-1]:
    diff=data[best][cols]-data[m][cols]
    lo,hi=np.percentile(diff.values[rng.integers(30,size=(10000,30))].mean(1),[2.5,97.5],axis=0)
    for j,c in enumerate(cols):pairs.append([m,c,diff[c].mean(),lo[j],hi[j],sum(diff[c]*(1 if j in (0,3) else -1)<0)])
pd.DataFrame(pairs,columns=['baseline','metric','delta','low','high','wins']).to_csv(root/'paired30.csv',index=False)
print('patterns',data[best].steps.map(tuple).nunique())
fig=root/'figures'
fig.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Serif','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def save(f,n):
    for ext in ['png','pdf']:f.savefig(fig/f'{n}.{ext}',dpi=320,bbox_inches='tight')
    plt.close(f)
colors=['#305586','#00907D','#8b629c','#c44a22']
f,(a,b)=plt.subplots(2,1,figsize=(8,4.6),layout='constrained')
for l,h,c in zip([0,15,35],[15,35,50],colors):
    a.axvspan(l-.5,h-.5,color=c,alpha=.08)
    a.text((l+h)/2-1,.058,f'$τ$ = {grid[best][[0,15,35].index(l)]}',ha='center')
for m in ['a2',best]:
    x=np.array(data[m].changes.tolist())
    a.plot(x.mean(0),color=colors[ms.index(m)-1],label=labels[ms.index(m)])
a.set(xlim=(-.5,49.5),ylabel='Mean relative drift')
a.legend(loc='upper left',bbox_to_anchor=(0,.77))
z=np.array([np.bincount(np.concatenate(data[m].steps.tolist()),minlength=50)/30 for m in ms[1:]])
b.imshow(z,aspect='auto',cmap='Blues',vmin=0,vmax=1)
b.set(yticks=range(4),yticklabels=labels[1:],xlabel='DDIM step   /   white = 0%, dark blue = 100% refresh')
save(f,'schedule')
f,(a,b)=plt.subplots(1,2,figsize=(9,3.4),layout='constrained')
for m,l,c in zip(ms[1:],labels[1:],colors):
    a.scatter(s.speedup[m],s.lpips[m],label=l,color=c,s=65)
a.set(xlabel='Speedup over SD 1.5',ylabel='LPIPS (lower is better)')
a.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.22),ncol=2)
a.grid(alpha=.2)
b.bar(t.index,t.lpips,color=[colors[-1] if m==best else colors[0] for m in t.index])
b.set(ylabel='Dev LPIPS',xlabel='Threshold candidates (8 prompts)')
save(f,'tradeoff')
rank=(data[best].lpips-data['d3'].lpips).sort_values()
cases=rank.index[[0,14,-1]]
print(rank.loc[cases])
f,axs=plt.subplots(3,5,figsize=(10,6.6),layout='constrained')
for j,i in enumerate(cases):
    for k,m in enumerate(ms):
        a=axs[j,k]
        a.imshow(Image.open((root if k>=3 else Path('runs'))/f'{i:03}_{m}.png'))
        a.set(xticks=[],yticks=[])
        if j==0:a.set_title(labels[k])
        if k:a.set_xlabel(f'LPIPS {data[m].lpips[i]:.3f}')
        else:a.set_ylabel(f'ID {i:03}')
save(f,'examples')
f,a=plt.subplots(figsize=(10,2.8))
a.axis('off')
def node(x,y,msg,c):
    a.text(x,y,msg,ha='center',va='center',color=c,bbox=dict(boxstyle='round,pad=.55',fc=c+'0f',ec=c))
def arrow(x,y,u,v):
    a.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='-|>',color='#465264'))
node(.08,.5,'Latent $x_i$\nDDIM step $i$',colors[0])
node(.29,.76,'Relative L2\naccumulate',colors[1])
node(.29,.24,'Stage threshold\n0–14 / 15–34 / 35–49',colors[2])
node(.505,.5,'Refresh gate\n17 of 50',colors[0])
node(.72,.76,'Deep blocks\nupdate cache',colors[-1])
node(.72,.24,'Reuse cache',colors[1])
node(.93,.5,'Shallow exit\nnoise estimate',colors[0])
for y in [.24,.76]:
    arrow(.15,.5,.198,y)
    arrow(.385,y,.436,.5)
    arrow(.58,.5,.64,y)
    arrow(.8,y,.85,.5)
arrow(.08,.65,.08,.98)
arrow(.08,.98,.93,.98)
arrow(.93,.98,.93,.65)
a.text(.5,1,'Current shallow features',ha='center')
save(f,'architecture')
