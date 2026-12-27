from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
root=Path('runs')
figs=Path('figures')
figs.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
blue,red,green='#245493','#BF512D','#087F75'
def save(f,name):
    for ext in ['png','pdf']:
        f.savefig(figs/(name+'.'+ext),bbox_inches='tight',dpi=260)
    plt.close(f)
f,ax=plt.subplots(figsize=(10,3.4))
ax.axis('off')
ax.set(xlim=(0,10),ylim=(0,4))
def box(x,y,label,c):
    ax.text(x,y,label,ha='center',va='center',color=c,bbox=dict(boxstyle='round,pad=.5',facecolor=c+'10',edgecolor=c))
def arrow(x,y,u,v,c):
    ax.annotate('',xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',color=c,lw=1.4))
box(.65,2,'Latent $x_i$',blue)
box(2.55,2,'Relative drift\n+ accumulation',blue)
box(4.65,2,'Budget gate\n17 / 50',blue)
box(6.9,3,'Deep blocks\nwrite cache',red)
box(6.9,1,'Cached features\nread cache',green)
box(9,2,'Shallow exit\nnoise estimate',blue)
arrow(1.17,2,1.63,2,blue)
arrow(3.49,2,3.89,2,blue)
for y,c in [(3,red),(1,green)]:
    arrow(5.36,2,6,y,c)
    arrow(7.8,y,8.12,2,c)
arrow(.65,2.38,.65,3.75,blue)
arrow(.65,3.75,9,3.75,blue)
arrow(9,3.75,9,2.42,blue)
ax.text(3.5,3.84,'Current shallow features',ha='center',color=blue)
ax.text(4.6,.12,'DDIM update feeds the next latent back to the gate',ha='center')
save(f,'architecture')
best=json.loads(Path('selection.json').read_text())['best']
df=pd.DataFrame(json.loads(p.read_text()) for p in root.glob('*.json'))
assert len(df)==412 and not df.duplicated(['i','method']).any()
for r in df.itertuples():
    with Image.open(root/f'{r.i:03}_{r.method}.png') as im:
        assert im.size==(512,512)
        im.verify()
    if r.method.startswith('a') or r.method=='guard':
        from adaptive import Budget
        b=Budget(999 if r.method=='guard' else int(r.method[1:])/100)
        for k,d in enumerate(r.changes):b.update(k,d)
        assert b.steps==r.steps and len(b.steps)==17
df['split']=np.where(df.i<8,'dev','test')
df['speedup']=df.i.map(df[df.method=='ref'].set_index('i').seconds)/df.seconds
df['full']=df.steps.str.len()
df.sort_values(['i','method']).to_csv('metrics.csv',index=False)
cols=['seconds','psnr','ssim','lpips']
assert np.isfinite(df[df.method!='ref'][cols]).all().all()
s=df.groupby(['split','method'])[cols+['MiB','full']].mean()
s['n']=df.groupby(['split','method']).size()
s['speedup']=[s.loc[(sp,'ref'),'seconds']/t for (sp,m),t in s.seconds.items()]
s.to_csv('summary.csv')
print(s.round(4).to_string())
test=df[df.i>=8]
assert test.prompt.nunique()==100 and set(test.method)=={'ref','d3',best}
a,d=[test[test.method==m].set_index('i').sort_index() for m in [best,'d3']]
delta=a[cols]-d[cols]
rng=np.random.default_rng(5060)
ci=pd.DataFrame(np.percentile(delta.values[rng.integers(100,size=(10000,100))].mean(1),[2.5,97.5],axis=0).T,index=cols,columns=['low','high'])
ci['mean']=delta.mean()
ci['wins']=(delta*[ -1,1,1,-1]>0).sum()
ci.to_csv('paired.csv')
print(ci,'schedules',a.steps.map(tuple).nunique())
f,axes=plt.subplots(1,3,figsize=(11,3),layout='constrained')
dev=s.loc['dev']
for ax,prefix,x,title,c in zip(axes,'da',[[2,3,4,5],[2,3,4,5,6,10,14,18]],['Fixed interval','Drift threshold'],[blue,red]):
    z=dev.loc[[prefix+str(i) for i in x]]
    ax.plot(np.array(x)/(100 if prefix=='a' else 1),z.lpips,'o-',color=c)
    ax.set(xlabel=title,ylabel='Dev LPIPS')
    ax.grid(alpha=.2)
    if prefix=='a':ax.axhline(dev.loc['guard','lpips'],ls=':',color=green,label='No drift');ax.legend()
for data,label,c in [(a,'Adaptive',red),(d,'DeepCache',blue)]:
    axes[2].plot(np.arange(50),np.bincount(np.concatenate(data.steps.tolist()),minlength=50)/100,label=label,color=c,lw=1.2)
axes[2].set(xlabel='DDIM step',ylabel='Test refresh frequency')
axes[2].legend(fontsize=8)
save(f,'curves')
f,ax=plt.subplots(3,4,figsize=(9,7))
for j,i in enumerate(delta.lpips.sort_values().index[[0,49,-1]]):
    imgs=[np.array(Image.open(root/f'{i:03}_{m}.png')) for m in ['ref','d3',best]]
    err=np.abs(np.float32(imgs[2])-imgs[0]).mean(2)
    for k,img in enumerate(imgs+[err]):
        b=ax[j,k]
        b.imshow(img,cmap='inferno',vmin=0,vmax=255)
        b.set(xticks=[],yticks=[])
        if not j:b.set_title(['SD 1.5','DeepCache','Adaptive','Adaptive MAE'][k])
        if not k:b.set_ylabel(f'ID {i:03}')
        if k in (1,2):b.set_xlabel(f'LPIPS {[d,a][k-1].loc[i,"lpips"]:.3f}')
f.tight_layout()
save(f,'comparison')


