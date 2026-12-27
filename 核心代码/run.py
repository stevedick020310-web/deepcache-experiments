import os,time,json,random,statistics
from pathlib import Path
import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler
from DeepCache import DeepCacheSDHelper
from adaptive import Budget
from PIL import Image
import numpy as np
from skimage.metrics import structural_similarity,peak_signal_noise_ratio
os.environ['TORCH_HOME']=str(Path('weights').resolve())
import lpips
out=Path('runs')
out.mkdir(exist_ok=True)
subjects='a kingfisher diving into water|a florist arranging tulips|a steam train crossing a viaduct|a lighthouse on a cliff|a silver robot playing chess|a bowl of ramen with eggs|a fox sleeping under a tree|a glass greenhouse in snow|a sailboat on a lake|a violin beside a candle'.split('|')
styles='documentary photograph|watercolor on paper|cinematic still at sunset|intricate ink illustration|clay miniature diorama|impressionist oil painting|vintage travel poster|pixel art|wide angle photograph at dawn|surreal pastel collage'.split('|')
prompts=['a mountain village','a corgi on a rug','a blue racing car','a chef baking bread','a ceramic teapot','a futuristic city skyline','a butterfly on lavender','a canyon waterfall']+[s+', '+t for t in styles for s in subjects]
assert len(set(prompts))==108
Path('prompts.json').write_text(json.dumps(prompts,indent=2))
p=StableDiffusionPipeline.from_pretrained('../dc-model',torch_dtype=torch.float16,variant='fp16',safety_checker=None,feature_extractor=None,local_files_only=True).to('cuda')
p.scheduler=DDIMScheduler.from_config(p.scheduler.config)
p.set_progress_bar_config(disable=True)
metric=lpips.LPIPS(net='squeeze').eval().cuda()
def tensor(a):
    return torch.tensor(a,device='cuda').permute(2,0,1)[None].float()/127.5-1

@torch.no_grad()
def run(i,m,warm=False):
    stem=out/f'{i:03}_{m}'
    meta=stem.with_suffix('.json')
    if not warm and meta.exists():return json.loads(meta.read_text())
    seed=26000+i
    h=DeepCacheSDHelper(pipe=p)
    policy=Budget(float(m[1:])/100 if m.startswith('a') else 999)
    changes=[]
    prev=None
    def decide(module,args):
        nonlocal prev
        x=args[0][0].float()
        d=0 if prev is None else ((x-prev).norm()/prev.norm().clamp_min(1e-6)).item()
        prev=x
        full=policy.update(len(changes),d)
        changes.append(d)
        h.params['skip_mode']='uniform' if full else 'reuse'
    dynamic=m.startswith('a') or m=='guard'
    if m!='ref':
        h.set_params(cache_interval=1 if dynamic else int(m[1:]),cache_branch_id=0)
        h.enable()
        if dynamic: hook=p.unet.register_forward_pre_hook(decide)
    gen=torch.Generator('cuda').manual_seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    im=p(prompts[i],generator=gen,num_inference_steps=50,height=512,width=512,guidance_scale=7.5).images[0]
    torch.cuda.synchronize()
    seconds=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated()/2**20
    if dynamic:
        hook.remove()
        assert len(changes)==50 and len(policy.steps)==17
    if m!='ref':h.disable()
    if warm:return
    im.save(stem.with_suffix('.png'))
    steps=policy.steps if dynamic else list(range(0,50,1 if m=='ref' else int(m[1:])))
    row=dict(i=i,method=m,seed=seed,prompt=prompts[i],seconds=seconds,MiB=peak,steps=steps,changes=changes)
    if m!='ref':
        a=np.array(Image.open(out/f'{i:03}_ref.png'))
        b=np.array(im)
        row.update(psnr=peak_signal_noise_ratio(a,b,data_range=255),ssim=structural_similarity(a,b,channel_axis=2,data_range=255),lpips=metric(tensor(a),tensor(b)).item())
    stem.with_suffix('.tmp').write_text(json.dumps(row))
    stem.with_suffix('.tmp').replace(meta)
    print(i,m,round(seconds,3),steps if dynamic else '',flush=True)
    return row

for m in ['ref','d3','a10']:run(0,m,True)
grid=['a2','a3','a4','a5','a6','a10','a14','a18']
for i in range(8):
    for m in ['ref','d2','d3','d4','d5','guard']+grid:run(i,m)
scores={m:statistics.mean(run(i,m)['lpips'] for i in range(8)) for m in grid}
best=min(scores,key=scores.get)
Path('selection.json').write_text(json.dumps(dict(scores=scores,best=best),indent=2))
print(scores,best)
for i in range(8,108):
    methods=['ref','d3',best]
    random.Random(i).shuffle(methods)
    # Allow randomized timing order by generating reference first when needed.
    methods.remove('ref')
    for m in ['ref']+methods:run(i,m)

