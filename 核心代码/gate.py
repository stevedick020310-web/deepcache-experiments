import json,statistics
from pathlib import Path
from adaptive import Budget

root=Path('stage')
ids=[8+10*s+(s+k)%10 for s in range(10) for k in (0,3,6)]
grid={'p1':[.016,.025,.045],'p2':[.018,.032,.060],'p3':[.022,.036,.075],'p4':[.024,.045,.085]}
def read(i,m):
    folder=Path('runs') if m in ('ref','d3','a2') else root
    return json.loads((folder/f'{i:03}_{m}.json').read_text())

class Gate(Budget):
    def __init__(self,m,fixed):
        super().__init__(0)
        self.m,self.fixed=m,fixed
    def update(self,i,d):
        # 固定对照只读取预先确定的步号，不使用当前样本漂移
        if self.m=='fixed':
            if i in self.fixed:
                self.steps.append(i)
                return True
            return False
        # 阶段切换时保留上次刷新以来的累计量
        self.threshold=grid[self.m][(i>=15)+(i>=35)]
        return super().update(i,d)

def lock(name,obj):
    f=root/name
    if f.exists():assert json.loads(f.read_text())==obj
    else:f.write_text(json.dumps(obj,indent=2))

def choose():
    scores={m:statistics.mean(read(i,m)['lpips'] for i in range(8)) for m in grid}
    best=min(scores,key=scores.get)
    # 取调参集上与其余序列总绝对距离最小的实际序列
    seq=[read(i,best)['steps'] for i in range(8)]
    fixed=min(seq,key=lambda a:sum(abs(x-y) for b in seq for x,y in zip(a,b)))
    lock('choice.json',dict(scores=scores,best=best,fixed=fixed))
    return best,fixed
