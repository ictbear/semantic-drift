from pathlib import Path
import csv, json, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

base = Path(__file__).resolve().parents[1]
source = base / "data"
out = base / "results"
out.mkdir(exist_ok=True)
models = ("Gemini", "NLLB", "Doubao", "DeepSeek")
data = {m: {} for m in models}
orig = {m: {} for m in models}
ex = {m: set() for m in models}

def read_csv(name):
    with (source / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def font(bold, size):
    for family in (("arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("arial.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)

corpus = read_csv("corpus.csv")
ref = {row["passage_id"]: row["original"] for row in corpus}
assert len(ref) == len(corpus) == 120
for row in read_csv("sources_by_model.csv"):
    texts = orig[row["model"]]
    assert row["passage_id"] not in texts
    texts[row["passage_id"]] = row["original"]
assert orig["DeepSeek"] == ref
excluded = {r["record_id"] for r in read_csv("review.csv") if r["excluded"] == "1"}
seen = set()
expected = {(k,r,n) for k in ref for r in "ABC" for n in range(1,16)}
for m in models:
    assert orig[m].keys() == ref.keys()
    with (source / (m + ".jsonl")).open(encoding="utf8") as records:
        for line in records:
            row = json.loads(line)
            k,r,n = key = row["passage_id"],row["path"],row["round"]
            uid = row["record_id"]
            assert uid == f"{m}-{k}-{r}-{n:02}" and row["model"] == m and uid not in seen
            seen.add(uid)
            score = row["semantic_equivalence_score"]
            drift = row["semantic_drift_score"]
            assert score in range(1,6) and drift == 5-score and row["back_translation"] and row["reason"]
            data[m][key] = drift
            assert row["excluded"] == (uid in excluded)
            if uid in excluded:
                ex[m].add(key)
    assert set(data[m]) == expected
assert excluded <= seen and len(excluded) == 401
stats={}
for k in data:
    for r in ('All','A','B','C'):
        for n in range(1,16):
            vals=[v for key,v in data[k].items() if key[2]==n and (r=='All' or key[1]==r) and key not in ex[k]]
            stats[k,r,n]=(len(vals),np.mean(vals),np.mean(np.array(vals)>=2))
    vals=[v for key,v in data[k].items() if key not in ex[k]]
    print(k,len(vals),np.mean(vals),np.mean(np.array(vals)>=2),[stats[k,'All',n] for n in [1,15]])
with (out/'round_statistics.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f);w.writerow(('model','path','round','n','mean_drift','drift_ge_2_rate'))
    w.writerows([(*key,*value) for key,value in stats.items()])
keys=[k for k in sorted(ref) if all(o[k]==ref[k] for o in orig.values())]
complete=[k for k in keys if all((k,r,15) not in ex[m] for m in data for r in 'ABC')]
X=np.array([[[data[m][k,r,15] for r in 'ABC'] for m in data] for k in complete],dtype=float)
N,A,B=X.shape
print('ANOVA',len(keys),N)
print('means',X.mean(axis=0))
def contrasts(size):
    return np.linalg.qr(np.column_stack((np.ones(size),np.eye(size)[:,:size-1])))[0][:,1:]
Q=contrasts(A);R=contrasts(B)
anova=[]
for name,z in [('Model',X.mean(axis=2)@Q),('Path',X.mean(axis=1)@R),
               ('Model × path',np.einsum('nia,ij,ak->njk',X,Q,R).reshape(N,-1))]:
    d=z.shape[1];cov=np.cov(z,rowvar=False)
    eps=np.trace(cov)**2/(d*np.sum(cov**2))
    ss=N*np.sum(z.mean(axis=0)**2)
    err=np.sum((z-z.mean(axis=0))**2)
    f=ss/err*(N-1);df1=d*eps;df2=d*(N-1)*eps
    # The F upper tail is a beta lower tail. Its Chernoff bound certifies p < .001.
    x=df2/(df2+df1*f); a=df2/2; b=df1/2; center=a/(a+b)
    log_bound=a*math.log(x/center)+b*math.log((1-x)/(1-center))
    assert x<center and log_bound<math.log(.001)
    anova.append((name,eps,df1,df2,f,'<.001',ss/(ss+err)))
print(anova)
with (out/'round15_anova.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f);w.writerow(('effect','GG epsilon','df1','df2','F','p','partial eta squared'))
    w.writerows(anova)

colors={'Gemini':'#168168','NLLB':'#b7472b','Doubao':'#8857b3','DeepSeek':'#2561b8'}
for metric,name in [(1,'Mean semantic drift'),(2,'Marked drift rate')]:
    im=Image.new('RGB',(1600,1140),'white');d=ImageDraw.Draw(im)
    def tx(x,y,s,z=25,c='#24334c',anchor='la',bold=False):
        d.text((x,y),s,font=font(bold,z),fill=c,anchor=anchor)
    tx(72,37,name+' by back-translation round',45,bold=True)
    tx(74,105,'Round 0 = original text (zero drift) · marked drift = score ≥ 2',24,'#526377')
    for i,(k,c) in enumerate(colors.items()):
        x=75+250*i;d.line((x,171,x+41,171),fill=c,width=5);tx(x+54,171,k,24,anchor='lm')
    for i,(r,title) in enumerate(zip(('All','A','B','C'),('All paths','English–Chinese–English','English–German–English','English–Japanese–English'))):
        left=75+(i%2)*780;top=237+(i//2)*433
        tx(left,top,title,27,bold=True)
        x0,x1=left+69,left+680
        low=max(stats[k,r,n][metric] for k in colors if k!='NLLB' for n in range(1,16))
        high=min(stats['NLLB',r,n][metric] for n in range(1,16))
        if metric==1: ranges=((0,math.ceil(low*5)/5),(math.floor(high*5)/5,4))
        else: ranges=((0,math.ceil(low*10)/10),(math.floor(high*10)/10,1))
        assert ranges[0][1]<ranges[1][0]
        tx(x0,top+39,f'Axis gap: {ranges[0][1]:.0%}–{ranges[1][0]:.0%}' if metric==2 else f'Axis gap: {ranges[0][1]:.1f}–{ranges[1][0]:.1f}',19,'#526377')
        for (lo,hi),yt,yb,models in [(ranges[1],top+72,top+161,['NLLB']),(ranges[0],top+193,top+342,['Gemini','Doubao','DeepSeek'])]:
            yp=lambda v:yb-(v-lo)/(hi-lo)*(yb-yt)
            xp=lambda n:x0+n*(x1-x0)/15
            for j in range(3):
                v=lo+(hi-lo)*j/2;y=yp(v)
                d.line((x0,y,x1,y),fill='#dce5ed',width=2);tx(x0-10,y,f'{v:.0%}' if metric==2 else f'{v:.2f}',18,anchor='rm')
            d.line((x0,yt,x0,yb),fill='#8a99aa',width=2)
            for k in models:
                start=stats[k,r,1][metric]
                pts=[(xp(n),yp(stats[k,r,n][metric])) for n in range(1,16)]
                pts.insert(0,(xp(lo/start),yp(lo)) if k=='NLLB' else (xp(0),yp(0)))
                d.line(pts,fill=colors[k],width=4)
                for x,y in (pts[1:] if k=='NLLB' else pts):
                    d.ellipse((x-3,y-3,x+3,y+3),fill=colors[k])
            if lo==0:
                start=stats['NLLB',r,1][metric]
                d.line((xp(0),yp(0),xp(hi/start),yp(hi)),fill=colors['NLLB'],width=3)
                d.ellipse((xp(0)-5,yp(0)-5,xp(0)+5,yp(0)+5),outline=colors['NLLB'],width=2)
        for y in (top+171,top+183):d.line((x0-8,y+5,x0+8,y-5),fill='#526377',width=3)
        for n in (0,1,3,5,7,9,11,13,15):tx(xp(n),top+356,str(n),19,anchor='mt')
        tx((x0+x1)/2,top+389,'Round',20,anchor='mt')
    im.save(out/f'figure_{metric}.png')
