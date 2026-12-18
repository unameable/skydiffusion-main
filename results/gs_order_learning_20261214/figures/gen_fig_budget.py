"""Rebuild the matched-budget figure and secondary paired spoilage intervals."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
dir=Path(__file__).resolve().parent
src=dir.parent/'union/confirm'
def read(name):
    with (src/(name+'.csv')).open() as f:return list(csv.DictReader(f))
per=read('per_image')
s={r['method']:r for r in read('summary') if r['area']=='both'}
order=['zncc','height','margin','E','D','A']
names=['图像匹配增益','高斯中心高度','高度置信度差','去除邻居信息 (E)','加入联动增强 (D)','完整邻居信息 (A)']
y=np.arange(len(names))[::-1]
colors=['#A3B6C6']*3+['#557689','#2A807D','#CF512E']
ink='#203542'; muted='#4C6473'
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':9,'axes.unicode_minus':False,
    'text.color':ink,'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':ink,
    'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300,'axes.spines.top':False,
    'axes.spines.left':False,'axes.spines.right':False,'axes.edgecolor':'#CBD6DC'})
fig,(a,b)=plt.subplots(1,2,figsize=(8.55,3.98),gridspec_kw={'width_ratios':[.96,1.15]})
fig.subplots_adjust(left=.21,bottom=.245,top=.766,right=.974,wspace=.165)
fig.text(.018,.928,'等量移动高斯后的几何误差',fontsize=13,weight='bold')
fig.text(.018,.855,'WHU-OMVS   /   Area2 与 Area3 各 40 组新视角   /   各策略逐图移动数量相同，合计 1,186 颗',fontsize=8.65,color=muted)
for ax,title in zip([a,b],['(a)  原本正确、试移后超出容差的像素','(b)  主导高斯高度 MAE 相对原图的变化']):
    ax.set_title(title,loc='left',fontsize=9.4,pad=10,weight='bold')
    ax.set_ylim(-.6,5.6)
    ax.grid(axis='x',linewidth=.6,color='#E2E9EE',zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both',length=0,pad=5,labelsize=8.5)
a.set_yticks(y,names)
a.set_xlim(0,2070);a.set_xticks([0,500,1000,1500,2000])
b.set_yticks([]);b.set_xlim(-2,1.9);b.set_xticks([-2,-1,0,1])
a.set_xlabel('误改像素数（越少越好）',labelpad=6,fontsize=8.7)
b.set_xlabel('高度误差变化（× 0.001 场景单位，负值为改善）',labelpad=6,fontsize=8.7)
b.axvline(0,color='#495F6B',lw=1.05,zorder=1)
for j,m in enumerate(order):
    r=s[m]
    v=int(r['spoiled'])
    a.barh(y[j],v,height=.56,color=colors[j])
    a.text(v+35,y[j],f'{v:,}',va='center',fontsize=8.5,weight='bold' if m=='A' else 'normal')
    x,lo,hi=np.array([float(r[k+'vs_orig_height_mae']) for k in ['','lo_','hi_']])*1000
    b.errorbar(x,y[j],xerr=[[x-lo],[hi-x]],fmt='D' if m=='A' else 'o',capsize=3.4,ms=5.5,color=colors[j],elinewidth=1.9,capthick=1.3)
    b.text(x,y[j]+.19,f'{x:+.3f}',va='bottom',ha='center',fontsize=7.6,weight='bold' if m=='A' else 'normal')
fig.text(.019,.063,'容差为 1.5625 个场景单位。左图分母为 533,071 个原本正确的像素。右图误差线为按区域分层、按图配对重采样的 95% 区间。',fontsize=7.8,color=muted)
for ext in ['pdf','png']:fig.savefig(dir/('fig_budget.'+ext),bbox_inches='tight',pad_inches=.12)
fig.savefig(dir/'preview.png',dpi=135,bbox_inches='tight',pad_inches=.12)
plt.close(fig)
rng=np.random.default_rng(20261214)
draw=np.hstack([rng.integers(i,i+40,size=(2000,40)) for i in (0,40)])
def col(m,k):return np.array([float(r[k]) for r in per if r['method']==m])
rows=[]
for m in order[:-1]:
    ac,bc=col('A','spoiled'),col(m,'spoiled')
    rel=1-ac[draw].sum(1)/bc[draw].sum(1)
    lo,hi=np.quantile(rel,[.025,.975])
    delta=col('A','height_mae')-col(m,'height_mae')
    rows.append(dict(vs=m,relative_reduction=1-ac.sum()/bc.sum(),low=lo,high=hi,
                     less_spoiled=int(sum(ac<bc)),same_spoiled=int(sum(ac==bc)),
                     more_spoiled=int(sum(ac>bc)),mae_better=int(sum(delta<0)),mae_tie=int(sum(delta==0)),mae_worse=int(sum(delta>0))))
with (src/'paired_spoilage.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('Images with at least one candidate:',sum(col('A','moved')>0))
print('A vs orig wins,ties,losses',[(np.sign(col('A','height_mae')-col('orig','height_mae'))==x).sum() for x in [-1,0,1]])
