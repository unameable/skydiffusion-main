"""Paper figures for the frozen 80-scene comparison, using saved data only."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import csv
import matplotlib.font_manager as fm

dest=Path(__file__).resolve().parent
root=dest.parent
out=root/'comparison'
label= root.parent/'gs_pair_rank_20261214'/'replica'/'cache'
font=fm.FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name()
ink,muted='#173248','#476071'
blue,orange='#0072B2','#CD5528'
plt.rcParams.update({'font.family':font,'font.size':9,'pdf.fonttype':42,'axes.unicode_minus':False,
                     'axes.labelcolor':ink,'text.color':ink,'xtick.color':muted,'ytick.color':muted,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b7c4cc'})
def records(name):
    with (out/(name+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))
def save(fig,name):
    for ext,dpi in [('pdf',300),('png',300)]:
        fig.savefig(dest/('fig_'+name+'.'+ext),bbox_inches='tight',pad_inches=.14,dpi=dpi)
    fig.savefig(dest/('preview_'+name+'.png'),bbox_inches='tight',pad_inches=.14,dpi=120)
    plt.close(fig)
def cases():
    rows=[r for r in records('per_image') if r['method']=='seven']
    group=[min(rows,key=lambda r:float(r['d_mae'])),max(rows,key=lambda r:float(r['d_mae'])),
           next(r for r in rows if int(r['moved'])==0)]
    fig,axs=plt.subplots(3,3,figsize=(9,5.7))
    fig.subplots_adjust(left=.135,right=.992,bottom=.145,top=.907,wspace=.07,hspace=.20)
    for j,title in enumerate(['融合后的 BEV','被检查的高斯','像素高度误差变化']):
        axs[0,j].set_title(title,pad=8,fontsize=10,fontweight='bold')
    for i,(title,r) in enumerate(zip(['改善最大','变差最大','保留原位'],group)):
        sid=r['sid']
        with np.load(out/'predictions'/(sid+'.npz')) as a:
            img=a['final'][2].transpose(1,2,0)
            h=a['height']
            ids=a['ids'][a['chosen']]
            shifts=a['delta'][2,ids]
            p=a['pixels'][a['chosen']]
        with np.load(label/r['group']/(sid+'_label.npz')) as l:
            err=abs(h[0]-l['full'])-abs(h[2]-l['full'])
            err=np.where(l['validfull']&(l['full']>=700)&(l['full']<=850),err,0)
        ax,b,c=axs[i]
        ax.imshow(img.clip(0,1),interpolation='nearest')
        ax.text(-.05,.71,title,transform=ax.transAxes,ha='right',fontweight='bold',fontsize=10)
        ax.text(-.05,.49,sid,transform=ax.transAxes,ha='right',color=muted,fontsize=8.5)
        ax.text(-.05,.28,'移动 '+r['moved']+' 颗',transform=ax.transAxes,ha='right',color=muted)
        for cond,marker,color,s in [(shifts==0,'.','#93a3ae',11),(shifts>0,'^',orange,26),(shifts<0,'v',blue,26)]:
            b.scatter(p[cond]%192,p[cond]//192,marker=marker,s=s,c=color,linewidths=0)
        for cond,mark,col in [(err>1e-6,'o',blue),(err<-1e-6,'x',orange)]:
            y,x=np.where(cond)
            c.scatter(x,y,s=9,marker=mark,c=col,linewidths=.7)
        assert (err>1e-6).sum()==int(r['better']) and (err<-1e-6).sum()==int(r['worse'])
        pos='top' if i!=1 else 'bottom'
        c.text(.97 if i==0 else .03,.95 if pos=='top' else .05,'改善 '+r['better']+'    变差 '+r['worse']+'  像素',
               color=ink,transform=c.transAxes,va=pos,ha='right' if i==0 else 'left',fontsize=8,
               bbox=dict(facecolor='#f5f8fa',alpha=.93,edgecolor='none',pad=1.5))
        for aa in (ax,b,c):
            aa.set(xlim=(-.5,191.5),ylim=(95.5,-.5),xticks=[],yticks=[],aspect='equal',facecolor='#f0f4f7')
            for sp in aa.spines.values():sp.set_visible(False)
    marks=[Line2D([],[],marker=m,color=col,linestyle='',markersize=5,label=t) for m,col,t in
        [('.','#93a3ae','检查后保留'),('v',blue,'下移'),('^',orange,'上移'),('o',blue,'误差减小'),('x',orange,'误差增大')]]
    fig.legend(handles=marks,frameon=False,loc='lower center',bbox_to_anchor=(.54,.046),ncol=5,columnspacing=1.75,handletextpad=.25)
    fig.text(.54,.014,'坐标与原图一致，标记放大以便观察。误差相对于不移动时的主导高斯高度计算。',ha='center',color=muted,fontsize=8)
    save(fig,'cases')
def aggregate():
    data=[r for r in records('per_image') if r['method']=='seven']
    diff=np.array([float(r['d_mae']) for r in data])
    fig,(a,b)=plt.subplots(1,2,figsize=(8.2,3.15),gridspec_kw={'width_ratios':[1.16,1]})
    fig.subplots_adjust(wspace=.32, bottom=.23,top=.81,left=.08,right=.98)
    a.set_title('各区域逐图高度 MAE 变化',loc='left',fontsize=10,fontweight='bold',pad=12)
    a.axhline(0,color=ink,lw=.8)
    for i in (0,1):
        y=np.sort(diff[i*40:i*40+40])
        a.bar(np.arange(40)+42*i,1000*y,color=np.where(y<0,blue,orange),width=.89)
    a.set_xticks([19.5,61.5],['Area 2  ·  40 组','Area 3  ·  40 组'])
    a.set_ylabel('七档减去原位（× 0.001）')
    a.set_xlim(-1,82)
    a.grid(axis='y',alpha=.16)
    a.set_axisbelow(True)
    b.set_title('按移动方向统计局部纠偏结果',loc='left',fontsize=10,fontweight='bold',pad=12)
    step=records('by_step')[1:3]
    for j,key,col,name in [(0,'better',blue,'误差减小'),(1,'worse',orange,'误差增大')]:
        val=[int(k[key]) for k in step]
        r=b.bar(np.arange(2)+.32*(j-.5),val,.30,color=col,label=name)
        b.bar_label(r,padding=2)
    b.set_xticks([0,1],['下移 284 颗','上移 115 颗'])
    b.set_ylabel('高斯数量')
    b.set_ylim(0,250)
    b.grid(axis='y',alpha=.16)
    b.set_axisbelow(True)
    b.legend(frameon=False,loc='upper right',fontsize=8)
    fig.text(.51,.018,'80 组复查影像，42 组高度误差下降，25 组上升，13 组不变。左图在各区域内按误差变化排序。',fontsize=8.1,ha='center',color=muted)
    save(fig,'moves')
if __name__=='__main__':
    cases()
    aggregate()
