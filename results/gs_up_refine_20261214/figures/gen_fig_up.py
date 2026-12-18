"""Reproducible fresh-frame diagnostic panels from frozen motion logs."""
from pathlib import Path
import csv, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

dest=Path(__file__).resolve().parent
root=dest.parent/'comparison'
font=fm.FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name()
ink,muted='#173248','#476071'
blue,orange='#0072B2','#C94C21'
plt.rcParams.update({'font.family':font,'font.size':9,'pdf.fonttype':42,'axes.unicode_minus':False,
                   'axes.labelcolor':ink,'text.color':ink,'xtick.color':muted,'ytick.color':muted,
                   'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bccad2'})
def read(name):
    with (root/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def draw():
    rows={(q['group'],q['method']):q for q in read('summary')}
    pairs={(q['group'],q['other']):q for q in read('paired') if q['metric']=='mae'}
    fig,(a,b)=plt.subplots(1,2,figsize=(9.25,3.3),gridspec_kw={'width_ratios':[1.15,1]})
    fig.subplots_adjust(wspace=.57,left=.115,right=.975,top=.79,bottom=.27)
    a.set_title('上移后局部误差变化',loc='left',pad=17,fontsize=11,fontweight='bold')
    measures=['seven','matched','guard']
    for y,key in enumerate(measures):
        r=rows['all',key]
        good,bad=int(r['up_better']),int(r['up_worse'])
        assert good+bad==int(r['up'])
        a.barh(y,good,color=blue,height=.51)
        a.barh(y,bad,left=good,color=orange,height=.51)
        for x,n in [(good/2,good),(good+bad/2,bad)]:
            a.text(x,y,str(n),ha='center',va='center',color='white',fontsize=8.5,fontweight='bold')
        a.text(good+bad+2,y,'%.1f%%'%(100*good/(good+bad)),va='center',fontsize=8.5)
    a.set_yticks(range(3),['原七档','等量高分','上移复核'])
    a.set_xlim(0,115)
    a.set_xticks([0,24,48,72,96])
    a.set_xlabel('上移高斯数量（颗）')
    a.invert_yaxis()
    a.grid(axis='x',alpha=.16)
    a.set_axisbelow(True)
    a.text(.53,1.08,'■ 改善',transform=a.transAxes,color=blue,fontsize=8.5)
    a.text(.78,1.08,'■ 变差',transform=a.transAxes,color=orange,fontsize=8.5)
    b.set_title('复核后与各对照的全图 MAE 差',loc='left',pad=17,fontsize=11,fontweight='bold')
    b.axvline(0,color='#6b7e8a',lw=1,ls='--')
    for i,k in enumerate(('stay','seven','down_only','matched')):
        r=pairs['all',k]
        m,l,h=[float(r[j])*1000 for j in ('mean','lo','hi')]
        b.errorbar(m,i,xerr=np.array([[m-l],[h-m]]),fmt='o',markersize=5,color=blue if h<0 else muted,capsize=3,lw=1.45)
        b.text(m-.015 if i==0 else l-.04,i-.24 if i==0 else i,'%.3f'%m,
               ha='center' if i==0 else 'right',va='bottom' if i==0 else 'center',fontsize=8.5)
    b.set_yticks(range(4),['不移动','原七档','仅下移','等量高分'])
    b.set_xlim(-.94,.075)
    b.set_ylim(3.5,-.72)
    b.set_xticks([-.8,-.6,-.4,-.2,0])
    b.set_xlabel('复核后减去对照（× 0.001）')
    b.grid(axis='x',alpha=.13)
    fig.text(.5,.026,'80 组同区域新视角。左图百分比为上移后局部误差下降的比例。右图为按图配对的 95% 区间，负值表示改善。',ha='center',color=muted,fontsize=8)
    for ext in ('pdf','png'):fig.savefig(dest/('fig_up.'+ext),bbox_inches='tight',pad_inches=.13,dpi=300)
    fig.savefig(dest/'preview.png',bbox_inches='tight',pad_inches=.13,dpi=120)
    plt.close(fig)
if __name__=='__main__':draw()
