"""Visualize two non-overlapping sets of image IDs with the same frozen models."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,csv
here=Path(__file__).resolve().parent
def load(name):
    with (here.parent/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
order='ARQUNL'
choice={v['arm']:v for v in load('role/choice') if v['group']=='macro' and v['mode']=='cells'}
test={v['method'][-1]:v for v in load('replica/move_summary') if v['group']=='both' and v['method'].startswith('risk_')}
labels=['真实样本  A','双向扰动  R','只取原位更好  Q','单颗移动  U','随机邻居  N','同图联动  L']
x1=[100*float(choice[i]['down_acc']) for i in order]
x2=[100*float(choice[i]['stay_acc']) for i in order]
x3=[100*float(choice[i]['balanced']) for i in order]
spoiled=[int(test[i]['spoiled']) for i in order]
y=np.arange(6)[::-1]
ink='#163449';grey='#486374';aqua='#007C83';orange='#C75331'
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':9,'pdf.fonttype':42,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#B6C6D0','text.color':ink,'axes.labelcolor':grey,'ytick.color':ink,
    'xtick.color':grey,'savefig.dpi':300,'axes.unicode_minus':False})
fig,(a,b)=plt.subplots(1,2,figsize=(8.65,4.05),gridspec_kw={'width_ratios':[1.25,1]})
fig.subplots_adjust(left=.192,right=.963,top=.74,bottom=.254,wspace=.18)
fig.text(.019,.924,'同图异高训练如何影响几何判断与实际修正',fontsize=13,weight='bold')
fig.text(.019,.846,'(a)  候选选择测试  ·  80 组视角',fontsize=10.6,weight='bold')
fig.text(.609,.846,'(b)  冻结模型复查  ·  另 80 组视角',fontsize=10.6,weight='bold')
for ax in (a,b):
    ax.set_ylim(-.56,5.56);ax.set_axisbelow(True);ax.grid(axis='x',color='#E2EAF0',lw=.7)
    ax.tick_params(length=0,pad=4,labelsize=8.6)
a.set_xlim(-3,101);a.set_xticks([0,25,50,75,100]);a.set_yticks(y,labels)
a.hlines(y,x1,x2,color='#B4C6D0',lw=1.6,zorder=1)
a.scatter(x1,y,s=34,color=aqua,marker='o',zorder=3,label='应下移时选对')
a.scatter(x2,y,s=32,color=orange,marker='s',zorder=3,label='应保留时选对')
a.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,.997),frameon=False,fontsize=8.6,
         handletextpad=.35,borderpad=.15,columnspacing=1.4)
for j,t in enumerate(y):
    a.text(x1[j]-2.4,t,f'{x1[j]:.1f}',ha='right',va='center',fontsize=7.7,color=aqua,
           bbox=dict(facecolor='white',pad=.3,edgecolor='none'))
    left=x2[j]>=90
    a.text(x2[j]+(-2.7 if left else 2.7),t,f'{x2[j]:.1f}',ha='right' if left else 'left',va='center',fontsize=7.7,color=orange,
           bbox=dict(facecolor='white',pad=.3,edgecolor='none'))
b.set_yticks([])
b.set_xlim(0,max(spoiled)*1.22)
b.barh(y,spoiled,height=.54,color=['#688397','#A4B7C5','#A4B7C5','#688397','#688397',aqua])
for j,val in enumerate(spoiled):b.text(val+max(spoiled)*.024,y[j],f'{val:,}',va='center',fontsize=8.5,weight='bold' if j==5 else 'normal')
b.text(.5,1.05,'每种方法移动 '+format(int(test['L']['moved']),',')+' 颗高斯',ha='center',transform=b.transAxes,fontsize=8.6,color=grey)
a.set_xlabel('两类候选的正确率（%，两区等权）',labelpad=6)
b.set_xlabel('按原位风险选点后的误改像素数',labelpad=6)
fig.text(.02,.069,'左图比较原位与下移位置的评分。右图仅按原位评分筛选，统计原本正确、试移后超出半档容差的像素。两批均来自 Area2 和 Area3。',fontsize=7.5,color=grey)
for suffix in ['png','pdf']:fig.savefig(here/('fig_choice.'+suffix),bbox_inches='tight',pad_inches=.12)
fig.savefig(here/'preview.png',dpi=133,bbox_inches='tight',pad_inches=.12)
plt.close(fig)
