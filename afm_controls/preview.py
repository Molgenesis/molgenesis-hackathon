"""Plot measured pixel values from a held-out synthetic panel, with a shared scale within each row."""
from engine._env import configure_runtime_env
configure_runtime_env()
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from load_sites import read_tag
from pathlib import Path
x,r=read_tag('toat_probe',key='clean_hz')
labels=['H','CH3','NH2','OH','Cl','Br','C=O']
title=['Bare H','CH₃','NH₂','OH','Cl','Br','C=O*']
indices=[]
for k in labels:
    indices.append(next(i for i,row in enumerate(r) if row['stack']=='T0_'+('H' if k=='C=O' else k)
                    and row['tip']=='0' and (row['role']=='target' if k!='C=O' else row['label']=='C=O')))
a=x[indices]
fig=plt.figure(figsize=(12,6.6),facecolor='#f6f7f9')
fig.text(.046,.927,'What changes as the tip moves away?',fontsize=22,color='#13283a',weight='bold')
fig.text(.047,.875,'Simulated TOAT trione  /  clean Δf in Hz  /  outward direction →  /  one shared colour scale per row',fontsize=12,color='#435b6c')
grid=fig.add_gridspec(3,8,width_ratios=[1]*7+[.12],left=.116,right=.929,top=.78,bottom=.152,hspace=.095,wspace=.07)
for k,z in enumerate([6.8,7.3,7.8]):
    vmin=np.floor(a[:,k].min()*2)*.5
    vmax=np.ceil(a[:,k].max()*2)*.5
    for j in range(len(labels)):
        ax=fig.add_subplot(grid[k,j])
        ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values():spine.set_visible(False)
        m=ax.imshow(a[j,k],origin='lower',cmap='magma',interpolation='nearest',vmin=vmin,vmax=vmax)
        if k==0:ax.set_title(title[j],fontsize=13,color='#13283a',weight='bold',pad=8)
        if j==0:ax.set_ylabel(f'{z:.1f} Å',rotation=0,ha='right',va='center',labelpad=10,fontsize=13,weight='bold',color='#13283a')
    cax=fig.add_subplot(grid[k,7])
    cb=fig.colorbar(m,cax=cax,ticks=[vmin,(vmin+vmax)/2,vmax])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9,length=2,colors='#435b6c')
fig.text(.049,.084,'* C=O is a separate carbonyl site on the H reference. The other six columns use the same ring position.',fontsize=11,color='#13283a')
fig.text(.049,.043,'Heights are relative to each geometry’s upper interaction envelope. Each crop is 28 × 28 pixels at 0.18 Å per pixel.',fontsize=10,color='#435b6c')
fig.savefig(Path(__file__).with_name('preview.png'),dpi=120)
