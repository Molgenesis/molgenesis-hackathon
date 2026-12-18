"""Plot simulated input crops on a common scale and the measured cross-height counts."""
from engine._env import configure_runtime_env
configure_runtime_env()
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
from load_heights import load, ROOT

data=json.loads((ROOT/'direct_results.json').read_text())
scores={(r['fit'],r['view']):r for r in data['scores'] if r['split']=='test'}
fig=plt.figure(figsize=(12,7.2),facecolor='white')
ink='#142c40'
fig.text(.045,.924,'A change in tip height can change the prediction',fontsize=20,weight='bold',color=ink)
fig.text(.046,.863,'Isatin  /  same ring position  /  nearest clean frame  /  one colour scale for all eight crops',fontsize=11,color='#516679')
grid=fig.add_gridspec(2,4,left=.145,right=.556,top=.75,bottom=.32,hspace=.6,wspace=.20)
for row,view in enumerate(['envelope','direct']):
    x,z,y,meta=load('test',view)
    for col,name in enumerate(['H','CH3','Cl','Br']):
        idx=next(i for i,r in enumerate(meta) if r['panel']=='P160' and r['tip']=='0' and r['arm']==name)
        ax=fig.add_subplot(grid[row,col])
        im=ax.imshow(x[idx,0],origin='lower',interpolation='nearest',cmap='magma',
                     norm=AsinhNorm(linear_width=1,vmin=-4,vmax=20))
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():spine.set_visible(False)
        if row==0:ax.set_title(['H','CH₃','Cl','Br'][col],fontsize=12,weight='bold',color=ink,pad=8)
        if col==0:
            ax.set_ylabel(['Original','Fixed ring\nheight'][row],ha='right',va='center',labelpad=9,rotation=0,fontsize=11,color=ink)
        ax.set_xlabel(f'{z[idx,0]:.2f} Å',color=ink,fontsize=10,labelpad=5)
bar=fig.colorbar(im,cax=fig.add_axes([.15,.202,.398,.018]),orientation='horizontal',ticks=[-4,-1,0,1,4,10,20])
bar.set_ticklabels(['−4','−1','0','1','4','10','20'])
bar.ax.tick_params(labelsize=9)
bar.set_label('Frequency shift (Hz)   /   nonlinear colour scale',fontsize=10,color=ink)
fig.text(.616,.786,'Correct calls out of 160',fontsize=14,weight='bold',color=ink)
ax=fig.add_axes([.628,.312,.313,.40])
for j,mode in enumerate(['envelope','direct','matched_budget']):
    for k,setting in enumerate(['envelope','direct']):
        n=scores[mode,setting]['correct']
        a=2-j-.29*k
        ax.barh(a,n,height=.236,color=['#2d658d','#0d8273'][k])
        ax.text(n-4,a,str(n),fontsize=10,weight='bold',color='white',ha='right',va='center')
    ax.text(0,2-j+.20,['Trained on original heights','Trained on fixed ring heights','Trained on both, same sample count'][j],
            ha='left',va='bottom',fontsize=10,color=ink)
ax.set_xlim(0,160)
ax.set_yticks([])
ax.set_xticks([0,40,80,120,160])
ax.tick_params(colors='#536678',length=2,labelsize=9)
for k in ('left','right','top'):ax.spines[k].set_visible(False)
ax.spines['bottom'].set_color('#aab7bf')
fig.text(.627,.206,'■  Original test heights',fontsize=11,color='#2d658d')
fig.text(.627,.159,'■  Fixed ring test heights',fontsize=11,color='#0d8273')
fig.text(.046,.05,'Heights are measured above the mean ring plane. Evaluation uses four held-out simulated cores and ten substitution choices.',fontsize=10.4,color='#435b6c')
fig.savefig(ROOT/'height_comparison.png',dpi=122)
