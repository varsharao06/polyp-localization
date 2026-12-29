"""Render saved metrics locally. No training data or model files required."""
from pathlib import Path
import csv
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT=Path(__file__).parent


def chart():
    with (ROOT/"results/epochs.csv").open() as f:
        rows=list(csv.DictReader(f))
    x=[int(r['epoch']) for r in rows]
    fig,axes=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
    for ax,keys,title in zip(axes,[
        [('box_loss','Box'),('seg_loss','Rectangle mask'),('cls_loss','Class')],
        [('box_map50','Box at 0.50'),('box_map50_95','Box at 0.50–0.95'),
         ('rectangle_map50_95','Rectangle at 0.50–0.95')]],
        ['Training loss','Validation mAP']):
        for (key,label),color,style in zip(keys,['#10685f','#325897','#b5522d'],['-','-','--']):
            ax.plot(x,[float(r[key]) for r in rows],style,label=label,lw=2,color=color)
        ax.spines[['top','right','left']].set_visible(False)
        ax.grid(axis='y',alpha=.2)
        ax.set_xticks([1,5,10,15,20,25])
        ax.set(xlim=(1,25),xlabel="Epoch")
        ax.set_title(title,loc='left',weight='bold',color='#143449',pad=10)
        ax.legend(frameon=False,fontsize=9,loc='upper right' if ax==axes[0] else 'lower right')
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(0,1)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    return fig


if __name__=="__main__":
    chart().savefig(ROOT/'training.png',dpi=150)
