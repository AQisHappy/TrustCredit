"""Plot real audit CSV without fitting or changing models."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scripts.eda import COLORS
from src.fairness import summarize_gaps

ROOT=Path(__file__).resolve().parents[1]

def main():
    f=pd.read_csv(ROOT/"results/fairness.csv")
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    for col,filename in [("SEX","07_fairness_sex"),("AGE_GROUP","08_fairness_age")]:
        d=f[f.group==col]
        groups=list(d.group_value.drop_duplicates())
        if col=="AGE_GROUP": groups=[g for g in ["<30","30-39","40-49","50-59","60+"] if g in groups]
        fig,axes=plt.subplots(1,3,figsize=(15,5))
        for ax,metric,title in zip(axes,["fpr","fnr","review_rate"],["False high-risk / all non-defaults","False low-risk / all defaults","Review / all clients"]):
            for i,strategy in enumerate(["S0","S1","S2","S3"]):
                dd=d[d.strategy==strategy].set_index("group_value").reindex(groups)
                x=np.arange(len(groups))+(i-1.5)*.19
                bars=ax.bar(x,dd[metric],width=.18,label=strategy,color=COLORS[i])
                for bar,unstable in zip(bars,dd.is_unstable):
                    if unstable:
                        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.007,"*",ha="center",fontsize=9)
            ax.set_xticks(range(len(groups)),groups,rotation=15 if col=="SEX" else 0)
            ax.set(title=title,ylim=(0,1))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y",alpha=.15)
        axes[0].legend(ncols=2,fontsize=8)
        samples=d[d.strategy=="S0"].set_index("group_value").reindex(groups).n
        fig.suptitle("Real test audit | "+"; ".join(f"{g}: n={int(n)}" for g,n in samples.items()),fontsize=11)
        fig.text(.01,.01,"Reference HGB | REVIEW is separate. * Some class/automatic denominators have limited support; see CSV stability_note.",fontsize=8)
        fig.tight_layout(rect=(0,.05,1,.93))
        fig.savefig(ROOT/f"results/figures/{filename}.png",dpi=170)
        plt.close(fig)
    summarize_gaps(f).to_csv(ROOT/"results/fairness_gaps.csv",index=False)
    print("Saved two fairness figures and full descriptive gaps with support warnings.")

if __name__=="__main__": main()
