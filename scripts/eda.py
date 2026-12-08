"""Train-only EDA; python -m scripts.eda. All plotted aggregates are also CSV."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from src.data import load_split
from src.features import build_features

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
TABLE = ROOT / "results" / "eda"
COLORS = ["#246b8e", "#e2a341", "#619b8a", "#c45b60", "#8874a3"]

def setup():
    FIG.mkdir(parents=True, exist_ok=True)
    TABLE.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "#ffffff", "axes.titleweight": "bold"})

def save(fig, name):
    fig.text(.01, .008, "TrustCredit | Train only (n=18,000) | UCI 350 | NT$", fontsize=8, color="#626d77")
    fig.tight_layout(rect=(0, .035, 1, 1))
    fig.savefig(FIG / f"{name}.png", dpi=170)
    plt.close(fig)

def grouped(df, key, name):
    out = df.groupby(key, observed=True)["y"].agg(n="size", defaults="sum", default_rate="mean")
    out.to_csv(TABLE / f"{name}.csv", encoding="utf-8", index_label=key)
    return out

def main():
    setup()
    d = load_split("train")
    f = build_features(d)
    counts = d.y.value_counts().sort_index()
    counts.rename_axis("y").rename("n").to_csv(TABLE / "01_target_balance.csv")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(["Non-default (0)", "Default (1)"], counts, color=COLORS[:2], width=.55)
    ax.bar_label(bars, labels=[f"{n:,} ({n/len(d):.1%})" for n in counts], padding=7)
    ax.set(title="Default class distribution", ylabel="Clients", ylim=(0, counts.max()*1.17))
    save(fig, "01_target_balance")

    # Fixed domain bins, not fitted using any held-out data.
    d["limit_bin"] = pd.cut(d.LIMIT_BAL, [0, 50000, 100000, 200000, 300000, np.inf],
                               labels=["0-50k", "50-100k", "100-200k", "200-300k", ">300k"])
    g = grouped(d, "limit_bin", "02_limit_default")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    b = ax.bar(g.index.astype(str), g.default_rate, color=COLORS[0])
    ax.bar_label(b, labels=[f"n={n:,}" for n in g.n], fontsize=9, padding=4)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(title="Credit limit and observed default rate", xlabel="Credit limit (NT$)", ylabel="Default rate", ylim=(0,g.default_rate.max()*1.25))
    save(fig, "02_limit_default")

    g = grouped(d, "PAY_0", "03_recent_delay_default")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    b = ax.bar(g.index.astype(str), g.default_rate, color=COLORS[1])
    ax.bar_label(b, labels=[f"n={n:,}" for n in g.n], fontsize=8, padding=4, rotation=0)
    ax.set(title="Recent repayment status and default", xlabel="PAY_0 (raw code; -2/0 kept as observed)", ylabel="Default rate", ylim=(0,1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, "03_recent_delay_default")

    d["age_group"] = pd.cut(d.AGE, [-np.inf,30,40,50,60,np.inf], right=False,
                             labels=["<30", "30-39", "40-49", "50-59", "60+"])
    fig, axes = plt.subplots(1,2,figsize=(12,4.8))
    for ax, col in zip(axes, ["SEX", "age_group"]):
        g = grouped(d,col,f"04_group_{col}")
        labels = [{1:"Male (1)",2:"Female (2)"}.get(v,str(v)) for v in g.index] if col=="SEX" else g.index.astype(str)
        b = ax.bar(labels,g.default_rate,color=COLORS[:len(g)])
        ax.bar_label(b,labels=[f"n={n:,}" for n in g.n],fontsize=9,padding=5)
        ax.set(title="Sex" if col=="SEX" else "Age", ylabel="Observed default rate",ylim=(0,.5))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle("Group base rates are descriptive, not causal")
    save(fig,"04_group_default")

    cols=["LIMIT_BAL","PAY_0","BILL_AMT1","PAY_AMT1", "recent_utilization","max_delay","delay_count","avg_payment","payment_bill_proxy"]
    corr=f[cols].corr(method="spearman")
    corr.to_csv(TABLE / "05_financial_correlation.csv")
    fig,ax=plt.subplots(figsize=(10,8))
    im=ax.imshow(corr,vmin=-1,vmax=1,cmap="RdBu_r")
    ax.set_xticks(range(len(cols)), cols,rotation=45,ha="right",fontsize=9)
    ax.set_yticks(range(len(cols)),cols,fontsize=9)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v=corr.iloc[i,j]
            ax.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=8,color="white" if abs(v)>.65 else "#20262b")
    fig.colorbar(im,ax=ax,shrink=.7,label="Spearman correlation")
    ax.set_title("Financial feature correlations (Spearman)")
    save(fig,"05_financial_correlation")

    fig,axes=plt.subplots(1,2,figsize=(12,5))
    rows=[]
    for ax,prefix,title in zip(axes,["BILL_AMT","PAY_AMT"],["Historical bill amounts","Historical payment amounts"]):
        arr=[d[f"{prefix}{i}"].values for i in range(6,0,-1)]
        ax.boxplot(arr,tick_labels=["Apr","May","Jun","Jul","Aug","Sep"],showfliers=False,patch_artist=True,
                   boxprops={"facecolor":COLORS[0],"alpha":.6},medianprops={"color":"#e2a341"})
        ax.set_yscale("symlog",linthresh=1000)
        ax.set(title=title,ylabel="NT$ (symmetric log scale)")
        for i in range(1,7):
            s=d[f"{prefix}{i}"]
            rows.append({"field":s.name,"min":s.min(),"q25":s.quantile(.25),"median":s.median(),"q75":s.quantile(.75),"max":s.max(),"negative_n":int((s<0).sum())})
    pd.DataFrame(rows).to_csv(TABLE / "06_history_summary.csv",index=False)
    fig.suptitle("Monthly distributions | outlier dots hidden, all rows retained")
    save(fig,"06_history_distribution")
    print("Saved six train-only EDA figures and their source tables.")

if __name__=="__main__":
    main()
