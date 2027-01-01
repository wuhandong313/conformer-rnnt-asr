"""Recreate the D128 plot in PNG and SVG from the full-precision main table."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
INK, MUTED = "#182d3c", "#526777"
BLUE, ORANGE, TEAL, GRAY = "#315C9A", "#B75119", "#007668", "#6D687C"
METHODS = {"Stride4": (BLUE,"s"), "TadaStride": (ORANGE,"^"), "Gate7": (TEAL,"o")}
COL = "PER69_percent"
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "text.color":INK,
                     "axes.labelcolor":INK, "xtick.color":MUTED, "ytick.color":MUTED,
                     "axes.edgecolor":"#93a6ae", "axes.spines.top":False,"axes.spines.right":False,
                     "axes.linewidth":0.8,"axes.axisbelow":True, "svg.hashsalt":"phone69-d128-20270101",
                     "pdf.fonttype":42,"svg.fonttype":"none", "figure.facecolor":"white"})


def read(filename):
    with (HERE / filename).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def export(fig, stem):
    for fmt in ["png","svg"]:
        opts = {"metadata":{"Date":None}} if fmt == "svg" else {"dpi":240}
        target = HERE / f"{stem}.{fmt}"
        fig.savefig(target, **opts)
        if fmt == "svg":
            lines = target.read_text(encoding="utf-8").splitlines()
            target.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    plt.close(fig)


def main_curve():
    rows = read("main.csv")
    assert len(rows)==12 and {int(x["width"]) for x in rows}=={128}
    fig, ax = plt.subplots(figsize=(8.5,4.8))
    fig.subplots_adjust(left=0.101,right=0.979,bottom=0.208,top=0.862)
    ax.set_xlim(2.30,7.13)
    ax.set_ylim(4.92,7.16)
    ax.set_yticks([5.0,5.4,5.8,6.2,6.6,7.0])
    ax.set_xticks([2.5,3,3.5,4,4.5,5,5.5,6,6.5,7])
    ax.set_xlabel("Encoder + compression per 30 s (GMAC)",labelpad=9,fontsize=11)
    ax.set_ylabel("Test-clean phone error rate (%)",labelpad=9,fontsize=11)
    ax.grid(axis="y",lw=.7,color="#D7E0E5")
    ax.tick_params(length=3.5,pad=4)
    locations = {
        "Stride4":[(-4,-14),(-6,-16),(-3,12),(13,-10)],
        "TadaStride":[(0,13),(-2,15),(0,12),(14,5)],
        "Gate7":[(-12,-8),(-7,-16),(-2,-14),(15,7)]}
    handles = []
    for method,(color,marker) in METHODS.items():
        series = sorted((r for r in rows if r["method"] == method), key=lambda r:int(r["layers"]))
        assert [int(x["layers"]) for x in series] == [6,8,10,12]
        xs = [float(x["GMAC_30s"]) for x in series]
        ys = [float(x[COL]) for x in series]
        ax.plot(xs, ys, color=color, alpha=.76, lw=1.85,solid_capstyle="round")
        for row,x,y,where in zip(series,xs,ys,locations[method],strict=True):
            revised = row["ID"].endswith("_ddp")
            ax.scatter([x],[y],s=65 if marker!="^" else 80,marker=marker,facecolor=color,
                       edgecolor="white",linewidth=1.05,zorder=3)
            ax.annotate(row["layers"] + ("*" if revised else ""), (x,y),
                        xytext=where, textcoords="offset points",ha="center",va="center",
                        color=color,weight="semibold",fontsize=9.2,
                        bbox={"facecolor":"white","edgecolor":"none","pad":.3})
        handles.append(Line2D([],[],marker=marker,ms=7.4,markeredgecolor="white",lw=1.7,color=color,
                              label=method if method!="Stride4" else "Stride 4"))
    ax.legend(handles=handles,loc="lower left",bbox_to_anchor=(0,1.04),ncols=3,frameon=False,
              handlelength=2.1,handletextpad=.5,borderaxespad=0,columnspacing=1.9,fontsize=10.3)
    fig.text(.978,.928,"D128   /   LibriSpeech 460 h",ha="right",va="center",fontsize=10.2,color=MUTED)
    fig.text(.101,.035,"Labels give encoder depth.   * Four-GPU rerun with a different training batch schedule.",
             fontsize=8.9,color=MUTED)
    export(fig,"d128-per-gmac")


if __name__ == "__main__":
    main_curve()
