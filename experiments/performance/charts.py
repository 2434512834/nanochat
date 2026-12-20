"""Render performance and memory PNGs from the saved ABBA measurements."""
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path("outputs/performance_audit")
data=json.loads((root/"gdn_qsa_abba.json").read_text())
rows=data["rows"]
labels=["Default","FLA + local QSA"]
speed=[data["summary"][name]["tokens_s"] for name in ("default","optimized")]
memory=[statistics.median(r["peak_allocated_mib"] for r in rows if r["label"]==name)
        for name in ("default","optimized")]
for filename,values,ylabel,title in (
    ("performance.png",speed,"tokens/s","GDN+QSA full training step (3 ABBA rounds)"),
    ("memory.png",memory,"peak allocated MiB","GDN+QSA peak memory")):
    fig,ax=plt.subplots(figsize=(6,4))
    bars=ax.bar(labels,values,color=["#777777","#2277bb"])
    ax.set_ylabel(ylabel);ax.set_title(title)
    ax.set_ylim(0,max(values)*1.15)
    for bar in bars:
        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()*1.01,
                f"{bar.get_height():,.0f}",ha="center",va="bottom")
    fig.tight_layout();fig.savefig(root/filename,dpi=170);plt.close(fig)
print("wrote charts")
