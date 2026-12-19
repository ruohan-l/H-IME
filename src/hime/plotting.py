"""Visualization of the estimated H-IME graph (B[child, parent])."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch

_COLORS = ("#D9E9F8", "#D9F0E5", "#F8E2CF")
_EDGES = ("#4979A4", "#377E60", "#996137")


def _save(fig, save_path, dpi):
    if save_path is not None:
        path = Path(save_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return fig


def plot_heatmap(adjacency, q, p, *, binary=False, save_path=None,
                 figsize=None, dpi=300, support_tol=1e-12):
    """Plot all X/M/Y graph weights (rows=children, columns=parents)."""
    B = adjacency.to_numpy()
    names = list(adjacency.index)
    d = len(names)
    size = max(5.6, min(16, 2.5 + .32*d))
    fig, ax = plt.subplots(figsize=figsize or (size, size), constrained_layout=True)
    if binary:
        im = ax.imshow(np.abs(B) > support_tol, cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
        fig.colorbar(im, ax=ax, ticks=[0,1], shrink=.8, label="Edge present")
        ax.set_title("Estimated graph support")
    else:
        lim = max(float(np.abs(B).max()), 1e-12)
        im = ax.imshow(B, cmap="bwr", norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),
                       interpolation="nearest")
        fig.colorbar(im, ax=ax, shrink=.8, label="Refitted edge coefficient")
        ax.set_title("Estimated H-IME graph")
    ax.set_xticks(range(d), names, rotation=90, fontsize=max(5, min(10, 150/d)))
    ax.set_yticks(range(d), names, fontsize=max(5, min(10, 150/d)))
    # Draw individual cell boundaries
    ax.set_xticks(np.arange(-0.5, d, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, d, 1), minor=True)

    ax.grid(
        which="minor",
        color="#B0B0B0",
        linestyle="-",
        linewidth=0.6
    )

    ax.tick_params(
        which="minor",
        bottom=False,
        left=False
    )
    for cut in (q-.5, q+p-.5):
        ax.axhline(cut,color="#333333",lw=1)
        ax.axvline(cut,color="#333333",lw=1)
    ax.set_xlabel("Parent")
    ax.set_ylabel("Child")
    return _save(fig, save_path, dpi)


def plot_dag(adjacency, q, p, *, exposures=None, mediators=None,
             show_weights=False, min_weight=0.0, save_path=None,
             figsize=None, dpi=300, support_tol=1e-12):
    """Draw the estimated directed graph in X, M, Y columns.

    Optional name selections show the induced subgraph, not a refitted DAG.
    min_weight is a display-only filter and never affects inference.
    """
    if not np.isfinite(min_weight) or min_weight < 0:
        raise ValueError("min_weight must be nonnegative")
    names = list(adjacency.index)
    B = adjacency.to_numpy()
    def select(selected, start, stop):
        group = names[start:stop]
        if selected is None:
            return list(range(start, stop))
        if isinstance(selected, str):
            selected = [selected]
        requested = list(selected)
        if any(s not in group for s in requested):
            raise ValueError(f"Unknown graph node in {requested!r}; valid names: {group}")
        return [i for i in range(start, stop) if names[i] in requested]
    groups = (select(exposures,0,q), select(mediators,q,q+p), [q+p])
    if not groups[0] or not groups[1]:
        raise ValueError("Select at least one exposure and one mediator")
    height = max(4.2, max(map(len,groups))*.55 + 1.4)
    fig, ax = plt.subplots(figsize=figsize or (10,min(32,height)), constrained_layout=True)
    positions = {}
    for g, idxs in enumerate(groups):
        for i,y in zip(idxs, np.linspace(.83,.17,len(idxs)) if len(idxs)>1 else [.5]):
            positions[i] = (g*1.8, float(y))
    selected = list(positions)
    limit = max(max(abs(B[child,parent]) for child in selected for parent in selected), 1e-12)
    for child in selected:
        for parent in selected:
            weight = B[child,parent]
            if child == parent or abs(weight) <= support_tol or abs(weight) < min_weight:
                continue
            start,end = positions[parent], positions[child]
            # Curve within-layer edges; consecutive nodes in the same column
            # must not be mistaken for undirected vertical lines.
            same = start[0] == end[0]
            rad = .24 if same else (.08 if abs(start[0]-end[0])>1.9 else 0)
            color = "#286F9E" if weight > 0 else "#B64141"
            patch=FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=12,
                                 connectionstyle=f"arc3,rad={rad}",color=color,
                                 linewidth=.65+1.5*abs(weight)/limit,alpha=.68,
                                 shrinkA=16,shrinkB=16,zorder=1)
            ax.add_patch(patch)
            if show_weights:
                x,y=(start[0]+end[0])/2,(start[1]+end[1])/2
                ax.text(x+(.12 if same else 0),y,f"{weight:.2g}",fontsize=7,
                        color=color,bbox=dict(facecolor="white",edgecolor="none",alpha=.8),zorder=2)
    for g, idxs in enumerate(groups):
        for i in idxs:
            x,y=positions[i]
            ax.scatter(x,y,s=670,c=_COLORS[g],edgecolor=_EDGES[g],linewidth=1.15,zorder=3)
            ax.annotate(names[i],(x,y),xytext=(0,-19),textcoords="offset points",
                        ha="center",va="top",fontsize=8,zorder=4,
                        bbox=dict(boxstyle="round,pad=.1",facecolor="white",edgecolor="none",alpha=.85))
        ax.text(g*1.8,.96,("Exposures","Mediators","Outcome")[g],
                ha="center",va="center",weight="bold",color=_EDGES[g])
    ax.set_xlim(-.8,4.4)
    ax.set_ylim(0,1.04)
    ax.set_title("Estimated H-IME DAG" + (" — selected nodes" if exposures is not None or mediators is not None else ""))
    ax.text(.5,.025,"Blue: positive edge  •  Red: negative edge",transform=ax.transAxes,
            ha="center",fontsize=9,color="#444444")
    ax.axis("off")
    return _save(fig, save_path, dpi)
