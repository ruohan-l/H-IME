"""Visualization of the estimated H-IME graph (B[child, parent])."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, Patch

_COLORS = ("#D9E9F8", "#D9F0E5", "#F8E2CF")
_EDGES = ("#4979A4", "#377E60", "#996137")


def _save(fig, save_path, dpi):
    if save_path is not None:
        path = Path(save_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return fig

def plot_heatmap(adjacency, q, p, *, binary=False,
                 save_path=None, figsize=None, dpi=300,
                 support_tol=1e-12, support=None):

    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch

    B = adjacency.to_numpy()
    names = list(adjacency.index)
    d = len(names)

    S = (
        np.abs(B) > support_tol
        if support is None
        else np.asarray(support, dtype=bool)
    )

    size = max(5.6, min(16, 2.5 + .32*d))
    fig, ax = plt.subplots(
        figsize=figsize or (size, size),
        constrained_layout=True
    )

    if binary:
        values = S.astype(int)
        colors = ["white", "black"]
        labels = ["No edge", "Edge present"]
        ax.set_title("Estimated graph support")

    else:
        values = np.zeros_like(B, dtype=int)
        values[S & (B > 0)] = 1
        values[S & (B < 0)] = 2
        values[S & (B == 0)] = 3

        colors = ["white", "#CE4141", "#3469B8", "#A0A0A0"]
        labels = [
            "No edge",
            "Positive edge",
            "Negative edge",
            "Selected edge (zero coefficient)"
        ]

        ax.set_title("Estimated signed graph")

    cmap = ListedColormap(colors)
    norm = BoundaryNorm(
        np.arange(len(colors) + 1) - 0.5,
        cmap.N
    )

    ax.imshow(
        values, cmap=cmap, norm=norm,
        interpolation="nearest"
    )

    handles = [
        Patch(facecolor=color, edgecolor="gray", label=label)
        for i, (color, label) in enumerate(zip(colors, labels))
        if i != 3 or np.any(values == 3)
    ]

    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.03, 1),
        frameon=False
    )

    ax.set_xticks(
        range(d), names, rotation=90,
        fontsize=max(5, min(10, 150/d))
    )
    ax.set_yticks(
        range(d), names,
        fontsize=max(5, min(10, 150/d))
    )

    # Individual cell boundaries
    ax.set_xticks(np.arange(-0.5, d, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, d, 1), minor=True)
    ax.grid(which="minor", color="#B0B0B0", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Separate X, M and Y blocks
    for cut in (q-.5, q+p-.5):
        ax.axhline(cut, color="#333333", lw=1.2)
        ax.axvline(cut, color="#333333", lw=1.2)

    ax.set_xlabel("Parent")
    ax.set_ylabel("Child")

    return _save(fig, save_path, dpi)


def plot_dag(adjacency, q, p, *, exposures=None, mediators=None,
             show_weights=False, min_weight=0.0, save_path=None,
             figsize=None, dpi=300, support_tol=1e-12):
    """Draw a hierarchical DAG with a graph-aware, staggered mediator layout.

    Edges run from parent to child (B[child, parent]); colors identify edge types.
    Node selections show the induced subgraph. min_weight filters the display
    only. Neither changes the estimated DAG or inference.
    """
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.lines import Line2D
    from textwrap import wrap
    from math import ceil

    if not np.isfinite(min_weight) or min_weight < 0:
        raise ValueError("min_weight must be nonnegative")

    names = list(adjacency.index)
    B = adjacency.to_numpy()

    def select(selected, start, stop):
        group = names[start:stop]
        if selected is None:
            return list(range(start, stop))
        requested = [selected] if isinstance(selected, str) else list(selected)
        if any(s not in group for s in requested):
            raise ValueError(f"Unknown graph node in {requested!r}; valid names: {group}")
        return [i for i in range(start, stop) if names[i] in requested]

    xs = select(exposures, 0, q)
    ms = select(mediators, q, q + p)
    y_node = q + p
    if not xs or not ms:
        raise ValueError("Select at least one exposure and one mediator")

    nodes = xs + ms + [y_node]
    edges = [
        (parent, child, float(B[child, parent]))
        for parent in nodes for child in nodes
        if parent != child and abs(B[child, parent]) > support_tol
        and abs(B[child, parent]) >= min_weight
    ]

    # Rank mediators using the displayed M -> M links. Within available
    # topological choices, prefer mediators linked to similarly placed Xs.
    x_order = {node: k for k, node in enumerate(xs)}
    def exposure_score(node):
        ranks = [x_order[a] for a, b, _ in edges if a in x_order and b == node]
        return float(np.mean(ranks)) if ranks else (len(xs) - 1) / 2

    parents = {m: set() for m in ms}
    for a, b, _ in edges:
        if a in parents and b in parents:
            parents[b].add(a)
    ordered = []
    remaining = set(ms)
    while remaining:
        ready = [m for m in remaining if not (parents[m] & remaining)]
        # Defensive fallback for an adjacency supplied by hand with cycles.
        m = min(ready or remaining, key=lambda i: (exposure_score(i), i))
        ordered.append(m)
        remaining.remove(m)

    # Keep X on the left and Y on the right. Use 1–3 staggered M lanes
    # instead of forcing every mediator onto the same vertical line.
    has_mm = any(parents.values())
    n_lanes = min(3, ceil(len(ms) / 5))
    if has_mm and len(ms) >= 2:
        n_lanes = max(2, n_lanes)
    lanes = [list(a) for a in np.array_split(ordered, n_lanes)]
    n_rows = max(len(xs), max(map(len, lanes)))
    node_w, node_h = 2.15, 0.68
    row_gap = 1.12
    # Expand vertically for large graphs rather than compressing the labels.
    span = max(2.7, row_gap * (n_rows - 1))
    x_pos = 0.0
    m_centers = [3.65 + 2.75 * j for j in range(n_lanes)]
    y_pos = m_centers[-1] + 3.75

    positions = {}
    def place_column(indices, x, offset=0.0):
        ys = np.linspace(span / 2, -span / 2, len(indices)) if len(indices) > 1 else [0.0]
        for node, yy in zip(indices, ys):
            positions[node] = (x, float(yy) + offset)

    place_column(xs, x_pos)
    for j, lane in enumerate(lanes):
        stagger = ((n_lanes - 1) / 2 - j) * (1.95 if len(ms) == 2 else 0.54)
        place_column(lane, m_centers[j], stagger)
    positions[y_node] = (y_pos, 0.0)

    palette = {
        "X": ("#E4F3E8", "#24744C"),
        "M": ("#DFEFFA", "#27658E"),
        "Y": ("#F9E4E2", "#A74742"),
    }
    # Categorical edge colors: not coefficient signs or significance.
    edge_styles = {
        ("X", "X"): ("#2E8B57", "-"),
        ("X", "M"): ("#2878B5", "-"),
        ("M", "M"): ("#8755A4", "-"),
        ("M", "Y"): ("#CF7417", "-"),
        ("X", "Y"): ("#C44545", "-"),
    }

    def node_group(node):
        return "X" if node in x_order else ("M" if node in parents else "Y")
    w = y_pos + 2 * node_w + 0.8
    h = span + 3.1
    fig, ax = plt.subplots(
        figsize=figsize or (max(10, w * 0.95), max(5.0, h * 0.86)),
        constrained_layout=True,
    )
    ax.set_aspect("equal")
    ax.set_xlim(-node_w / 2 - 0.95, y_pos + node_w / 2 + 0.95)
    ax.set_ylim(-span / 2 - 1.55, span / 2 + 1.55)
    ax.axis("off")

    # Create node boxes first, so arrowheads terminate at their boundaries.
    boxes = {}
    for node in nodes:
        group = node_group(node)
        fill, border = palette[group]
        x, yy = positions[node]
        label = "\n".join(wrap(str(names[node]), width=23, break_long_words=True))
        fontsize = 10 if len(label) <= 45 else max(6, 10 - (len(label) - 45) / 12)
        lines = label.count("\n") + 1
        box_h = max(node_h, 0.24 * lines + 0.20)
        box = FancyBboxPatch(
            (x - node_w / 2, yy - box_h / 2), node_w, box_h,
            boxstyle="round,pad=0.03,rounding_size=0.13",
            facecolor=fill, edgecolor=border, linewidth=1.3, zorder=4,
        )
        boxes[node] = box
        ax.add_patch(box)
        ax.text(x, yy, label, color="#233244", fontsize=fontsize,
                ha="center", va="center", weight="medium", zorder=5)

    # Distinguish all five hierarchical edge types.
    # Draw highlighted M -> Y edges last for readability.
    def is_highlighted(a, b):
        return a in parents and b == y_node

    for parent, child, weight in sorted(edges, key=lambda e: is_highlighted(e[0], e[1])):
        start, end = positions[parent], positions[child]
        emphasized = is_highlighted(parent, child)
        edge_type = (node_group(parent), node_group(child))
        color, linestyle = edge_styles.get(edge_type, ("#84919D", ":"))
        same_lane = abs(start[0] - end[0]) < 1e-9
        direct = parent in x_order and child == y_node
        if same_lane:
            # Route same-column links around the node boxes.
            rad = 0.40 if start[1] > end[1] else -0.40
        elif direct:
            # Bend direct X -> Y edges away from the mediator cluster.
            rad = 0.30 if start[1] <= 0 else -0.30
        else:
            rad = 0.045 if start[1] >= end[1] else -0.045

        arrow = FancyArrowPatch(
            start, end, patchA=boxes[parent], patchB=boxes[child],
            arrowstyle="-|>", mutation_scale=13,
            connectionstyle=f"arc3,rad={rad}",
            color=color, linestyle=linestyle,
            linewidth=1.9 if emphasized else 1.55,
            alpha=0.95 if emphasized else 0.88,
            shrinkA=2, shrinkB=2, zorder=3 if emphasized else 2,
        )
        ax.add_patch(arrow)
        if show_weights:
            # Arc3 paths start with a quadratic Bezier, then the arrow head.
            path = arrow.get_path()
            # Evaluate its curve at t=.5 for the coefficient label.
            v = path.vertices
            mid = (v[0] + 2 * v[1] + v[2]) / 4 if len(v) >= 3 else (np.array(start) + end) / 2
            ax.text(*mid, f"{weight:.2g}", ha="center", va="center",
                    fontsize=8, color=color, zorder=3.5,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.9, pad=1.1))

    for x, label, key in (
        (x_pos, "Exposures (X)", "X"),
        (float(np.mean(m_centers)), "Mediators (M)", "M"),
        (y_pos, "Outcome (Y)", "Y"),
    ):
        ax.text(x, span / 2 + 1.15, label, ha="center", va="center",
                fontsize=12, weight="bold", color=palette[key][1])

    subset = exposures is not None or mediators is not None
    ax.set_title("Estimated H-IME DAG" + (" — selected nodes" if subset else ""),
                 fontsize=16, weight="semibold", pad=18, color="#233244")
    ax.legend(
        handles=[
            Line2D([0], [0], color=color, linestyle=style, lw=1.9,
                   label=f"{a} → {b}")
            for (a, b), (color, style) in edge_styles.items()
        ],
        loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=5,
        frameon=False, fontsize=10,
    )
    return _save(fig, save_path, dpi)
