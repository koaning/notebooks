# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "imageio-ffmpeg==0.8.2",
#     "marimo>=0.26.1",
#     "matplotlib==3.11.2",
#     "numpy==2.5.5",
#     "scikit-learn==1.10.0",
#     "umap-learn==0.6.0",
#     "shufflesnap==0.6.0",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import io

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.collections import PolyCollection
    import shufflesnap as ss
    from sklearn.datasets import load_digits
    from umap import UMAP
    import imageio_ffmpeg
    from matplotlib.animation import FFMpegWriter

    return (
        FFMpegWriter,
        PolyCollection,
        UMAP,
        imageio_ffmpeg,
        io,
        load_digits,
        mo,
        np,
        plt,
        ss,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # ShuffleSnap demo

    [ShuffleSnap](https://github.com/kylemcdonald/shufflesnap) takes a 2D layout (UMAP, t-SNE, ...) and gives every point its own grid cell, while keeping the total squared distance points move as small as possible. Handy for turning an embedding of images into a tidy mosaic.

    Below: the sklearn digits (1797 small images), laid out with UMAP, then snapped onto a grid.
    """)


@app.cell
def _(UMAP, load_digits):
    digits = load_digits()
    xy = UMAP(random_state=0).fit_transform(digits.data)
    return digits, xy


@app.cell
def _(mo):
    preset = mo.ui.dropdown(["fast", "balanced", "quality"], value="balanced", label="preset")
    shape = mo.ui.dropdown(["square", "disk"], value="square", label="grid shape")
    mo.hstack([preset, shape], justify="start")
    return preset, shape


@app.cell
def _(digits, mo, preset, shape, ss, xy):
    n = len(digits.data)
    grid = ss.Grid.for_count(n) if shape.value == "square" else ss.Grid.disk(n)
    res = ss.assign(xy, grid, preset=preset.value)
    mo.md(f"Mean squared displacement: **{res.cost / n:.3f}** cells²")
    return (res,)


@app.cell
def _(PolyCollection, digits, np, plt):
    colors = plt.get_cmap("tab10")(digits.target)
    corners = np.array([[-0.4, -0.4], [0.4, -0.4], [0.4, 0.4], [-0.4, 0.4]])

    def squares(pts):
        """One square per point, 0.8 cells wide, centered on the point."""
        return pts[:, None, :] + corners

    def draw_cells(ax, pts, extent):
        """Draw each point as a square colored by digit; returns the collection."""
        cells = ax.add_collection(
            PolyCollection(squares(pts), facecolors=colors, linewidths=0)
        )
        ax.set_xlim(-1, extent)
        ax.set_ylim(extent, -1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        return cells

    def smootherstep(t):
        return t**3 * (t * (6 * t - 15) + 10)

    def lerp(a, b, t):
        return (1 - t) * a + t * b

    return draw_cells, lerp, smootherstep, squares


@app.cell
def _(draw_cells, plt, res):
    extent = res.xy.max() + 1
    fig, (ax_before, ax_after) = plt.subplots(1, 2, figsize=(12, 6), dpi=160)
    draw_cells(ax_before, res.points, extent)
    ax_before.set_title("before: UMAP layout")
    draw_cells(ax_after, res.xy, extent)
    ax_after.set_title("after: snapped to grid")
    fig.tight_layout()
    fig
    return (extent,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The morph

    Every point slides from its UMAP spot to its grid cell. Rendered to an mp4 in `__marimo__/` (gitignored); tweak the knobs at the top of the cell below.
    """)


@app.cell
def _(
    FFMpegWriter,
    draw_cells,
    extent,
    imageio_ffmpeg,
    lerp,
    mo,
    np,
    plt,
    res,
    smootherstep,
    squares,
):
    fps = 30
    move_seconds = 4
    hold_seconds = 1
    dpi = 160

    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    video_path = mo.notebook_dir() / "__marimo__" / "shufflesnap-morph.mp4"
    video_path.parent.mkdir(exist_ok=True)

    hold = np.zeros(hold_seconds * fps)
    ts = np.concatenate([hold, np.linspace(0, 1, move_seconds * fps), hold + 1])

    fig_video, ax_video = plt.subplots(figsize=(6, 6), dpi=dpi)
    cells = draw_cells(ax_video, res.points, extent)
    fig_video.tight_layout()
    writer = FFMpegWriter(fps=fps)
    with writer.saving(fig_video, video_path, dpi=dpi):
        for t in ts:
            cells.set_verts(squares(lerp(res.points, res.xy, smootherstep(t))))
            writer.grab_frame()
    plt.close(fig_video)

    mo.video(video_path, width=600)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Pick from the grid

    Drag a box on the grid (hold Shift for a lasso) to see the digits you selected.
    """)


@app.cell(expand_output=True)
def _(draw_cells, extent, mo, plt, res):
    fig_pick, ax_pick = plt.subplots(figsize=(6, 6), dpi=120)
    draw_cells(ax_pick, res.xy, extent)
    fig_pick.tight_layout()
    grid_select = mo.ui.matplotlib(ax_pick, debounce=True)
    grid_select
    return (grid_select,)


@app.cell
def _(digits, grid_select, io, mo, np, plt, res):
    mask = (
        grid_select.value.get_mask(res.xy[:, 0], res.xy[:, 1])
        if grid_select.value
        else np.zeros(len(res.xy), dtype=bool)
    )
    # first 16 selected digits in reading order (row, then column), in a fixed 4x4 grid
    order = np.lexsort((res.xy[:, 0], res.xy[:, 1]))
    shown = order[mask[order]][:16]
    mosaic = np.full((4 * 9 - 1, 4 * 9 - 1), np.nan)
    for slot, i in enumerate(shown):
        r, c = divmod(slot, 4)
        mosaic[r * 9 : r * 9 + 8, c * 9 : c * 9 + 8] = digits.images[i]

    fig_sel, ax_sel = plt.subplots(figsize=(3, 3), dpi=120)
    ax_sel.imshow(mosaic, cmap="gray_r", interpolation="nearest", vmin=0, vmax=16)
    ax_sel.set_axis_off()
    ax_sel.set_title(
        f"{mask.sum()} selected" + (", showing 16" if mask.sum() > 16 else "")
        if mask.any()
        else "Nothing selected yet"
    )
    fig_sel.tight_layout()
    # save at a fixed size (no tight crop) so the output never changes height
    buf = io.BytesIO()
    fig_sel.savefig(buf, format="png")
    plt.close(fig_sel)
    mo.image(buf.getvalue())


if __name__ == "__main__":
    app.run()
