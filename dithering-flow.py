# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "marimo>=0.26.0",
#     "matplotlib==3.11.2",
#     "numpy==2.5.5",
#     "pillow==13.0.0",
#     "scikit-image==0.26.0",
#     "wigglystuff==0.6.2",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full")


@app.cell
def _():
    import base64
    import io
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import hsv_to_rgb
    from PIL import Image
    from skimage import data
    from skimage.transform import resize
    from wigglystuff import HoverZoom, WidgetFlow

    return (
        HoverZoom,
        Image,
        WidgetFlow,
        base64,
        data,
        hsv_to_rgb,
        io,
        mo,
        np,
        plt,
        resize,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # How dithering works, as a program

    Say your screen can only show **black and white**. No grays. How do you show
    a photo? Dithering mixes black and white pixels so that, from a distance,
    your eye averages them into gray.

    The graphs below are the whole program. Every box shows the photo with a
    smooth gradient strip under it, so you can see what each step does to every
    shade. Change a control and everything downstream of it updates. Hover over
    any image to zoom in on the pixels.
    """)


@app.cell
def _(HoverZoom, Image, base64, io, np, plt):
    in_place_css = str(HoverZoom._css) + """
    .hover-zoom-wrapper { display: inline-block; }
    .hover-zoom-rect { display: none !important; }
    .hover-zoom-panel {
        position: absolute; inset: 0; z-index: 5; pointer-events: none;
        width: auto !important; height: auto !important;
        background-color: white;
    }
    """

    class PixelZoom(HoverZoom):
        """HoverZoom with crisp square pixels, and the zoom drawn on top of the
        image itself so hovering never changes the size of a box in the graph."""

        _css = in_place_css + """
        .hover-zoom-img, .hover-zoom-panel { image-rendering: pixelated; }
        """

    class ChartZoom(HoverZoom):
        """Same in-place zoom, with normal smoothing, for charts with text."""

        _css = in_place_css

    def fig_to_url(fig):
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=200)
        plt.close(fig)
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    def to_data_url(img):
        pixels = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    def zoom_box(width=192):
        return PixelZoom(zoom_factor=4.0, width=width)

    def stack(photo_img, strip_img):
        gap_shape = (6, photo_img.shape[1], *photo_img.shape[2:])
        return np.concatenate([photo_img, np.ones(gap_shape), strip_img], axis=0)

    def tile_over(cutoffs, shape):
        n = cutoffs.shape[0]
        reps = (-(-shape[0] // n), -(-shape[1] // n))
        return np.tile(cutoffs, reps)[: shape[0], : shape[1]]

    def bayer(n):
        m = np.array([[0, 2], [3, 1]])
        while m.shape[0] < n:
            m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
        return m

    def cluster(n):
        ys, xs = np.mgrid[0:n, 0:n] - (n - 1) / 2
        order = np.lexsort((np.arctan2(ys, xs).ravel(), np.hypot(xs, ys).ravel()))
        ranks = np.empty(n * n, dtype=int)
        ranks[order] = np.arange(n * n)
        return ranks.reshape(n, n)

    tiles = {
        "bayer 2x2": bayer(2),
        "bayer 4x4": bayer(4),
        "bayer 8x8": bayer(8),
        "cluster 4x4": cluster(4),
        "cluster 6x6": cluster(6),
        "cluster 8x8": cluster(8),
    }
    return (
        ChartZoom,
        fig_to_url,
        stack,
        tile_over,
        tiles,
        to_data_url,
        zoom_box,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Black and white

    Both methods below ask every pixel the same question: **is it brighter than
    its cutoff?** Yes means white, no means black. The only difference is which
    cutoff each pixel gets, so the graph shows the cutoffs as a picture too (a
    32x32 corner of them).

    - **One cutoff for every pixel.** Every shade between "a bit dark" and "a
      bit light" ends up the same color, so the gradient turns into one hard
      edge. Dragging the cutoff only moves that edge around.
    - **Cutoffs from a repeating tile.** Each cell of the tile is the cutoff for
      one pixel, and copies of the tile are laid over the image like floor tiles.
      The tile holds cutoffs spread evenly from almost 0 to almost 1, so a 30%
      gray patch beats about 30% of them and comes out about 30% white. From a
      distance that looks gray again. **Bayer** tiles spread the white pixels out
      evenly, **cluster** tiles grow them as one blob, like newspaper dots.

    **When does what happen?** Two separate steps. First the cutoffs are laid
    out for the whole image, without looking at a single pixel. Then every pixel
    is compared with its own cutoff. No pixel cares what any other pixel did, so
    the order you check them in doesn't matter.
    """)


@app.cell
def _(mo, tiles):
    cutoff = mo.ui.slider(0, 1, step=0.01, value=0.5, label="cutoff", show_value=True)
    tile_pick = mo.ui.dropdown(list(tiles), value="bayer 4x4", label="tile")
    # The graph cell reads the controls through this plain dict. A cell that names
    # a UI element directly re-runs whenever it changes, which would redraw the
    # whole graph on every slider move.
    bw_controls = {"cutoff": cutoff, "tile_pick": tile_pick}
    return bw_controls, cutoff, tile_pick


@app.cell
def _(data, np, resize, zoom_box):
    photo = resize(data.camera(), (192, 192), anti_aliasing=True)
    gradient = np.tile(np.linspace(0, 1, 192), (32, 1))

    bw_names = ["source", "map_flat", "map_tiled", "out_flat", "out_tiled"]
    bw_zooms = {
        name: zoom_box(width=128 if name.startswith("map") else 192) for name in bw_names
    }
    return bw_zooms, gradient, photo


@app.cell
def _(
    bw_zooms,
    cutoff,
    gradient,
    np,
    photo,
    stack,
    tile_over,
    tile_pick,
    tiles,
    to_data_url,
):
    ranks = tiles[tile_pick.value]
    tile_cutoffs = (ranks + 0.5) / ranks.size

    cutoff_makers = {
        "flat": lambda shape: np.full(shape, cutoff.value),
        "tiled": lambda shape: tile_over(tile_cutoffs, shape),
    }

    bw_zooms["source"].image = to_data_url(stack(photo, gradient))
    for method, make_map in cutoff_makers.items():
        photo_out = (photo > make_map(photo.shape)).astype(float)
        strip_out = (gradient > make_map(gradient.shape)).astype(float)
        bw_zooms[f"map_{method}"].image = to_data_url(make_map((32, 32)))
        bw_zooms[f"out_{method}"].image = to_data_url(stack(photo_out, strip_out))


@app.cell
def _(WidgetFlow, bw_controls, bw_zooms):
    z = bw_zooms
    WidgetFlow(
        [
            bw_controls["cutoff"],
            bw_controls["tile_pick"],
            z["map_flat"],
            z["source"],
            z["map_tiled"],
            z["out_flat"],
            z["out_tiled"],
        ],
        edges=[
            (bw_controls["cutoff"], z["map_flat"]),
            (bw_controls["tile_pick"], z["map_tiled"], "repeat"),
            (z["map_flat"], z["out_flat"]),
            (z["source"], z["out_flat"]),
            (z["source"], z["out_tiled"]),
            (z["map_tiled"], z["out_tiled"]),
        ],
        labels=[
            (z["map_flat"], "cutoffs: all the same"),
            (z["map_tiled"], "cutoffs: from the tile"),
            (z["source"], "photo + gradient"),
            (z["out_flat"], "brighter than cutoff?"),
            (z["out_tiled"], "brighter than cutoff?"),
        ],
        layers=[(z["source"], 1)],
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Color

    Old hardware could only show a fixed set of colors, called a palette. With a
    palette, "brighter than the cutoff?" becomes "which **palette color is
    closest**?" Without dithering that gives flat blotches: a whole region of
    slightly different skin tones snaps to the same color.

    To dither, nudge every pixel up or down with the repeating tile before
    picking. A pixel halfway between two palette colors lands on one in some
    cells of the tile and on the other in the rest, and from a distance the mix
    looks like the color in between. Palettes with fewer colors have bigger gaps
    between their colors, so they need a bigger nudge.

    Again two separate steps: first nudge the whole image with the tile, then
    pick the closest palette color for every pixel on its own.

    The strip under the photo runs through every hue, dark at the top and light
    at the bottom.
    """)


@app.cell
def _(mo, np, tiles):
    palette_hex = {
        "pico-8": [
            "000000", "1D2B53", "7E2553", "008751", "AB5236", "5F574F", "C2C3C7", "FFF1E8",
            "FF004D", "FFA300", "FFEC27", "00E436", "29ADFF", "83769C", "FF77A8", "FFCCAA",
        ],
        "game boy": ["0F380F", "306230", "8BAC0F", "9BBC0F"],
        "cga": [
            "000000", "0000AA", "00AA00", "00AAAA", "AA0000", "AA00AA", "AA5500", "AAAAAA",
            "555555", "5555FF", "55FF55", "55FFFF", "FF5555", "FF55FF", "FFFF55", "FFFFFF",
        ],
        "c64": [
            "000000", "FFFFFF", "68372B", "70A4B2", "6F3D86", "588D43", "352879", "B8C76F",
            "6F4F25", "433900", "9A6759", "444444", "6C6C6C", "9AD284", "6C5EB5", "959595",
        ],
        "mac": [
            "FFFFFF", "FCF305", "FF6403", "DD0807", "F20884", "4700A5", "0000D3", "02ABEA",
            "1FB714", "006412", "562C05", "90713A", "C0C0C0", "808080", "404040", "000000",
        ],
        "black and white": ["000000", "FFFFFF"],
    }
    palettes = {
        name: np.array([[int(h[i : i + 2], 16) for i in (0, 2, 4)] for h in hexes]) / 255
        for name, hexes in palette_hex.items()
    }

    palette_pick = mo.ui.dropdown(list(palettes), value="pico-8", label="palette")
    color_tile = mo.ui.dropdown(list(tiles), value="bayer 4x4", label="tile")
    nudge = mo.ui.slider(0, 1, step=0.05, value=0.4, label="nudge size", show_value=True)
    # read by the graph cell, so slider moves don't redraw the graph
    color_controls = {"palette": palette_pick, "tile": color_tile, "nudge": nudge}
    return color_controls, color_tile, nudge, palette_pick, palettes


@app.cell
def _(data, hsv_to_rgb, np, resize, zoom_box):
    astronaut = resize(data.astronaut(), (192, 192), anti_aliasing=True)
    hue, brightness = np.meshgrid(np.linspace(0, 1, 192), np.linspace(0.25, 1, 32))
    hue_strip = hsv_to_rgb(np.stack([hue, np.full_like(hue, 0.8), brightness], axis=-1))

    color_zooms = {
        "source": zoom_box(),
        "palette": zoom_box(),
        "nudge": zoom_box(width=128),
        "nudged": zoom_box(),
        "plain": zoom_box(),
        "dithered": zoom_box(),
    }
    return astronaut, color_zooms, hue_strip


@app.cell
def _(
    astronaut,
    color_tile,
    color_zooms,
    hue_strip,
    np,
    nudge,
    palette_pick,
    palettes,
    stack,
    tile_over,
    tiles,
    to_data_url,
):
    def nearest_color(img, palette):
        dist = ((img[..., None, :] - palette) ** 2).sum(axis=-1)
        return palette[dist.argmin(axis=-1)]

    palette = palettes[palette_pick.value]
    color_ranks = tiles[color_tile.value]
    offsets = (color_ranks + 0.5) / color_ranks.size - 0.5

    def nudge_map(shape):
        return nudge.value * tile_over(offsets, shape)[..., None]

    astronaut_nudged = astronaut + nudge_map(astronaut.shape[:2])
    strip_nudged = hue_strip + nudge_map(hue_strip.shape[:2])

    swatch = np.repeat(np.repeat(palette[None], 24, axis=0), 192 // len(palette), axis=1)
    color_zooms["source"].image = to_data_url(stack(astronaut, hue_strip))
    color_zooms["palette"].image = to_data_url(swatch)
    color_zooms["nudge"].image = to_data_url(0.5 + nudge_map((32, 32))[..., 0])
    color_zooms["nudged"].image = to_data_url(stack(astronaut_nudged, strip_nudged))
    color_zooms["plain"].image = to_data_url(
        stack(nearest_color(astronaut, palette), nearest_color(hue_strip, palette))
    )
    color_zooms["dithered"].image = to_data_url(
        stack(nearest_color(astronaut_nudged, palette), nearest_color(strip_nudged, palette))
    )


@app.cell
def _(WidgetFlow, color_controls, color_zooms, mo):
    c = color_zooms
    palette_box = mo.vstack([color_controls["palette"], c["palette"]], align="center")
    WidgetFlow(
        [
            color_controls["tile"],
            color_controls["nudge"],
            c["nudge"],
            c["source"],
            palette_box,
            c["nudged"],
            c["plain"],
            c["dithered"],
        ],
        edges=[
            (color_controls["tile"], c["nudge"]),
            (color_controls["nudge"], c["nudge"]),
            (c["nudge"], c["nudged"]),
            (c["source"], c["nudged"]),
            (c["source"], c["plain"]),
            (palette_box, c["plain"]),
            (c["nudged"], c["dithered"]),
            (palette_box, c["dithered"]),
        ],
        labels=[
            (c["nudge"], "nudge from the tile"),
            (c["source"], "photo + hue strip"),
            (c["nudged"], "photo + nudge"),
            (c["plain"], "closest color, no dither"),
            (c["dithered"], "closest color, dithered"),
        ],
        layers=[(c["source"], 1), (palette_box, 1)],
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Passing the mistake along (error diffusion)

    The tile decides every pixel's cutoff before it looks at the image. Error
    diffusion does the opposite: it keeps the cutoff at 0.5, rounds the pixels
    one at a time, and keeps track of how wrong it has been so far.

    **One row first.** Take a row of ten pixels that are all 0.3 gray, and hand
    each pixel's mistake to the pixel on its right.

    | pixel | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
    |---|---|---|---|---|---|---|---|---|---|---|
    | value it sees | 0.3 | 0.6 | -0.1 | 0.2 | 0.5 | 0.8 | 0.1 | 0.4 | 0.7 | 0.0 |
    | rounds to | black | **white** | black | black | black | **white** | black | black | **white** | black |

    Pixel 1 sees 0.3, rounds to black, and is 0.3 too dark. Pixel 2 gets that
    0.3 on top of its own 0.3, sees 0.6, and rounds to white. Now it's 0.4 too
    bright, so pixel 3 sees 0.3 - 0.4 = -0.1. And so on. Three of the ten come
    out white, which is exactly 30%. Every mistake gets paid back by a later
    pixel, so over any stretch the average stays right.

    **Why pass it down as well?** If every row only passes to the right, a flat
    gray makes every row come out the same, and the white pixels line up into
    vertical stripes. Handing part of the mistake to the row below breaks that
    up. It only goes to pixels that haven't been decided yet (to the right and
    below), because the ones already done can't change anymore.

    **The kernel** says how the mistake is split. In the kernel box, black is the
    current pixel, gray is already done, and the numbers are each neighbour's
    share.

    - **Floyd-Steinberg** splits it over 4 neighbours, most of it to the right
      (7/16) and straight below (5/16).
    - **Jarvis** spreads it over 12 neighbours, two rows deep. Each neighbour
      gets a thinner slice. Compared with Floyd-Steinberg you get fewer neat
      grid-like patches, but more wavy streaks.
    - **Atkinson** gives 1/8 to six neighbours. That adds up to 6/8, so a
      quarter of every mistake is thrown away. In a light gray area every white
      pixel is a tiny bit too bright, and that darkness has to pile up before a
      black pixel appears. With a quarter dropped each time it piles up slowly,
      sometimes never, so very light and very dark areas go solid. That's the
      crisp, high-contrast look of the early Macintosh.

    **When does what happen?** This is the big difference with the tile. There
    are no separate steps for the whole image. There is one walk, and for each
    pixel, in reading order, three things happen right after each other:

    1. add the mistakes it received from pixels that are already done,
    2. round it to black or white,
    3. split its own mistake over the neighbours that aren't done yet.

    Only then does the next pixel get its turn. A pixel can't be decided before
    all the pixels before it are, because until then it doesn't know what
    mistakes it will receive. That's why the graph has a single "walk" box
    instead of a chain of steps.

    **Seen from one pixel**, the mistakes it received shift its cutoff. A pixel
    that got pushed 0.2 brighter by its neighbours turns white above 0.3 instead
    of 0.5. To show you this, the walk in the graph has one extra step that
    isn't part of dithering itself: right after a pixel has received its
    mistakes, and before it gets rounded, the walk writes down that pixel's
    cutoff (step 2). The left box at the bottom is all of those, collected over
    the whole walk. Compare it with the tile graph: there every cutoff exists
    before a single pixel is looked at, here a pixel's cutoff only exists once
    every pixel before it is done.
    """)


@app.cell
def _(mo):
    kernels = {
        "floyd-steinberg": (16, [(0, 1, 7), (1, -1, 3), (1, 0, 5), (1, 1, 1)]),
        "jarvis": (
            48,
            [(0, 1, 7), (0, 2, 5)]
            + [(1, dx, w) for dx, w in zip(range(-2, 3), [3, 5, 7, 5, 3])]
            + [(2, dx, w) for dx, w in zip(range(-2, 3), [1, 3, 5, 3, 1])],
        ),
        "atkinson": (8, [(0, 1, 1), (0, 2, 1), (1, -1, 1), (1, 0, 1), (1, 1, 1), (2, 0, 1)]),
    }
    kernel_pick = mo.ui.dropdown(list(kernels), value="floyd-steinberg", label="kernel")
    # read by the graph cell, so picking a kernel doesn't redraw the graph
    diffusion_controls = {"kernel": kernel_pick}
    return diffusion_controls, kernel_pick, kernels


@app.cell
def _(np):
    def error_diffuse(img, palette, divisor, kernel):
        """Visit pixels in reading order, round each to the closest palette color,
        and hand the rounding mistake to unvisited neighbours. Returns the result
        and the value each pixel saw when its turn came."""
        h, w, channels = img.shape
        padded = np.zeros((h + 2, w + 4, channels))
        padded[:h, 2 : w + 2] = img
        rows = padded.tolist()
        colors = palette.tolist()
        out = np.zeros((h, w, channels))
        seen = np.zeros((h, w, channels))
        shares = [(dy, dx, weight / divisor) for dy, dx, weight in kernel]
        for y in range(h):
            for x in range(w):
                value = rows[y][x + 2]
                best = min(colors, key=lambda c: sum((a - b) ** 2 for a, b in zip(c, value)))
                seen[y, x] = value
                out[y, x] = best
                mistake = [a - b for a, b in zip(value, best)]
                for dy, dx, share in shares:
                    target = rows[y + dy][x + 2 + dx]
                    for ch in range(channels):
                        target[ch] += mistake[ch] * share
        return out, seen

    return (error_diffuse,)


@app.cell
def _(ChartZoom, gradient, photo, stack, to_data_url, zoom_box):
    diffusion_zooms = {
        "kernel": ChartZoom(zoom_factor=2.0, width=200),
        "source": zoom_box(),
        "cutoffs": zoom_box(),
        "result": zoom_box(),
    }
    diffusion_zooms["source"].image = to_data_url(stack(photo, gradient))
    return (diffusion_zooms,)


@app.cell
def _(
    diffusion_zooms,
    error_diffuse,
    fig_to_url,
    gradient,
    kernel_pick,
    kernels,
    np,
    photo,
    plt,
    stack,
    to_data_url,
):
    divisor, kernel = kernels[kernel_pick.value]

    fig_kernel, ax_kernel = plt.subplots(figsize=(2.6, 1.7))
    for kernel_row in range(3):
        for kernel_col in range(-2, 3):
            done = kernel_row == 0 and kernel_col < 0
            is_current = (kernel_row, kernel_col) == (0, 0)
            face = "black" if is_current else ("#d4d4d4" if done else "white")
            ax_kernel.add_patch(
                plt.Rectangle(
                    (kernel_col - 0.5, kernel_row - 0.5), 1, 1, facecolor=face, edgecolor="#888"
                )
            )
    for dy, dx, weight in kernel:
        ax_kernel.text(dx, dy, f"{weight}/{divisor}", ha="center", va="center", fontsize=8)
    ax_kernel.set_xlim(-2.5, 2.5)
    ax_kernel.set_ylim(2.5, -0.5)
    ax_kernel.set_aspect("equal")
    ax_kernel.axis("off")
    fig_kernel.tight_layout(pad=0.1)
    diffusion_zooms["kernel"].image = fig_to_url(fig_kernel)

    black_white = np.array([[0.0], [1.0]])
    gray_results = {}
    for name, img in [("photo", photo), ("strip", gradient)]:
        out, seen = error_diffuse(img[..., None], black_white, divisor, kernel)
        gray_results[name] = (out[..., 0], 0.5 - (seen[..., 0] - img))
    diffusion_zooms["cutoffs"].image = to_data_url(
        stack(gray_results["photo"][1], gray_results["strip"][1])
    )
    diffusion_zooms["result"].image = to_data_url(
        stack(gray_results["photo"][0], gray_results["strip"][0])
    )


@app.cell
def _(WidgetFlow, diffusion_controls, diffusion_zooms, mo):
    d = diffusion_zooms
    walk = mo.Html(
        """
        <div style="border: 1px solid #999; border-radius: 6px; padding: 8px 14px;
                    font-size: 13px; line-height: 1.5; width: 330px;">
          <div style="color: #777; margin-bottom: 2px;">for each pixel, in reading order:</div>
          <div style="display: flex; gap: 6px;"><span style="color: #777;">1.</span><span>add the mistakes it received</span></div>
          <div style="display: flex; gap: 6px;"><span style="color: #777;">2.</span><span>write down its cutoff: 0.5 minus what it received</span></div>
          <div style="display: flex; gap: 6px;"><span style="color: #777;">3.</span><span>round it to black or white</span></div>
          <div style="display: flex; gap: 6px;"><span style="color: #777;">4.</span><span>pass its own mistake to the neighbours not done yet</span></div>
        </div>
        """
    )
    WidgetFlow(
        [diffusion_controls["kernel"], d["kernel"], d["source"], walk, d["cutoffs"], d["result"]],
        edges=[
            (diffusion_controls["kernel"], d["kernel"]),
            (d["kernel"], walk),
            (d["source"], walk),
            (walk, d["cutoffs"], "step 2"),
            (walk, d["result"], "step 3"),
        ],
        labels=[
            (d["kernel"], "how the mistake is split"),
            (d["source"], "photo + gradient"),
            (d["result"], "result"),
            (d["cutoffs"], "cutoff each pixel faced"),
        ],
        layers=[(d["source"], 1)],
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Error diffusion with a palette

    Same walk over the image, but each pixel rounds to the **closest palette
    color**, and the mistake is now a difference in color. If a pixel ends up a
    palette color that's a bit too red, its neighbours get pushed a bit away
    from red, so over a patch the reds even out.

    So do we apply the kernel first, or pick the colors first? Neither. For
    each pixel, in reading order: add the mistakes it received, pick the closest
    palette color, and pass its own mistake on through the kernel. Then the
    next pixel. The mistakes a pixel receives depend on which colors the earlier
    pixels picked, so the two can't be split into separate passes.

    Again the walk in the graph has one extra step, only so you can see what's
    going on: after a pixel has received its mistakes, and before it picks a
    palette color, the walk writes down the color it has at that moment (step
    2). The left box at the bottom collects those. Compare it with "photo +
    nudge" in the tile graph: that nudge is made for the whole image up front,
    here a pixel's nudge only exists once every pixel before it is done.
    """)


@app.cell
def _(kernels, mo, palettes):
    color_kernel_pick = mo.ui.dropdown(list(kernels), value="floyd-steinberg", label="kernel")
    color_palette_pick = mo.ui.dropdown(list(palettes), value="pico-8", label="palette")
    # read by the graph cell, so picking doesn't redraw the graph
    color_diffusion_controls = {"kernel": color_kernel_pick, "palette": color_palette_pick}
    return color_diffusion_controls, color_kernel_pick, color_palette_pick


@app.cell
def _(astronaut, hue_strip, stack, to_data_url, zoom_box):
    color_diffusion_zooms = {
        "source": zoom_box(),
        "palette": zoom_box(),
        "seen": zoom_box(),
        "result": zoom_box(),
    }
    color_diffusion_zooms["source"].image = to_data_url(stack(astronaut, hue_strip))
    return (color_diffusion_zooms,)


@app.cell
def _(
    astronaut,
    color_diffusion_zooms,
    color_kernel_pick,
    color_palette_pick,
    error_diffuse,
    hue_strip,
    kernels,
    np,
    palettes,
    stack,
    to_data_url,
):
    diffusion_palette = palettes[color_palette_pick.value]
    color_divisor, color_kernel = kernels[color_kernel_pick.value]
    astronaut_out, astronaut_seen = error_diffuse(astronaut, diffusion_palette, color_divisor, color_kernel)
    hue_out, hue_seen = error_diffuse(hue_strip, diffusion_palette, color_divisor, color_kernel)

    color_diffusion_zooms["palette"].image = to_data_url(
        np.repeat(np.repeat(diffusion_palette[None], 24, axis=0), 192 // len(diffusion_palette), axis=1)
    )
    color_diffusion_zooms["seen"].image = to_data_url(stack(astronaut_seen, hue_seen))
    color_diffusion_zooms["result"].image = to_data_url(stack(astronaut_out, hue_out))


@app.cell
def _(WidgetFlow, color_diffusion_controls, color_diffusion_zooms, mo):
    cd = color_diffusion_zooms
    diffusion_palette_box = mo.vstack(
        [color_diffusion_controls["palette"], cd["palette"]], align="center"
    )
    color_walk = mo.Html(
        """
        <div style="border: 1px solid #999; border-radius: 6px; padding: 8px 14px;
                    font-size: 13px; line-height: 1.5; width: 330px;">
          <div style="color: #777; margin-bottom: 2px;">for each pixel, in reading order:</div>
          <div style="display: flex; gap: 6px;"><span style="color: #777;">1.</span><span>add the mistakes it received</span></div>
          <div style="display: flex; gap: 6px;"><span style="color: #777;">2.</span><span>write down the color it has now</span></div>
          <div style="display: flex; gap: 6px;"><span style="color: #777;">3.</span><span>pick the closest palette color</span></div>
          <div style="display: flex; gap: 6px;"><span style="color: #777;">4.</span><span>pass the difference to the neighbours not done yet</span></div>
        </div>
        """
    )
    WidgetFlow(
        [
            color_diffusion_controls["kernel"],
            cd["source"],
            diffusion_palette_box,
            color_walk,
            cd["seen"],
            cd["result"],
        ],
        edges=[
            (color_diffusion_controls["kernel"], color_walk),
            (cd["source"], color_walk),
            (diffusion_palette_box, color_walk),
            (color_walk, cd["seen"], "step 2"),
            (color_walk, cd["result"], "step 3"),
        ],
        labels=[
            (cd["source"], "photo + hue strip"),
            (cd["result"], "result"),
            (cd["seen"], "color each pixel tried to match"),
        ],
    )


@app.cell
def _(
    astronaut,
    color_kernel_pick,
    color_palette_pick,
    kernels,
    mo,
    np,
    palettes,
):
    def color_chip(rgb):
        r, g, b = (np.clip(rgb, 0, 1) * 255).astype(int)
        return (
            f'<span style="display:inline-block;width:2.4em;height:1.1em;'
            f'background:rgb({r},{g},{b});border:1px solid #999;vertical-align:middle"></span>'
        )

    def numbers(rgb, signed=False):
        return "".join(
            f"<td style='text-align:right;padding:2px 10px'>{v:+.2f}</td>"
            if signed
            else f"<td style='text-align:right;padding:2px 10px'>{v:.2f}</td>"
            for v in rgb
        )

    example_palette = palettes[color_palette_pick.value]
    example_divisor, example_kernel = kernels[color_kernel_pick.value]
    right_weight = next(w for dy, dx, w in example_kernel if (dy, dx) == (0, 1))

    def closest(rgb):
        return example_palette[((example_palette - rgb) ** 2).sum(axis=1).argmin()]

    pixel_a = astronaut[124, 24]
    got_a = closest(pixel_a)
    mistake_a = pixel_a - got_a
    passed = mistake_a * right_weight / example_divisor
    pixel_b = astronaut[124, 25]
    seen_b = pixel_b + passed
    got_b = closest(seen_b)

    def table_row(label, rgb, signed=False, show_swatch=True):
        color_cell = color_chip(rgb) if show_swatch else ""
        return f"<tr><td style='padding:2px 10px'>{label}</td>{numbers(rgb, signed)}<td>{color_cell}</td></tr>"

    example_rows = "".join(
        [
            table_row("pixel A wants", pixel_a),
            table_row("closest palette color, A gets", got_a),
            table_row("A's mistake: wants minus gets", mistake_a, signed=True, show_swatch=False),
            table_row(
                f"{right_weight}/{example_divisor} of it goes to B, on the right",
                passed,
                signed=True,
                show_swatch=False,
            ),
            table_row("pixel B wants", pixel_b),
            table_row("B plus what it received", seen_b),
            table_row("closest palette color, B gets", got_b),
        ]
    )
    mo.vstack(
        [
            mo.md(r"""
            ### What is a mistake, for a color?

            A color is three numbers: how much red, green and blue, each from 0
            to 1. So a mistake is three numbers too, one per channel: what the
            pixel wanted minus what it got. Each one can be positive or
            negative. "Adding a mistake" to a neighbour means adding those three
            numbers to the neighbour's three numbers, channel by channel. Here
            are two neighbouring pixels from the suit, A and B, using the
            palette and kernel picked in the graph above. To keep it small, A
            starts without having received anything itself.
            """),
            mo.Html(
                "<table style='font-size:13px;border-collapse:collapse;width:auto'>"
                "<tr><th></th><th style='padding:2px 10px'>red</th>"
                "<th style='padding:2px 10px'>green</th>"
                "<th style='padding:2px 10px'>blue</th><th></th></tr>"
                f"{example_rows}</table>"
            ),
            mo.md(r"""
            Read the mistake row sign by sign: a plus means A wanted more of
            that channel than it got, a minus means it got too much. With the
            default palette and kernel, A is a light orange, and the closest
            PICO-8 color is a darker brown. So A came out too dark in all three
            channels, B gets pushed brighter, and B picks pink instead of brown.
            Brown next to pink reads as light orange from a distance.

            B can end up with numbers below 0 or above 1. That's fine: it's
            bookkeeping, not a color anyone sees. Only the palette color it
            picks gets shown.
            """),
        ],
        align="start",
    )


if __name__ == "__main__":
    app.run()
