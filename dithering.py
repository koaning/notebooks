# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "marimo>=0.26.0",
#     "matplotlib==3.11.2",
#     "numpy==2.5.5",
#     "scikit-image==0.26.0",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from skimage import data

    return data, mo, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # How dithering works

    Say your screen (or printer, or e-ink display) can only show **black and white**.
    No grays. How do you show a photo?

    Dithering is the trick: you can't make a pixel gray, but you can mix black and
    white pixels so that, from a distance, your eye averages them into gray.
    """)


@app.cell
def _(data, np):
    photo = data.camera()[::2, ::2].astype(float) / 255
    gradient = np.tile(np.linspace(0, 1, 256), (48, 1))
    return gradient, photo


@app.cell
def _(plt):
    def show(images, titles, height=3.2):
        fig, axes = plt.subplots(
            1,
            len(images),
            figsize=(height * len(images), height),
            squeeze=False,
        )
        for ax, img, title in zip(axes[0], images, titles):
            ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(title)
            ax.axis("off")
        fig.tight_layout()
        return fig

    def block_mean(img, size=8):
        h = img.shape[0] // size * size
        w = img.shape[1] // size * size
        blocks = img[:h, :w].reshape(h // size, size, w // size, size)
        return blocks.mean(axis=(1, 3))

    return block_mean, show


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The naive approach: pick a cutoff

    The obvious move is to pick a cutoff. Brighter than the cutoff? White.
    Darker? Black. Every pixel decides on its own, without looking at its neighbours.

    Drag the cutoff and watch what happens to the gradient on top.
    """)


@app.cell
def _(mo):
    cutoff = mo.ui.slider(0, 1, step=0.01, value=0.5, label="cutoff", show_value=True)
    cutoff
    return (cutoff,)


@app.cell
def _(cutoff, gradient, photo, plt, show):
    fig_grad = show(
        [gradient, (gradient > cutoff.value).astype(float)],
        ["gradient", "after cutoff"],
        height=2.0,
    )
    fig_photo = show(
        [photo, (photo > cutoff.value).astype(float)],
        ["photo", "after cutoff"],
    )
    plt.close("all")
    [fig_grad, fig_photo]


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The smooth gradient turns into one hard edge. All the shades between
    "a bit dark" and "a bit light" collapse into the same color, so the coat and
    the sky lose all their texture. Moving the cutoff only moves the edge around.

    ## 2. Add some noise first

    Here's a strange fix: before applying the cutoff, nudge every pixel up or down
    by a random amount.

    Think about a pixel that's 30% gray. Without noise it's always black. With
    enough noise it lands above the cutoff some of the time, and it does so
    **about 30% of the time**. So a patch of 30% gray pixels turns into a patch
    that's roughly 30% white dots. Up close it's speckle, from a distance it's gray.
    """)


@app.cell
def _(mo):
    noise = mo.ui.slider(0, 1, step=0.05, value=0.0, label="noise amount", show_value=True)
    noise
    return (noise,)


@app.cell
def _(gradient, noise, np, photo):
    rng = np.random.default_rng(0)

    def noisy_cutoff(img):
        jitter = rng.uniform(-0.5, 0.5, img.shape) * noise.value
        return (img + jitter > 0.5).astype(float)

    grad_noisy = noisy_cutoff(gradient)
    photo_noisy = noisy_cutoff(photo)
    return grad_noisy, photo_noisy


@app.cell
def _(block_mean, grad_noisy, gradient, photo, photo_noisy, plt, show):
    fig_noise_grad = show(
        [gradient, grad_noisy],
        ["gradient", "noise + cutoff"],
        height=2.0,
    )
    fig_noise_photo = show(
        [photo, photo_noisy, block_mean(photo_noisy)],
        ["photo", "noise + cutoff", "squinting (8x8 average)"],
    )
    plt.close("all")
    [fig_noise_grad, fig_noise_photo]


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The right panel is what your eye does when you lean back: it averages
    neighbouring pixels. Turn the noise up and the gray comes back.

    To check that the averaging really recovers the original gray, take the
    gradient and, for each column, compare the true gray value with the fraction
    of white pixels after dithering. If it works, the dots sit on the diagonal.
    """)


@app.cell
def _(grad_noisy, gradient, noise, plt):
    fig_check, ax_check = plt.subplots(figsize=(5, 4))
    ax_check.plot([0, 1], [0, 1], color="lightgray", label="perfect")
    ax_check.scatter(gradient[0], grad_noisy.mean(axis=0), s=8, label="noise + cutoff")
    ax_check.set_xlabel("true gray value")
    ax_check.set_ylabel("fraction of white pixels in column")
    ax_check.set_title(f"noise amount = {noise.value}")
    ax_check.legend()
    fig_check.tight_layout()
    fig_check


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    At noise 0 you get a step: wrong almost everywhere. At noise 1 the dots hug
    the diagonal, because uniform noise of width 1 makes a pixel with gray value
    *v* come out white with probability exactly *v*.

    The catch: random noise looks grainy. The dots clump together in some spots and
    leave gaps in others. The next two methods keep the "right average" property
    but place the dots more carefully.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Ordered dithering: a pattern of cutoffs

    Instead of random nudges, give every pixel its **own cutoff**. The cutoffs come
    from a small tile, say 4x4. Each cell of the tile is one pixel's cutoff, so
    the tile covers a 4x4 block of pixels. Lay copies of it over the image like
    floor tiles and every pixel ends up under exactly one cell.

    The tile holds every cutoff from "very dark" to "very bright" exactly once.
    The number in each cell is its rank: cell 0 has the lowest cutoff and turns
    white first.

    So a flat patch of gray turns white in exactly the right fraction of cells.
    The only question left is *which* cells go first, and that's what the
    different tiles decide:

    - **Bayer** spreads the white cells out as evenly as possible.
    - **Cluster** grows them as one blob from the middle, like dots in a newspaper.

    Slide the gray level to see which cells turn on.
    """)


@app.cell
def _(np):
    def bayer(n):
        m = np.array([[0, 2], [3, 1]])
        while m.shape[0] < n:
            m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
        return m

    def cluster(n):
        ys, xs = np.mgrid[0:n, 0:n] - (n - 1) / 2
        dist = np.hypot(xs, ys)
        angle = np.arctan2(ys, xs)
        order = np.lexsort((angle.ravel(), dist.ravel()))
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

    def ordered_dither(img, ranks):
        n = ranks.shape[0]
        cutoffs = (ranks + 0.5) / n**2
        reps = (-(-img.shape[0] // n), -(-img.shape[1] // n))
        tiled = np.tile(cutoffs, reps)[: img.shape[0], : img.shape[1]]
        return (img > tiled).astype(float)

    return ordered_dither, tiles


@app.cell
def _(mo, tiles):
    tile_pick = mo.ui.dropdown(list(tiles), value="bayer 4x4", label="tile")
    gray_level = mo.ui.slider(0, 1, step=0.01, value=0.3, label="gray level", show_value=True)
    mo.hstack([tile_pick, gray_level], justify="start")
    return gray_level, tile_pick


@app.cell
def _(gray_level, np, ordered_dither, plt, tile_pick, tiles):
    ranks = tiles[tile_pick.value]
    n_tile = ranks.shape[0]
    patch = ordered_dither(np.full((32, 32), gray_level.value), ranks)
    lit = ordered_dither(np.full(ranks.shape, gray_level.value), ranks)

    fig_tile, (ax_map, ax_patch) = plt.subplots(1, 2, figsize=(7, 3.4))
    ax_map.imshow(lit, cmap="gray", vmin=-0.4, vmax=1.2, interpolation="nearest")
    for (row, col), rank in np.ndenumerate(ranks):
        ax_map.text(
            col,
            row,
            rank,
            ha="center",
            va="center",
            fontsize=12 if n_tile <= 4 else 7,
            color="black" if lit[row, col] else "white",
        )
    ax_map.set_title(f"{tile_pick.value}: {int(lit.sum())} of {n_tile**2} cells white")
    ax_patch.imshow(patch, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax_patch.set_title(f"flat gray {gray_level.value:.2f}, tiled")
    for ax in (ax_map, ax_patch):
        ax.axis("off")
    fig_tile.tight_layout()
    fig_tile
    return (ranks,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Here's that in action on an 8x8 crop of the photo, one square per pixel.
    The thick lines mark where one copy of the tile ends and the next begins.
    Each pixel compares its own gray value (left) with the cutoff of the tile
    cell it sits under (middle). If it's brighter, it turns white (right).
    """)


@app.cell
def _(np, ordered_dither, photo, plt, ranks):
    crop = photo[80:88, 104:112]
    n_crop = ranks.shape[0]
    crop_cutoffs = np.tile((ranks + 0.5) / n_crop**2, (-(-8 // n_crop), -(-8 // n_crop)))[:8, :8]
    crop_out = ordered_dither(crop, ranks)

    fig_crop, crop_axes = plt.subplots(1, 3, figsize=(10, 3.6))
    panels = [
        (crop, "pixel gray value"),
        (crop_cutoffs, "cutoff from the tile"),
        (crop_out, "result"),
    ]
    for crop_ax, (values, title) in zip(crop_axes, panels):
        crop_ax.imshow(values, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        if title != "result":
            for (pixel_row, pixel_col), value in np.ndenumerate(values):
                crop_ax.text(
                    pixel_col,
                    pixel_row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="black" if value > 0.5 else "white",
                )
        for edge in range(0, 9, n_crop):
            crop_ax.axhline(edge - 0.5, color="tab:red", linewidth=2.5)
            crop_ax.axvline(edge - 0.5, color="tab:red", linewidth=2.5)
        crop_ax.set_title(title)
        crop_ax.axis("off")
    fig_crop.tight_layout()
    fig_crop


@app.cell
def _(gradient, np, ordered_dither, photo, plt, ranks, show, tile_pick):
    photo_random = (
        photo + np.random.default_rng(0).uniform(-0.5, 0.5, photo.shape) > 0.5
    ).astype(float)
    fig_ord_grad = show(
        [gradient, ordered_dither(gradient, ranks)],
        ["gradient", tile_pick.value],
        height=2.0,
    )
    fig_ord_photo = show(
        [photo_random, ordered_dither(photo, ranks)],
        ["full noise + cutoff", tile_pick.value],
        height=4.0,
    )
    plt.close("all")
    [fig_ord_grad, fig_ord_photo]


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Compared with the noise version, Bayer looks clean and even, but you can see
    the repeating crosshatch pattern, especially in flat areas like the sky.
    Cluster tiles look like a printed newspaper photo: bigger tiles give rounder
    dots, but you lose fine detail because one tile can only make one dot.

    So far everything has been black and white. Next up: real colors.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Dithering with a color palette

    The same trick works with colors. Old hardware could only show a fixed set
    of colors, called a palette. Pick one: the Game Boy had 4 shades of green,
    PICO-8 (a fantasy console) has 16 colors, and so on.
    """)


@app.cell
def _(mo, np):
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
    palette_pick
    return palette_pick, palettes


@app.cell
def _(palette_pick, palettes, plt):
    palette = palettes[palette_pick.value]
    fig_palette, ax_palette = plt.subplots(figsize=(8, 0.6))
    ax_palette.imshow(palette[None], interpolation="nearest")
    ax_palette.set_title(f"{palette_pick.value}: {len(palette)} colors")
    ax_palette.axis("off")
    fig_palette
    return (palette,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With black and white, "apply the cutoff" meant "pick whichever of the two is
    closer". With a palette it's the same rule: replace every pixel with the
    **closest palette color**. Without dithering that gives flat blotches, because
    a whole region of slightly different skin tones all snaps to the same color.

    To dither, nudge every pixel before picking, using the same repeating tile of
    cutoffs from section 3. A pixel halfway between two palette colors then lands
    on one in some cells of the tile and on the other in the rest, and from a
    distance the mix looks like the color in between.
    The nudge size controls how far each pixel gets pushed. At 0 there's no
    dithering at all.
    """)


@app.cell
def _(data, mo, tiles):
    astronaut = data.astronaut()[::2, ::2].astype(float) / 255
    color_tile = mo.ui.dropdown(list(tiles), value="bayer 4x4", label="tile")
    nudge = mo.ui.slider(0, 1, step=0.05, value=0.4, label="nudge size", show_value=True)
    mo.hstack([color_tile, nudge], justify="start")
    return astronaut, color_tile, nudge


@app.cell
def _(np):
    def nearest_color(img, palette):
        dist = ((img[..., None, :] - palette) ** 2).sum(axis=-1)
        return palette[dist.argmin(axis=-1)]

    def ordered_dither_color(img, palette, ranks, spread):
        n = ranks.shape[0]
        cutoffs = (ranks + 0.5) / n**2 - 0.5
        reps = (-(-img.shape[0] // n), -(-img.shape[1] // n))
        tiled = np.tile(cutoffs, reps)[: img.shape[0], : img.shape[1]]
        return nearest_color(img + spread * tiled[..., None], palette)

    return nearest_color, ordered_dither_color


@app.cell
def _(
    astronaut,
    color_tile,
    nearest_color,
    nudge,
    ordered_dither_color,
    palette,
    palette_pick,
    plt,
    show,
    tiles,
):
    fig_color = show(
        [
            astronaut,
            nearest_color(astronaut, palette),
            ordered_dither_color(astronaut, palette, tiles[color_tile.value], nudge.value),
        ],
        [
            "original",
            f"{palette_pick.value}, no dither",
            f"{color_tile.value}, nudge {nudge.value}",
        ],
        height=4.0,
    )
    plt.close("all")
    fig_color


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Too small a nudge and you're back to blotches. Too big and every pixel gets
    pushed so far that colors from the other end of the palette show up as
    speckle. Somewhere in the middle, the skin and the flag get smooth shading
    out of only a handful of colors.

    Palettes with fewer colors need a bigger nudge, because the gaps between their
    colors are bigger. Try the Game Boy palette at 0.4 and then at 0.8.
    """)


if __name__ == "__main__":
    app.run()
