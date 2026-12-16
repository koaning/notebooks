# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.26.0",
#     "wigglystuff==0.6.2",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json

    import marimo as mo
    from wigglystuff import ManimWeb, StateViewer

    return ManimWeb, StateViewer, json, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Backpropagation, one path at a time

    One value, $a$, affects the loss twice. Follow the forward pass to see where
    it gets reused, then follow both gradient contributions back to $a$.

    The input is $x=2$ and the target is $t=5$. Use the player's next arrow to
    animate one step at a time, or scrub the timeline to revisit a step.

    Blue arrows carry values forward. Red and purple arrows carry gradient
    contributions backward. Read each pair of arrows to see what goes into
    the next calculation and what comes back.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    layout = mo.Html(
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,16rem),1fr));'
        'gap:0.75rem"><div>{weight}</div><div>{rate}</div></div>'
    )
    controls = layout.batch(
        weight=mo.ui.slider(
            -3, 3, step=0.05, value=1, label="Starting weight · w", show_value=True
        ),
        rate=mo.ui.slider(
            0, 1, step=0.01, value=0.01, label="Learning rate · η", show_value=True
        ),
    ).form(submit_button_label="Apply and rewind")
    controls
    return (controls,)


@app.cell(hide_code=True)
def _():
    x, target = 2, 5

    def forward(weight):
        a = weight * x
        b = a**2
        c = b + a
        loss = 0.5 * (c - target) ** 2
        return a, b, c, loss

    def backward(weight, a, c):
        dc = c - target
        db = dc  # ∂c/∂b = 1
        direct = dc  # ∂c/∂a along the direct edge = 1
        through_square = db * 2 * a
        da = direct + through_square
        dw = da * x
        dx = da * weight
        return {
            "dc": dc,
            "db": db,
            "throughSquare": through_square,
            "da": da,
            "dw": dw,
            "dx": dx,
        }

    def training_step(weight, rate):
        a, b, c, loss = forward(weight)
        gradients = backward(weight, a, c)
        next_weight = weight - rate * gradients["dw"]
        _, _, next_c, next_loss = forward(next_weight)
        return {
            "weight": weight,
            "rate": rate,
            "x": x,
            "target": target,
            "a": a,
            "b": b,
            "c": c,
            "loss": loss,
            **gradients,
            "nextWeight": next_weight,
            "nextC": next_c,
            "nextLoss": next_loss,
        }

    return backward, forward, training_step


@app.cell(hide_code=True)
def _():
    scene_source = r"""
    const {Player, Text, MathTexImage, RoundedRectangle, Line, Polygon, UpdateFromAlphaFunc,
           FadeIn, FadeOut, easeInOutCubic, easeOutCubic} = manim;
    const paper = "#fcfbf8", ink = "#222631", muted = "#60636e", border = "#dedcd6";
    const blue = "#245d81", direct = "#ac432a", square = "#6840a0", update = "#25674e";
    const {weight, rate, x, target, a, b, c, loss, dc, db, da, dw, dx,
           throughSquare, nextWeight, nextC, nextLoss} = values;
    const tex = String.raw;
    function fmt(n) {
        const magnitude = Math.abs(n);
        if (magnitude >= 10000 || (magnitude > 0 && magnitude < 0.0001)) {
            const [coefficient, exponent] = n.toExponential(3).split("e");
            return tex`${Number(coefficient)}\times 10^{${Number(exponent)}}`;
        }
        return String(Number(n.toPrecision(5)));
    }
    const term = n => n < 0 ? tex`\left(${fmt(n)}\right)` : fmt(n);
    const at = (x, y) => [x, y, 0];
    const left = -6.65;
    function label(text, x, y, {size = 25, color = muted, weight = 400, alignLeft = false} = {}) {
        const item = new Text({text, color, fontSize: size, fontFamily: "Inter, system-ui, sans-serif",
                              fontWeight: weight});
        return item.moveTo(at(alignLeft ? x + item.getWidth() / 2 : x, y));
    }
    async function math(latex, x, y, {
        size = 34, color = ink, maxWidth = Infinity, alignLeft = false, accents = [],
    } = {}) {
        // The player can seek and restore a typeset formula as a single texture.
        const item = new MathTexImage({latex, color, fontSize: size, renderer: "katex"});
        await item.waitForRender();
        for (const [part, color] of accents) item.getPart(part).setColor(color);
        if (item.getWidth() > maxWidth) item.scale(maxWidth / item.getWidth());
        return item.moveTo(at(alignLeft ? x + item.getWidth() / 2 : x, y));
    }
    const box = ({x, y, width}) =>
        new RoundedRectangle({width, height: 1.07, cornerRadius: 0.15, color: border, strokeWidth: 1.2})
            .setFill("#ffffff", 1).moveTo(at(x, y));

    const viewWidth = Math.min(width, container.parentElement.clientWidth || width);
    container.style.width = viewWidth + "px";
    const player = new Player(container, {
        width: viewWidth, height: viewWidth * height / width,
        frameHeight: 7.25, backgroundColor: paper, autoHideMs: 0, slidesMode: true,
    });
    const playerStyle = document.createElement("style");
    playerStyle.textContent = `
        .manim-web-container:not(:fullscreen) > [data-player-bar] {
            position: relative !important;
            background: ${ink} !important;
        }
        .manim-web-container > [data-player-bar] > div:last-child {
            flex-wrap: wrap;
        }
    `;
    container.appendChild(playerStyle);
    // The form replaces this widget when a new set of values is submitted.
    const removal = new MutationObserver(() => {
        if (!container.isConnected) {
            removal.disconnect();
            player.dispose();
        }
    });
    removal.observe(document.body, {childList: true, subtree: true});

    const nodes = {
        w: {x: -5.86, y: 1.47, width: 1.57, title: "w", value: weight},
        x: {x: -5.86, y: -0.02, width: 1.57, title: "x", value: x},
        a: {x: -3.48, y: 0.72, width: 2.0, title: "a = wx", value: a},
        b: {x: -0.62, y: 2.28, width: 2.0, title: "b = a^2", value: b},
        c: {x: 2.33, y: 0.72, width: 2.1, title: "c = b+a", value: c},
        loss: {x: 5.51, y: 0.72, width: 2.45, title: tex`L = \tfrac12(c-t)^2`, value: loss},
    };
    const number = node => math(fmt(node.value), node.x, node.y - 0.25,
                                {size: 30, color: blue, maxWidth: node.width - 0.28});
    function edge(from, to, backward, labels, {start = 0, end = 0, color = direct, maxWidth = 1.25} = {}) {
        const left = from.x + from.width / 2 + 0.08;
        const right = to.x - to.width / 2 - 0.08;
        const source = from.y + start;
        const target = to.y + end;
        const offset = 0.15;
        return {
            forward: {points: [at(left, source + offset), at(right, target + offset)],
                      value: from.value, labelAt: labels[0], color: blue},
            backward: {points: [at(right, target - offset), at(left, source - offset)],
                       value: backward, labelAt: labels[1], color},
            maxWidth,
        };
    }
    const wa = edge(nodes.w, nodes.a, dw, [[-4.55, 1.64], [-4.84, 0.87]], {end: 0.20, maxWidth: 0.68});
    const xa = edge(nodes.x, nodes.a, dx, [[-4.84, 0.52], [-4.55, -0.21]], {end: -0.20, maxWidth: 0.68});
    const ab = edge(nodes.a, nodes.b, throughSquare, [[-2.25, 2.05], [-1.76, 1.42]],
                    {start: 0.32, color: square});
    const bc = edge(nodes.b, nodes.c, db, [[1.32, 1.88], [0.59, 1.45]], {end: 0.32, color: square});
    const ac = edge(nodes.a, nodes.c, dc, [[-0.59, 1.03], [-0.59, -0.23]], {start: -0.18, end: -0.18});
    const cl = edge(nodes.c, nodes.loss, dc, [[3.89, 1.20], [3.89, 0.22]], {maxWidth: 0.88});

    function traceArrow(start, end, color) {
        const dx = end[0] - start[0], dy = end[1] - start[1];
        const distance = Math.hypot(dx, dy);
        const ux = dx / distance, uy = dy / distance;
        const point = (along, across) =>
            at(start[0] + ux * along - uy * across, start[1] + uy * along + ux * across);
        function outline(progress) {
            const tip = progress * distance;
            const head = Math.min(tip, 0.15);
            const neck = tip - head;
            const wing = 0.58 * head;
            const shaft = Math.min(0.022, wing);
            return [point(0, -shaft), point(neck, -shaft), point(neck, -wing), point(tip, 0),
                    point(neck, wing), point(neck, shaft), point(0, shaft)];
        }
        const arrow = new Polygon({vertices: outline(1), fillOpacity: 1, color, strokeWidth: 0});
        return new UpdateFromAlphaFunc(arrow, (shape, progress) => {
            shape.opacity = Math.min(1, progress * 12);
            shape.setVertices(outline(Math.max(0.0001, progress)));
        }, {duration: 0.54, rateFunc: easeInOutCubic});
    }

    await player.sequence(async scene => {
        const reveal = m => new FadeIn(m, {duration: 0.27, shift: at(0, -0.10), rateFunc: easeOutCubic});
        const dismiss = m => new FadeOut(m, {duration: 0.18, rateFunc: easeOutCubic});
        async function send(edges, direction, ...results) {
            const traces = [];
            const labels = [];
            for (const edge of edges) {
                const {points: [start, end], value, labelAt: [x, y], color} = edge[direction];
                traces.push(traceArrow(start, end, color));
                labels.push(math(fmt(value), x, y, {size: 26, color, maxWidth: edge.maxWidth}));
            }
            const arcLabels = await Promise.all(labels);
            const nodeLabels = await Promise.all(results);
            await scene.play(...traces);
            await scene.play(...arcLabels.map(reveal), ...nodeLabels.map(reveal));
        }

        const nodeTitles = await Promise.all(Object.values(nodes).map(node =>
            math(node.title, node.x, node.y + 0.20, {size: 30, maxWidth: node.width - 0.26})));
        scene.add(
            ...[wa, xa, ab, bc, ac, cl].map(({forward: {points: [start, end]}}) =>
                new Line({start, end, color: border, strokeWidth: 1.8})),
            ...Object.values(nodes).map(box),
            ...nodeTitles,
            ...await Promise.all([
                number(nodes.w), number(nodes.x),
                math(`t = ${target}`, nodes.loss.x, 1.62, {size: 24, color: muted}),
            ]),
            label("Through the square", -0.62, 3.19, {size: 23, color: square, weight: 550}),
            label("Direct path", -0.59, 0.17, {size: 22, color: direct, weight: 550}),
            new Line({start: at(left, -1.30), end: at(6.65, -1.30), color: border, strokeWidth: 1.3}),
        );

        async function caption(title, formula, detail, color, accents) {
            return [
                label(title, left, -1.70, {size: 25, color, weight: 640, alignLeft: true}),
                await math(formula, left, -2.40, {size: 44, maxWidth: 13.30, alignLeft: true, accents}),
                label(detail, left, -3.17, {size: 23, alignLeft: true}),
            ];
        }
        let current = await caption(
            "One value, two paths",
            tex`a \longrightarrow c \qquad a \longrightarrow b \longrightarrow c`,
            "Both paths use the same value of a.", blue,
        );
        async function showCaption(title, formula, detail, color, accents) {
            const next = await caption(title, formula, detail, color, accents);
            await scene.play(...current.map(dismiss));
            await scene.play(...next.map(reveal));
            current = next;
        }
        async function step(title, formula, detail, color, accents) {
            await scene.nextSlide();
            await showCaption(title, formula, detail, color, accents);
        }
        const partial = variable => tex`\frac{\partial L}{\partial ${variable}}`;
        const gradient = (name, value, x, y, color = direct) =>
            math(tex`\tfrac{\partial L}{\partial ${name}}=${fmt(value)}`,
                 x, y, {size: 25, color, maxWidth: 2.48});

        await scene.play(...current.map(m => new FadeIn(m, {duration: 0.01})));
        await scene.wait(0.35);
        await showCaption("Forward pass",
                          tex`a = wx,\qquad b = a^2,\qquad c = b+a,\qquad L = \tfrac12(c-t)^2`,
                          "Move left to right and keep each value for the backward pass.", blue);
        await send([wa, xa], "forward", number(nodes.a));
        await send([ab], "forward", number(nodes.b));
        await showCaption("Forward pass · add the inputs",
                          tex`c = b+a = ${fmt(b)} + ${term(a)} = ${fmt(c)}`,
                          "The sum becomes the prediction that goes into the loss.", blue);
        await send([ac, bc], "forward", number(nodes.c));
        await send([cl], "forward", number(nodes.loss));
        await scene.wait(2.1);

        await step("Start at the loss", tex`${partial("L")}=1,\qquad ${partial("c")}=c-t=${fmt(dc)}`,
                   "The loss sets the starting gradient for the backward pass.", direct);
        const seed = await gradient("L", 1, nodes.loss.x, -0.19);
        await scene.play(reveal(seed));
        await send([cl], "backward", gradient("c", dc, nodes.c.x, -0.19));
        await scene.wait(2.1);

        await step("Split at the addition",
                   tex`\frac{\partial c}{\partial a}\bigg|_{\rm direct}
                       = \frac{\partial c}{\partial b} = 1`,
                   "Each input to the addition receives the same gradient.", direct);
        await send([ac], "backward");
        await send([bc], "backward", gradient("b", db, nodes.b.x, 1.47, square));
        await scene.wait(2.1);

        await step("Follow the square",
                   tex`${partial("b")}\,(2a) = ${fmt(db)}\cdot ${term(2 * a)} = ${fmt(throughSquare)}`,
                   "Multiply the gradient arriving at the square by its local slope.", square);
        await send([ab], "backward");
        await scene.wait(2.1);

        await step("Add the two contributions",
                   [tex`\dfrac{\partial L}{\partial a}\,=\,`,
                    fmt(dc), tex`\,+\,`, term(throughSquare), tex`\,=\,${fmt(da)}`],
                   "The two contributions meet at a before the gradient moves on.", direct,
                   [[1, direct], [3, square]]);
        const total = await gradient("a", da, nodes.a.x, -0.19);
        await scene.play(reveal(total));
        await scene.wait(2.5);

        await step("Find the weight gradient",
                   tex`${partial("w")} = ${partial("a")}\,x = ${fmt(da)}\cdot ${x} = ${fmt(dw)}`,
                   "The local slope with respect to the weight is the input value.", direct);
        await send([wa, xa], "backward",
                   gradient("w", dw, nodes.w.x, 0.73), gradient("x", dx, nodes.x.x, -0.87));
        await scene.wait(2.5);

        await step("Take one gradient descent step",
                   tex`w' = w-\eta\,${partial("w")} = ${fmt(nextWeight)}`,
                   "Recompute the prediction and loss at the new weight.", update);
        const comparison = await math(
            tex`\eta=${fmt(rate)}\qquad c'=${fmt(nextC)}\qquad L: ${fmt(loss)}\longrightarrow ${fmt(nextLoss)}`,
            1.64, -0.82, {size: 30, color: update, maxWidth: 9.0},
        );
        await scene.play(reveal(comparison));
        await scene.wait(3.2);
    });
    player.seek(0.01);
    """
    return (scene_source,)


@app.cell(hide_code=True)
def _(controls):
    settings = controls.value or {"weight": 1, "rate": 0.01}
    return (settings,)


@app.cell(hide_code=True)
def _(ManimWeb, json, mo, scene_source, settings, training_step):
    values = training_step(**settings)
    code = "const values = " + json.dumps(values) + ";\n" + scene_source
    mo.ui.anywidget(ManimWeb(code=code, width=900, height=455))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Try it.** At $w=1$, the two contributions to $\partial L/\partial a$
    are $1$ and $4$. Can you find a starting weight where they cancel?
    With $w=1$, compare one update at $\eta=0.01$ with one at $\eta=0.5$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## From one step to a training loop

    This loop starts from the same weight and learning rate as the animation.
    Play it or step through the highlighted Python lines. The charts record the
    weight, loss, and weight gradient before each update. Step 0 is the starting
    point. The loop stops early if the loss exceeds $10^{12}$.
    """)
    return


@app.cell(hide_code=True)
def _(backward, forward):
    def gradient_descent(weight, rate, updates):
        history = []
        for iteration in range(updates + 1):
            a, b, c, loss = forward(weight)
            gradient = backward(weight, a, c)["dw"]
            history.append((weight, loss, gradient))
            if loss > 1e12 or iteration == updates:
                break
            weight -= rate * gradient
        return history

    return (gradient_descent,)


@app.cell(hide_code=True)
def _():
    from math import log10

    def training_charts(history, full_history, updates):
        left, right = 76, 386
        plot_height = 54
        output = [
            '<svg xmlns="http://www.w3.org/2000/svg" width="100%" viewBox="0 0 408 314"'
            ' role="img" aria-label="Weight, loss, and weight gradient by update"'
            ' style="display:block;font:12px system-ui,sans-serif">',
            '<rect x="1" y="1" width="406" height="312" rx="12" fill="#fcfbf8" stroke="#dedcd6"/>',
        ]
        if history:
            cursor = left + (right - left) * (len(history) - 1) / updates
            output.append(
                f'<line x1="{cursor:.2f}" x2="{cursor:.2f}" y1="39" y2="276"'
                ' stroke="#a3a6ae" stroke-dasharray="3 4" opacity="0.6"/>'
            )
        loss_floor = 1e-24
        series = [
            ("Weight", "#245d81", float),
            ("Loss · log scale", "#25674e", lambda loss: log10(max(loss_floor, loss))),
            ("Weight gradient", "#ac432a", float),
        ]
        for column, (title, color, scale) in enumerate(series):
            top = 38 + column * 92
            bottom = top + plot_height
            samples = [row[column] for row in full_history]
            scaled = [scale(value) for value in samples]
            low, high = min(scaled), max(scaled)
            low_label = f"{min(samples):.3g}"
            high_label = f"{max(samples):.3g}"
            if column == 1 and min(samples) < loss_floor:
                low_label = "≤1e-24"
                if low == high:
                    high_label = low_label
            high_tick = top if high != low else (top + bottom) / 2
            value = f"{history[-1][column]:.4g}" if history else "—"
            output.extend([
                f'<text x="20" y="{top - 11}" fill="#222631" font-weight="650">{title}</text>',
                f'<text x="{right}" y="{top - 11}" text-anchor="end" fill="{color}"'
                f' font-weight="650">{value}</text>',
                f'<path d="M {left} {top} H {right} M {left} {bottom} H {right}"'
                ' stroke="#dedcd6" fill="none"/>',
                f'<text x="{left - 8}" y="{high_tick + 4}" fill="#60636e" text-anchor="end">{high_label}</text>',
            ])
            if high != low:
                output.append(
                    f'<text x="{left - 8}" y="{bottom + 4}" fill="#60636e" text-anchor="end">{low_label}</text>'
                )
            points = []
            for index, row in enumerate(history):
                sample = scale(row[column])
                position = (sample - low) / (high - low) if high != low else 0.5
                points.append((left + (right - left) * index / updates, bottom - plot_height * position))
            if points:
                path = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
                x, y = points[-1]
                output.extend([
                    f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2.2"'
                    ' stroke-linecap="round" stroke-linejoin="round"/>',
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.5" fill="{color}"/>',
                ])
        output.append(
            f'<text x="{left}" y="298" fill="#60636e">0</text>'
            f'<text x="{(left + right) / 2}" y="298" text-anchor="middle" fill="#60636e">Updates</text>'
            f'<text x="{right}" y="298" text-anchor="end" fill="#60636e">{updates}</text></svg>'
        )
        return "".join(output)

    return (training_charts,)


@app.cell(hide_code=True)
def _(StateViewer, gradient_descent, mo, settings, training_charts):
    updates = 12
    full_history = gradient_descent(**settings, updates=updates)

    def draw(history):
        return training_charts(history, full_history, updates)

    trace = StateViewer(
        gradient_descent,
        draw,
        kwargs={**settings, "updates": updates},
        variables=["iteration", "weight", "a", "b", "c", "loss", "gradient"],
        timeline_func=lambda iteration=0: iteration,
        timeline_label="Update",
        interval_ms=145,
    )
    mo.ui.anywidget(trace)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    Adapted from the [Data Analysis Block Course walkthrough](https://rub-ep1.github.io/Data-Analysis-Block-Course-2026/slides/lectures/Lecture_1A/widgets/backpropagation/index.html).
    """)
    return


if __name__ == "__main__":
    app.run()
