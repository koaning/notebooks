# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "altair==6.4.0",
#     "implicit==0.7.3",
#     "marimo==0.26.1",
#     "numpy==2.5.5",
#     "polars==2.2.0",
#     "scipy==1.18.1",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # What if we just used Polars?

    The Netflix Prize made matrix factorisation famous, and ALS is a classic way to
    fit one. But the question underneath is very Bayesian: **given that you saw A, B
    and C, how likely is it that you want to see X?** That is counting, and Polars is
    good at counting.

    So here is the simplest benchmark we could think of: naive Bayes in a few Polars
    joins, against ALS, against just recommending whatever is popular. And then: can two
    more Polars filters boost it?
    """)
    return


@app.cell
def _():
    import os

    # ALS does its own threading. This has to be set before BLAS gets loaded.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    import hashlib
    import io
    import time
    import urllib.request
    import zipfile
    from itertools import product

    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl
    from implicit.als import AlternatingLeastSquares
    from scipy.sparse import csr_matrix

    return (
        AlternatingLeastSquares,
        alt,
        csr_matrix,
        hashlib,
        io,
        mo,
        np,
        pl,
        product,
        time,
        urllib,
        zipfile,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The data

    [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) from GroupLens stands
    in for the Netflix Prize data. We treat a rating of 4 or 5 as "wanted to see it"
    and drop the rest. That is an assumption: a low rating also means somebody chose to
    watch the film.
    """)
    return


@app.cell
def _(hashlib, io, mo, pl, urllib, zipfile):
    DATA_URL = "https://huggingface.co/datasets/Recommenders/MovieLens/resolve/60852f2c4ed6af3ff3e9a0fed926a4b1c83e9f27/ml-1m.zip"
    DATA_SHA256 = "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"

    zip_path = mo.notebook_dir() / ".cache" / "ml-1m.zip"
    if zip_path.exists():
        zip_bytes = zip_path.read_bytes()
    else:
        with urllib.request.urlopen(DATA_URL, timeout=60) as response:
            zip_bytes = response.read()
    if hashlib.sha256(zip_bytes).hexdigest() != DATA_SHA256:
        raise ValueError(f"Checksum mismatch for ml-1m.zip, delete {zip_path} if it exists")
    zip_path.parent.mkdir(exist_ok=True)
    zip_path.write_bytes(zip_bytes)

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        ratings_csv = archive.read("ml-1m/ratings.dat").replace(b"::", b",")
        movie_lines = archive.read("ml-1m/movies.dat").decode("latin-1").splitlines()

    ratings = pl.read_csv(
        ratings_csv,
        has_header=False,
        schema={"user": pl.UInt16, "item": pl.UInt16, "rating": pl.UInt8, "timestamp": pl.UInt32},
    )
    movies = pl.DataFrame(
        [line.split("::") for line in movie_lines],
        schema=["item", "title", "genres"],
        orient="row",
    ).with_columns(pl.col("item").cast(pl.UInt16))
    return movies, ratings


@app.cell
def _(pl, ratings):
    likes = (
        ratings.filter(pl.col("rating") >= 4)
        .sort("user", "timestamp", "item")
        .select("user", "item", "timestamp")
    )
    return (likes,)


@app.cell(hide_code=True)
def _(likes, mo, movies, pl):
    mo.vstack(
        [
            mo.md(
                f"That leaves **{len(likes):,} likes** from **{likes['user'].n_unique():,} users** "
                f"on **{likes['item'].n_unique():,} films**."
            ),
            likes.head(50)
            .join(movies, on="item", how="left", maintain_order="left")
            .with_columns(pl.from_epoch("timestamp")),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## No peeking at the future

    A popular way to split is to hide each user's last few films and train on the rest.
    That leaks: if you were active in June, the model gets to learn from what everybody
    else did in July. So we pick a **cutoff date** for everybody instead.

    - **Counting** only uses likes from before the cutoff, for everybody.
    - **Held out** are the last 5 likes of each user with at least 10, if all 5 happened
      after the cutoff.
    - **Given** to the model is what that user liked before the first held-out film. Likes
      in the same second as that film are dropped, because we can't tell which came first.

    We do this twice. Settings are picked on **validation**, with an early cutoff and
    without any data from after the later one. The **test** uses that later cutoff, counts
    again on everything before it, and never picks a setting.

    It is not an untouched test set though. We saw test scores for earlier versions of this
    notebook, and extended the grids for the boosts and for ALS after that. So read the test
    scores as a bit optimistic.
    """)
    return


@app.cell
def _(likes, pl):
    def split(likes, cutoff):
        held_out = (
            likes.filter(pl.len().over("user") >= 10)
            .group_by("user", maintain_order=True)
            .tail(5)
            .filter(pl.col("timestamp").min().over("user") >= cutoff)
        )
        first_held_out = held_out.group_by("user").agg(until=pl.col("timestamp").min())
        given = (
            likes.join(first_held_out, on="user", maintain_order="left")
            .filter(pl.col("timestamp") < pl.col("until"))
            .drop("until")
        )
        held_out = held_out.join(given, on="user", how="semi", maintain_order="left")
        past = likes.filter(pl.col("timestamp") < cutoff)
        return past, given, held_out

    tune_cutoff, test_cutoff = (
        likes["timestamp"].quantile(q, interpolation="nearest") for q in [0.8, 0.9]
    )
    tune_past, tune_given, tune_held_out = split(
        likes.filter(pl.col("timestamp") < test_cutoff), tune_cutoff
    )
    test_past, test_given, test_held_out = split(likes, test_cutoff)
    return (
        test_cutoff,
        test_given,
        test_held_out,
        test_past,
        tune_cutoff,
        tune_given,
        tune_held_out,
        tune_past,
    )


@app.cell(hide_code=True)
def _(
    mo,
    pl,
    test_cutoff,
    test_held_out,
    test_past,
    tune_cutoff,
    tune_held_out,
    tune_past,
):
    mo.ui.table(
        pl.DataFrame(
            {
                "split": name,
                "cutoff": cutoff,
                "likes to count": len(past),
                "users to evaluate": held_out["user"].n_unique(),
            }
            for name, cutoff, past, held_out in [
                ("validation", tune_cutoff, tune_past, tune_held_out),
                ("test", test_cutoff, test_past, test_held_out),
            ]
        ).with_columns(pl.from_epoch("cutoff").dt.date()),
        selection=None,
        show_download=False,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The Bayes idea

    Bayes' rule, plus the naive assumption that your films are independent of each other
    once we know that you want to see X:

    $$P(X \mid A, B, C) \propto P(X) \cdot P(A \mid X) \cdot P(B \mid X) \cdot P(C \mid X)$$

    Every term is a count. With $U$ users, $n_X$ who liked X, $n_{AX}$ who liked both,
    and $P(A) = n_A / U$:

    $$P(A \mid X) = \frac{n_{AX} + \alpha P(A)}{n_X + \alpha}$$

    The only knob is $\alpha$, the strength of the prior. It is as if every film X starts
    out with $\alpha$ imaginary, perfectly average viewers. A film with few real viewers
    needs more than one lucky overlap to stand out.

    Take logs, divide by $P(A)$ (the same for every X, so the ranking doesn't change),
    and pull out the part that doesn't need $n_{AX}$. For a history of $h$ films:

    $$\text{score}(X) = \log n_X + h \log \frac{\alpha}{n_X + \alpha} + \sum_{A} \log\left(1 + \frac{n_{AX}}{\alpha P(A)}\right)$$

    Pairs that never occur together add $\log 1 = 0$, so we only need the pairs that do.

    ### Two boosts

    Textbook naive Bayes ignores time: all your films count equally, in any order. Both
    of these are one extra filter in Polars:

    - **recent**: only use your latest few films as evidence. It also leaves fewer
      correlated films to double count.
    - **next**: only count a pair if people liked X *after* A, within their next `window`
      likes. $n_{AX}$ goes from "liked both" to "liked A, then soon X".

    The formula stays the same, so with **next** it is a ranking trick more than
    textbook Bayes.
    """)
    return


@app.cell
def _(pl):
    def fit_bayes(past, window=None):
        """Count the likes per film, and per pair of films."""
        films = past.group_by("item").agg(n=pl.len().cast(pl.UInt16)).with_columns(
            p=pl.col("n") / past["user"].n_unique()
        )
        ordered = past.lazy().with_columns(
            position=pl.int_range(pl.len(), dtype=pl.Int16).over("user")
        )
        pairs = ordered.rename({"item": "seen"}).join(ordered, on="user", suffix="_x")
        if window is None:
            pairs = pairs.filter(pl.col("seen") != pl.col("item"))
        else:
            pairs = pairs.filter(
                pl.col("timestamp_x") > pl.col("timestamp"),
                pl.col("position_x") - pl.col("position") <= window,
            )
        pairs = (
            pairs.group_by("seen", "item")
            .agg(n_both=pl.len().cast(pl.UInt16))
            .collect(engine="streaming")  # the self-join is big, so don't hold it in memory
        )
        return films, pairs

    def recommend_bayes(model, given, users, alpha, recent=None, k=10):
        """Top k films per user. Without any given films this is just popularity."""
        films, pairs = model
        given = given.filter(pl.col("user").is_in(users)).select("user", seen="item")
        used = given if recent is None else given.group_by("user", maintain_order=True).tail(recent)

        # One row per pair of films that were liked together: log(1 + n_AX / (alpha * P(A)))
        evidence = (
            pairs.join(used, on="seen", how="semi")
            .join(films.select(seen="item", p_seen="p"), on="seen")
            .select(
                "seen",
                "item",
                weight=(pl.col("n_both") / (alpha * pl.col("p_seen"))).log1p().cast(pl.Float32),
            )
        )
        # h should only count films that the model knows about
        used = used.join(films.select(seen="item"), on="seen", how="semi")

        top = []
        for start in range(0, len(users), 100):  # batches keep the memory in check
            batch = pl.DataFrame({"user": users[start : start + 100]}, schema={"user": pl.UInt16})
            seen = used.join(batch, on="user", how="semi")
            summed = (
                seen.lazy()
                .join(evidence.lazy(), on="seen")
                .group_by("user", "item")
                .agg(pl.col("weight").cast(pl.Float64).sum())
                .collect(engine="streaming")
            )
            top.append(
                batch.join(seen.group_by("user").agg(h=pl.len()), on="user", how="left")
                .join(films, how="cross")
                .join(given, left_on=["user", "item"], right_on=["user", "seen"], how="anti")
                .join(summed, on=["user", "item"], how="left")
                .select(
                    "user",
                    "item",
                    score=pl.col("n").log()
                    + pl.col("h").fill_null(0) * (alpha / (pl.col("n") + alpha)).log()
                    + pl.col("weight").fill_null(0),
                )
                .sort("user", "score", "item", descending=[False, True, False])
                .group_by("user", maintain_order=True)
                .head(k)
            )
        return pl.concat(top)

    return fit_bayes, recommend_bayes


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Try it

    Pick some films you like. This uses the same function as the benchmark below, with
    plain naive Bayes: the $\alpha$ that did best on validation, and the counts from before
    the test cutoff. All the films you pick are used. The boosts need to know the order in
    which you liked them, and a list of picks doesn't have one. The first run has to wait
    for the benchmark.
    """)
    return


@app.cell
def _(likes, mo, movies):
    demo_titles = movies.join(likes, on="item", how="semi").sort("title")
    demo_films = mo.ui.multiselect(
        options=dict(zip(demo_titles["title"], demo_titles["item"])),
        value=["Alien (1979)", "Blade Runner (1982)", "Terminator, The (1984)"],
        label="Films you like",
        full_width=True,
    )
    demo_films
    return (demo_films,)


@app.cell
def _(best_settings, demo_films, final_bayes, mo, movies, pl, recommend_bayes):
    demo_given = pl.DataFrame(
        {"user": [0] * len(demo_films.value), "item": demo_films.value},
        schema={"user": pl.UInt16, "item": pl.UInt16},
    )
    demo_top = (
        recommend_bayes(final_bayes, demo_given, [0], best_settings["Bayes"]["alpha"])
        .join(movies, on="item", how="left", maintain_order="left")
        .select("title", "genres", pl.col("score").round(2).alias("ranking score"))
    )
    demo_note = (
        "The score only ranks films, it is not a calibrated probability."
        if demo_films.value
        else "Nothing selected, so all that is left is the prior: the most popular films."
    )
    mo.vstack([mo.ui.table(demo_top, selection=None), mo.md(demo_note)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The benchmark

    Every method counts the same past likes, gets the same films per user, and recommends
    10 new films to the same users. We compare those with the 5 held-out films:

    - **recall@10**: the share of a user's 5 held-out films that we recommended
    - **hit rate@10**: the share of users for whom we got at least one right

    We use every user that the cutoff leaves us with, so there is no need to sample. ALS
    learns the films from everybody's past likes, and then fits each user on the films they
    were given. It gets to try **recent** as well, otherwise boosting Bayes wouldn't be fair.

    This is implicit-feedback ALS on a ranking task, not a replay of the Netflix Prize:
    that was about predicting star ratings (RMSE), and the winner was a blend of many
    models in which matrix factorisation was an important part, not ALS alone.
    """)
    return


@app.cell
def _(AlternatingLeastSquares, csr_matrix, np, pl):
    def recommend_popular(past, given, users, k=10):
        films = past.group_by("item").agg(score=pl.len())
        return (
            pl.DataFrame({"user": users}, schema={"user": pl.UInt16})
            .join(films, how="cross")
            .join(given, on=["user", "item"], how="anti")
            .sort("user", "score", "item", descending=[False, True, False])
            .group_by("user", maintain_order=True)
            .head(k)
        )

    def to_matrix(likes):
        values = np.ones(len(likes), dtype=np.float32)
        # ids go up to 6040 users and 3952 films, so we can use them as positions
        return csr_matrix((values, (likes["user"], likes["item"])), shape=(6041, 3953))

    def fit_als(past, factors, alpha):
        als = AlternatingLeastSquares(
            factors=factors, alpha=alpha, iterations=15, random_state=42, use_gpu=False
        )
        als.fit(to_matrix(past), show_progress=False)
        return als, np.setdiff1d(np.arange(3953), past["item"])

    def recommend_als(model, given, users, recent=None, k=10):
        als, unknown_films = model
        used = given if recent is None else given.group_by("user", maintain_order=True).tail(recent)
        user_factors = als.recalculate_user(users, to_matrix(used)[users])
        scores = user_factors @ als.item_factors.T
        scores[to_matrix(given)[users].nonzero()] = -np.inf
        scores[:, unknown_films] = -np.inf
        top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        return pl.DataFrame(
            {"user": np.repeat(users, k), "item": top.ravel()},
            schema={"user": pl.UInt16, "item": pl.UInt16},
        )

    return fit_als, recommend_als, recommend_popular


@app.cell
def _(pl):
    def count_hits(recommended, held_out):
        """How many of the 5 held-out films did each user get?"""
        return (
            held_out.join(
                recommended.select("user", "item", hit=1), on=["user", "item"], how="left"
            )
            .group_by("user")
            .agg(hits=pl.col("hit").count())
            .sort("user")["hits"]
        )

    def metrics(hits):
        return {"recall@10": hits.mean() / 5, "hit rate@10": (hits > 0).mean()}

    return count_hits, metrics


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Tuning on validation
    """)
    return


@app.cell
def _(
    count_hits,
    fit_als,
    fit_bayes,
    metrics,
    pl,
    product,
    recommend_als,
    recommend_bayes,
    recommend_popular,
    tune_given,
    tune_held_out,
    tune_past,
):
    tune_users = tune_held_out["user"].unique().sort().to_numpy()

    def bayes_scores():
        grid = [("Bayes", None, [None], [300, 3000, 30_000])] + [
            ("Bayes + recent + next", window, [1, 2, 3, 5], [100, 300, 1000])
            for window in [5, 10, 20, 50]
        ]
        for method, window, recents, alphas in grid:
            model = fit_bayes(tune_past, window)
            for recent, alpha in product(recents, alphas):
                top = recommend_bayes(model, tune_given, tune_users, alpha, recent)
                settings = {"window": window, "recent": recent, "alpha": alpha}
                yield {"method": method} | settings | metrics(count_hits(top, tune_held_out))

    def als_scores():
        for factors, alpha in product([16, 32, 64, 128], [1, 10, 30]):
            model = fit_als(tune_past, factors, alpha)
            for recent in [None, 2, 3, 5, 10]:
                method = "ALS" if recent is None else "ALS + recent"
                top = recommend_als(model, tune_given, tune_users, recent)
                settings = {"factors": factors, "recent": recent, "alpha": alpha}
                yield {"method": method} | settings | metrics(count_hits(top, tune_held_out))

    tuning = pl.DataFrame(
        [
            {"method": "Popularity"}
            | metrics(count_hits(recommend_popular(tune_past, tune_given, tune_users), tune_held_out)),
            *bayes_scores(),
            *als_scores(),
        ],
        infer_schema_length=None,
    ).select("method", "window", "recent", "factors", "alpha", "recall@10", "hit rate@10")

    best = (
        tuning.sort("recall@10", descending=True, maintain_order=True)
        .unique("method", keep="first", maintain_order=True)
        .sort("recall@10", maintain_order=True)
    )
    best_settings = {row["method"]: row for row in best.rows(named=True)}
    return best, best_settings, tuning


@app.cell(hide_code=True)
def _(best, mo, pl, tuning):
    def tuning_table(frame):
        return mo.ui.table(
            frame,
            selection=None,
            show_download=False,
            format_mapping={"alpha": "{:,.0f}", "recall@10": "{:.3f}", "hit rate@10": "{:.3f}"},
        )

    def best_per(knob, method):
        """Validation recall for each value of one knob, with the other knobs at their best."""
        others = [name for name in ["window", "recent", "alpha"] if name != knob]
        return (
            tuning.filter(pl.col("method") == method)
            .join(best, on=["method", *others], how="semi", nulls_equal=True)
            .select(knob, "recall@10")
            .sort(knob)
        )

    boosted = "Bayes + recent + next"
    mo.vstack(
        [
            mo.md("The best settings per method:"),
            tuning_table(best),
            mo.md("Validation recall@10 for plain Bayes by alpha, and for each knob of boosted Bayes:"),
            mo.hstack(
                [
                    mo.vstack([mo.md(f"**{label}**"), tuning_table(best_per(knob, method))])
                    for label, knob, method in [
                        ("plain: alpha", "alpha", "Bayes"),
                        ("boosted: window", "window", boosted),
                        ("boosted: recent", "recent", boosted),
                        ("boosted: alpha", "alpha", boosted),
                    ]
                ],
                widths="equal",
            ),
            mo.md(r"""
    For Bayes, alpha is the number of imaginary viewers. For ALS it is something else: how
    much a like counts compared to an unseen film.

    Plain naive Bayes likes a strong prior. A likely reason is the "naive" part: somebody who
    liked Alien probably liked Aliens too, but the model counts those as two independent
    pieces of evidence and gets overconfident. A large alpha tones that down.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The test set
    """)
    return


@app.cell
def _(
    best_settings,
    count_hits,
    fit_als,
    fit_bayes,
    metrics,
    pl,
    recommend_als,
    recommend_bayes,
    recommend_popular,
    test_given,
    test_held_out,
    test_past,
    time,
):
    test_users = test_held_out["user"].unique().sort().to_numpy()
    test_models, test_hits, result_rows = {}, {}, []
    for method, tuned in best_settings.items():
        started = time.perf_counter()
        if method == "Popularity":  # one query, so there is no separate fit
            fitted = started
            test_top = recommend_popular(test_past, test_given, test_users)
        elif method.startswith("Bayes"):
            test_models[method] = fit_bayes(test_past, tuned["window"])
            fitted = time.perf_counter()
            test_top = recommend_bayes(
                test_models[method], test_given, test_users, tuned["alpha"], tuned["recent"]
            )
        else:
            test_models[method] = fit_als(test_past, tuned["factors"], tuned["alpha"])
            fitted = time.perf_counter()
            test_top = recommend_als(test_models[method], test_given, test_users, tuned["recent"])
        scored = time.perf_counter()

        test_hits[method] = count_hits(test_top, test_held_out)
        result_rows.append(
            {"method": method}
            | metrics(test_hits[method])
            | {"fit (s)": fitted - started, "score (s)": scored - fitted}
        )

    results = pl.DataFrame(result_rows).sort("recall@10", descending=True)
    final_bayes = test_models["Bayes"]
    return final_bayes, results, test_hits


@app.cell(hide_code=True)
def _(alt, mo, results):
    bars = (
        alt.Chart(results)
        .encode(
            x=alt.X("recall@10:Q", title="test recall@10", axis=alt.Axis(tickCount=5, format=".2f")),
            y=alt.Y("method:N", title=None, sort="-x", axis=alt.Axis(labelLimit=200)),
            tooltip=["method", alt.Tooltip("recall@10:Q", format=".4f")],
        )
        .properties(width=480, height=200)
    )
    mo.vstack(
        [
            mo.ui.table(
                results,
                selection=None,
                show_download=False,
                format_mapping={
                    "recall@10": "{:.3f}",
                    "hit rate@10": "{:.3f}",
                    "fit (s)": "{:.2f}",
                    "score (s)": "{:.2f}",
                },
            ),
            bars.mark_bar(size=22, color="#2a78d6", cornerRadiusEnd=4)
            + bars.mark_text(align="left", dx=5, color="#898781").encode(
                text=alt.Text("recall@10:Q", format=".3f")
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo, results, test_hits):
    recall = dict(zip(results["method"], results["recall@10"]))

    def compare(label, bayes, als):
        """One table row. Same users for both methods, so take the gap user by user."""
        gap_per_user = (test_hits[bayes].cast(int) - test_hits[als].cast(int)) / 5
        gap = gap_per_user.mean()
        error = gap_per_user.std() / len(gap_per_user) ** 0.5
        if abs(gap) < 2 * error:
            verdict = "too close to call"
        else:
            verdict = "Bayes is ahead" if gap > 0 else "ALS is ahead"
        return (
            f"| {label} | {recall[bayes]:.3f} | {recall[als]:.3f} "
            f"| {recall[bayes] / recall[als]:.0%} | {gap:+.3f} ± {error:.3f} | {verdict} |"
        )

    mo.md(f"""
    ## So, how close does Polars get to ALS?

    | test recall@10 | Bayes | ALS | Bayes as % of ALS | gap | |
    |---|---|---|---|---|---|
    {compare("plain", "Bayes", "ALS")}
    {compare("boosted", "Bayes + recent + next", "ALS + recent")}

    The ± is the standard error over {len(test_hits["Bayes"]):,} users. We call a gap too
    close to call when it is less than twice that. Popularity, the floor, gets
    {recall["Popularity"]:.3f}.

    Two things to keep in mind. MovieLens timestamps say when somebody *rated* a film, not
    when they watched it, and people rate many films in one sitting. So the order partly
    reflects how the website listed its films, and a boost that uses the order can pick that
    up. And ALS has no notion of order: a fair opponent for **next** would be a sequence model.
    """)
    return


if __name__ == "__main__":
    app.run()
