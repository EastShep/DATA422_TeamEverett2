# Team 2 Final Project: U.S. Airline Delays (Shiny for Python)
# Run with:  shiny run Team2_TsungSorianoShepard_Final.py
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import statsmodels.formula.api as smf
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from shiny import App, ui, render, reactive

# ------------------------------------------------------------------
# 1. Load and clean the data (same steps as our notebooks)
# ------------------------------------------------------------------
HERE = Path(__file__).parent
df = pd.read_csv(HERE / "Airline_Delay_Cause_Jan_2022_to_July_2026.csv", encoding="utf-8-sig")
df = df.dropna(subset=["arr_flights", "arr_del15"])
df["delay_rate"] = df.arr_del15 / df.arr_flights * 100
df = df[df.arr_flights >= 20].copy()

names = df.groupby("carrier").carrier_name.last()        # one name per airline code
df["airline"] = df.carrier.map(names)
df["spring"] = df.month.isin([3, 4, 5]).astype(int)
df["summer"] = df.month.isin([6, 7, 8]).astype(int)
df["winter"] = df.month.isin([12, 1, 2]).astype(int)
df["log_flights"] = np.log(df.arr_flights)
df["date"] = pd.to_datetime(dict(year=df.year, month=df.month, day=1))

CAUSES = {"carrier_ct": "Air Carrier", "weather_ct": "Weather", "nas_ct": "NAS",
          "security_ct": "Security", "late_aircraft_ct": "Late Aircraft"}
COLORS = {"Air Carrier": "#1f77b4", "Weather": "#ff7f0e", "NAS": "#2ca02c",
          "Security": "#d62728", "Late Aircraft": "#9467bd"}
BLUE, RED, GREY = "#1f4e79", "#c0392b", "#9aa5b1"
plt.rcParams.update({"figure.constrained_layout.use": True, "figure.dpi": 96, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def rate(d, by):
    """Delay rate (% of flights 15+ min late) for each group."""
    g = d.groupby(by).agg(delayed=("arr_del15", "sum"), flights=("arr_flights", "sum"))
    return g.delayed / g.flights * 100


def no_data():
    fig, ax = plt.subplots()
    ax.text(0.5, 0.5, "No data for these filters", ha="center", va="center")
    ax.axis("off")
    return fig


# ------------------------------------------------------------------
# 2. User interface
# ------------------------------------------------------------------
overview = ui.nav_panel(
    "Overview",
    ui.h2("What makes U.S. flights late?"),
    ui.p("Team 2: Natelie Tsung, John Soriano and Easton Shepard"),
    ui.layout_columns(
        ui.value_box("Rows of data", f"{len(df):,}"),
        ui.value_box("Airlines", f"{df.carrier.nunique()}"),
        ui.value_box("Airports", f"{df.airport.nunique()}"),
        ui.value_box("Overall delay rate", f"{df.arr_del15.sum() / df.arr_flights.sum() * 100:.1f}%"),
    ),
    ui.layout_columns(
        ui.card(
            ui.card_header("About our data"),
            ui.p("Our data comes from the Bureau of Transportation Statistics (January 2022 to July 2026). "
                 "Each row is one airline at one airport in one month. The delay rate is the percent of "
                 "flights that arrived 15 or more minutes late. We use a rate instead of a count so busy "
                 "airlines and airports are compared fairly. We only keep rows with at least 20 flights, "
                 "because a month with only a few flights can show 0% or 100% by chance."),
            ui.p("The five delay causes are Air Carrier (the airline's own problem), Weather, "
                 "NAS (air traffic control and airport congestion), Security, and Late Aircraft "
                 "(the plane arrived late from its last flight)."),
        ),
        ui.card(
            ui.card_header("Our questions and where to find them"),
            ui.tags.ul(
                ui.tags.li(ui.strong("Which factors explain the delay rate? "), "Models tab, Regression."),
                ui.tags.li(ui.strong("What will delays look like next year? "), "Models tab, Forecast."),
                ui.tags.li(ui.strong("Which delay causes move together? "), "Models tab, PCA."),
                ui.tags.li(ui.strong("Can airports be grouped by their delay causes? "), "Models tab, Clusters."),
                ui.tags.li(ui.strong("How do delays change by airline, cause and time? "), "Visualizations tab."),
                ui.tags.li(ui.strong("Want to look at the raw data? "), "Tabulations tab."),
            ),
        ),
        ui.card(
            ui.card_header("What we found"),
            ui.tags.ul(
                ui.tags.li("Summer is the worst season and fall is the best."),
                ui.tags.li("JetBlue, American and Frontier have the highest delay rates."),
                ui.tags.li("Airline explains more of the differences than season does."),
                ui.tags.li("Delay rates rise about 0.5 points per year."),
                ui.tags.li("Airport size barely matters."),
            ),
        ),
    ),
)

visuals = ui.nav_panel(
    "Visualizations",
    ui.layout_sidebar(
        ui.sidebar(
            ui.input_slider("v_years", "Years", 2022, 2026, (2022, 2026), sep=""),
            ui.input_selectize("v_airlines", "Airlines (leave empty for all)",
                               sorted(names.unique()), multiple=True),
            ui.input_numeric("v_minflights", "Minimum flights per row", 20, min=20, max=500),
            ui.input_checkbox_group("v_causes", "Delay causes to show", list(CAUSES.values()),
                                    selected=list(CAUSES.values())),
            ui.input_radio_buttons("v_airport_view", "Airport chart shows", ["Highest", "Lowest"]),
            width=300,
        ),
        ui.layout_columns(
            ui.card(ui.card_header("Delay rate over time"), ui.output_plot("plot_time")),
            ui.card(ui.card_header("Delay rate by calendar month"), ui.output_plot("plot_month")),
            col_widths=[6, 6],
        ),
        ui.layout_columns(
            ui.card(ui.card_header("Delay rate by airline"), ui.output_plot("plot_airline", height="420px")),
            ui.card(ui.card_header("Delay rate by year and cause"), ui.output_plot("plot_cause", height="420px")),
            col_widths=[6, 6],
        ),
        ui.card(ui.card_header("Airports (at least 50,000 flights in the filtered data)"),
                ui.output_plot("plot_airport", height="380px")),
    ),
)

tables = ui.nav_panel(
    "Tabulations",
    ui.layout_sidebar(
        ui.sidebar(
            ui.input_select("t_year", "Year", ["All"] + [str(y) for y in sorted(df.year.unique())]),
            ui.input_select("t_airline", "Airline", ["All"] + sorted(names.unique())),
            ui.input_select("t_season", "Season", ["All", "Winter", "Spring", "Summer", "Fall"]),
            ui.p("Tip: you can also sort and filter inside the table using the boxes under the column names.",
                 style="font-size:13px"),
            width=300,
        ),
        ui.card(ui.card_header("Data snapshot (first 1,000 rows that match your filters)"),
                ui.output_data_frame("data_table")),
        ui.card(ui.card_header("Summary by airline (uses the same filters)"),
                ui.output_data_frame("summary_table")),
    ),
)

reg_panel = ui.nav_panel(
    "Regression",
    ui.layout_sidebar(
        ui.sidebar(
            ui.input_checkbox_group(
                "m_factors", "Factors in the model",
                ["Airline", "Season", "Year", "Airport size", "Airport (slower)"],
                selected=["Airline", "Season", "Year", "Airport size"]),
            ui.input_action_button("m_run", "Run model"),
            ui.p("Q: which factors explain the delay rate, and by how much?", style="font-size:13px;margin-top:10px"),
            width=300,
        ),
        ui.card(ui.card_header("Model summary"), ui.output_code("reg_text")),
        ui.card(ui.card_header("Effects"), ui.output_data_frame("reg_table")),
        ui.card(ui.output_plot("reg_plot", height="520px")),
    ),
)

fc_panel = ui.nav_panel(
    "Forecast",
    ui.card(ui.card_header("Forecast accuracy on the last 12 months"), ui.output_data_frame("fc_acc")),
    ui.card(ui.output_plot("fc_plot", height="450px")),
    ui.card(ui.card_header("National 12-Month Forecast"), ui.output_data_frame("fc_table")),
)

PCS = ["PC1", "PC2", "PC3", "PC4", "PC5"]
pca_panel = ui.nav_panel(
    "PCA",
    ui.layout_sidebar(
        ui.sidebar(
            ui.input_select("p_x", "X-axis component", PCS, selected="PC1"),
            ui.input_select("p_y", "Y-axis component", PCS, selected="PC2"),
            ui.p("Q: which of the five delay causes move together?", style="font-size:13px"),
            width=300,
        ),
        ui.card(ui.card_header("PCA summary"), ui.output_code("pca_text")),
        ui.layout_columns(
            ui.card(ui.output_plot("pca_scree", height="420px")),
            ui.card(ui.output_plot("pca_scatter", height="420px")),
            col_widths=[5, 7],
        ),
        ui.card(ui.card_header("PCA loadings"), ui.output_data_frame("pca_table")),
    ),
)

cl_panel = ui.nav_panel(
    "Clusters",
    ui.layout_sidebar(
        ui.sidebar(
            ui.input_slider("c_k", "Number of clusters (K)", 2, 6, 2),
            ui.input_select("c_show", "List airports in cluster", ["0", "1"]),
            ui.p("Q: can airports be grouped by their delay causes?", style="font-size:13px"),
            width=300,
        ),
        ui.card(ui.card_header("Clustering check"), ui.output_code("cl_text")),
        ui.layout_columns(
            ui.card(ui.output_plot("cl_elbow", height="400px")),
            ui.card(ui.card_header("Silhouette score by K"), ui.output_data_frame("cl_sil")),
            col_widths=[7, 5],
        ),
        ui.card(ui.output_plot("cl_plot", height="450px")),
        ui.card(ui.card_header("Top 10 airports in the chosen cluster (by carrier delay)"), ui.output_data_frame("cl_table")),
    ),
)

models = ui.nav_panel("Models", ui.navset_card_tab(reg_panel, fc_panel, pca_panel, cl_panel))



app_ui = ui.page_navbar(overview, visuals, tables, models,
                        title="U.S. Airline Delays", id="tabs")


# ------------------------------------------------------------------
# 3. Server (everything that reacts to the widgets)
# ------------------------------------------------------------------
def server(input, output, session):

    # ---------------- Visualizations ----------------
    @reactive.calc
    def vdata():
        lo, hi = input.v_years()
        d = df[df.year.between(lo, hi) & (df.arr_flights >= input.v_minflights())]
        if input.v_airlines():
            d = d[d.airline.isin(input.v_airlines())]
        return d

    @render.plot
    def plot_time():
        d = vdata()
        if d.empty: return no_data()
        r = rate(d, "date")
        fig, ax = plt.subplots()
        ax.plot(r.index, r.values, color=BLUE)
        ax.set(ylabel="Flights delayed 15+ min (%)", xlabel="")
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        fig.autofmt_xdate()
        return fig

    @render.plot
    def plot_month():
        d = vdata()
        if d.empty: return no_data()
        r = rate(d, "month").reindex(range(1, 13))
        fig, ax = plt.subplots()
        ax.bar(MONTHS, r.values, color=BLUE)
        ax.set(ylabel="Flights delayed 15+ min (%)")
        return fig

    @render.plot
    def plot_airline():
        d = vdata()
        if d.empty: return no_data()
        r = rate(d, "airline").sort_values()
        fig, ax = plt.subplots()
        ax.barh(r.index, r.values, color=BLUE)
        ax.set(xlabel="Flights delayed 15+ min (%)")
        ax.tick_params(axis="y", labelsize=6)
        return fig

    @render.plot
    def plot_cause():
        d = vdata()
        chosen = [c for c, label in CAUSES.items() if label in input.v_causes()]
        if d.empty or not chosen: return no_data()
        g = d.groupby("year")[chosen + ["arr_flights"]].sum()
        fig, ax = plt.subplots()
        bottom = np.zeros(len(g))
        for c in chosen:
            vals = (g[c] / g.arr_flights * 100).values
            ax.bar(g.index.astype(str), vals, bottom=bottom, label=CAUSES[c], color=COLORS[CAUSES[c]])
            bottom += vals
        ax.set(ylabel="Flights delayed 15+ min (%)")
        ax.legend(fontsize=8)
        return fig

    @render.plot
    def plot_airport():
        d = vdata()
        if d.empty: return no_data()
        g = d.groupby("airport").agg(delayed=("arr_del15", "sum"), flights=("arr_flights", "sum"))
        g = g[g.flights >= 50000]
        if g.empty: return no_data()
        r = (g.delayed / g.flights * 100).sort_values(ascending=(input.v_airport_view() == "Lowest")).head(10)
        r = r.sort_values(ascending=(input.v_airport_view() == "Highest"))
        fig, ax = plt.subplots()
        ax.barh(r.index, r.values, color=RED if input.v_airport_view() == "Highest" else GREY)
        ax.set(xlabel="Flights delayed 15+ min (%)")
        return fig

    # ---------------- Tabulations ----------------
    @reactive.calc
    def tdata():
        d = df
        if input.t_year() != "All": d = d[d.year == int(input.t_year())]
        if input.t_airline() != "All": d = d[d.airline == input.t_airline()]
        if input.t_season() != "All":
            months = {"Winter": [12, 1, 2], "Spring": [3, 4, 5], "Summer": [6, 7, 8], "Fall": [9, 10, 11]}
            d = d[d.month.isin(months[input.t_season()])]
        return d

    @render.data_frame
    def data_table():
        cols = ["year", "month", "airline", "airport", "airport_name", "arr_flights", "arr_del15",
                "delay_rate", "carrier_ct", "weather_ct", "nas_ct", "security_ct", "late_aircraft_ct"]
        d = tdata()[cols].head(1000).round(1)
        return render.DataGrid(d, filters=True, height="380px")

    @render.data_frame
    def summary_table():
        d = tdata()
        g = d.groupby("airline").agg(rows=("airline", "size"), flights=("arr_flights", "sum"),
                                     delayed=("arr_del15", "sum"))
        g["delay_rate_%"] = (g.delayed / g.flights * 100).round(1)
        g = g.sort_values("delay_rate_%", ascending=False).reset_index()
        return render.DataGrid(g, height="300px")

    # ---------------- Regression ----------------
    @reactive.calc
    @reactive.event(input.m_run, ignore_none=False)
    def reg():
        f = input.m_factors()
        parts = []
        if "Airline" in f: parts.append("C(carrier)")
        if "Season" in f: parts += ["spring", "summer", "winter"]
        if "Year" in f: parts.append("year")
        if "Airport size" in f: parts.append("log_flights")
        if "Airport (slower)" in f: parts.append("C(airport)")
        if not parts: return None
        formula = "delay_rate ~ " + " + ".join(parts)

        fit = smf.ols(formula, df).fit()

        # test 1 (same as our notebook): random 80/20 split
        train = df.sample(frac=0.8, random_state=42)
        test = df.drop(train.index)
        test = test[test.airport.isin(train.airport)]
        check = smf.ols(formula, train).fit()
        err = test.delay_rate - check.predict(test)
        test_r2 = 1 - (err ** 2).sum() / ((test.delay_rate - test.delay_rate.mean()) ** 2).sum()

        # test 2: train on 2022-2024, test on 2025 to July 2026
        past, future = df[df.year <= 2024], df[df.year >= 2025]
        future = future[future.airport.isin(past.airport)]
        check2 = smf.ols(formula, past).fit()
        err2 = future.delay_rate - check2.predict(future)
        future_r2 = 1 - (err2 ** 2).sum() / ((future.delay_rate - future.delay_rate.mean()) ** 2).sum()
        return fit, test_r2, err.abs().mean(), future_r2

    @render.code
    def reg_text():
        out = reg()
        if out is None: return "Pick at least one factor and press Run model."
        fit, test_r2, mae, future_r2 = out
        return (f"Rows used: {int(fit.nobs):,}\n"
                f"R-squared: {fit.rsquared:.2f}\n"
                f"Test R-squared (random 80/20 split): {test_r2:.2f}\n"
                f"Average error: {mae:.1f} percentage points\n"
                f"Test R-squared on future years (train 2022-2024, test 2025 to July 2026): {future_r2:.2f}")

    @render.data_frame
    def reg_table():
        out = reg()
        if out is None: return render.DataGrid(pd.DataFrame({"note": ["No factors chosen"]}))
        fit = out[0]
        keep = [p for p in fit.params.index if not p.startswith(("C(carrier)", "C(airport)", "Intercept"))]
        t = pd.DataFrame({"Estimate": fit.params[keep], "P-value": fit.pvalues[keep]}).round(3)
        return render.DataGrid(t.reset_index().rename(columns={"index": ""}))

    @render.plot
    def reg_plot():
        out = reg()
        if out is None or "Airline" not in input.m_factors(): return no_data()
        model = out[0]
        airline = model.params[model.params.index.str.startswith("C(carrier)")]
        airline.index = airline.index.str.extract(r"\[T\.(.*)\]")[0]
        airline.index = airline.index.map(df.groupby("carrier")["carrier_name"].last())
        airline = airline.sort_values()

        fig, ax = plt.subplots(figsize=(9, 6))
        colors = ["#D17A55" if x < 0 else "#3976A8" for x in airline]
        ax.barh(airline.index, airline.values, color=colors)
        ax.axvline(0, color="black", linewidth=1)
        ax.set(title="Estimated Airline Differences in Delay Rates",
               xlabel="Difference from Endeavor Air (percentage points)")
        ax.set_ylabel("")
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
        for y, value in enumerate(airline):
            ax.text(value + (0.15 if value >= 0 else -0.15), y, f"{value:+.1f}",
                    va="center", ha="left" if value >= 0 else "right", fontsize=8)
        return fig

    # ---------------- Forecast ----------------
    @reactive.calc
    def national():
        number_columns = ["arr_flights", "arr_del15", "carrier_ct", "weather_ct", "nas_ct", "security_ct", "late_aircraft_ct"]
        n = df.sort_values("date").groupby("date")[number_columns].sum().sort_index()
        n["delay_rate"] = n["arr_del15"] / n["arr_flights"] * 100
        n["time"] = range(len(n))
        n["month"] = n.index.month
        return n

    @render.data_frame
    def fc_acc():
        n = national()
        train, test = n.iloc[:-12].copy(), n.iloc[-12:].copy()
        model = smf.ols("delay_rate ~ time + C(month)", data=train).fit()
        pred = model.predict(test)
        seasonal = test["month"].map(train.groupby("month")["delay_rate"].mean())
        t = pd.DataFrame({
            "Model": ["Seasonal Average", "Seasonal Linear Regression"],
            "MAE": [mean_absolute_error(test.delay_rate, seasonal), mean_absolute_error(test.delay_rate, pred)],
            "RMSE": [np.sqrt(mean_squared_error(test.delay_rate, seasonal)), np.sqrt(mean_squared_error(test.delay_rate, pred))]})
        return render.DataGrid(t.round(2))

    @reactive.calc
    def forecast():
        n = national()
        final_model = smf.ols("delay_rate ~ time + C(month)", data=n).fit()
        forecast_dates = pd.date_range(start=n.index.max() + pd.offsets.MonthBegin(1), periods=12, freq="MS")
        future = pd.DataFrame({"date": forecast_dates, "month": forecast_dates.month,
                               "time": range(len(n), len(n) + 12)})
        p = final_model.get_prediction(future).summary_frame()
        return pd.DataFrame({"date": forecast_dates, "forecast_delay_rate": p["mean"].values,
                             "lower_bound": p["obs_ci_lower"].values, "upper_bound": p["obs_ci_upper"].values})

    @render.plot
    def fc_plot():
        national_ = national()
        national_forecast = forecast()
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(national_.index, national_["delay_rate"], label="Actual Delay Rate")
        ax.plot(national_forecast["date"], national_forecast["forecast_delay_rate"],
                label="Linear Regression Forecast", linestyle="--", marker="o")
        ax.fill_between(national_forecast["date"], national_forecast["lower_bound"],
                        national_forecast["upper_bound"], alpha=0.2, label="95% Prediction Interval")
        ax.set_title("U.S. Flight Delay Rate: 12-Month Forecast")
        ax.set_xlabel("Month")
        ax.set_ylabel("Flights Delayed 15+ Minutes (%)")
        ax.legend()
        ax.grid(alpha=0.3)
        return fig

    @render.data_frame
    def fc_table():
        t = forecast().copy()
        t["date"] = t["date"].dt.strftime("%Y-%m-%d")
        return render.DataGrid(t.round(2))

    # ---------------- PCA ----------------
    @reactive.calc
    def pca_fit():
        X = StandardScaler().fit_transform(df[["carrier_ct", "weather_ct", "nas_ct", "security_ct", "late_aircraft_ct"]])
        p = PCA()
        return p, p.fit_transform(X)

    @render.code
    def pca_text():
        p, _ = pca_fit()
        v = p.explained_variance_ratio_ * 100
        lines = [f"PC{i + 1} explains {x:.1f}% of the total variance" for i, x in enumerate(v)]
        return "\n".join(lines) + f"\n\nPC1 and PC2 together explain {v[0] + v[1]:.1f}% of the variation."

    @render.plot
    def pca_scree():
        p, _ = pca_fit()
        fig, ax = plt.subplots()
        ax.plot(range(1, len(p.explained_variance_ratio_) + 1), p.explained_variance_ratio_, marker="o", linestyle="--")
        ax.set_title("Scree Plot")
        ax.set_xlabel("Principal Component")
        ax.set_ylabel("Explained Variance Ratio")
        return fig

    @render.plot
    def pca_scatter():
        p, X_pca = pca_fit()
        i, j = PCS.index(input.p_x()), PCS.index(input.p_y())
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(X_pca[:, i], X_pca[:, j], alpha=0.5)
        ax.set_title("PCA of Airline Delay Factors")
        ax.set_xlabel(f"{PCS[i]} ({p.explained_variance_ratio_[i] * 100:.2f}%)")
        ax.set_ylabel(f"{PCS[j]} ({p.explained_variance_ratio_[j] * 100:.2f}%)")
        return fig

    @render.data_frame
    def pca_table():
        p, _ = pca_fit()
        t = pd.DataFrame(p.components_, columns=["carrier_ct", "weather_ct", "nas_ct", "security_ct", "late_aircraft_ct"],
                         index=PCS).round(6)
        return render.DataGrid(t.reset_index().rename(columns={"index": ""}))

    # ---------------- Clusters ----------------
    DELAY_COLS = ["carrier_delay", "weather_delay", "nas_delay", "security_delay", "late_aircraft_delay"]

    @reactive.calc
    def airports():
        a = df.groupby(["airport", "airport_name"]).agg(
            arr_flights=("arr_flights", "sum"), **{c: (c, "sum") for c in DELAY_COLS}).reset_index()
        for c in DELAY_COLS:
            a[c] = a[c] / a.arr_flights          # delay minutes per flight
        return a

    @reactive.calc
    def scaled():
        return StandardScaler().fit_transform(airports()[DELAY_COLS])

    @reactive.calc
    def clustered():
        a = airports().copy()
        km = KMeans(n_clusters=input.c_k(), random_state=42, n_init=10).fit(scaled())
        a["cluster"] = km.labels_
        return a, silhouette_score(scaled(), km.labels_)

    @reactive.effect
    def _update_cluster_choices():
        ui.update_select("c_show", choices=[str(i) for i in range(input.c_k())])

    @render.code
    def cl_text():
        a, s = clustered()
        sizes = ", ".join(f"cluster {k}: {v} airports" for k, v in a.cluster.value_counts().sort_index().items())
        return (f"Silhouette score: {s:.2f} (closer to 1 means better separated groups)\n{sizes}\n"
                "Airports are grouped by their average delay minutes per flight for each of the five causes.")

    @render.data_frame
    def cl_sil():
        rows = []
        for k in range(2, 11):
            labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(scaled())
            rows.append([k, round(silhouette_score(scaled(), labels), 4)])
        return render.DataGrid(pd.DataFrame(rows, columns=["K", "Silhouette Score"]))

    @render.plot
    def cl_elbow():
        inertia = [KMeans(n_clusters=k, random_state=42, n_init=10).fit(scaled()).inertia_ for k in range(1, 11)]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(range(1, 11), inertia, marker="o")
        ax.set_xlabel("Number of Clusters (K)")
        ax.set_ylabel("Inertia")
        ax.set_title("Elbow Method for Optimal Number of Clusters")
        ax.set_xticks(range(1, 11))
        ax.grid(True)
        return fig

    @render.plot
    def cl_plot():
        a, _ = clustered()
        cluster_profiles = a.groupby("cluster")[DELAY_COLS].mean()
        fig, ax = plt.subplots(figsize=(10, 6))
        cluster_profiles.plot(kind="bar", ax=ax)
        ax.set_title("Average Delay Minutes per Flight by Airport Cluster")
        ax.set_xlabel("Airport Cluster")
        ax.set_ylabel("Average Delay Minutes per Flight")
        ax.tick_params(axis="x", rotation=0)
        ax.legend(title="Delay Category")
        return fig

    @render.data_frame
    def cl_table():
        a, _ = clustered()
        show = int(input.c_show() or 0)
        t = a[a.cluster == show].sort_values("carrier_delay", ascending=False).head(10)
        return render.DataGrid(t[["airport", "airport_name"] + DELAY_COLS].round(2), height="300px")


app = App(app_ui, server)
