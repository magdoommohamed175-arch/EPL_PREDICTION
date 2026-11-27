
import sys
from pathlib import Path
 
import altair as alt
import pandas as pd
import streamlit as st
 
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
 
from predict import _ratio_quantiles, available_teams, predict_dataframe, predict_value  # noqa: E402
 
OOF_PATH = ROOT / "reports" / "oof_predictions.csv"
DATA_PATH = ROOT / "data" / "ml_dataset_clean.csv"
MODEL_PATH = ROOT / "models" / "best_model.joblib"
POSITIONS = ["GK", "DF", "MF", "FW"]
BIG_SIX = ["Arsenal", "Chelsea", "Liverpool", "Manchester City", "Manchester United", "Tottenham Hotspur"]
 
st.set_page_config(page_title="Premier League Value Explorer", page_icon="⚽", layout="wide")
 
 
# ------------------------------------------------------------------ helpers
def eur(v):
    return f"€{v / 1e6:,.1f}M" if v >= 1e6 else f"€{v / 1e3:,.0f}K"
 
 
@st.cache_data
def load_players():
    oof = pd.read_csv(OOF_PATH)[["Player", "Predicted_EUR"]]
    raw = pd.read_csv(DATA_PATH)
    df = raw.merge(oof, on="Player", how="left")
    df["Team"] = df["Team"].str.replace("-", " ", regex=False)
    df["Primary_Position"] = df["Position"].str.split(",").str[0]
    return df.dropna(subset=["Predicted_EUR"])
 
 
def profile_of(team, position, age, minutes, goals, assists, xg, xa):
    return {"Team": team, "Position": position, "Age": float(age), "Minutes": float(minutes),
            "Goals": float(goals), "Assists": float(assists), "xG": float(xg), "xA": float(xa)}
 
 
def age_chart(profile):
    ages = list(range(17, 39))
    rows = pd.DataFrame([{**profile, "Age": float(a)} for a in ages])
    d = pd.DataFrame({"Age": ages, "Predicted value (M EUR)": predict_dataframe(rows).values / 1e6})
    line = alt.Chart(d).mark_line(point=True).encode(
        x=alt.X("Age:Q", scale=alt.Scale(zero=False)),
        y=alt.Y("Predicted value (M EUR):Q"),
        tooltip=["Age", alt.Tooltip("Predicted value (M EUR):Q", format=".1f")],
    )
    marker = alt.Chart(pd.DataFrame({"Age": [profile["Age"]]})).mark_rule(strokeDash=[4, 4], color="#e63946").encode(x="Age:Q")
    st.altair_chart(line + marker)
 
 
def club_chart(profile, team_list):
    rows = pd.DataFrame([{**profile, "Team": t} for t in team_list])
    d = pd.DataFrame({"Team": team_list, "Predicted value (M EUR)": predict_dataframe(rows).values / 1e6})
    d["Current"] = d["Team"] == profile["Team"]
    chart = alt.Chart(d).mark_bar().encode(
        x=alt.X("Predicted value (M EUR):Q"),
        y=alt.Y("Team:N", sort="-x"),
        color=alt.condition("datum.Current", alt.value("#e63946"), alt.value("#8fa8c8")),
        tooltip=["Team", alt.Tooltip("Predicted value (M EUR):Q", format=".1f")],
    )
    st.altair_chart(chart)
 
 
def verdict(actual, pred, q):
    ratio = actual / max(pred, 1)
    gap = (pred - actual) / actual * 100
    if ratio < q[0]:
        return (f"The model values this player about {abs(gap):.0f}% higher than the listed value, which is outside its "
                "normal error range. That could mean the player is undervalued, or that the model is crediting the "
                "club or age profile more than the player's own form.")
    if ratio > q[1]:
        return (f"The model values this player about {abs(gap):.0f}% lower than the listed value, which is outside its "
                "normal error range. Listed values often reflect reputation and past seasons, which the model can't see.")
    return ("The listed value is within the model's normal error range, so the model broadly agrees with the market.")
 
 
# ------------------------------------------------------------------ load + guard
if not (OOF_PATH.exists() and DATA_PATH.exists() and MODEL_PATH.exists()):
    st.error("Missing files. Run `python src/train.py` and then `python src/evaluate.py` first.")
    st.stop()
 
players = load_players()
teams = available_teams()
q = _ratio_quantiles() or (0.5, 2.0)
 
# ------------------------------------------------------------------ header + sidebar
st.title("⚽ Premier League Value Explorer")
st.caption("v2.0 · Estimate a player's market value, see what drives it, and spot gaps between the model and the market.")
 
with st.sidebar:
    st.header("How to use this app")
    st.markdown("**1. Look up** an existing player and compare their listed value with the model.")
    st.markdown("**2. Build a player** to test your own profile and see results update live.")
    st.markdown("**3. Compare** two to four players side by side.")
    st.markdown("**4. Scout** the biggest gaps between model and market.")
    st.divider()
    st.caption("About 340 players, about four games of stats each. Estimates are a guide to the right tier, not exact prices.")
 
tab_lookup, tab_build, tab_compare, tab_scout, tab_about = st.tabs(
    ["Look up a player", "Build a player", "Compare players", "Scouting", "About"]
)
 
# ------------------------------------------------------------------ tab 1: look up
with tab_lookup:
    name = st.selectbox("Search by name", sorted(players["Player"]), index=None, placeholder="Start typing a player's name...")
    if name is None:
        st.info("Pick a player to see how the model's estimate compares with their listed value.")
    else:
        r = players[players["Player"] == name].iloc[0]
        actual, pred = float(r["Market_Value_EUR"]), float(r["Predicted_EUR"])
        st.markdown(f"### {r['Player']}")
        st.caption(f"{r['Team']} · {r['Primary_Position']} · age {int(r['Age'])}")
 
        c1, c2, c3 = st.columns(3)
        c1.metric("Listed value (Transfermarkt)", eur(actual))
        c2.metric("Model estimate", eur(pred))
        c3.metric("Typical range", f"{eur(pred * q[0])} – {eur(pred * q[1])}")
        st.info(verdict(actual, pred, q))
        st.caption("The model estimate comes from a version of the model that never saw this player.")
 
        s = st.columns(5)
        s[0].metric("Minutes", int(r["Minutes"]))
        s[1].metric("Goals", int(r["Goals"]))
        s[2].metric("Assists", int(r["Assists"]))
        s[3].metric("xG", f"{r['xG']:.1f}")
        s[4].metric("xA", f"{r['xA']:.1f}")
 
        prof = profile_of(r["Team"], r["Position"], r["Age"], r["Minutes"], r["Goals"], r["Assists"], r["xG"], r["xA"])
        with st.expander("What if this player were a different age?", expanded=True):
            st.caption("Same club and stats; only age changes. The dashed line marks the real age.")
            age_chart(prof)
        with st.expander("What if this player were at a different club?"):
            st.caption("Same age and stats; only the club changes. The red bar is the real club.")
            club_chart(prof, teams)
 
# ------------------------------------------------------------------ tab 2: build
with tab_build:
    templates = {
        "Custom": dict(team=None, pos="MF", age=25, min=270, g=0, a=0, xg=0.0, xa=0.0),
        "Young attacking star": dict(team="Arsenal", pos="FW", age=22, min=300, g=2, a=1, xg=1.5, xa=0.6),
        "Prime midfielder, mid-table club": dict(team="Brentford", pos="MF", age=26, min=300, g=1, a=1, xg=0.6, xa=0.5),
        "Veteran defender, small club": dict(team="Burnley", pos="DF", age=33, min=360, g=0, a=0, xg=0.1, xa=0.1),
        "Promising teenager": dict(team="Leeds United", pos="MF", age=18, min=120, g=0, a=0, xg=0.1, xa=0.2),
    }
    choice = st.selectbox("Start from a template", list(templates))
    p = templates[choice]
    k = choice.replace(" ", "_")
 
    c1, c2, c3 = st.columns(3)
    team = c1.selectbox("Club", teams, index=teams.index(p["team"]) if p["team"] in teams else 0, key=f"team_{k}")
    position = c1.selectbox("Position", POSITIONS, index=POSITIONS.index(p["pos"]), key=f"pos_{k}")
    age = c2.slider("Age", 16, 40, p["age"], key=f"age_{k}")
    minutes = c2.slider("Minutes played", 1, 360, p["min"], key=f"min_{k}", help="The data covers about four games, so the maximum is 360.")
    goals = c3.number_input("Goals", 0, 20, p["g"], key=f"g_{k}")
    assists = c3.number_input("Assists", 0, 20, p["a"], key=f"a_{k}")
    xg = c3.number_input("xG (expected goals)", 0.0, 20.0, float(p["xg"]), step=0.1, key=f"xg_{k}")
    xa = c3.number_input("xA (expected assists)", 0.0, 20.0, float(p["xa"]), step=0.1, key=f"xa_{k}")
 
    res = predict_value(team, position, age, minutes, goals, assists, xg, xa)
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted value", eur(res["predicted_value_eur"]))
    if "low_eur" in res:
        m2.metric("Typical low", eur(res["low_eur"]))
        m3.metric("Typical high", eur(res["high_eur"]))
    st.caption("Results update as you change the inputs. The range is where about 80% of players' listed values fell in testing.")
 
    prof = profile_of(team, position, age, minutes, goals, assists, xg, xa)
    with st.expander("How does age change this value?", expanded=True):
        age_chart(prof)
    with st.expander("How does the club change this value?"):
        club_chart(prof, teams)
 
# ------------------------------------------------------------------ tab 3: compare
with tab_compare:
    picks = st.multiselect("Choose two to four players", sorted(players["Player"]), max_selections=4)
    if len(picks) < 2:
        st.info("Pick at least two players to compare them.")
    else:
        d = players[players["Player"].isin(picks)].copy()
        d["Listed (M)"] = (d["Market_Value_EUR"] / 1e6).round(1)
        d["Model (M)"] = (d["Predicted_EUR"] / 1e6).round(1)
        table = d[["Player", "Team", "Primary_Position", "Age", "Minutes", "Goals", "Assists", "xG", "xA", "Listed (M)", "Model (M)"]]
        st.dataframe(table.rename(columns={"Primary_Position": "Pos"}), hide_index=True)
        long = d.melt(id_vars="Player", value_vars=["Listed (M)", "Model (M)"], var_name="Type", value_name="Value (M EUR)")
        chart = alt.Chart(long).mark_bar().encode(
            x=alt.X("Player:N", title=None), y="Value (M EUR):Q", color="Type:N", xOffset="Type:N",
            tooltip=["Player", "Type", "Value (M EUR)"],
        )
        st.altair_chart(chart)
 
# ------------------------------------------------------------------ tab 4: scouting
with tab_scout:
    st.markdown("Each estimate comes from a model that **never saw that player**. A positive gap means the model values the player higher than the listed value.")
    with st.expander("How to read this table"):
        st.markdown("- **Gap** is the model value minus the listed value.")
        st.markdown("- **Signal = Strong** means the listed value is outside the model's normal 80% error band.")
        st.markdown("- **Signal = Weak** gaps are within normal error and should not be treated as findings.")
        st.markdown("- Big clubs often show a positive gap because the model learns a club premium. Tick the box below to hide them.")
 
    f1, f2, f3, f4 = st.columns(4)
    direction = f1.radio("Show", ["Model higher than listed", "Model lower than listed"])
    min_minutes = f2.slider("Minimum minutes", 0, 360, 180)
    pos_sel = f3.multiselect("Positions", POSITIONS, default=POSITIONS)
    age_lo, age_hi = f4.slider("Age range", 15, 40, (16, 40))
    team_sel = st.multiselect("Clubs (empty = all)", sorted(players["Team"].unique()))
    hide_big = st.checkbox("Hide the six biggest clubs (reduces the club-premium effect)")
    top_n = st.slider("Number of players", 5, 50, 15)
 
    d = players[(players["Minutes"] >= min_minutes) & (players["Primary_Position"].isin(pos_sel)) & (players["Age"].between(age_lo, age_hi))].copy()
    if team_sel:
        d = d[d["Team"].isin(team_sel)]
    if hide_big:
        d = d[~d["Team"].isin(BIG_SIX)]
 
    d["Gap (M)"] = ((d["Predicted_EUR"] - d["Market_Value_EUR"]) / 1e6).round(1)
    d["Gap %"] = ((d["Predicted_EUR"] - d["Market_Value_EUR"]) / d["Market_Value_EUR"] * 100).round(0)
    ratio = d["Market_Value_EUR"] / d["Predicted_EUR"].clip(lower=1)
    if direction == "Model higher than listed":
        d["Signal"] = ratio.lt(q[0]).map({True: "Strong", False: "Weak"})
        d = d.sort_values("Gap (M)", ascending=False)
    else:
        d["Signal"] = ratio.gt(q[1]).map({True: "Strong", False: "Weak"})
        d = d.sort_values("Gap (M)", ascending=True)
 
    d["Listed (M)"] = (d["Market_Value_EUR"] / 1e6).round(1)
    d["Model (M)"] = (d["Predicted_EUR"] / 1e6).round(1)
    show = d.head(top_n)[["Player", "Team", "Primary_Position", "Age", "Minutes", "Goals", "Assists", "xG", "xA",
                          "Listed (M)", "Model (M)", "Gap (M)", "Gap %", "Signal"]].rename(columns={"Primary_Position": "Pos"})
    if show.empty:
        st.warning("No players match these filters. Try lowering the minimum minutes or widening the age range.")
    else:
        st.dataframe(show, hide_index=True)
        st.bar_chart(show.set_index("Player")["Gap (M)"])
        st.download_button("Download this table as CSV", data=show.to_csv(index=False).encode("utf-8"),
                           file_name="scouting_shortlist.csv", mime="text/csv")
    st.warning("This is a screening aid, not a transfer recommendation. The data can't see reputation, contract length or injuries.")
 
# ------------------------------------------------------------------ tab 5: about
with tab_about:
    st.markdown("**Model:** Ridge regression on log(market value) with club and position, an age curve (flat to 27, then falling), playing time and per-90 attacking stats.")
    st.markdown("**Accuracy (cross-validated, about 340 players):** R² ≈ 0.59, average error ≈ €10M, median error ≈ 30%.")
    st.markdown("**What matters most:** age past 27, then club, then playing time. Goals and xG add little because the data covers only about four games per player.")
    st.markdown("**Limits**")
    st.markdown("- Market values are current Transfermarkt figures, not values at the time of the stats.")
    st.markdown("- The model can't see reputation, contract status, injuries or international record, so young stars are usually under-estimated.")
    st.markdown("- Some player positions in the source data may be mislabelled.")
    st.markdown("- The typical range is approximate and uses the same ratio at every price level.")
 
