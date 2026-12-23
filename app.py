
from pathlib import Path
import os
import re

from dotenv import load_dotenv
from google import genai
import streamlit as st
import pandas as pd
import plotly.express as px


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="CricAI - Cricket Analyst",
    page_icon="🏏",
    layout="wide"
)

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


# =====================================
# LOAD IPL DATASET
# =====================================

@st.cache_data
def load_data():
    data = pd.read_csv(
        BASE_DIR / "data" / "all_matches.csv",
        low_memory=False
    )

    numeric_columns = [
        "runs_off_bat",
        "extras",
        "wides",
        "noballs"
    ]

    for column in numeric_columns:
        if column not in data.columns:
            data[column] = 0

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        ).fillna(0)

    season_mapping = {
        "2007/08": "2008",
        "2009/10": "2010",
        "2020/21": "2020"
    }

    data["season"] = (
        data["season"]
        .astype(str)
        .str.strip()
        .replace(season_mapping)
    )

    return data


df = load_data()


# =====================================
# STANDARDIZE TEAM NAMES
# =====================================

TEAM_MAPPING = {
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings"
}

df["batting_team"] = df["batting_team"].replace(TEAM_MAPPING)
df["bowling_team"] = df["bowling_team"].replace(TEAM_MAPPING)

VALID_BOWLER_WICKETS = [
    "bowled",
    "caught",
    "caught and bowled",
    "lbw",
    "stumped",
    "hit wicket"
]

MIN_BOWLING_BALLS = 500
MIN_BATTING_RUNS = 500
MIN_BATTING_BALLS = 500


# =====================================
# GENERAL HELPERS
# =====================================

def filter_season(data, season):
    return data[
        data["season"].astype(str).str.strip() == str(season)
    ].copy()


def normalize_wicket_types(data):
    return (
        data["wicket_type"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )


def format_overs(legal_balls):
    legal_balls = int(legal_balls)
    return f"{legal_balls // 6}.{legal_balls % 6}"


def get_seasons():
    return sorted(
        df["season"].dropna().astype(str).unique(),
        reverse=True
    )


def select_season_data(data, season):
    if season == "All Seasons":
        return data.copy()

    return filter_season(data, season)


def safe_number(value, decimals=2):
    if pd.isna(value):
        return "N/A"

    return f"{value:,.{decimals}f}"


# =====================================
# BATTING STATISTICS
# =====================================

@st.cache_data
def calculate_player_stats(data):
    work = data.copy()

    work["ball_faced"] = (
        work["wides"].fillna(0).eq(0)
    ).astype(int)

    work["four"] = (
        work["runs_off_bat"] == 4
    ).astype(int)

    work["six"] = (
        work["runs_off_bat"] == 6
    ).astype(int)

    stats = work.groupby("striker").agg(
        runs=("runs_off_bat", "sum"),
        balls_faced=("ball_faced", "sum"),
        fours=("four", "sum"),
        sixes=("six", "sum")
    )

    dismissed = work[
        work["player_dismissed"].notna()
        & (
            work["player_dismissed"]
            .astype(str)
            .str.strip() != ""
        )
        & (
            normalize_wicket_types(work) != "retired hurt"
        )
    ]

    dismissals = dismissed.groupby(
        "player_dismissed"
    ).size()

    stats["dismissals"] = (
        dismissals.reindex(stats.index)
        .fillna(0)
        .astype(int)
    )

    stats["batting_average"] = (
        stats["runs"]
        / stats["dismissals"].replace(0, float("nan"))
    )

    stats["strike_rate"] = (
        stats["runs"] * 100
        / stats["balls_faced"].replace(0, float("nan"))
    )

    return stats.sort_values("runs", ascending=False)


# =====================================
# BOWLING STATISTICS
# =====================================

@st.cache_data
def calculate_bowling_stats(data):
    work = data.dropna(subset=["bowler"]).copy()

    work["legal_ball"] = (
        work["wides"].fillna(0).eq(0)
        & work["noballs"].fillna(0).eq(0)
    ).astype(int)

    work["runs_conceded"] = (
        work["runs_off_bat"].fillna(0)
        + work["wides"].fillna(0)
        + work["noballs"].fillna(0)
    )

    work["credited_wicket"] = (
        normalize_wicket_types(work).isin(
            VALID_BOWLER_WICKETS
        )
        & work["player_dismissed"].notna()
    ).astype(int)

    stats = work.groupby("bowler").agg(
        legal_balls=("legal_ball", "sum"),
        runs_conceded=("runs_conceded", "sum"),
        wickets=("credited_wicket", "sum")
    )

    stats["overs"] = stats["legal_balls"].apply(format_overs)

    stats["economy_rate"] = (
        stats["runs_conceded"] * 6
        / stats["legal_balls"].replace(0, float("nan"))
    )

    stats["bowling_average"] = (
        stats["runs_conceded"]
        / stats["wickets"].replace(0, float("nan"))
    )

    stats["bowling_strike_rate"] = (
        stats["legal_balls"]
        / stats["wickets"].replace(0, float("nan"))
    )

    return stats.sort_values("wickets", ascending=False)


# =====================================
# TEAM BOWLING ECONOMY
# =====================================

@st.cache_data
def calculate_team_economy(data):
    work = data.dropna(subset=["bowling_team"]).copy()

    work["legal_ball"] = (
        work["wides"].fillna(0).eq(0)
        & work["noballs"].fillna(0).eq(0)
    ).astype(int)

    work["runs_conceded"] = (
        work["runs_off_bat"].fillna(0)
        + work["wides"].fillna(0)
        + work["noballs"].fillna(0)
    )

    stats = work.groupby("bowling_team").agg(
        legal_balls=("legal_ball", "sum"),
        runs_conceded=("runs_conceded", "sum")
    )

    stats = stats[stats["legal_balls"] > 0].copy()

    stats["economy_rate"] = (
        stats["runs_conceded"] * 6
        / stats["legal_balls"]
    )

    stats["overs"] = stats["legal_balls"].apply(format_overs)

    return stats.sort_values("economy_rate")


# =====================================
# TEAM STATISTICS
# =====================================

@st.cache_data
def calculate_team_stats(data):
    work = data.copy()

    work["total_runs"] = (
        work["runs_off_bat"].fillna(0)
        + work["extras"].fillna(0)
    )

    work["four"] = (
        work["runs_off_bat"] == 4
    ).astype(int)

    work["six"] = (
        work["runs_off_bat"] == 6
    ).astype(int)

    innings = work.groupby(
        ["match_id", "innings", "batting_team"],
        as_index=False
    ).agg(
        innings_runs=("total_runs", "sum")
    )

    stats = work.groupby("batting_team").agg(
        total_runs=("total_runs", "sum"),
        batter_runs=("runs_off_bat", "sum"),
        matches=("match_id", "nunique"),
        fours=("four", "sum"),
        sixes=("six", "sum")
    )

    innings_stats = innings.groupby("batting_team").agg(
        innings=("innings_runs", "size"),
        average_score=("innings_runs", "mean"),
        highest_score=("innings_runs", "max")
    )

    stats = stats.join(innings_stats)

    return stats.sort_values("total_runs", ascending=False)


# =====================================
# TEAM RUNS CONCEDED
# =====================================

@st.cache_data
def calculate_team_conceded(data):
    work = data.copy()

    work["total_runs"] = (
        work["runs_off_bat"].fillna(0)
        + work["extras"].fillna(0)
    )

    innings = work.groupby(
        ["match_id", "innings", "bowling_team"],
        as_index=False
    ).agg(
        innings_runs=("total_runs", "sum")
    )

    stats = innings.groupby("bowling_team").agg(
        total_runs_conceded=("innings_runs", "sum"),
        innings_conceded=("innings_runs", "size"),
        average_runs_conceded=("innings_runs", "mean"),
        highest_score_conceded=("innings_runs", "max")
    )

    return stats.sort_values("total_runs_conceded")


# =====================================
# CHART FUNCTIONS
# =====================================

def show_bar_chart(
    data,
    name_column,
    value_column,
    chart_title
):
    if data.empty:
        st.info("No records available.")
        return

    fig = px.bar(
        data,
        x=value_column,
        y=name_column,
        orientation="h",
        title=chart_title,
        text=value_column
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"},
        height=max(350, len(data) * 40),
        xaxis_title=value_column,
        yaxis_title=name_column
    )

    fig.update_traces(textposition="outside")

    st.plotly_chart(fig, width="stretch")


def prepare_chart_rows(
    stats,
    name_column,
    value_column,
    label,
    number
):
    result = (
        stats.head(number)
        .reset_index()
        .rename(columns={
            name_column: "Name",
            value_column: label
        })
    )

    result = result[["Name", label]].copy()
    result[label] = result[label].round(2)

    return result.to_dict("records")


def render_chat_message(message):
    st.markdown(message["content"])

    chart = message.get("chart")

    if chart:
        chart_data = pd.DataFrame(chart)

        if len(chart_data.columns) >= 2:
            name_column = chart_data.columns[0]
            value_column = chart_data.columns[1]

            show_bar_chart(
                chart_data,
                name_column,
                value_column,
                message.get("chart_title", "Leaderboard")
            )


# =====================================
# PLAYER AND TEAM NAME MATCHING
# =====================================

def normalize_text(value):
    return re.sub(
        r"[^a-z0-9 ]",
        " ",
        str(value).lower()
    ).strip()


def find_players(question, names):
    question_lower = normalize_text(question)
    question_lower = re.sub(r"\s+", " ", question_lower)

    aliases = {
        "virat kohli": "V Kohli",
        "rohit sharma": "RG Sharma",
        "ms dhoni": "MS Dhoni",
        "mahendra singh dhoni": "MS Dhoni",
        "ab de villiers": "AB de Villiers",
        "chris gayle": "CH Gayle",
        "jasprit bumrah": "JJ Bumrah",
        "ravindra jadeja": "RA Jadeja",
        "david warner": "DA Warner",
        "shikhar dhawan": "S Dhawan",
        "suresh raina": "SK Raina",
        "rishabh pant": "RR Pant",
        "rashid khan": "Rashid Khan",
        "hardik pandya": "HH Pandya",
        "ravichandran ashwin": "R Ashwin",
        "yuzvendra chahal": "YS Chahal",
        "kl rahul": "KL Rahul",
        "andre russell": "AD Russell",
        "sunil narine": "SP Narine"
    }

    available = set(names)
    matches = []

    for alias, player in aliases.items():
        if (
            re.search(
                r"\b" + re.escape(alias) + r"\b",
                question_lower
            )
            and player in available
        ):
            matches.append(player)

    for name in names:
        normalized = normalize_text(name)
        normalized = re.sub(r"\s+", " ", normalized)

        if normalized and re.search(
            r"\b" + re.escape(normalized) + r"\b",
            question_lower
        ):
            matches.append(name)

    return list(dict.fromkeys(matches))


def find_team(question, teams):
    question_lower = normalize_text(question)

    aliases = {
        "rcb": "Royal Challengers Bengaluru",
        "csk": "Chennai Super Kings",
        "mi": "Mumbai Indians",
        "kkr": "Kolkata Knight Riders",
        "srh": "Sunrisers Hyderabad",
        "dc": "Delhi Capitals",
        "pbks": "Punjab Kings",
        "kxip": "Punjab Kings",
        "rr": "Rajasthan Royals",
        "gt": "Gujarat Titans",
        "lsg": "Lucknow Super Giants",
        "royal challengers bangalore": "Royal Challengers Bengaluru",
        "delhi daredevils": "Delhi Capitals",
        "kings xi punjab": "Punjab Kings"
    }

    available = set(teams)

    for team_name in sorted(available, key=len, reverse=True):
        normalized = normalize_text(team_name)

        if re.search(
            r"\b" + re.escape(normalized) + r"\b",
            question_lower
        ):
            return team_name

    for alias, team_name in aliases.items():
        if team_name in available and re.search(
            r"\b" + re.escape(alias) + r"\b",
            question_lower
        ):
            return team_name

    return None


def get_top_number(question):
    match = re.search(
        r"\b(?:top|first|best)\s*(\d+)\b",
        question.lower()
    )

    if match:
        return max(1, min(int(match.group(1)), 50))

    words = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10
    }

    match = re.search(
        r"\b(?:top|first|best)\s+"
        r"(one|two|three|four|five|six|seven|eight|nine|ten)\b",
        question.lower()
    )

    if match:
        return words[match.group(1)]

    return 1


def get_requested_season(question):
    match = re.search(
        r"\b(?:200[89]|201\d|202\d)\b",
        question
    )

    if match:
        return match.group()

    return "All Seasons"


def wants_chart(question):
    return bool(re.search(
        r"\b(chart|graph|plot|visualize|visualise|"
        r"visualization|visualisation|bar chart)\b",
        question.lower()
    ))


def get_question_data(question):
    season = get_requested_season(question)

    if season == "All Seasons":
        season = selected_season

    return select_season_data(df, season), season


# =====================================
# LEADERBOARD RESPONSE
# =====================================

def leaderboard_answer(
    stats,
    value_column,
    label,
    number,
    season,
    chart_requested=False,
    ascending=False
):
    ranked = (
        stats.dropna(subset=[value_column])
        .sort_values(value_column, ascending=ascending)
        .head(number)
    )

    if ranked.empty:
        return "No matching records found.", None

    lines = [
        f"**Top {len(ranked)} by {label} — {season}**",
        ""
    ]

    for position, (name, row) in enumerate(
        ranked.iterrows(),
        start=1
    ):
        value = row[value_column]

        if float(value).is_integer():
            formatted = f"{int(value):,}"
        else:
            formatted = f"{value:,.2f}"

        lines.append(
            f"{position}. **{name}** — {formatted} {label}"
        )

    chart = None

    if chart_requested or number > 1:
        chart = prepare_chart_rows(
            ranked,
            ranked.index.name,
            value_column,
            label,
            len(ranked)
        )

    return "\n".join(lines), chart


# =====================================
# DIRECT CHATBOT ANSWERS
# =====================================

def direct_answer(question):
    q = question.lower().strip()
    data, season = get_question_data(question)

    if data.empty:
        return "No IPL records found for this season.", None

    number = get_top_number(question)
    chart_requested = wants_chart(question)

    teams = data["batting_team"].dropna().unique().tolist()
    team = find_team(question, teams)

    players = find_players(
        question,
        data["striker"].dropna().unique().tolist()
    )

    bowlers = find_players(
        question,
        data["bowler"].dropna().unique().tolist()
    )

    bowling_query = bool(re.search(
        r"wicket|bowler|bowling|economy|"
        r"bowling average|bowling strike",
        q
    ))

    conceded_query = bool(re.search(
        r"runs conceded|run conceded|"
        r"conceded the most|conceded the fewest|"
        r"conceded the least",
        q
    ))

    lowest_query = bool(re.search(
        r"lowest|least|fewest|minimum|best economy",
        q
    ))

    # =================================
    # TEAM RUNS CONCEDED
    # =================================

    if conceded_query:
        stats = calculate_team_conceded(data)

        if team:
            if team not in stats.index:
                return "No records found for this team.", None

            row = stats.loc[team]

            return (
                f"**{team} — {season}**\n\n"
                f"- Total runs conceded: "
                f"**{int(row['total_runs_conceded']):,}**\n"
                f"- Innings: {int(row['innings_conceded']):,}\n"
                f"- Average runs conceded: "
                f"{row['average_runs_conceded']:.2f}"
            ), None

        return leaderboard_answer(
            stats,
            "total_runs_conceded",
            "Runs conceded",
            number,
            season,
            chart_requested,
            ascending=lowest_query
        )

    # =================================
    # TEAM BOWLING ECONOMY
    # =================================

    if "economy" in q and (
        team or "team" in q or "teams" in q
    ):
        stats = calculate_team_economy(data)

        if team:
            if team not in stats.index:
                return "No bowling records found for this team.", None

            row = stats.loc[team]

            return (
                f"**{team} — {season}**\n\n"
                f"- Bowling economy: "
                f"**{row['economy_rate']:.2f}**\n"
                f"- Runs conceded: "
                f"{int(row['runs_conceded']):,}\n"
                f"- Overs: {row['overs']}"
            ), None

        return leaderboard_answer(
            stats,
            "economy_rate",
            "Economy",
            number,
            season,
            chart_requested,
            ascending=lowest_query
        )

    # =================================
    # TEAM TOP RUN SCORER
    # =================================

    team_top_scorer_query = bool(re.search(
        r"who\s+(?:scored|has scored|is)\s+"
        r"(?:the\s+)?(?:most|highest|top)\s+runs?"
        r"|(?:top|highest|leading)\s+"
        r"(?:run\s+)?scorer",
        q
    ))

    if team and team_top_scorer_query:
        team_data = data[
            data["batting_team"] == team
        ]

        stats = calculate_player_stats(team_data)

        if stats.empty:
            return "No batting records found for this team.", None

        return leaderboard_answer(
            stats,
            "runs",
            "Runs",
            number,
            season,
            chart_requested
        )

    # =================================
    # TEAM RUNS
    # =================================

    if (
        team
        and not bowling_query
        and not players
        and re.search(
            r"run|score|total|match|innings|four|six|average",
            q
        )
    ):
        stats = calculate_team_stats(data)

        if team not in stats.index:
            return "No records found for this team.", None

        row = stats.loc[team]

        return (
            f"**{team} — {season}**\n\n"
            f"- Total runs: **{int(row['total_runs']):,}**\n"
            f"- Batter runs: {int(row['batter_runs']):,}\n"
            f"- Matches: {int(row['matches']):,}\n"
            f"- Innings: {int(row['innings']):,}\n"
            f"- Average score: {row['average_score']:.2f}\n"
            f"- Highest score: {int(row['highest_score'])}\n"
            f"- Fours: {int(row['fours']):,}\n"
            f"- Sixes: {int(row['sixes']):,}"
        ), None

    if (
        ("team" in q or "teams" in q)
        and not bowling_query
        and re.search(r"run|score", q)
    ):
        stats = calculate_team_stats(data)

        return leaderboard_answer(
            stats,
            "total_runs",
            "Runs",
            number,
            season,
            chart_requested,
            ascending=lowest_query
        )

    # =================================
    # PLAYER BOWLING STATISTICS
    # =================================

    if bowling_query:
        stats = calculate_bowling_stats(data)

        if bowlers:
            matched = [
                player for player in bowlers
                if player in stats.index
            ]

            if matched:
                lines = [
                    f"**Bowling statistics — {season}**",
                    ""
                ]

                for player in matched:
                    row = stats.loc[player]

                    lines.extend([
                        f"**{player}**",
                        f"- Wickets: {int(row['wickets'])}",
                        f"- Overs: {row['overs']}",
                        f"- Runs conceded: "
                        f"{int(row['runs_conceded']):,}",
                        f"- Economy: "
                        f"{safe_number(row['economy_rate'])}",
                        f"- Bowling average: "
                        f"{safe_number(row['bowling_average'])}",
                        f"- Bowling strike rate: "
                        f"{safe_number(row['bowling_strike_rate'])}",
                        ""
                    ])

                return "\n".join(lines), None

        if "economy" in q:
            stats = stats[
                stats["legal_balls"] >= MIN_BOWLING_BALLS
            ]

            return leaderboard_answer(
                stats,
                "economy_rate",
                "Economy",
                number,
                season,
                chart_requested,
                ascending=lowest_query
            )

        if "average" in q:
            stats = stats[
                stats["legal_balls"] >= MIN_BOWLING_BALLS
            ]

            return leaderboard_answer(
                stats,
                "bowling_average",
                "Bowling average",
                number,
                season,
                chart_requested,
                ascending=True
            )

        if "strike rate" in q:
            stats = stats[
                stats["legal_balls"] >= MIN_BOWLING_BALLS
            ]

            return leaderboard_answer(
                stats,
                "bowling_strike_rate",
                "Bowling strike rate",
                number,
                season,
                chart_requested,
                ascending=True
            )

        return leaderboard_answer(
            stats,
            "wickets",
            "Wickets",
            number,
            season,
            chart_requested,
            ascending=lowest_query
        )

    # =================================
    # PLAYER BATTING STATISTICS
    # =================================

    if players:
        stats = calculate_player_stats(data)

        lines = [
            f"**Batting statistics — {season}**",
            ""
        ]

        for player in players:
            if player not in stats.index:
                continue

            row = stats.loc[player]

            lines.extend([
                f"**{player}**",
                f"- Runs: {int(row['runs']):,}",
                f"- Balls faced: {int(row['balls_faced']):,}",
                f"- Dismissals: {int(row['dismissals']):,}",
                f"- Batting average: "
                f"{safe_number(row['batting_average'])}",
                f"- Strike rate: "
                f"{safe_number(row['strike_rate'])}",
                f"- Fours: {int(row['fours']):,}",
                f"- Sixes: {int(row['sixes']):,}",
                ""
            ])

        chart = None

        if chart_requested:
            chart = prepare_chart_rows(
                stats.loc[players],
                "striker",
                "runs",
                "Runs",
                len(players)
            )

        return "\n".join(lines), chart

    # =================================
    # BATTING LEADERBOARDS
    # =================================

    if re.search(
        r"run|scorer|batter|batsman|batting|"
        r"strike rate|average|fours|sixes",
        q
    ):
        stats = calculate_player_stats(data)

        if "strike rate" in q:
            # Only players with at least 500 balls faced
            stats = stats[
                stats["balls_faced"] >= MIN_BATTING_BALLS
            ]

            column = "strike_rate"
            label = "Strike rate"

        elif "average" in q:
            # Only players with at least 500 runs
            stats = stats[
                stats["runs"] >= MIN_BATTING_RUNS
            ]

            column = "batting_average"
            label = "Batting average"

        elif "fours" in q:
            column = "fours"
            label = "Fours"

        elif "sixes" in q:
            column = "sixes"
            label = "Sixes"

        else:
            column = "runs"
            label = "Runs"

        return leaderboard_answer(
            stats,
            column,
            label,
            number,
            season,
            chart_requested,
            ascending=lowest_query
        )

    return None, None


# =====================================
# GEMINI CONTEXT
# =====================================

def get_cricket_context(question):
    data, season = get_question_data(question)

    batting = calculate_player_stats(data)
    bowling = calculate_bowling_stats(data)
    teams = calculate_team_stats(data)
    economy = calculate_team_economy(data)

    players = find_players(
        question,
        batting.index.tolist()
    )

    bowlers = find_players(
        question,
        bowling.index.tolist()
    )

    context = [
        f"Season: {season}",
        f"Matches: {data['match_id'].nunique()}",
        f"Total deliveries: {len(data)}",
        "",
        "Top 10 run scorers:",
        batting.head(10).round(2).to_string(),
        "",
        "Top 10 wicket takers:",
        bowling.head(10).round(2).to_string(),
        "",
        "Team statistics:",
        teams.round(2).to_string(),
        "",
        "Team bowling economy:",
        economy.round(2).to_string()
    ]

    if players:
        context.extend([
            "",
            "Requested player batting statistics:",
            batting.loc[players].round(2).to_string()
        ])

    if bowlers:
        context.extend([
            "",
            "Requested player bowling statistics:",
            bowling.loc[bowlers].round(2).to_string()
        ])

    return "\n".join(context)


# =====================================
# GEMINI AI RESPONSE
# =====================================

def get_gemini_answer(question):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        return (
            "GEMINI_API_KEY was not found. "
            "Add it to your .env file."
        )

    client = genai.Client(api_key=api_key)

    cricket_context = get_cricket_context(question)

    conversation = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in st.session_state.chat_history[-6:]
    )

    prompt = f"""
You are CricAI, an IPL cricket analyst.

Rules:
1. Answer using only the supplied IPL dataset statistics.
2. Do not invent statistics.
3. Do not claim to have live scores.
4. Respect the requested season.
5. Clearly distinguish total runs from batter runs.
6. If the supplied data is insufficient, say so.
7. Compare all requested players when data exists.
8. Use simple English.
9. Include all requested leaderboard entries when available.
10. Do not confuse team statistics with player statistics.

DATASET STATISTICS:
{cricket_context}

PREVIOUS CONVERSATION:
{conversation}

USER QUESTION:
{question}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text or "No response received from Gemini."


# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("CricAI Menu")

page = st.sidebar.radio(
    "Choose a feature",
    [
        "Home",
        "Player Statistics",
        "Player Comparison",
        "Bowling Statistics",
        "Team Analysis",
        "Cricket Chatbot"
    ]
)

season_options = ["All Seasons"] + get_seasons()

selected_season = st.sidebar.selectbox(
    "Select Season",
    season_options
)

selected_data = select_season_data(
    df,
    selected_season
)


# =====================================
# HOME
# =====================================

if page == "Home":
    st.title("🏏 CricAI - AI Cricket Analyst")

    st.write(
        "Welcome to CricAI! Explore IPL player "
        "statistics, team records and AI-powered "
        "cricket analysis."
    )

    team_stats = calculate_team_stats(selected_data)

    total_runs = (
        selected_data["runs_off_bat"].fillna(0)
        + selected_data["extras"].fillna(0)
    ).sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Matches",
        selected_data["match_id"].nunique()
    )

    col2.metric("Total Runs", f"{int(total_runs):,}")

    col3.metric(
        "Batters",
        selected_data["striker"].nunique()
    )

    col4.metric(
        "Teams",
        selected_data["batting_team"].nunique()
    )

    st.subheader("Top 10 Teams by Runs")

    show_bar_chart(
        team_stats.head(10).reset_index(),
        "batting_team",
        "total_runs",
        "Team Run Leaderboard"
    )


# =====================================
# PLAYER STATISTICS
# =====================================

elif page == "Player Statistics":
    st.title("Player Statistics")

    stats = calculate_player_stats(selected_data)

    if stats.empty:
        st.info("No player records found.")

    else:
        player = st.selectbox(
            "Select Player",
            stats.index.tolist()
        )

        row = stats.loc[player]

        col1, col2, col3 = st.columns(3)

        col1.metric("Runs", f"{int(row['runs']):,}")
        col2.metric("Balls Faced", int(row["balls_faced"]))
        col3.metric("Strike Rate", safe_number(row["strike_rate"]))

        col1, col2, col3 = st.columns(3)

        col1.metric("Average", safe_number(row["batting_average"]))
        col2.metric("Fours", int(row["fours"]))
        col3.metric("Sixes", int(row["sixes"]))

        st.subheader("Top 10 Run Scorers")

        show_bar_chart(
            stats.head(10).reset_index(),
            "striker",
            "runs",
            "Top 10 Run Scorers"
        )

        st.dataframe(stats.round(2), width="stretch")


# =====================================
# PLAYER COMPARISON
# =====================================

elif page == "Player Comparison":
    st.title("Player Comparison")

    stats = calculate_player_stats(selected_data)

    players = st.multiselect(
        "Select Players",
        stats.index.tolist(),
        max_selections=5
    )

    if len(players) >= 2:
        comparison = stats.loc[players].round(2)

        st.dataframe(comparison, width="stretch")

        show_bar_chart(
            comparison.reset_index(),
            "striker",
            "runs",
            "Player Runs Comparison"
        )

    else:
        st.info("Select at least two players.")


# =====================================
# BOWLING STATISTICS
# =====================================

elif page == "Bowling Statistics":
    st.title("Bowling Statistics")

    stats = calculate_bowling_stats(selected_data)

    if stats.empty:
        st.info("No bowling records found.")

    else:
        bowler = st.selectbox(
            "Select Bowler",
            stats.index.tolist()
        )

        row = stats.loc[bowler]

        col1, col2, col3 = st.columns(3)

        col1.metric("Wickets", int(row["wickets"]))
        col2.metric("Overs", row["overs"])
        col3.metric("Economy", safe_number(row["economy_rate"]))

        col1, col2, col3 = st.columns(3)

        col1.metric("Runs Conceded", int(row["runs_conceded"]))
        col2.metric("Average", safe_number(row["bowling_average"]))
        col3.metric("Strike Rate", safe_number(row["bowling_strike_rate"]))

        st.subheader("Top 10 Wicket Takers")

        show_bar_chart(
            stats.head(10).reset_index(),
            "bowler",
            "wickets",
            "Top 10 Wicket Takers"
        )

        st.dataframe(stats.round(2), width="stretch")


# =====================================
# TEAM ANALYSIS
# =====================================

elif page == "Team Analysis":
    st.title("Team Analysis")

    stats = calculate_team_stats(selected_data)

    if stats.empty:
        st.info("No team records found.")

    else:
        team = st.selectbox(
            "Select Team",
            stats.index.tolist()
        )

        row = stats.loc[team]

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Runs", f"{int(row['total_runs']):,}")
        col2.metric("Matches", int(row["matches"]))
        col3.metric("Highest Score", int(row["highest_score"]))

        col1, col2, col3 = st.columns(3)

        col1.metric("Average Score", safe_number(row["average_score"]))
        col2.metric("Fours", f"{int(row['fours']):,}")
        col3.metric("Sixes", f"{int(row['sixes']):,}")

        st.subheader("Top 5 Team Run Scorers")

        team_data = selected_data[
            selected_data["batting_team"] == team
        ]

        team_players = (
            calculate_player_stats(team_data)
            .head(5)
            .reset_index()
        )

        show_bar_chart(
            team_players,
            "striker",
            "runs",
            f"Top 5 Run Scorers - {team}"
        )

        st.subheader("Team Bowling Economy")

        economy = calculate_team_economy(selected_data)

        if team in economy.index:
            team_economy = economy.loc[team]

            st.metric(
                "Bowling Economy",
                safe_number(team_economy["economy_rate"])
            )

        st.dataframe(economy.round(2), width="stretch")


# =====================================
# CRICKET CHATBOT
# =====================================

elif page == "Cricket Chatbot":
    st.title("🤖 CricAI - Cricket Chatbot")

    st.write(
        "Ask questions about IPL players, teams, "
        "records and statistics!"
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if st.sidebar.button("Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

    with st.expander("Example questions"):
        st.markdown("""
- Who scored the most runs in IPL 2025?
- Who took the most wickets in IPL 2025?
- Show the top 5 wicket takers in IPL 2025.
- Compare Virat Kohli and Rohit Sharma.
- How many total runs did RCB score?
- Who scored the most runs for RCB?
- Which team scored the fewest runs in IPL 2025?
- Which team had the lowest bowling economy in IPL 2025?
- Show a chart of team bowling economy in IPL 2025.
- Show a chart of the top 5 run scorers in IPL 2025.
- Show a chart of the top ten run scorers in IPL 2024.
- Who scored the most runs in IPL 2008?
- Who took the most wickets in IPL 2010?
- Who scored the most runs in IPL 2020?
- Who has the best batting strike rate?
""")

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            render_chat_message(message)

    user_question = st.chat_input(
        "Ask your cricket question..."
    )

    if user_question:
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.write(user_question)

        with st.chat_message("assistant"):
            with st.spinner(
                "CricAI is analyzing the IPL data..."
            ):
                try:
                    answer, chart = direct_answer(
                        user_question
                    )

                    if answer is None:
                        answer = get_gemini_answer(
                            user_question
                        )

                    message = {
                        "role": "assistant",
                        "content": answer,
                        "chart": chart,
                        "chart_title": (
                            "Leaderboard: " + user_question
                        )
                    }

                    render_chat_message(message)

                    st.session_state.chat_history.append(
                        message
                    )

                except Exception as e:
                    st.error(f"CricAI error: {e}")
