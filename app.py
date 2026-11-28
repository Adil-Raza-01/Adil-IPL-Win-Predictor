import os, json, zipfile, urllib.request
from pathlib import Path
import streamlit as st

DATA_DIR = Path("ipl_data")
ZIP_PATH = Path("ipl_male_json.zip")

@st.cache_resource(show_spinner="Downloading IPL match data and preparing the original model...")
def prepare_model():
    """Download and extract Cricsheet IPL JSON files, then expose their paths."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    json_files = [str(p) for p in DATA_DIR.rglob("*.json")]

    if not json_files:
        url = "https://cricsheet.org/downloads/ipl_male_json.zip"
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                archive_bytes = response.read()

            if not archive_bytes:
                raise RuntimeError("Cricsheet returned an empty dataset archive.")

            with open(ZIP_PATH, "wb") as archive_file:
                archive_file.write(archive_bytes)

            with zipfile.ZipFile(ZIP_PATH, "r") as zf:
                bad_file = zf.testzip()
                if bad_file:
                    raise RuntimeError(f"Dataset ZIP is damaged at: {bad_file}")
                zf.extractall(DATA_DIR)

            json_files = [str(p) for p in DATA_DIR.rglob("*.json")]

        except Exception as exc:
            raise RuntimeError(
                "Could not download or extract the Cricsheet IPL dataset. "
                f"Details: {exc}"
            ) from exc

    if not json_files:
        raise RuntimeError(
            "The Cricsheet archive was extracted, but no IPL JSON match files "
            "were found. Please retry the app launch."
        )

    return json_files


# Streamlit interface: uses the notebook's original calculate_prediction()
st.set_page_config(page_title="Adil's IPL Win Predictor", page_icon="🏏", layout="centered")
st.title("🏏 Adil's IPL Win Predictor")
st.caption("Machine-learning estimate of the chasing team's win probability after 10 overs.")
st.info("Player-aware Logistic Regression trained on historical Cricsheet IPL match situations. First launch downloads data and trains the model.")

try:
    json_files = prepare_model()
    # Train/build the notebook model once; Streamlit reuses this cached object
    # on input changes instead of rebuilding the dataset and model each rerun.
    @st.cache_resource(show_spinner="Preparing IPL data and training the model (first load only)...")
    def load_model_and_data(json_paths):
        json_files = list(json_paths)

        # ================================================================
        # IPL WIN PROBABILITY PREDICTION
        # PLAYER-AWARE MODEL + COMPLETE INTERACTIVE PREDICTION INTERFACE
        # ================================================================

        import os
        import json
        import re
        import warnings
        import numpy as np
        import pandas as pd

        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

        warnings.filterwarnings("ignore")

        # ------------------------------------------------
        # 1. CHECK DATA
        # ------------------------------------------------

        print("=" * 65)
        print("IPL PLAYER-AWARE MODEL")
        print("=" * 65)

        if "json_files" not in globals() or len(json_files) == 0:
            raise ValueError("JSON files not found. Run your dataset extraction cells first.")

        print("JSON files found:", len(json_files))


        # ------------------------------------------------
        # 2. HELPER FUNCTIONS
        # ------------------------------------------------

        def normalize_name(name):
            return re.sub(r"\s+", " ", str(name).strip().lower())


        def get_overs(innings):
            return innings.get("overs", [])


        def get_over_number(over, index):
            return int(over.get("over", index))


        def get_deliveries_before_cutoff(innings, cutoff=10):
            selected = []

            for index, over in enumerate(get_overs(innings)):
                over_number = get_over_number(over, index)

                if over_number < cutoff:
                    for delivery in over.get("deliveries", []):
                        selected.append((over_number, delivery))

            return selected


        def is_legal_delivery(delivery):
            extras = delivery.get("extras", {})
            return "wides" not in extras and "noballs" not in extras


        def get_bowler_runs(delivery):
            runs = delivery.get("runs", {})
            extras = delivery.get("extras", {})

            return (
                runs.get("total", 0)
                - extras.get("byes", 0)
                - extras.get("legbyes", 0)
                - extras.get("penalty", 0)
            )


        def get_bowler_wickets(delivery):
            credited = 0

            for wicket in delivery.get("wickets", []):
                kind = wicket.get("kind", "")

                if kind not in [
                    "run out",
                    "retired hurt",
                    "obstructing the field",
                    "retired out"
                ]:
                    credited += 1

            return credited


        # ------------------------------------------------
        # 3. LOAD AND SORT ALL MATCHES
        # ------------------------------------------------

        match_records = []

        for filepath in json_files:

            try:
                with open(filepath, "r", encoding="utf-8") as file:
                    match = json.load(file)

                info = match.get("info", {})
                dates = info.get("dates", [])

                if not dates:
                    continue

                match_date = str(dates[0])

                match_records.append({
                    "date": match_date,
                    "filepath": filepath,
                    "match": match
                })

            except Exception:
                continue


        match_records.sort(key=lambda x: x["date"])

        print("Successfully loaded matches:", len(match_records))


        # ------------------------------------------------
        # 4. HISTORICAL PLAYER STATISTICS
        # Only matches played BEFORE the current match date
        # ------------------------------------------------

        player_stats = {}

        def get_player_record(name):

            key = normalize_name(name)

            if key not in player_stats:
                player_stats[key] = {
                    "bat_runs": 0,
                    "bat_balls": 0,
                    "dismissals": 0,
                    "bowl_runs": 0,
                    "bowl_balls": 0,
                    "bowl_wickets": 0
                }

            return player_stats[key]


        def historical_batting_sr(name):

            record = player_stats.get(normalize_name(name))

            if not record or record["bat_balls"] == 0:
                return 125.0

            # Smoothed strike rate
            return (
                record["bat_runs"] + 125.0 * 30
            ) / (
                record["bat_balls"] + 30
            )


        def historical_bowling_economy(name):

            record = player_stats.get(normalize_name(name))

            if not record or record["bowl_balls"] == 0:
                return 8.5

            overs = record["bowl_balls"] / 6

            return (
                record["bowl_runs"] + 8.5 * 12
            ) / (
                overs + 12
            )


        def historical_bowling_wicket_rate(name):

            record = player_stats.get(normalize_name(name))

            if not record or record["bowl_balls"] == 0:
                return 0.25

            overs = record["bowl_balls"] / 6

            return (
                record["bowl_wickets"] + 0.25 * 12
            ) / (
                overs + 12
            )


        # ------------------------------------------------
        # 5. HISTORICAL VENUE STATISTICS
        # ------------------------------------------------

        venue_stats = {}

        def get_venue_features(venue):

            record = venue_stats.get(venue, {
                "matches": 0,
                "chasing_wins": 0,
                "first_innings_scores": []
            })

            matches = record["matches"]

            if matches == 0:
                return 0.50, 165.0

            win_percentage = (
                record["chasing_wins"] / matches
            )

            average_score = np.mean(
                record["first_innings_scores"]
            )

            return win_percentage, average_score


        # ------------------------------------------------
        # 6. UPDATE PLAYER STATISTICS AFTER A MATCH
        # ------------------------------------------------

        def update_player_statistics(match):

            for innings in match.get("innings", []):

                for over in get_overs(innings):

                    for delivery in over.get("deliveries", []):

                        batter = delivery.get("batter")
                        bowler = delivery.get("bowler")

                        runs = delivery.get("runs", {})
                        batter_runs = runs.get("batter", 0)

                        extras = delivery.get("extras", {})

                        if batter:
                            batter_record = get_player_record(batter)

                            batter_record["bat_runs"] += batter_runs

                            if "wides" not in extras:
                                batter_record["bat_balls"] += 1

                        if bowler:
                            bowler_record = get_player_record(bowler)

                            bowler_record["bowl_runs"] += get_bowler_runs(delivery)

                            if is_legal_delivery(delivery):
                                bowler_record["bowl_balls"] += 1

                            bowler_record["bowl_wickets"] += get_bowler_wickets(delivery)

                        for wicket in delivery.get("wickets", []):

                            dismissed = wicket.get("player_out")

                            if dismissed:
                                get_player_record(dismissed)["dismissals"] += 1


        # ------------------------------------------------
        # 7. BUILD TRAINING ROW AT THE 10-OVER POINT
        # ------------------------------------------------

        training_rows = []


        def build_match_row(match):

            info = match.get("info", {})
            innings_list = match.get("innings", [])

            if len(innings_list) != 2:
                return None

            outcome = info.get("outcome", {})
            winner = outcome.get("winner")

            if not winner:
                return None

            # Exclude DLS/revised-result matches
            if outcome.get("by", {}).get("method"):
                return None

            first_innings = innings_list[0]
            second_innings = innings_list[1]

            batting_team = second_innings.get("team")

            if batting_team not in info.get("teams", []):
                return None

            if first_innings.get("team") == batting_team:
                return None

            # First innings total
            first_score = 0

            for _, delivery in get_deliveries_before_cutoff(first_innings, 100):
                first_score += delivery.get("runs", {}).get("total", 0)

            target = first_score + 1

            # Find the first delivery of the 11th over.
            # Its batter and non-striker identify the batters at the cutoff.
            over_10 = None

            for index, over in enumerate(get_overs(second_innings)):

                if get_over_number(over, index) == 10:
                    over_10 = over
                    break

            if over_10 is None or not over_10.get("deliveries"):
                return None

            current_delivery = over_10["deliveries"][0]

            striker = current_delivery.get("batter")
            non_striker = current_delivery.get("non_striker")

            if not striker or not non_striker:
                return None

            deliveries = get_deliveries_before_cutoff(second_innings, 10)

            if not deliveries:
                return None

            score_10 = 0
            wickets_lost = 0
            last_3_runs = 0

            bowler_legal_balls = {}
            bowler_runs = {}
            bowler_wickets = {}

            dismissed_players = set()

            for over_number, delivery in deliveries:

                total_runs = delivery.get("runs", {}).get("total", 0)

                score_10 += total_runs

                if over_number >= 7:
                    last_3_runs += total_runs

                wickets = delivery.get("wickets", [])

                wickets_lost += len(wickets)

                for wicket in wickets:
                    dismissed_players.add(wicket.get("player_out"))

                bowler = delivery.get("bowler")

                if bowler:

                    bowler_legal_balls[bowler] = (
                        bowler_legal_balls.get(bowler, 0)
                        + int(is_legal_delivery(delivery))
                    )

                    bowler_runs[bowler] = (
                        bowler_runs.get(bowler, 0)
                        + get_bowler_runs(delivery)
                    )

                    bowler_wickets[bowler] = (
                        bowler_wickets.get(bowler, 0)
                        + get_bowler_wickets(delivery)
                    )

            # Exclude matches already finished or all-out at the cutoff
            if score_10 >= target or wickets_lost >= 10:
                return None

            runs_required = target - score_10
            wickets_in_hand = 10 - wickets_lost

            current_batters = {striker, non_striker}

            roster = info.get("players", {}).get(batting_team, [])

            # Approximation: roster members not dismissed and not currently
            # batting are treated as remaining batting resources.
            remaining_batters = [
                p for p in roster
                if p not in dismissed_players
                and p not in current_batters
            ]

            # Include the full bowling XI, including bowlers not used yet.
            # An unused bowler can still have up to four overs available.
            bowling_team = first_innings.get("team")
            bowling_roster = info.get("players", {}).get(bowling_team, [])
            available_bowlers = []

            for bowler in bowling_roster:
                legal_balls = bowler_legal_balls.get(bowler, 0)
                remaining = max(0.0, 4.0 - legal_balls / 6.0)
                if remaining > 0:
                    available_bowlers.append((bowler, remaining))

            # Training represents the two strongest available key bowlers;
            # the website therefore accepts up to two selected key bowlers.
            available_bowlers.sort(
                key=lambda item: (
                    -historical_bowling_wicket_rate(item[0]),
                    historical_bowling_economy(item[0])
                )
            )
            available_bowlers = available_bowlers[:2]

            # Player batting features
            striker_sr = historical_batting_sr(striker)
            non_striker_sr = historical_batting_sr(non_striker)

            # Keep the three strongest remaining batters, matching the
            # maximum number of key batters accepted by the website.
            remaining_batter_srs = sorted(
                [historical_batting_sr(p) for p in remaining_batters],
                reverse=True
            )[:3]

            if remaining_batter_srs:
                key_batter_mean_sr = float(np.mean(remaining_batter_srs))
                key_batter_max_sr = float(np.max(remaining_batter_srs))
            else:
                key_batter_mean_sr = 125.0
                key_batter_max_sr = 125.0

            # Player bowling features
            weighted_economy = []
            weighted_wicket_rate = []
            weights = []

            for bowler, remaining in available_bowlers:

                weighted_economy.append(
                    historical_bowling_economy(bowler)
                )

                weighted_wicket_rate.append(
                    historical_bowling_wicket_rate(bowler)
                )

                weights.append(remaining)

            if weights and sum(weights) > 0:

                key_bowler_economy = float(
                    np.average(weighted_economy, weights=weights)
                )

                key_bowler_wicket_rate = float(
                    np.average(weighted_wicket_rate, weights=weights)
                )

            else:
                key_bowler_economy = 8.5
                key_bowler_wicket_rate = 0.25

            total_bowler_overs_remaining = sum(weights)

            # Venue statistics from previous dates only
            venue = info.get("venue", "Unknown")

            venue_win_pct, venue_avg_score = get_venue_features(venue)

            # Match result: 1 = chasing team won
            result = int(winner == batting_team)

            return {
                "date": info.get("dates", [""])[0],
                "season": str(info.get("season", "Unknown")),
                "venue": venue,
                "target": target,
                "score_10": score_10,
                "runs_required": runs_required,
                "wickets_lost": wickets_lost,
                "wickets_in_hand": wickets_in_hand,
                "last_3_overs_runs": last_3_runs,
                "CRR": score_10 / 10,
                "RRR": runs_required / 10,

                "striker_sr_prior": striker_sr,
                "non_striker_sr_prior": non_striker_sr,

                "key_batter_mean_sr": key_batter_mean_sr,
                "key_batter_max_sr": key_batter_max_sr,
                "key_batter_count": len(remaining_batters),

                "key_bowler_economy": key_bowler_economy,
                "key_bowler_wicket_rate": key_bowler_wicket_rate,
                "key_bowler_remaining_overs": total_bowler_overs_remaining,
                "key_bowler_count": len(available_bowlers),

                "venue_chasing_win_pct": venue_win_pct,
                "venue_avg_first_innings_score": venue_avg_score,

                "result": result
            }


        # ------------------------------------------------
        # 8. PROCESS MATCHES CHRONOLOGICALLY
        # Matches on the same date use the same prior statistics.
        # ------------------------------------------------

        from itertools import groupby

        for match_date, group in groupby(
            match_records,
            key=lambda x: x["date"]
        ):

            same_day_matches = list(group)

            # First create all rows using only earlier-date statistics
            for item in same_day_matches:

                match = item["match"]

                try:
                    row = build_match_row(match)

                    if row is not None:
                        training_rows.append(row)

                except Exception:
                    continue

            # Then update player statistics using completed matches
            for item in same_day_matches:

                match = item["match"]

                try:
                    update_player_statistics(match)

                    info = match.get("info", {})
                    innings_list = match.get("innings", [])
                    outcome = info.get("outcome", {})

                    if len(innings_list) == 2 and outcome.get("winner"):

                        venue = info.get("venue", "Unknown")

                        first_score = sum(
                            delivery.get("runs", {}).get("total", 0)
                            for _, delivery in get_deliveries_before_cutoff(
                                innings_list[0], 100
                            )
                        )

                        if venue not in venue_stats:
                            venue_stats[venue] = {
                                "matches": 0,
                                "chasing_wins": 0,
                                "first_innings_scores": []
                            }

                        venue_stats[venue]["matches"] += 1

                        if outcome.get("winner") == innings_list[1].get("team"):
                            venue_stats[venue]["chasing_wins"] += 1

                        venue_stats[venue]["first_innings_scores"].append(first_score)

                except Exception:
                    continue


        # ------------------------------------------------
        # 9. CREATE FINAL DATAFRAME
        # ------------------------------------------------

        model_df = pd.DataFrame(training_rows)

        if len(model_df) < 100:
            raise ValueError(
                "Too few training matches were created. Check your JSON dataset."
            )

        print("\nTraining dataset created:", model_df.shape)
        print("Eligible matches:", len(model_df))

        print("\nSample training rows:")
        print(model_df.head())


        # ------------------------------------------------
        # 10. SELECT MODEL FEATURES
        # ------------------------------------------------

        model_features = [
            "target",
            "score_10",
            "runs_required",
            "wickets_in_hand",
            "last_3_overs_runs",
            "CRR",
            "RRR",

            "striker_sr_prior",
            "non_striker_sr_prior",

            "key_batter_mean_sr",
            "key_batter_max_sr",
            "key_batter_count",

            "key_bowler_economy",
            "key_bowler_wicket_rate",
            "key_bowler_remaining_overs",
            "key_bowler_count",

            "venue_chasing_win_pct",
            "venue_avg_first_innings_score"
        ]

        X = model_df[model_features].replace(
            [np.inf, -np.inf], np.nan
        ).fillna(0)

        y = model_df["result"].astype(int)


        # ------------------------------------------------
        # 11. CHRONOLOGICAL TRAIN-TEST SPLIT
        # ------------------------------------------------

        model_df = model_df.reset_index(drop=True)

        split_index = int(len(model_df) * 0.80)

        X_train = X.iloc[:split_index]
        X_test = X.iloc[split_index:]

        y_train = y.iloc[:split_index]
        y_test = y.iloc[split_index:]

        if y_train.nunique() < 2 or y_test.nunique() < 2:
            raise ValueError(
                "The chronological split does not contain both result classes."
            )


        # ------------------------------------------------
        # 12. TRAIN MODEL
        # ------------------------------------------------

        final_model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=3000, class_weight=None)
        )

        final_model.fit(X_train, y_train)

        # Keep coefficients learned from the historical data unchanged.
        # Manually forcing coefficient signs can distort probability calibration.

        predictions = final_model.predict(X_test)
        probabilities = final_model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, predictions)
        auc = roc_auc_score(y_test, probabilities)

        print("\n" + "=" * 65)
        print("MODEL EVALUATION")
        print("=" * 65)

        print(f"Accuracy: {accuracy * 100:.2f}%")
        print(f"ROC-AUC: {auc:.4f}")

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, predictions))

        print("\nModel feature count:", len(model_features))


        # ------------------------------------------------
        # 13. PLAYER LOOKUP AND INPUT PROCESSING
        # ------------------------------------------------

        def get_batter_strength(name):

            key = normalize_name(name)

            if key not in player_stats or player_stats[key]["bat_balls"] == 0:
                return 125.0, False

            return historical_batting_sr(name), True


        def get_bowler_strength(name):

            key = normalize_name(name)

            if key not in player_stats or player_stats[key]["bowl_balls"] == 0:
                return 8.5, 0.25, False

            return (
                historical_bowling_economy(name),
                historical_bowling_wicket_rate(name),
                True
            )


        def parse_names(text):

            return [
                name.strip()
                for name in re.split(r"[,;\n]+", text)
                if name.strip()
            ]


        def parse_bowlers(text):

            bowlers = []

            for line in text.splitlines():

                line = line.strip()

                if not line:
                    continue

                # Accepted format: Bowler Name - 2.0
                parts = re.split(r"\s*[-:]\s*", line)

                if len(parts) < 2:
                    raise ValueError(
                        f"Invalid bowler entry: {line}. Use Name - remaining overs."
                    )

                name = parts[0].strip()
                remaining = float(parts[-1].strip())

                if remaining < 0 or remaining > 4:
                    raise ValueError(
                        f"Remaining overs for {name} must be between 0 and 4."
                    )

                bowlers.append((name, remaining))

            return bowlers


        # ------------------------------------------------
        # 14. PREDICTION FUNCTION
        # ------------------------------------------------

        def calculate_prediction(
            score,
            target,
            wickets,
            last3,
            striker,
            non_striker,
            key_batters,
            key_bowlers,
            venue
        ):

            score = float(score)
            target = float(target)
            wickets = int(wickets)
            last3 = float(last3)

            if target <= score:
                raise ValueError("Target must be greater than the current score.")

            if wickets < 0 or wickets > 9:
                raise ValueError("Wickets lost must be between 0 and 9.")

            if score < 0 or target <= 0 or last3 < 0:
                raise ValueError("Enter valid non-negative match values.")

            striker = striker.strip()
            non_striker = non_striker.strip()

            if not striker or not non_striker:
                raise ValueError("Enter both striker and non-striker names.")

            if normalize_name(striker) == normalize_name(non_striker):
                raise ValueError("Striker and non-striker must be different players.")

            # Batter historical statistics
            striker_sr, striker_known = get_batter_strength(striker)
            non_striker_sr, non_striker_known = get_batter_strength(non_striker)

            # Remaining key batters
            batter_names = parse_names(key_batters)

            batter_srs = []
            unknown_players = []

            for name in batter_names:

                strength, known = get_batter_strength(name)
                batter_srs.append(strength)

                if not known:
                    unknown_players.append(name)

            if batter_srs:
                batter_mean = float(np.mean(batter_srs))
                batter_max = float(np.max(batter_srs))
            else:
                batter_mean = 125.0
                batter_max = 125.0

            # Remaining key bowlers
            bowler_entries = parse_bowlers(key_bowlers)

            weighted_economies = []
            weighted_wicket_rates = []
            weights = []

            for name, remaining in bowler_entries:

                if remaining == 0:
                    continue

                economy, wicket_rate, known = get_bowler_strength(name)

                weighted_economies.append(economy)
                weighted_wicket_rates.append(wicket_rate)
                weights.append(remaining)

                if not known:
                    unknown_players.append(name)

            if weights and sum(weights) > 0:

                bowler_economy = float(
                    np.average(weighted_economies, weights=weights)
                )

                bowler_wicket_rate = float(
                    np.average(weighted_wicket_rates, weights=weights)
                )

            else:
                bowler_economy = 8.5
                bowler_wicket_rate = 0.25

            total_remaining_overs = sum(weights)

            # Venue history
            venue_win_pct, venue_avg_score = get_venue_features(venue)

            runs_required = target - score
            wickets_in_hand = 10 - wickets

            input_values = {
                "target": target,
                "score_10": score,
                "runs_required": runs_required,
                "wickets_in_hand": wickets_in_hand,
                "last_3_overs_runs": last3,
                "CRR": score / 10,
                "RRR": runs_required / 10,

                "striker_sr_prior": striker_sr,
                "non_striker_sr_prior": non_striker_sr,

                # Diagnostics only; these are not model input features.
                "striker_record_found": striker_known,
                "non_striker_record_found": non_striker_known,

                "key_batter_mean_sr": batter_mean,
                "key_batter_max_sr": batter_max,
                "key_batter_count": len(batter_names),

                "key_bowler_economy": bowler_economy,
                "key_bowler_wicket_rate": bowler_wicket_rate,
                "key_bowler_remaining_overs": total_remaining_overs,
                "key_bowler_count": len(weights),

                "venue_chasing_win_pct": venue_win_pct,
                "venue_avg_first_innings_score": venue_avg_score
            }

            input_df = pd.DataFrame(
                [input_values],
                columns=model_features
            )

            chasing_probability = final_model.predict_proba(input_df)[0][1]

            return (
                chasing_probability,
                unknown_players,
                input_values
            )



        # Build the same searchable player list used by the notebook widgets.
        player_options = sorted({
            player
            for record in match_records
            for team_players in record["match"].get("info", {}).get("players", {}).values()
            for player in team_players
        })


        return (final_model, model_features, model_df, accuracy, auc, player_options, calculate_prediction)

    (final_model, model_features, model_df, accuracy, auc, player_options, calculate_prediction) = load_model_and_data(tuple(json_files))

    st.success(f"Model ready · {len(model_df):,} eligible matches · {len(model_features)} features")
    st.caption(f"Chronological test accuracy: {accuracy:.1%} · ROC-AUC: {auc:.3f}")
    st.divider()

    st.header("IPL Win Probability Predictor")
    st.subheader("Match Situation")

    col1, col2 = st.columns(2)
    with col1:
        score = st.number_input("Score after 10 overs:", min_value=0, max_value=300, value=0, step=1)
        wickets = st.selectbox("Wickets lost:", options=list(range(10)), index=0)
    with col2:
        target = st.number_input("Target:", min_value=0, max_value=400, value=0, step=1)
        last3 = st.number_input("Runs in last 3 overs:", min_value=0, max_value=100, value=0, step=1)

    st.subheader("Current Batters")
    striker = st.selectbox(
        "Striker:", options=player_options, index=None,
        placeholder="Type or select player name...", key="striker_select"
    )
    non_striker = st.selectbox(
        "Non-striker:", options=player_options, index=None,
        placeholder="Type or select player name...", key="non_striker_select"
    )

    st.subheader("Key Batters Yet to Bat")
    selected_batters = st.session_state.setdefault("selected_batters", [])
    batter_choice = st.selectbox(
        "Search and choose batter:",
        options=[p for p in player_options if p not in selected_batters],
        index=None,
        placeholder="Click here and type a player name to search...",
        key="batter_choice"
    )
    if st.button("Add batter", key="add_batter"):
        if batter_choice and batter_choice not in selected_batters:
            if len(selected_batters) >= 3:
                st.warning("Select up to 3 key batters.")
            else:
                selected_batters.append(batter_choice)
                st.session_state.selected_batters = selected_batters
                st.rerun()
        else:
            st.warning("Choose a new batter first.")
    if selected_batters:
        st.write("**Selected batters:** " + ", ".join(selected_batters))
        remove_batters = st.multiselect(
            "Remove batter(s), if needed:",
            options=selected_batters,
            default=[],
            key="remove_batters"
        )
        if st.button("Remove selected batter(s)", key="remove_batter_button"):
            st.session_state.selected_batters = [
                p for p in selected_batters if p not in remove_batters
            ]
            st.rerun()

    st.subheader("Key Bowlers Available")
    selected_bowlers = st.session_state.setdefault("selected_bowlers", [])
    bowler_choice = st.selectbox(
        "Search and choose bowler:",
        options=[p for p in player_options if p not in selected_bowlers],
        index=None,
        placeholder="Click here and type a player name to search...",
        key="bowler_choice"
    )
    if st.button("Add bowler", key="add_bowler"):
        if bowler_choice and bowler_choice not in selected_bowlers:
            if len(selected_bowlers) >= 2:
                st.warning("Select up to 2 key bowlers.")
            else:
                selected_bowlers.append(bowler_choice)
                st.session_state.selected_bowlers = selected_bowlers
                st.rerun()
        else:
            st.warning("Choose a new bowler first.")
    if selected_bowlers:
        st.write("**Selected bowlers:** " + ", ".join(selected_bowlers))
        remove_bowlers = st.multiselect(
            "Remove bowler(s), if needed:",
            options=selected_bowlers,
            default=[],
            key="remove_bowlers"
        )
        if st.button("Remove selected bowler(s)", key="remove_bowler_button"):
            st.session_state.selected_bowlers = [
                p for p in selected_bowlers if p not in remove_bowlers
            ]
            st.rerun()

    st.subheader("Remaining Overs Per Selected Bowler")
    bowler_overs = {}
    for index, bowler_name in enumerate(st.session_state.get("selected_bowlers", [])):
        overs_key = "remaining_overs_" + str(index) + "_" + str(abs(hash(bowler_name)))
        bowler_overs[bowler_name] = st.number_input(
            f"{bowler_name} remaining overs:",
            min_value=0.0, max_value=4.0, value=0.0, step=0.5,
            key=overs_key
        )

    st.subheader("Match Venue")
    venues = sorted(model_df["venue"].dropna().unique().tolist())
    venue = st.selectbox("Match Venue:", options=venues)

    if st.button("PREDICT WIN PROBABILITY", type="primary", use_container_width=True):
        try:
            if not striker or not non_striker:
                raise ValueError("Please select both striker and non-striker.")
            if striker == non_striker:
                raise ValueError("Striker and non-striker must be different players.")

            batters_text = "\n".join(st.session_state.get("selected_batters", []))
            bowlers_text = "\n".join(
                f"{name} - {bowler_overs[name]}"
                for name in st.session_state.get("selected_bowlers", [])
            )

            probability, unknown_players, features = calculate_prediction(
                score=score, target=target, wickets=wickets, last3=last3,
                striker=striker, non_striker=non_striker,
                key_batters=batters_text, key_bowlers=bowlers_text,
                venue=venue
            )

            left, right = st.columns(2)
            left.metric("Chasing Team Win Probability", f"{probability * 100:.2f}%")
            right.metric("Opposition Win Probability", f"{(1 - probability) * 100:.2f}%")
            if unknown_players:
                st.warning("Some players have no historical records: " + ", ".join(sorted(set(unknown_players))))

            with st.expander("Player impact check (diagnostics)"):
                st.write(f"**Striker:** {striker}")
                st.write(f"Historical strike rate used: {features['striker_sr_prior']:.2f}")
                st.write(f"Historical record found: {'Yes' if features['striker_record_found'] else 'No — default 125.00 used'}")
                st.divider()
                st.write(f"**Non-striker:** {non_striker}")
                st.write(f"Historical strike rate used: {features['non_striker_sr_prior']:.2f}")
                st.write(f"Historical record found: {'Yes' if features['non_striker_record_found'] else 'No — default 125.00 used'}")
                st.caption(f"Exact model output: {probability:.8f} (chasing probability)")

            st.caption("These are model estimates, not guaranteed match outcomes.")
        except Exception as error:
            st.error(f"Prediction error: {error}")

except Exception as e:
    st.error(f"App setup failed: {e}")
    st.info("Please refresh after a short wait. If this persists, share the error text.")
