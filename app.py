import os
import zipfile
import urllib.request
import streamlit as st

st.set_page_config(page_title="IPL Win Probability Predictor", page_icon="🏏", layout="centered")

st.markdown("""
<style>
.main {background: #f7f9fc;}
.block-container {max-width: 900px; padding-top: 2rem;}
.hero {padding: 1.5rem; border-radius: 18px; background: linear-gradient(120deg,#102a43,#176b87); color:white; margin-bottom:1.2rem;}
.hero h1 {color:white; margin-bottom:.25rem;}
.small-note {color:#52606d; font-size:.9rem;}
.result {padding:1.4rem; border-radius:16px; background:#e8f5ee; text-align:center; margin-top:1rem;}
</style>
<div class="hero">
<h1>🏏 IPL Win Probability Predictor</h1>
<p>Estimate the chasing team's winning probability using match situation, player history and venue data.</p>
</div>
""", unsafe_allow_html=True)

CORE_CODE = '\n# ================================================================\n# IPL WIN PROBABILITY PREDICTION\n# PLAYER-AWARE MODEL + COMPLETE INTERACTIVE PREDICTION INTERFACE\n# ================================================================\n\nimport os\nimport json\nimport re\nimport warnings\nimport numpy as np\nimport pandas as pd\n\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix\n\nwarnings.filterwarnings("ignore")\n\n# ------------------------------------------------\n# 1. CHECK DATA\n# ------------------------------------------------\n\nprint("=" * 65)\nprint("IPL PLAYER-AWARE MODEL")\nprint("=" * 65)\n\nif "json_files" not in globals() or len(json_files) == 0:\n    raise ValueError("JSON files not found. Run your dataset extraction cells first.")\n\nprint("JSON files found:", len(json_files))\n\n\n# ------------------------------------------------\n# 2. HELPER FUNCTIONS\n# ------------------------------------------------\n\ndef normalize_name(name):\n    return re.sub(r"\\s+", " ", str(name).strip().lower())\n\n\ndef get_overs(innings):\n    return innings.get("overs", [])\n\n\ndef get_over_number(over, index):\n    return int(over.get("over", index))\n\n\ndef get_deliveries_before_cutoff(innings, cutoff=10):\n    selected = []\n\n    for index, over in enumerate(get_overs(innings)):\n        over_number = get_over_number(over, index)\n\n        if over_number < cutoff:\n            for delivery in over.get("deliveries", []):\n                selected.append((over_number, delivery))\n\n    return selected\n\n\ndef is_legal_delivery(delivery):\n    extras = delivery.get("extras", {})\n    return "wides" not in extras and "noballs" not in extras\n\n\ndef get_bowler_runs(delivery):\n    runs = delivery.get("runs", {})\n    extras = delivery.get("extras", {})\n\n    return (\n        runs.get("total", 0)\n        - extras.get("byes", 0)\n        - extras.get("legbyes", 0)\n        - extras.get("penalty", 0)\n    )\n\n\ndef get_bowler_wickets(delivery):\n    credited = 0\n\n    for wicket in delivery.get("wickets", []):\n        kind = wicket.get("kind", "")\n\n        if kind not in [\n            "run out",\n            "retired hurt",\n            "obstructing the field",\n            "retired out"\n        ]:\n            credited += 1\n\n    return credited\n\n\n# ------------------------------------------------\n# 3. LOAD AND SORT ALL MATCHES\n# ------------------------------------------------\n\nmatch_records = []\n\nfor filepath in json_files:\n\n    try:\n        with open(filepath, "r", encoding="utf-8") as file:\n            match = json.load(file)\n\n        info = match.get("info", {})\n        dates = info.get("dates", [])\n\n        if not dates:\n            continue\n\n        match_date = str(dates[0])\n\n        match_records.append({\n            "date": match_date,\n            "filepath": filepath,\n            "match": match\n        })\n\n    except Exception:\n        continue\n\n\nmatch_records.sort(key=lambda x: x["date"])\n\nprint("Successfully loaded matches:", len(match_records))\n\n\n# ------------------------------------------------\n# 4. HISTORICAL PLAYER STATISTICS\n# Only matches played BEFORE the current match date\n# ------------------------------------------------\n\nplayer_stats = {}\n\ndef get_player_record(name):\n\n    key = normalize_name(name)\n\n    if key not in player_stats:\n        player_stats[key] = {\n            "bat_runs": 0,\n            "bat_balls": 0,\n            "dismissals": 0,\n            "bowl_runs": 0,\n            "bowl_balls": 0,\n            "bowl_wickets": 0\n        }\n\n    return player_stats[key]\n\n\ndef historical_batting_sr(name):\n\n    record = player_stats.get(normalize_name(name))\n\n    if not record or record["bat_balls"] == 0:\n        return 125.0\n\n    # Smoothed strike rate\n    return (\n        record["bat_runs"] + 125.0 * 30\n    ) / (\n        record["bat_balls"] + 30\n    )\n\n\ndef historical_bowling_economy(name):\n\n    record = player_stats.get(normalize_name(name))\n\n    if not record or record["bowl_balls"] == 0:\n        return 8.5\n\n    overs = record["bowl_balls"] / 6\n\n    return (\n        record["bowl_runs"] + 8.5 * 12\n    ) / (\n        overs + 12\n    )\n\n\ndef historical_bowling_wicket_rate(name):\n\n    record = player_stats.get(normalize_name(name))\n\n    if not record or record["bowl_balls"] == 0:\n        return 0.25\n\n    overs = record["bowl_balls"] / 6\n\n    return (\n        record["bowl_wickets"] + 0.25 * 12\n    ) / (\n        overs + 12\n    )\n\n\n# ------------------------------------------------\n# 5. HISTORICAL VENUE STATISTICS\n# ------------------------------------------------\n\nvenue_stats = {}\n\ndef get_venue_features(venue):\n\n    record = venue_stats.get(venue, {\n        "matches": 0,\n        "chasing_wins": 0,\n        "first_innings_scores": []\n    })\n\n    matches = record["matches"]\n\n    if matches == 0:\n        return 0.50, 165.0\n\n    win_percentage = (\n        record["chasing_wins"] / matches\n    )\n\n    average_score = np.mean(\n        record["first_innings_scores"]\n    )\n\n    return win_percentage, average_score\n\n\n# ------------------------------------------------\n# 6. UPDATE PLAYER STATISTICS AFTER A MATCH\n# ------------------------------------------------\n\ndef update_player_statistics(match):\n\n    for innings in match.get("innings", []):\n\n        for over in get_overs(innings):\n\n            for delivery in over.get("deliveries", []):\n\n                batter = delivery.get("batter")\n                bowler = delivery.get("bowler")\n\n                runs = delivery.get("runs", {})\n                batter_runs = runs.get("batter", 0)\n\n                extras = delivery.get("extras", {})\n\n                if batter:\n                    batter_record = get_player_record(batter)\n\n                    batter_record["bat_runs"] += batter_runs\n\n                    if "wides" not in extras:\n                        batter_record["bat_balls"] += 1\n\n                if bowler:\n                    bowler_record = get_player_record(bowler)\n\n                    bowler_record["bowl_runs"] += get_bowler_runs(delivery)\n\n                    if is_legal_delivery(delivery):\n                        bowler_record["bowl_balls"] += 1\n\n                    bowler_record["bowl_wickets"] += get_bowler_wickets(delivery)\n\n                for wicket in delivery.get("wickets", []):\n\n                    dismissed = wicket.get("player_out")\n\n                    if dismissed:\n                        get_player_record(dismissed)["dismissals"] += 1\n\n\n# ------------------------------------------------\n# 7. BUILD TRAINING ROW AT THE 10-OVER POINT\n# ------------------------------------------------\n\ntraining_rows = []\n\n\ndef build_match_row(match):\n\n    info = match.get("info", {})\n    innings_list = match.get("innings", [])\n\n    if len(innings_list) != 2:\n        return None\n\n    outcome = info.get("outcome", {})\n    winner = outcome.get("winner")\n\n    if not winner:\n        return None\n\n    # Exclude DLS/revised-result matches\n    if outcome.get("by", {}).get("method"):\n        return None\n\n    first_innings = innings_list[0]\n    second_innings = innings_list[1]\n\n    batting_team = second_innings.get("team")\n\n    if batting_team not in info.get("teams", []):\n        return None\n\n    if first_innings.get("team") == batting_team:\n        return None\n\n    # First innings total\n    first_score = 0\n\n    for _, delivery in get_deliveries_before_cutoff(first_innings, 100):\n        first_score += delivery.get("runs", {}).get("total", 0)\n\n    target = first_score + 1\n\n    # Find the first delivery of the 11th over.\n    # Its batter and non-striker identify the batters at the cutoff.\n    over_10 = None\n\n    for index, over in enumerate(get_overs(second_innings)):\n\n        if get_over_number(over, index) == 10:\n            over_10 = over\n            break\n\n    if over_10 is None or not over_10.get("deliveries"):\n        return None\n\n    current_delivery = over_10["deliveries"][0]\n\n    striker = current_delivery.get("batter")\n    non_striker = current_delivery.get("non_striker")\n\n    if not striker or not non_striker:\n        return None\n\n    deliveries = get_deliveries_before_cutoff(second_innings, 10)\n\n    if not deliveries:\n        return None\n\n    score_10 = 0\n    wickets_lost = 0\n    last_3_runs = 0\n\n    bowler_legal_balls = {}\n    bowler_runs = {}\n    bowler_wickets = {}\n\n    dismissed_players = set()\n\n    for over_number, delivery in deliveries:\n\n        total_runs = delivery.get("runs", {}).get("total", 0)\n\n        score_10 += total_runs\n\n        if over_number >= 7:\n            last_3_runs += total_runs\n\n        wickets = delivery.get("wickets", [])\n\n        wickets_lost += len(wickets)\n\n        for wicket in wickets:\n            dismissed_players.add(wicket.get("player_out"))\n\n        bowler = delivery.get("bowler")\n\n        if bowler:\n\n            bowler_legal_balls[bowler] = (\n                bowler_legal_balls.get(bowler, 0)\n                + int(is_legal_delivery(delivery))\n            )\n\n            bowler_runs[bowler] = (\n                bowler_runs.get(bowler, 0)\n                + get_bowler_runs(delivery)\n            )\n\n            bowler_wickets[bowler] = (\n                bowler_wickets.get(bowler, 0)\n                + get_bowler_wickets(delivery)\n            )\n\n    # Exclude matches already finished or all-out at the cutoff\n    if score_10 >= target or wickets_lost >= 10:\n        return None\n\n    runs_required = target - score_10\n    wickets_in_hand = 10 - wickets_lost\n\n    current_batters = {striker, non_striker}\n\n    roster = info.get("players", {}).get(batting_team, [])\n\n    # Approximation: roster members not dismissed and not currently\n    # batting are treated as remaining batting resources.\n    remaining_batters = [\n        p for p in roster\n        if p not in dismissed_players\n        and p not in current_batters\n    ]\n\n    # Bowlers who have bowled in the first 10 overs\n    available_bowlers = []\n\n    for bowler, legal_balls in bowler_legal_balls.items():\n\n        remaining = max(0, 4 - legal_balls / 6)\n\n        if remaining > 0:\n            available_bowlers.append((bowler, remaining))\n\n    # Player batting features\n    striker_sr = historical_batting_sr(striker)\n    non_striker_sr = historical_batting_sr(non_striker)\n\n    remaining_batter_srs = [\n        historical_batting_sr(p)\n        for p in remaining_batters\n    ]\n\n    if remaining_batter_srs:\n        key_batter_mean_sr = float(np.mean(remaining_batter_srs))\n        key_batter_max_sr = float(np.max(remaining_batter_srs))\n    else:\n        key_batter_mean_sr = 125.0\n        key_batter_max_sr = 125.0\n\n    # Player bowling features\n    weighted_economy = []\n    weighted_wicket_rate = []\n    weights = []\n\n    for bowler, remaining in available_bowlers:\n\n        weighted_economy.append(\n            historical_bowling_economy(bowler)\n        )\n\n        weighted_wicket_rate.append(\n            historical_bowling_wicket_rate(bowler)\n        )\n\n        weights.append(remaining)\n\n    if weights and sum(weights) > 0:\n\n        key_bowler_economy = float(\n            np.average(weighted_economy, weights=weights)\n        )\n\n        key_bowler_wicket_rate = float(\n            np.average(weighted_wicket_rate, weights=weights)\n        )\n\n    else:\n        key_bowler_economy = 8.5\n        key_bowler_wicket_rate = 0.25\n\n    total_bowler_overs_remaining = sum(weights)\n\n    # Venue statistics from previous dates only\n    venue = info.get("venue", "Unknown")\n\n    venue_win_pct, venue_avg_score = get_venue_features(venue)\n\n    # Match result: 1 = chasing team won\n    result = int(winner == batting_team)\n\n    return {\n        "date": info.get("dates", [""])[0],\n        "season": str(info.get("season", "Unknown")),\n        "venue": venue,\n        "target": target,\n        "score_10": score_10,\n        "runs_required": runs_required,\n        "wickets_lost": wickets_lost,\n        "wickets_in_hand": wickets_in_hand,\n        "last_3_overs_runs": last_3_runs,\n        "CRR": score_10 / 10,\n        "RRR": runs_required / 10,\n\n        "striker_sr_prior": striker_sr,\n        "non_striker_sr_prior": non_striker_sr,\n\n        "key_batter_mean_sr": key_batter_mean_sr,\n        "key_batter_max_sr": key_batter_max_sr,\n        "key_batter_count": len(remaining_batters),\n\n        "key_bowler_economy": key_bowler_economy,\n        "key_bowler_wicket_rate": key_bowler_wicket_rate,\n        "key_bowler_remaining_overs": total_bowler_overs_remaining,\n        "key_bowler_count": len(available_bowlers),\n\n        "venue_chasing_win_pct": venue_win_pct,\n        "venue_avg_first_innings_score": venue_avg_score,\n\n        "result": result\n    }\n\n\n# ------------------------------------------------\n# 8. PROCESS MATCHES CHRONOLOGICALLY\n# Matches on the same date use the same prior statistics.\n# ------------------------------------------------\n\nfrom itertools import groupby\n\nfor match_date, group in groupby(\n    match_records,\n    key=lambda x: x["date"]\n):\n\n    same_day_matches = list(group)\n\n    # First create all rows using only earlier-date statistics\n    for item in same_day_matches:\n\n        match = item["match"]\n\n        try:\n            row = build_match_row(match)\n\n            if row is not None:\n                training_rows.append(row)\n\n        except Exception:\n            continue\n\n    # Then update player statistics using completed matches\n    for item in same_day_matches:\n\n        match = item["match"]\n\n        try:\n            update_player_statistics(match)\n\n            info = match.get("info", {})\n            innings_list = match.get("innings", [])\n            outcome = info.get("outcome", {})\n\n            if len(innings_list) == 2 and outcome.get("winner"):\n\n                venue = info.get("venue", "Unknown")\n\n                first_score = sum(\n                    delivery.get("runs", {}).get("total", 0)\n                    for _, delivery in get_deliveries_before_cutoff(\n                        innings_list[0], 100\n                    )\n                )\n\n                if venue not in venue_stats:\n                    venue_stats[venue] = {\n                        "matches": 0,\n                        "chasing_wins": 0,\n                        "first_innings_scores": []\n                    }\n\n                venue_stats[venue]["matches"] += 1\n\n                if outcome.get("winner") == innings_list[1].get("team"):\n                    venue_stats[venue]["chasing_wins"] += 1\n\n                venue_stats[venue]["first_innings_scores"].append(first_score)\n\n        except Exception:\n            continue\n\n\n# ------------------------------------------------\n# 9. CREATE FINAL DATAFRAME\n# ------------------------------------------------\n\nmodel_df = pd.DataFrame(training_rows)\n\nif len(model_df) < 100:\n    raise ValueError(\n        "Too few training matches were created. Check your JSON dataset."\n    )\n\nprint("\\nTraining dataset created:", model_df.shape)\nprint("Eligible matches:", len(model_df))\n\nprint("\\nSample training rows:")\npass\n\n\n# ------------------------------------------------\n# 10. SELECT MODEL FEATURES\n# ------------------------------------------------\n\nmodel_features = [\n    "target",\n    "score_10",\n    "runs_required",\n    "wickets_in_hand",\n    "last_3_overs_runs",\n    "CRR",\n    "RRR",\n\n    "striker_sr_prior",\n    "non_striker_sr_prior",\n\n    "key_batter_mean_sr",\n    "key_batter_max_sr",\n    "key_batter_count",\n\n    "key_bowler_economy",\n    "key_bowler_wicket_rate",\n    "key_bowler_remaining_overs",\n    "key_bowler_count",\n\n    "venue_chasing_win_pct",\n    "venue_avg_first_innings_score"\n]\n\nX = model_df[model_features].replace(\n    [np.inf, -np.inf], np.nan\n).fillna(0)\n\ny = model_df["result"].astype(int)\n\n\n# ------------------------------------------------\n# 11. CHRONOLOGICAL TRAIN-TEST SPLIT\n# ------------------------------------------------\n\nmodel_df = model_df.reset_index(drop=True)\n\nsplit_index = int(len(model_df) * 0.80)\n\nX_train = X.iloc[:split_index]\nX_test = X.iloc[split_index:]\n\ny_train = y.iloc[:split_index]\ny_test = y.iloc[split_index:]\n\nif y_train.nunique() < 2 or y_test.nunique() < 2:\n    raise ValueError(\n        "The chronological split does not contain both result classes."\n    )\n\n\n# ------------------------------------------------\n# 12. TRAIN MODEL\n# ------------------------------------------------\n\nfinal_model = make_pipeline(\n    StandardScaler(),\n    LogisticRegression(max_iter=3000, class_weight=None)\n)\n\nfinal_model.fit(X_train, y_train)\n\npredictions = final_model.predict(X_test)\nprobabilities = final_model.predict_proba(X_test)[:, 1]\n\naccuracy = accuracy_score(y_test, predictions)\nauc = roc_auc_score(y_test, probabilities)\n\nprint("\\n" + "=" * 65)\nprint("MODEL EVALUATION")\nprint("=" * 65)\n\nprint(f"Accuracy: {accuracy * 100:.2f}%")\nprint(f"ROC-AUC: {auc:.4f}")\n\nprint("\\nConfusion Matrix:")\nprint(confusion_matrix(y_test, predictions))\n\nprint("\\nModel feature count:", len(model_features))\n\n\n# ------------------------------------------------\n# 13. PLAYER LOOKUP AND INPUT PROCESSING\n# ------------------------------------------------\n\ndef get_batter_strength(name):\n\n    key = normalize_name(name)\n\n    if key not in player_stats or player_stats[key]["bat_balls"] == 0:\n        return 125.0, False\n\n    return historical_batting_sr(name), True\n\n\ndef get_bowler_strength(name):\n\n    key = normalize_name(name)\n\n    if key not in player_stats or player_stats[key]["bowl_balls"] == 0:\n        return 8.5, 0.25, False\n\n    return (\n        historical_bowling_economy(name),\n        historical_bowling_wicket_rate(name),\n        True\n    )\n\n\ndef parse_names(text):\n\n    return [\n        name.strip()\n        for name in re.split(r"[,;\\n]+", text)\n        if name.strip()\n    ]\n\n\ndef parse_bowlers(text):\n\n    bowlers = []\n\n    for line in text.splitlines():\n\n        line = line.strip()\n\n        if not line:\n            continue\n\n        # Accepted format: Bowler Name - 2.0\n        parts = re.split(r"\\s*[-:]\\s*", line)\n\n        if len(parts) < 2:\n            raise ValueError(\n                f"Invalid bowler entry: {line}. Use Name - remaining overs."\n            )\n\n        name = parts[0].strip()\n        remaining = float(parts[-1].strip())\n\n        if remaining < 0 or remaining > 4:\n            raise ValueError(\n                f"Remaining overs for {name} must be between 0 and 4."\n            )\n\n        bowlers.append((name, remaining))\n\n    return bowlers\n\n\n# ------------------------------------------------\n# 14. PREDICTION FUNCTION\n# ------------------------------------------------\n\ndef calculate_prediction(\n    score,\n    target,\n    wickets,\n    last3,\n    striker,\n    non_striker,\n    key_batters,\n    key_bowlers,\n    venue\n):\n\n    score = float(score)\n    target = float(target)\n    wickets = int(wickets)\n    last3 = float(last3)\n\n    if target <= score:\n        raise ValueError("Target must be greater than the current score.")\n\n    if wickets < 0 or wickets > 9:\n        raise ValueError("Wickets lost must be between 0 and 9.")\n\n    if score < 0 or target <= 0 or last3 < 0:\n        raise ValueError("Enter valid non-negative match values.")\n\n    striker = striker.strip()\n    non_striker = non_striker.strip()\n\n    if not striker or not non_striker:\n        raise ValueError("Enter both striker and non-striker names.")\n\n    if normalize_name(striker) == normalize_name(non_striker):\n        raise ValueError("Striker and non-striker must be different players.")\n\n    # Batter historical statistics\n    striker_sr, striker_known = get_batter_strength(striker)\n    non_striker_sr, non_striker_known = get_batter_strength(non_striker)\n\n    # Remaining key batters\n    batter_names = parse_names(key_batters)\n\n    batter_srs = []\n    unknown_players = []\n\n    for name in batter_names:\n\n        strength, known = get_batter_strength(name)\n        batter_srs.append(strength)\n\n        if not known:\n            unknown_players.append(name)\n\n    if batter_srs:\n        batter_mean = float(np.mean(batter_srs))\n        batter_max = float(np.max(batter_srs))\n    else:\n        batter_mean = 125.0\n        batter_max = 125.0\n\n    # Remaining key bowlers\n    bowler_entries = parse_bowlers(key_bowlers)\n\n    weighted_economies = []\n    weighted_wicket_rates = []\n    weights = []\n\n    for name, remaining in bowler_entries:\n\n        if remaining == 0:\n            continue\n\n        economy, wicket_rate, known = get_bowler_strength(name)\n\n        weighted_economies.append(economy)\n        weighted_wicket_rates.append(wicket_rate)\n        weights.append(remaining)\n\n        if not known:\n            unknown_players.append(name)\n\n    if weights and sum(weights) > 0:\n\n        bowler_economy = float(\n            np.average(weighted_economies, weights=weights)\n        )\n\n        bowler_wicket_rate = float(\n            np.average(weighted_wicket_rates, weights=weights)\n        )\n\n    else:\n        bowler_economy = 8.5\n        bowler_wicket_rate = 0.25\n\n    total_remaining_overs = sum(weights)\n\n    # Venue history\n    venue_win_pct, venue_avg_score = get_venue_features(venue)\n\n    runs_required = target - score\n    wickets_in_hand = 10 - wickets\n\n    input_values = {\n        "target": target,\n        "score_10": score,\n        "runs_required": runs_required,\n        "wickets_in_hand": wickets_in_hand,\n        "last_3_overs_runs": last3,\n        "CRR": score / 10,\n        "RRR": runs_required / 10,\n\n        "striker_sr_prior": striker_sr,\n        "non_striker_sr_prior": non_striker_sr,\n\n        "key_batter_mean_sr": batter_mean,\n        "key_batter_max_sr": batter_max,\n        "key_batter_count": len(batter_names),\n\n        "key_bowler_economy": bowler_economy,\n        "key_bowler_wicket_rate": bowler_wicket_rate,\n        "key_bowler_remaining_overs": total_remaining_overs,\n        "key_bowler_count": len(weights),\n\n        "venue_chasing_win_pct": venue_win_pct,\n        "venue_avg_first_innings_score": venue_avg_score\n    }\n\n    input_df = pd.DataFrame(\n        [input_values],\n        columns=model_features\n    )\n\n    chasing_probability = final_model.predict_proba(input_df)[0][1]\n\n    return (\n        chasing_probability,\n        unknown_players,\n        input_values\n    )\n\n\n'

@st.cache_resource(show_spinner="Preparing IPL data and training the prediction model. This may take a few minutes the first time...")
def initialise_model():
    data_url = "https://cricsheet.org/downloads/ipl_male_json.zip"
    zip_path = "/tmp/ipl_male_json.zip"
    extract_path = "/tmp/ipl_data"

    if not os.path.isdir(extract_path) or not any(
        name.endswith(".json")
        for root, dirs, files in os.walk(extract_path)
        for name in files
    ):
        os.makedirs(extract_path, exist_ok=True)
        urllib.request.urlretrieve(data_url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(extract_path)

    json_files = []
    for root, dirs, files in os.walk(extract_path):
        for filename in files:
            if filename.endswith(".json"):
                json_files.append(os.path.join(root, filename))

    # Run the original notebook's model/data preparation code unchanged.
    namespace = globals()
    namespace["json_files"] = json_files
    exec(CORE_CODE, namespace)

    player_name_map = {}
    for item in namespace["match_records"]:
        teams = item["match"].get("info", {}).get("players", {})
        for team_players in teams.values():
            for player in team_players:
                key = namespace["normalize_name"](player)
                if key in namespace["player_stats"]:
                    player_name_map.setdefault(key, player.strip())

    namespace["player_options"] = sorted(player_name_map.values(), key=str.casefold)
    return {
        "players": namespace["player_options"],
        "venues": sorted(namespace["model_df"]["venue"].dropna().unique().tolist()),
        "accuracy": namespace.get("accuracy"),
        "auc": namespace.get("auc"),
        "matches": len(namespace["match_records"]),
        "eligible": len(namespace["model_df"])
    }

try:
    model_info = initialise_model()
except Exception as error:
    st.error("The prediction model could not be prepared.")
    st.exception(error)
    st.stop()

st.caption(f"Model data: {model_info['matches']:,} IPL matches loaded | {model_info['eligible']:,} eligible training examples")

st.subheader("1. Match situation")
c1, c2 = st.columns(2)
with c1:
    score = st.number_input("Score after 10 overs", min_value=0, max_value=300, value=100, step=1)
    wickets = st.selectbox("Wickets lost", list(range(10)), index=3)
with c2:
    target = st.number_input("Target", min_value=1, max_value=400, value=180, step=1)
    last3 = st.number_input("Runs in last 3 overs", min_value=0, max_value=100, value=35, step=1)

st.subheader("2. Current batters")
players = model_info["players"]
p1, p2 = st.columns(2)
with p1:
    striker = st.selectbox("Striker", [""] + players, index=0, help="Start typing a player name to search.")
with p2:
    non_striker = st.selectbox("Non-striker", [""] + players, index=0, help="Start typing a player name to search.")

st.subheader("3. Key batters yet to bat")
key_batters = st.multiselect("Select remaining key batters", players, help="You can search by typing a player name.")

st.subheader("4. Opposition bowlers available")
key_bowlers = st.multiselect("Select available bowlers", players, help="Select the bowlers who may still bowl.")
bowler_overs = {}
if key_bowlers:
    st.caption("Enter remaining overs for each selected bowler (0 to 4).")
    for player in key_bowlers:
        bowler_overs[player] = st.number_input(
            f"{player} — remaining overs",
            min_value=0.0, max_value=4.0, value=2.0, step=0.5,
            key=f"overs_{player}"
        )

st.subheader("5. Match venue")
venue = st.selectbox("Select venue", model_info["venues"])

st.markdown("---")
if st.button("PREDICT WIN PROBABILITY", type="primary", use_container_width=True):
    if target <= score:
        st.error("Target must be greater than the current score.")
    elif not striker or not non_striker:
        st.error("Please select both striker and non-striker.")
    else:
        bowler_text = "\n".join(f"{name} - {overs}" for name, overs in bowler_overs.items())
        try:
            probability, unknown_players, features = calculate_prediction(
                score=score,
                target=target,
                wickets=wickets,
                last3=last3,
                striker=striker,
                non_striker=non_striker,
                key_batters="\n".join(key_batters),
                key_bowlers=bowler_text,
                venue=venue
            )
            st.markdown(
                f'<div class="result"><div>Chasing Team Win Probability</div><h1>{probability*100:.2f}%</h1></div>',
                unsafe_allow_html=True
            )
            st.progress(float(probability))
            if unknown_players:
                st.warning("No historical player records found for: " + ", ".join(unknown_players))
            st.caption("This is a model-based estimate, not a guaranteed match outcome.")
        except Exception as error:
            st.error(str(error))

with st.expander("About this project"):
    st.write("This app uses the Logistic Regression player-aware model from the submitted IPL notebook. It uses match-state features, historical batter and bowler statistics, and venue history.")
    st.write("The model is trained when the app starts. The first load can take a few minutes.")
