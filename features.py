import pandas as pd
from tqdm import tqdm
import numpy as np

# Simple type-effectiveness chart. Keys are attacker types; values map defender types to multipliers.
# This is a compact chart covering the standard Pokémon types. Missing entries default to 1.0.
TYPE_CHART = {
    'normal': {'rock': 0.5, 'ghost': 0.0, 'steel': 0.5},
    'fire': {'fire': 0.5, 'water': 0.5, 'grass': 2.0, 'ice': 2.0, 'bug': 2.0, 'rock': 0.5, 'dragon': 0.5, 'steel': 2.0},
    'water': {'fire': 2.0, 'water': 0.5, 'grass': 0.5, 'ground': 2.0, 'rock': 2.0, 'dragon': 0.5},
    'electric': {'water': 2.0, 'electric': 0.5, 'grass': 0.5, 'ground': 0.0, 'flying': 2.0, 'dragon': 0.5},
    'grass': {'fire': 0.5, 'water': 2.0, 'grass': 0.5, 'ground': 2.0, 'rock': 2.0, 'flying': 0.5, 'bug': 0.5, 'dragon': 0.5, 'steel': 0.5},
    'ice': {'fire': 0.5, 'water': 0.5, 'grass': 2.0, 'ground': 2.0, 'flying': 2.0, 'dragon': 2.0, 'steel': 0.5},
    'fighting': {'normal': 2.0, 'ice': 2.0, 'rock': 2.0, 'dark': 2.0, 'steel': 2.0, 'poison': 0.5, 'flying': 0.5, 'psychic': 0.5, 'bug': 0.5, 'ghost': 0.0, 'fairy': 0.5},
    'poison': {'grass': 2.0, 'fairy': 2.0, 'poison': 0.5, 'ground': 0.5, 'rock': 0.5, 'ghost': 0.5, 'steel': 0.0},
    'ground': {'fire': 2.0, 'electric': 2.0, 'grass': 0.5, 'poison': 2.0, 'flying': 0.0, 'bug': 0.5, 'rock': 2.0, 'steel': 2.0},
    'flying': {'electric': 0.5, 'grass': 2.0, 'fighting': 2.0, 'bug': 2.0, 'rock': 0.5, 'steel': 0.5},
    'psychic': {'fighting': 2.0, 'poison': 2.0, 'psychic': 0.5, 'dark': 0.0, 'steel': 0.5},
    'bug': {'fire': 0.5, 'grass': 2.0, 'fighting': 0.5, 'poison': 0.5, 'flying': 0.5, 'psychic': 2.0, 'ghost': 0.5, 'dark': 2.0, 'steel': 0.5, 'fairy': 0.5},
    'rock': {'fire': 2.0, 'ice': 2.0, 'fighting': 0.5, 'ground': 0.5, 'flying': 2.0, 'bug': 2.0, 'steel': 0.5},
    'ghost': {'normal': 0.0, 'psychic': 2.0, 'ghost': 2.0, 'dark': 0.5},
    'dragon': {'dragon': 2.0, 'steel': 0.5, 'fairy': 0.0},
    'dark': {'fighting': 0.5, 'psychic': 2.0, 'ghost': 2.0, 'dark': 0.5, 'fairy': 0.5},
    'steel': {'fire': 0.5, 'water': 0.5, 'electric': 0.5, 'ice': 2.0, 'rock': 2.0, 'fairy': 2.0, 'steel': 0.5},
    'fairy': {'fighting': 2.0, 'dragon': 2.0, 'dark': 2.0, 'fire': 0.5, 'poison': 0.5, 'steel': 0.5}
}


def type_multiplier(attacker_type: str, defender_type: str) -> float:
    """Return multiplier for attacker_type attacking defender_type (fallback 1.0)."""
    if not attacker_type or not defender_type:
        return 1.0
    attacker_type = attacker_type.lower()
    defender_type = defender_type.lower()
    return TYPE_CHART.get(attacker_type, {}).get(defender_type, 1.0)


def average_type_multiplier(attacker_types, defender_types):
    """Compute the average multiplier across all attacker/defender type combinations."""
    if not attacker_types or not defender_types:
        return 1.0
    mults = []
    for a in attacker_types:
        for d in defender_types:
            mults.append(type_multiplier(a, d))
    return float(np.mean(mults)) if mults else 1.0

def create_simple_features(data):
    """
    Feature extraction function with core stat differentials and team-wide aggregations.
    """
    feature_list = []
    for battle in tqdm(data, desc="Extracting features"):
        features = {}
        
        # --- Player 1 Team Features ---
        p1_team = battle.get('p1_team_details', [])
        if p1_team:
            # Team-wide aggregations for all core stats
            stats = ['base_hp', 'base_atk', 'base_def', 'base_spa', 'base_spd', 'base_spe']
            for stat in stats:
                stat_values = [p.get(stat, 0) for p in p1_team]
                features[f'p1_{stat}_sum'] = np.sum(stat_values)
                features[f'p1_{stat}_mean'] = np.mean(stat_values)
                features[f'p1_{stat}_std'] = np.std(stat_values)
            
            # Assume first Pokémon is the lead for P1
            p1_lead = p1_team[0]

        # --- Player 2 Lead Features ---
        p2_lead = battle.get('p2_lead_details')
        if p2_lead:
            for stat in ['base_hp', 'base_atk', 'base_def', 'base_spa', 'base_spd', 'base_spe']:
                features[f'p2_lead_{stat}'] = p2_lead.get(stat, 0)

        # --- Core Stat Differentials (P1 lead vs P2 lead) ---
        if p1_team and p2_lead:
            p1_lead = p1_team[0]  # Assume first Pokémon is lead
            for stat in ['base_hp', 'base_atk', 'base_def', 'base_spa', 'base_spd', 'base_spe']:
                p1_stat = p1_lead.get(stat, 0)
                p2_stat = p2_lead.get(stat, 0)
                features[f'{stat}_diff'] = p1_stat - p2_stat
                features[f'{stat}_ratio'] = p1_stat / p2_stat if p2_stat != 0 else 0

            # --- Lead matchup features: type advantage and speed ---
            p1_types = [t.lower() for t in p1_lead.get('types', []) if isinstance(t, str)]
            p2_types = [t.lower() for t in p2_lead.get('types', []) if isinstance(t, str)]

            # Average multipliers: P1 attacking P2 and vice-versa
            p1_to_p2 = average_type_multiplier(p1_types, p2_types)
            p2_to_p1 = average_type_multiplier(p2_types, p1_types)
            features['p1_to_p2_type_mult'] = p1_to_p2
            features['p2_to_p1_type_mult'] = p2_to_p1
            features['lead_type_advantage'] = p1_to_p2 - p2_to_p1

            # Speed-based features
            p1_spe = p1_lead.get('base_spe', 0)
            p2_spe = p2_lead.get('base_spe', 0)
            features['lead_speed_diff'] = p1_spe - p2_spe
            features['lead_p1_faster'] = int(p1_spe > p2_spe)

        # --- Live battle / timeline features ---
        # --- Additional matchup features: team offensive advantage and lead defensive vulnerability ---
        # Stat differentials for P1 lead vs P2 lead are already computed above (e.g., base_hp_diff etc.).
        # Compute P1 team offensive advantage against P2's lead: for each P1 team member,
        # take the maximum effectiveness of that member's types against the P2 lead's types,
        # then aggregate across the team (mean/sum/std).
        p1_team_off_adv = []
        if p1_team and p2_lead:
            p2_lead_types = [t.lower() for t in p2_lead.get('types', []) if isinstance(t, str)]
            for p in p1_team:
                p_types = [t.lower() for t in p.get('types', []) if isinstance(t, str)]
                if not p_types:
                    # default to neutral
                    p1_team_off_adv.append(1.0)
                    continue
                # for each of this pokemon's types, compute effectiveness vs p2_lead_types and take max
                per_type_mults = [average_type_multiplier([pt], p2_lead_types) for pt in p_types]
                p1_team_off_adv.append(float(np.max(per_type_mults)) if per_type_mults else 1.0)
        if p1_team_off_adv:
            features['p1_team_off_adv_mean'] = float(np.mean(p1_team_off_adv))
            features['p1_team_off_adv_sum'] = float(np.sum(p1_team_off_adv))
            features['p1_team_off_adv_std'] = float(np.std(p1_team_off_adv))
        else:
            features['p1_team_off_adv_mean'] = 1.0
            features['p1_team_off_adv_sum'] = 0.0
            features['p1_team_off_adv_std'] = 0.0

        # Defensive vulnerability: how vulnerable is P1's lead to P2 lead's potential move types
        # We'll compute average and max multiplier where attacker types are P2 lead's types and
        # defender types are P1 lead's types.
        if p1_team and p2_lead:
            p1_lead_types = [t.lower() for t in p1_team[0].get('types', []) if isinstance(t, str)]
            p2_lead_types = [t.lower() for t in p2_lead.get('types', []) if isinstance(t, str)]
            vuln_vals = []
            for atk in p2_lead_types or []:
                vuln_vals.append(float(average_type_multiplier([atk], p1_lead_types)))
            if vuln_vals:
                features['p1_lead_def_vuln_avg'] = float(np.mean(vuln_vals))
                features['p1_lead_def_vuln_max'] = float(np.max(vuln_vals))
            else:
                features['p1_lead_def_vuln_avg'] = 1.0
                features['p1_lead_def_vuln_max'] = 1.0
        else:
            features['p1_lead_def_vuln_avg'] = 1.0
            features['p1_lead_def_vuln_max'] = 1.0

        timeline = battle.get('battle_timeline', []) or []

        # Ensure we have P2 full team if present
        p2_team = battle.get('p2_team_details', [])

        # Build name->types maps from team details for lookup during timeline moves
        p1_type_map = {p.get('name', '').lower(): [t.lower() for t in p.get('types', []) if isinstance(t, str)] for p in p1_team} if p1_team else {}
        p2_type_map = {p.get('name', '').lower(): [t.lower() for t in p.get('types', []) if isinstance(t, str)] for p in p2_team} if p2_team else {}

        # default lead types for fallbacks
        p1_types = []
        p2_types = []
        if p1_team:
            try:
                p1_types = [t.lower() for t in p1_team[0].get('types', []) if isinstance(t, str)]
            except Exception:
                p1_types = []
        if p2_lead:
            try:
                p2_types = [t.lower() for t in p2_lead.get('types', []) if isinstance(t, str)]
            except Exception:
                p2_types = []

        # Collect hp_pct lists per player across turns
        p1_hp_by_turn = {}
        p2_hp_by_turn = {}

        # Record active Pokémon names and statuses per turn for switches and final-status features
        p1_name_by_turn = {}
        p2_name_by_turn = {}
        p1_status_by_turn = {}
        p2_status_by_turn = {}

        # Collect boost stages per player across turns (for stat-boost-differentials)
        boost_stages = ['atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion']
        p1_boost_by_turn = {}
        p2_boost_by_turn = {}

        # Status counters per known status
        known_statuses = ['par', 'brn', 'psn', 'tox', 'frz', 'slp', 'confusion', 'nostatus']
        for s in known_statuses:
            features[f'p1_status_{s}'] = 0
            features[f'p1_status_turns_{s}'] = 0
            features[f'p2_status_{s}'] = 0
            features[f'p2_status_turns_{s}'] = 0

        # Cumulative move effectiveness counters
        cum = {
            'p1_super': 0, 'p1_normal': 0, 'p1_notvery': 0,
            'p2_super': 0, 'p2_normal': 0, 'p2_notvery': 0
        }

        # Track fainted names (unique) up to each turn
        p1_fainted = set()
        p2_fainted = set()

        # Map turns for quick lookup
        timeline_by_turn = {int(entry.get('turn', i+1)): entry for i, entry in enumerate(timeline)}

        # Iterate turns up to 30 and compute per-turn cumulative features
        max_turns = 30
        for t in range(1, max_turns + 1):
            entry = timeline_by_turn.get(t)

            # Use previous known hp_pct if current turn missing
            if entry:
                p1_state = entry.get('p1_pokemon_state', {})
                p2_state = entry.get('p2_pokemon_state', {})

                # hp_pct may be missing; default to 0
                p1_hp = float(p1_state.get('hp_pct', 0) or 0)
                p2_hp = float(p2_state.get('hp_pct', 0) or 0)

                p1_hp_by_turn[t] = p1_hp
                p2_hp_by_turn[t] = p2_hp

                # status handling
                p1_status = (p1_state.get('status') or 'nostatus').lower()
                p2_status = (p2_state.get('status') or 'nostatus').lower()
                if p1_status in known_statuses:
                    features[f'p1_status_{p1_status}'] = 1
                    features[f'p1_status_turns_{p1_status}'] += 1
                else:
                    # unknown statuses count under 'nostatus' bucket
                    features[f'p1_status_nostatus'] += 1 if p1_status == 'nostatus' else 0
                if p2_status in known_statuses:
                    features[f'p2_status_{p2_status}'] = 1
                    features[f'p2_status_turns_{p2_status}'] += 1
                else:
                    features[f'p2_status_nostatus'] += 1 if p2_status == 'nostatus' else 0

                # update fainted sets by name if hp_pct <= 0
                p1_name = (p1_state.get('name') or '').lower()
                p2_name = (p2_state.get('name') or '').lower()
                if p1_hp <= 0 and p1_name:
                    p1_fainted.add(p1_name)
                if p2_hp <= 0 and p2_name:
                    p2_fainted.add(p2_name)
                # record active names and statuses for this turn
                p1_name_by_turn[t] = p1_name
                p2_name_by_turn[t] = p2_name
                p1_status_by_turn[t] = p1_status
                p2_status_by_turn[t] = p2_status

                # moves effectiveness
                p1_move = entry.get('p1_move_details') or {}
                p2_move = entry.get('p2_move_details') or {}

                # Helper to process a move and increment cumulative counters
                def process_move(move, attacker_type_map, defender_types_lookup, cum_prefix):
                    if not move:
                        return
                    mtype = (move.get('type') or '')
                    if not isinstance(mtype, str) or mtype.strip() == '':
                        return
                    mtype = mtype.lower()
                    # defender active name lookup
                    # attempt to use defender_types_lookup by active name if present
                    # defender types fallback to lead types if necessary
                    # We will try to find opponent name in move entry's target state
                    # Here we accept that defender_types_lookup may be empty
                    defender_types = []
                    # try to find defender name in move's context (not always available)
                    # otherwise use lead types
                    # We'll attempt to use p2_state name mapping when called appropriately
                    if defender_types_lookup:
                        # caller will provide proper map and active name
                        pass
                    # to compute multiplier safely, assume defender_types provided by caller
                    # caller will pass defender types directly when invoking
                    return

                # For simplicity: compute effectiveness using move type vs opponent active types via maps
                # p1 move against p2 active
                if p1_move and isinstance(p1_move, dict) and p1_move.get('type'):
                    move_type = str(p1_move.get('type')).lower()
                    # get opponent active name types
                    opp_types = p2_type_map.get(p2_name, []) or p2_types
                    mult = average_type_multiplier([move_type], opp_types)
                    if mult > 1.0:
                        cum['p1_super'] += 1
                    elif mult < 1.0:
                        cum['p1_notvery'] += 1
                    else:
                        cum['p1_normal'] += 1

                if p2_move and isinstance(p2_move, dict) and p2_move.get('type'):
                    move_type = str(p2_move.get('type')).lower()
                    opp_types = p1_type_map.get(p1_name, []) or p1_types
                    mult = average_type_multiplier([move_type], opp_types)
                    if mult > 1.0:
                        cum['p2_super'] += 1
                    elif mult < 1.0:
                        cum['p2_notvery'] += 1
                    else:
                        cum['p2_normal'] += 1

                # --- Stat boosts: record active boosts for each stage (if available) ---
                p1_boosts = entry.get('p1_pokemon_state', {}).get('boosts', {}) or {}
                p2_boosts = entry.get('p2_pokemon_state', {}).get('boosts', {}) or {}
                for stage in boost_stages:
                    try:
                        b1 = int(p1_boosts.get(stage, 0) or 0)
                    except Exception:
                        try:
                            b1 = int(float(p1_boosts.get(stage, 0)))
                        except Exception:
                            b1 = 0
                    try:
                        b2 = int(p2_boosts.get(stage, 0) or 0)
                    except Exception:
                        try:
                            b2 = int(float(p2_boosts.get(stage, 0)))
                        except Exception:
                            b2 = 0
                    p1_boost_by_turn[t] = p1_boost_by_turn.get(t, {})
                    p2_boost_by_turn[t] = p2_boost_by_turn.get(t, {})
                    p1_boost_by_turn[t] = p1_boost_by_turn[t] if isinstance(p1_boost_by_turn[t], dict) else {}
                    p2_boost_by_turn[t] = p2_boost_by_turn[t] if isinstance(p2_boost_by_turn[t], dict) else {}
                    p1_boost_by_turn[t][stage] = b1
                    p2_boost_by_turn[t][stage] = b2

            else:
                # no entry this turn: carry previous hp if available
                prev_t = max([k for k in p1_hp_by_turn.keys() if k < t], default=None)
                if prev_t is not None:
                    p1_hp_by_turn[t] = p1_hp_by_turn[prev_t]
                else:
                    p1_hp_by_turn[t] = 0.0
                prev_t2 = max([k for k in p2_hp_by_turn.keys() if k < t], default=None)
                if prev_t2 is not None:
                    p2_hp_by_turn[t] = p2_hp_by_turn[prev_t2]
                else:
                    p2_hp_by_turn[t] = 0.0

                # carry forward last-known names and statuses when missing
                prev_name_t = max([k for k in p1_name_by_turn.keys() if k < t], default=None)
                prev_name_t2 = max([k for k in p2_name_by_turn.keys() if k < t], default=None)
                p1_name_by_turn[t] = p1_name_by_turn.get(prev_name_t, '') if prev_name_t is not None else ''
                p2_name_by_turn[t] = p2_name_by_turn.get(prev_name_t2, '') if prev_name_t2 is not None else ''
                prev_status_t = max([k for k in p1_status_by_turn.keys() if k < t], default=None)
                prev_status_t2 = max([k for k in p2_status_by_turn.keys() if k < t], default=None)
                p1_status_by_turn[t] = p1_status_by_turn.get(prev_status_t, 'nostatus') if prev_status_t is not None else 'nostatus'
                p2_status_by_turn[t] = p2_status_by_turn.get(prev_status_t2, 'nostatus') if prev_status_t2 is not None else 'nostatus'

                # carry previous boost values for each stage when turn missing
                prev_b_t = max([k for k in p1_boost_by_turn.keys() if k < t], default=None)
                prev_b_t2 = max([k for k in p2_boost_by_turn.keys() if k < t], default=None)
                for stage in boost_stages:
                    if prev_b_t is not None and isinstance(p1_boost_by_turn.get(prev_b_t), dict):
                        prev_b1 = p1_boost_by_turn[prev_b_t].get(stage, 0)
                    else:
                        prev_b1 = 0
                    if prev_b_t2 is not None and isinstance(p2_boost_by_turn.get(prev_b_t2), dict):
                        prev_b2 = p2_boost_by_turn[prev_b_t2].get(stage, 0)
                    else:
                        prev_b2 = 0
                    p1_boost_by_turn[t] = p1_boost_by_turn.get(t, {})
                    p2_boost_by_turn[t] = p2_boost_by_turn.get(t, {})
                    p1_boost_by_turn[t][stage] = prev_b1
                    p2_boost_by_turn[t][stage] = prev_b2

            # Now set per-turn features (cumulative up to this turn for move counts and faint differential)
            features[f'hp_adv_turn_{t}'] = float(p1_hp_by_turn.get(t, 0.0) - p2_hp_by_turn.get(t, 0.0))
            features[f'fainted_diff_turn_{t}'] = int(len(p1_fainted) - len(p2_fainted))
            # set boost differential features for each stage
            for stage in boost_stages:
                b1 = p1_boost_by_turn.get(t, {}).get(stage, 0) if isinstance(p1_boost_by_turn.get(t, {}), dict) else 0
                b2 = p2_boost_by_turn.get(t, {}).get(stage, 0) if isinstance(p2_boost_by_turn.get(t, {}), dict) else 0
                features[f'boost_diff_{stage}_turn_{t}'] = int(b1 - b2)
            # cumulative move effectiveness counts up to turn t
            features[f'p1_moves_super_up_to_{t}'] = cum['p1_super']
            features[f'p1_moves_normal_up_to_{t}'] = cum['p1_normal']
            features[f'p1_moves_notvery_up_to_{t}'] = cum['p1_notvery']
            features[f'p2_moves_super_up_to_{t}'] = cum['p2_super']
            features[f'p2_moves_normal_up_to_{t}'] = cum['p2_normal']
            features[f'p2_moves_notvery_up_to_{t}'] = cum['p2_notvery']

        # After iterating turns, compute HP trajectory stats (slope, total loss, avg) for active Pokemon
        def compute_hp_stats(hp_by_turn):
            turns = sorted(hp_by_turn.keys())
            if not turns:
                return 0.0, 0.0, 0.0
            y = np.array([hp_by_turn[t] for t in turns], dtype=float)
            x = np.array(turns, dtype=float)
            # slope via simple linear regression (polyfit)
            slope = float(np.polyfit(x, y, 1)[0]) if len(x) >= 2 else 0.0
            total_loss = float(y[0] - y[-1])
            avg = float(np.mean(y))
            return slope, total_loss, avg

        p1_slope, p1_total_loss, p1_avg = compute_hp_stats(p1_hp_by_turn)
        p2_slope, p2_total_loss, p2_avg = compute_hp_stats(p2_hp_by_turn)

        features['p1_hp_slope'] = p1_slope
        features['p1_hp_total_loss'] = p1_total_loss
        features['p1_hp_avg'] = p1_avg
        features['p2_hp_slope'] = p2_slope
        features['p2_hp_total_loss'] = p2_total_loss
        features['p2_hp_avg'] = p2_avg

        # --- Final-state features (at last recorded turn, default turn = max_turns) ---
        last_turn = max_turns
        # final hp values for each player
        p1_final_hp = float(p1_hp_by_turn.get(last_turn, p1_hp_by_turn.get(max(p1_hp_by_turn.keys(), default=last_turn), 0.0)))
        p2_final_hp = float(p2_hp_by_turn.get(last_turn, p2_hp_by_turn.get(max(p2_hp_by_turn.keys(), default=last_turn), 0.0)))
        features['p1_final_hp_pct'] = p1_final_hp
        features['p2_final_hp_pct'] = p2_final_hp
        features['final_hp_diff'] = float(p1_final_hp - p2_final_hp)

        # Fainted counts and difference
        features['p1_fainted_count'] = int(len(p1_fainted))
        features['p2_fainted_count'] = int(len(p2_fainted))
        features['fainted_count_diff'] = int(len(p1_fainted) - len(p2_fainted))

        # Final active statuses (binary) for known statuses
        for s in ['par', 'brn', 'psn', 'tox', 'frz', 'slp', 'confusion', 'nostatus']:
            p1_final_status = (p1_status_by_turn.get(last_turn) or p1_status_by_turn.get(max(p1_status_by_turn.keys(), default=last_turn), 'nostatus')).lower()
            p2_final_status = (p2_status_by_turn.get(last_turn) or p2_status_by_turn.get(max(p2_status_by_turn.keys(), default=last_turn), 'nostatus')).lower()
            features[f'p1_final_status_{s}'] = int(p1_final_status == s)
            features[f'p2_final_status_{s}'] = int(p2_final_status == s)

        # Stat boost sums at final active (sum of boost stages)
        p1_final_boosts = p1_boost_by_turn.get(last_turn) or p1_boost_by_turn.get(max(p1_boost_by_turn.keys(), default=last_turn), {})
        p2_final_boosts = p2_boost_by_turn.get(last_turn) or p2_boost_by_turn.get(max(p2_boost_by_turn.keys(), default=last_turn), {})
        p1_final_boost_sum = int(sum([int(v) for v in (p1_final_boosts.values() if isinstance(p1_final_boosts, dict) else [])]))
        p2_final_boost_sum = int(sum([int(v) for v in (p2_final_boosts.values() if isinstance(p2_final_boosts, dict) else [])]))
        features['p1_final_boost_sum'] = p1_final_boost_sum
        features['p2_final_boost_sum'] = p2_final_boost_sum
        features['final_boost_sum_diff'] = int(p1_final_boost_sum - p2_final_boost_sum)

        # --- Aggregated features over turns ---
        # Average HP already computed as p1_hp_avg/p2_hp_avg

        # Total damage dealt approximated: sum of positive drops in opponent hp_pct across consecutive turns
        def total_damage_to(opponent_hp_by_turn):
            turns = sorted(opponent_hp_by_turn.keys())
            if not turns:
                return 0.0
            dmg = 0.0
            prev = opponent_hp_by_turn[turns[0]]
            for tt in turns[1:]:
                cur = opponent_hp_by_turn.get(tt, prev)
                # positive drop in hp_pct (prev - cur)
                delta = float(prev - cur)
                if delta > 0:
                    dmg += delta
                prev = cur
            return float(dmg)

        features['p1_total_damage_dealt_est'] = total_damage_to(p2_hp_by_turn)
        features['p2_total_damage_dealt_est'] = total_damage_to(p1_hp_by_turn)

        # Number of switches: count changes in active pokemon name across turns
        def count_switches(name_by_turn):
            turns = sorted(name_by_turn.keys())
            if not turns:
                return 0
            switches = 0
            prev = name_by_turn.get(turns[0], '')
            for tt in turns[1:]:
                cur = name_by_turn.get(tt, prev)
                if cur != prev and cur != '' and prev != '':
                    switches += 1
                prev = cur
            return int(switches)

        features['p1_switches'] = count_switches(p1_name_by_turn)
        features['p2_switches'] = count_switches(p2_name_by_turn)

        # Move effectiveness totals (we have cumulative per-turn values; use final cum values)
        features['p1_moves_super_total'] = int(cum.get('p1_super', 0))
        features['p1_moves_normal_total'] = int(cum.get('p1_normal', 0))
        features['p1_moves_notvery_total'] = int(cum.get('p1_notvery', 0))
        features['p2_moves_super_total'] = int(cum.get('p2_super', 0))
        features['p2_moves_normal_total'] = int(cum.get('p2_normal', 0))
        features['p2_moves_notvery_total'] = int(cum.get('p2_notvery', 0))

        # Status infliction counts: count transitions where opponent status changes to a non-'nostatus' value
        def count_inflictions(status_by_turn):
            turns = sorted(status_by_turn.keys())
            if not turns:
                return 0
            inf = 0
            prev = status_by_turn.get(turns[0], 'nostatus')
            for tt in turns[1:]:
                cur = status_by_turn.get(tt, prev)
                if cur != prev and cur != 'nostatus':
                    inf += 1
                prev = cur
            return int(inf)

        # p1_inflicts = times p2 status changed (inflicted by p1)
        features['p1_status_inflictions'] = count_inflictions(p2_status_by_turn)
        features['p2_status_inflictions'] = count_inflictions(p1_status_by_turn)

        # --- Derived ratio features ---
        # Use a small epsilon to avoid division by zero
        eps = 1e-8
        p1_dmg = float(features.get('p1_total_damage_dealt_est', 0.0))
        p2_dmg = float(features.get('p2_total_damage_dealt_est', 0.0))
        features['damage_efficiency_ratio'] = p1_dmg / (p2_dmg + eps)

        p1_inf = float(features.get('p1_status_inflictions', 0.0))
        p2_inf = float(features.get('p2_status_inflictions', 0.0))
        features['status_control_ratio'] = p1_inf / (p2_inf + eps)

        p1_sw = float(features.get('p1_switches', 0.0))
        p2_sw = float(features.get('p2_switches', 0.0))
        features['switch_ratio'] = p1_sw / (p2_sw + eps)

        # --- HP momentum: change in HP advantage over the last 5 turns ---
        # default turn indices (max_turns defined earlier)
        t_end = max_turns
        t_start = max(1, max_turns - 5)
        hp_end = features.get(f'hp_adv_turn_{t_end}', 0.0)
        hp_start = features.get(f'hp_adv_turn_{t_start}', 0.0)
        features['hp_adv_momentum_last_5_turns'] = float(hp_end - hp_start)

        # --- Turn of first faint ---
        # Find earliest turn where a player's hp dropped from >0 to <=0
        def _first_faint_turn(hp_by_turn_dict):
            turns = sorted(hp_by_turn_dict.keys())
            prev = None
            for tt in turns:
                cur = float(hp_by_turn_dict.get(tt, 0.0))
                if prev is not None and prev > 0 and cur <= 0:
                    return int(tt)
                prev = cur
            return 0

        fb1 = _first_faint_turn(p1_hp_by_turn)
        fb2 = _first_faint_turn(p2_hp_by_turn)
        # overall first faint (0 if none)
        if fb1 == 0 and fb2 == 0:
            features['turn_of_first_faint'] = 0
        elif fb1 == 0:
            features['turn_of_first_faint'] = fb2
        elif fb2 == 0:
            features['turn_of_first_faint'] = fb1
        else:
            features['turn_of_first_faint'] = int(min(fb1, fb2))

        # --- Volatility (std) of HP loss per turn for each player ---
        def _hp_loss_std(hp_by_turn_dict):
            turns = sorted(hp_by_turn_dict.keys())
            if not turns:
                return 0.0
            losses = []
            prev = hp_by_turn_dict.get(turns[0], 0.0)
            for tt in turns[1:]:
                cur = hp_by_turn_dict.get(tt, prev)
                loss = float(max(0.0, prev - cur))
                losses.append(loss)
                prev = cur
            if len(losses) == 0:
                return 0.0
            return float(np.std(np.array(losses, dtype=float)))

        features['p1_hp_loss_volatility'] = _hp_loss_std(p1_hp_by_turn)
        features['p2_hp_loss_volatility'] = _hp_loss_std(p2_hp_by_turn)

        features['battle_id'] = battle.get('battle_id')
        if 'player_won' in battle:
            features['player_won'] = int(battle['player_won'])
            
        feature_list.append(features)
        
    return pd.DataFrame(feature_list).fillna(0)