import pandas as pd
from tqdm import tqdm
import numpy as np

# Simple type-effectiveness chart. Keys are attacker types; values map defender types to multipliers.
# This is a compact chart covering the standard Pokémon types. Missing entries default to 1.0.
TYPE_CHART = {
    # Smogon / Gen RBY type chart (classic Gen 1)
    # attacker_type: { defender_type: multiplier, ... }
    'normal': {'rock': 0.5, 'ghost': 0.0},
    'fire': {'fire': 0.5, 'water': 0.5, 'grass': 2.0, 'ice': 2.0, 'bug': 2.0, 'rock': 0.5, 'dragon': 0.5},
    'water': {'fire': 2.0, 'water': 0.5, 'grass': 0.5, 'ground': 2.0, 'rock': 2.0, 'dragon': 0.5},
    'electric': {'water': 2.0, 'electric': 0.5, 'grass': 0.5, 'ground': 0.0, 'flying': 2.0, 'dragon': 0.5},
    'grass': {'fire': 0.5, 'water': 2.0, 'grass': 0.5, 'ground': 2.0, 'rock': 2.0, 'flying': 0.5, 'bug': 0.5, 'poison': 0.5, 'dragon': 0.5},
    'ice': {'fire': 0.5, 'water': 0.5, 'grass': 2.0, 'ground': 2.0, 'flying': 2.0, 'dragon': 2.0},
    'fighting': {'normal': 2.0, 'ice': 2.0, 'rock': 2.0, 'bug': 0.5, 'poison': 0.5, 'flying': 0.5, 'psychic': 0.5, 'ghost': 0.0},
    'poison': {'grass': 2.0, 'poison': 0.5, 'ground': 0.5, 'rock': 0.5, 'ghost': 0.5},
    'ground': {'fire': 2.0, 'electric': 2.0, 'grass': 0.5, 'poison': 2.0, 'flying': 0.0, 'bug': 0.5, 'rock': 2.0},
    'flying': {'electric': 0.5, 'grass': 2.0, 'fighting': 2.0, 'bug': 2.0, 'rock': 0.5},
    'psychic': {'fighting': 2.0, 'poison': 2.0, 'psychic': 0.5, 'ghost': 0.0},
    'bug': {'fire': 0.5, 'grass': 2.0, 'fighting': 0.5, 'poison': 0.5, 'flying': 0.5, 'psychic': 2.0, 'ghost': 0.5},
    'rock': {'fire': 2.0, 'ice': 2.0, 'fighting': 0.5, 'ground': 0.5, 'flying': 2.0, 'bug': 2.0},
    'ghost': {'normal': 0.0, 'psychic': 2.0, 'ghost': 2.0},
    'dragon': {'dragon': 2.0}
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

        # === NEW: Team Role Identification ===
        # Classify Pokemon based on stat distribution: Sweeper (high atk/spa and spe), Wall (high def/spd), Pivot (balanced)
        def classify_pokemon_role(pokemon):
            """Classify a pokemon as sweeper, wall, or pivot based on base stats"""
            atk = pokemon.get('base_atk', 0)
            spa = pokemon.get('base_spa', 0)
            defense = pokemon.get('base_def', 0)
            spd = pokemon.get('base_spd', 0)
            spe = pokemon.get('base_spe', 0)
            
            # Offensive stat (max of atk or spa)
            offensive = max(atk, spa)
            # Defensive stat (average of def and spd)
            defensive = (defense + spd) / 2.0
            
            # Sweeper: high offense (>100) and high speed (>90), low defense (<80)
            if offensive > 100 and spe > 90 and defensive < 80:
                return 'sweeper'
            # Wall: high defense (>90), low speed (<70)
            elif defensive > 90 and spe < 70:
                return 'wall'
            # Pivot: balanced stats or decent bulk with moderate speed
            elif defensive > 70 and 50 < spe < 90:
                return 'pivot'
            else:
                return 'other'
        
        p1_sweeper_count = 0
        p1_wall_count = 0
        p1_pivot_count = 0
        
        if p1_team:
            for pokemon in p1_team:
                role = classify_pokemon_role(pokemon)
                if role == 'sweeper':
                    p1_sweeper_count += 1
                elif role == 'wall':
                    p1_wall_count += 1
                elif role == 'pivot':
                    p1_pivot_count += 1
        
        features['p1_sweeper_count'] = int(p1_sweeper_count)
        features['p1_wall_count'] = int(p1_wall_count)
        features['p1_pivot_count'] = int(p1_pivot_count)
        
        # === NEW: Team Defensive Synergy ===
        # Measure how well team members cover each other's weaknesses
        def calculate_defensive_synergy(team):
            """Calculate how well team members cover each other's weaknesses"""
            if not team or len(team) < 2:
                return 0.0
            
            synergy_scores = []
            for i, pokemon in enumerate(team):
                # Get this pokemon's types
                poke_types = [t.lower() for t in pokemon.get('types', []) if isinstance(t, str)]
                if not poke_types:
                    continue
                
                # Find weaknesses (types that are super-effective against this pokemon)
                weaknesses = []
                for attack_type in TYPE_CHART.keys():
                    multiplier = average_type_multiplier([attack_type], poke_types)
                    if multiplier > 1.0:
                        weaknesses.append(attack_type)
                
                if not weaknesses:
                    synergy_scores.append(1.0)
                    continue
                
                # Count how many teammates resist these weaknesses
                coverage_count = 0
                for j, teammate in enumerate(team):
                    if i == j:  # Skip self
                        continue
                    teammate_types = [t.lower() for t in teammate.get('types', []) if isinstance(t, str)]
                    if not teammate_types:
                        continue
                    
                    # Check if teammate resists any of this pokemon's weaknesses
                    for weakness_type in weaknesses:
                        resistance = average_type_multiplier([weakness_type], teammate_types)
                        if resistance < 1.0:  # Teammate resists this weakness
                            coverage_count += 1
                            break  # Count each teammate only once
                
                # Synergy score = coverage_count / (team_size - 1)
                synergy_scores.append(float(coverage_count) / float(len(team) - 1))
            
            return float(np.mean(synergy_scores)) if synergy_scores else 0.0
        
        p1_team_defensive_synergy = calculate_defensive_synergy(p1_team)
        features['p1_team_defensive_synergy_score'] = p1_team_defensive_synergy

        # === NEW: Specific P1 Team Composition Features ===
        # Create boolean features for specific team compositions (order-insensitive)
        # Teams provided by user (normalized to lowercase)
        specific_teams = [
            ['alakazam', 'chansey', 'exeggutor', 'rhydon', 'snorlax', 'starmie'],
            ['alakazam', 'exeggutor', 'gengar', 'jolteon', 'rhydon', 'tauros'],
            ['alakazam', 'articuno', 'cloyster', 'exeggutor', 'golem', 'tauros'],
            ['chansey', 'cloyster', 'exeggutor', 'jynx', 'snorlax', 'tauros'],
            ['chansey', 'gengar', 'snorlax', 'starmie', 'tauros', 'zapdos'],
            ['chansey', 'exeggutor', 'golem', 'jynx', 'snorlax', 'tauros'],
            ['alakazam', 'chansey', 'exeggutor', 'golem', 'snorlax', 'tauros'],
            ['alakazam', 'chansey', 'gengar', 'snorlax', 'starmie', 'tauros'],
            # Additional low-performing teams to include
            ['alakazam', 'chansey', 'rhydon', 'snorlax', 'starmie', 'tauros'],
            ['chansey', 'jolteon', 'jynx', 'snorlax', 'starmie', 'tauros'],
            ['chansey', 'exeggutor', 'golem', 'lapras', 'starmie', 'tauros'],
            ['chansey', 'exeggutor', 'golem', 'snorlax', 'starmie', 'tauros'],
            ['chansey', 'exeggutor', 'jynx', 'slowbro', 'snorlax', 'tauros'],
            ['alakazam', 'chansey', 'exeggutor', 'slowbro', 'snorlax', 'tauros']
        ]

        # Build a normalized set of P1 team member names (lowercase, ignore empty names)
        p1_names_set = set()
        if p1_team:
            for p in p1_team:
                name = p.get('name') if isinstance(p, dict) else p
                if name:
                    p1_names_set.add(str(name).lower())

        # Attach boolean features for each specified team (1 if exact set match, else 0)
        for team in specific_teams:
            # create a stable feature name (join sorted names)
            slug = "_".join(sorted(team))
            feat_name = f"p1_team_is_{slug}"
            # Compare as sets to ignore order
            try:
                match = int(set(team) == p1_names_set)
            except Exception:
                match = 0
            features[feat_name] = match
        
        # === NEW: Core Speed Tiers ===
        # Calculate speed advantages for P1's team
        if p1_team:
            team_speeds = [p.get('base_spe', 0) for p in p1_team]
            p1_avg_team_speed = float(np.mean(team_speeds)) if team_speeds else 0.0
            p1_max_team_speed = float(np.max(team_speeds)) if team_speeds else 0.0
            p1_min_team_speed = float(np.min(team_speeds)) if team_speeds else 0.0
        else:
            p1_avg_team_speed = 0.0
            p1_max_team_speed = 0.0
            p1_min_team_speed = 0.0
        
        p2_lead_speed = float(p2_lead.get('base_spe', 0)) if p2_lead else 0.0
        
        features['p1_avg_team_speed'] = p1_avg_team_speed
        features['p1_max_team_speed'] = p1_max_team_speed
        features['p1_min_team_speed'] = p1_min_team_speed
        
        # Speed advantages relative to P2's lead
        features['team_speed_advantage'] = float(p1_avg_team_speed - p2_lead_speed)
        features['max_speed_advantage'] = float(p1_max_team_speed - p2_lead_speed)
        features['min_speed_advantage'] = float(p1_min_team_speed - p2_lead_speed)
        
        # Speed tier diversity (std dev of team speeds)
        if p1_team and len(p1_team) > 1:
            features['p1_speed_diversity'] = float(np.std([p.get('base_spe', 0) for p in p1_team]))
        else:
            features['p1_speed_diversity'] = 0.0

        # === NEW: Primary Threat Identification ===
        # Identify the Pokemon with highest offensive potential (win condition/sweeper)
        # Offensive potential = (base_atk + base_spa) * base_spe
        def identify_primary_threat(team):
            """Identify the primary offensive threat (highest offensive potential)"""
            if not team:
                return None, 0.0
            
            max_threat_score = 0.0
            primary_threat = None
            
            for pokemon in team:
                atk = pokemon.get('base_atk', 0)
                spa = pokemon.get('base_spa', 0)
                spe = pokemon.get('base_spe', 0)
                
                # Offensive potential formula
                threat_score = (atk + spa) * spe
                
                if threat_score > max_threat_score:
                    max_threat_score = threat_score
                    primary_threat = pokemon
            
            return primary_threat, max_threat_score
        
        timeline = battle.get('battle_timeline', []) or []

        # Ensure we have P2 full team if present
        p2_team = battle.get('p2_team_details', [])
        
        # Identify primary threats for both teams (after p2_team is defined)
        p1_primary_threat, p1_threat_score = identify_primary_threat(p1_team)
        p2_primary_threat, p2_threat_score = identify_primary_threat(p2_team)
        
        # Store primary threat name for tracking during battle
        p1_primary_threat_name = p1_primary_threat.get('name', '').lower() if p1_primary_threat else ''
        p2_primary_threat_name = p2_primary_threat.get('name', '').lower() if p2_primary_threat else ''
        
        features['p1_primary_threat_score'] = float(p1_threat_score)
        # features['p2_primary_threat_score'] = float(p2_threat_score)
        features['primary_threat_score_diff'] = float(p1_threat_score - p2_threat_score)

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

        # Record field effects per turn (e.g., reflect, light_screen, safeguard, mist)
        p1_effects_by_turn = {}
        p2_effects_by_turn = {}
        # Totals / counts and seen-effect sets
        p1_effects_total_count = {}
        p2_effects_total_count = {}
        p1_effects_seen = set()
        p2_effects_seen = set()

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

        # === NEW: Entry Hazard Tracking ===
        # Track which entry hazards are active on each side and for how many turns
        # Hazard moves: Stealth Rock, Spikes, Toxic Spikes, Sticky Web
        hazard_moves = {
            'stealth rock': 'stealthrock',
            'spikes': 'spikes',
            'toxic spikes': 'toxicspikes',
            'sticky web': 'stickyweb',
            'stealthrock': 'stealthrock',
            'toxicspikes': 'toxicspikes',
            'stickyweb': 'stickyweb'
        }
        
        # Hazard removal moves: Rapid Spin, Defog
        hazard_removal_moves = {
            'rapid spin': True,
            'defog': True,
            'rapidspin': True
        }
        
        # Track hazards on each side: {hazard_name: turn_activated}
        p1_hazards_active = {}  # Hazards P1 set on P2's side
        p2_hazards_active = {}  # Hazards P2 set on P1's side
        
        # Track hazard control metrics
        p1_hazards_set = 0
        p2_hazards_set = 0
        p1_hazards_removed = 0  # Hazards P1 removed from their own side
        p2_hazards_removed = 0  # Hazards P2 removed from their own side
        
        # === NEW: PP Tracking (Move Attrition) ===
        # Dictionary of common moves and their base PP
        # Lower PP moves indicate higher risk of running out in long battles
        move_pp_database = {
            'hydro pump': 5, 'fire blast': 5, 'blizzard': 5, 'thunder': 10,
            'focus blast': 5, 'stone edge': 5, 'draco meteor': 5, 'overheat': 5,
            'leaf storm': 5, 'close combat': 5, 'outrage': 10, 'gunk shot': 5,
            'meteor mash': 10, 'wood hammer': 15, 'iron head': 15, 'earthquake': 10,
            'surf': 15, 'ice beam': 10, 'thunderbolt': 15, 'flamethrower': 15,
            'psychic': 10, 'shadow ball': 15, 'energy ball': 10, 'flash cannon': 10,
            'hyper beam': 5, 'giga impact': 5, 'explosion': 5, 'self-destruct': 5,
            'recover': 10, 'roost': 10, 'synthesis': 5, 'moonlight': 5,
            'stealth rock': 20, 'spikes': 20, 'toxic': 10, 'will-o-wisp': 15,
            'rapid spin': 40, 'defog': 15, 'u-turn': 20, 'volt switch': 20,
            'protect': 10, 'substitute': 10, 'calm mind': 20, 'swords dance': 20,
        }
        
        # Track low-PP move usage
        p1_low_pp_move_usage = 0  # Count of moves with PP <= 8
        p2_low_pp_move_usage = 0
        p1_total_move_count = 0
        p2_total_move_count = 0
        
        # === NEW: Weather/Terrain Tracking ===
        # Track active weather and terrain conditions
        weather_conditions = {
            'sun': 'sun', 'rain': 'rain', 'sandstorm': 'sandstorm', 
            'hail': 'hail', 'harsh sunshine': 'sun', 'heavy rain': 'rain',
            'sunlight': 'sun', 'raindance': 'rain'
        }
        terrain_conditions = {
            'electric terrain': 'electric', 'grassy terrain': 'grassy',
            'misty terrain': 'misty', 'psychic terrain': 'psychic',
            'electricterrain': 'electric', 'grassyterrain': 'grassy',
            'mistyterrain': 'misty', 'psychicterrain': 'psychic'
        }
        
        # Track weather/terrain by turn: {turn: condition_type}
        weather_by_turn = {}
        terrain_by_turn = {}
        
        # Track who set the weather/terrain (for control features)
        weather_setter_by_turn = {}  # {turn: 'p1' or 'p2'}
        terrain_setter_by_turn = {}  # {turn: 'p1' or 'p2'}
      

        # === NEW: Primary Threat Tracking ===
        # Track HP and faint status of each player's primary offensive threat
        p1_primary_threat_hp_by_turn = {}  # Track HP of primary threat each turn
        p2_primary_threat_hp_by_turn = {}
        p1_primary_threat_has_fainted = False
        p2_primary_threat_has_fainted = False
        p1_primary_threat_faint_turn = 31  # Default to 31 if survived
        p2_primary_threat_faint_turn = 31

        
        # === NEW: Hail Mary Play Tracking ===
        # Track high-risk, high-reward moves used when at low HP (< 25%)
        # These are desperate plays showing a losing position
        p1_hail_mary_attempts = 0
        p2_hail_mary_attempts = 0
        
        # === NEW: Sacrificial Play Tracking ===
        # Track when a pokemon faints without using a move on its final turn
        # This indicates intentional sacrifice to get a free switch
        p1_sacrificial_ko_count = 0
        p2_sacrificial_ko_count = 0
        p1_last_move_by_pokemon = {}  # {pokemon_name: last_turn_they_moved}
        p2_last_move_by_pokemon = {}  # {pokemon_name: last_turn_they_moved}
        
        # === NEW: Move Accuracy Tracking ===
        # Track move accuracy to measure risk tolerance
        p1_move_accuracies = []  # List of accuracy values for all P1 moves
        p2_move_accuracies = []  # List of accuracy values for all P2 moves
        
        # === NEW: Predictive Switch Tracking ===
        # Track switches where player anticipated opponent's move and switched to a resistant pokemon
        p1_predictive_switches = 0
        p2_predictive_switches = 0
        p1_total_switches_analyzed = 0
        p2_total_switches_analyzed = 0
        
        # === NEW: Forced Error Tracking ===
        # Track when a player's move forces opponent to switch (applying pressure)
        p1_forced_errors = 0
        p2_forced_errors = 0
        
        # === NEW: Missed KO Opportunities Tracking ===
        # Track when player fails to KO a low-HP opponent when they could have
        p1_missed_ko_opportunities = 0
        p2_missed_ko_opportunities = 0
        p1_ko_opportunities = 0
        p2_ko_opportunities = 0
        p1_low_accuracy_moves = 0  # Count of moves with <90% accuracy
        p2_low_accuracy_moves = 0
        p1_total_moves = 0
        p2_total_moves = 0
        
        # === NEW: Specific Move Usage Tracking ===
        # Track usage of specific important moves
        p1_hyperbeam_usage = 0   # High power but requires recharge
        p2_hyperbeam_usage = 0
        p1_lovelykiss_usage = 0  # Sleep-inducing move
        p2_lovelykiss_usage = 0
        p1_wrap_usage = 0        # Trapping/binding move
        p2_wrap_usage = 0
        p1_softboiled_usage = 0  # Healing move (defensive strategy)
        p2_softboiled_usage = 0
        p1_thunderwave_usage = 0 # Paralysis-inducing move
        p2_thunderwave_usage = 0
        p1_psychic_usage = 0     # Powerful psychic-type move
        p2_psychic_usage = 0
        p1_icebeam_usage = 0     # Ice-type move with freeze chance
        p2_icebeam_usage = 0
        p1_drillpeck_usage = 0   # Flying-type physical move
        p2_drillpeck_usage = 0
        p1_counter_usage = 0     # Fighting-type counter move
        p2_counter_usage = 0
        p1_clamp_usage = 0       # Water-type trapping move
        p2_clamp_usage = 0
        p1_earthquake_usage = 0  # Ground-type high power move
        p2_earthquake_usage = 0
        p1_slash_usage = 0       # Normal-type high crit move
        p2_slash_usage = 0
        p1_stunspore_usage = 0   # Grass-type paralysis move
        p2_stunspore_usage = 0
        p1_seismictoss_usage = 0 # Fighting-type fixed damage move
        p2_seismictoss_usage = 0
        p1_surf_usage = 0        # Water-type high power move
        p2_surf_usage = 0
        p1_nightshade_usage = 0  # Ghost-type fixed damage move
        p2_nightshade_usage = 0
        p1_razorleaf_usage = 0   # Grass-type high crit move
        p2_razorleaf_usage = 0
        p1_doublekick_usage = 0  # Fighting-type multi-hit move
        p2_doublekick_usage = 0
        p1_toxic_usage = 0       # Poison-type badly poison move
        p2_toxic_usage = 0
        p1_confuseray_usage = 0  # Ghost-type confusion move
        p2_confuseray_usage = 0
        p1_amnesia_usage = 0     # Psychic-type special defense boost
        p2_amnesia_usage = 0
        p1_doubleedge_usage = 0  # Normal-type high power recoil move
        p2_doubleedge_usage = 0
        p1_rockslide_usage = 0   # Rock-type flinch move
        p2_rockslide_usage = 0
        p1_supersonic_usage = 0  # Normal-type confusion move
        p2_supersonic_usage = 0
        p1_sweetkiss_usage = 0   # Fairy-type confusion move
        p2_sweetkiss_usage = 0
        p1_dizzypunch_usage = 0  # Normal-type confusion move
        p2_dizzypunch_usage = 0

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
                if p2_status in known_statuses:
                    features[f'p2_status_{p2_status}'] = 1
                    features[f'p2_status_turns_{p2_status}'] += 1

                # update fainted sets by name if hp_pct <= 0
                p1_name = (p1_state.get('name') or '').lower()
                p2_name = (p2_state.get('name') or '').lower()
                if p1_hp <= 0 and p1_name:
                    p1_fainted.add(p1_name)
                    # === NEW: Detect Sacrificial Play ===
                    # If pokemon fainted without using a move on its final turn, it's likely sacrificial
                    # Check if last move by this pokemon was before current turn
                    last_move_turn = p1_last_move_by_pokemon.get(p1_name, 0)
                    if last_move_turn < t:
                        # Pokemon didn't move this turn but fainted - likely sacrificial
                        p1_sacrificial_ko_count += 1
                
                if p2_hp <= 0 and p2_name:
                    p2_fainted.add(p2_name)
                    # === NEW: Detect Sacrificial Play ===
                    last_move_turn = p2_last_move_by_pokemon.get(p2_name, 0)
                    if last_move_turn < t:
                        # Pokemon didn't move this turn but fainted - likely sacrificial
                        p2_sacrificial_ko_count += 1
                
                # === NEW: Track Primary Threat HP and Faint Status ===
                # Track if the active pokemon is the primary threat and record its HP
                if p1_name == p1_primary_threat_name and p1_primary_threat_name:
                    p1_primary_threat_hp_by_turn[t] = p1_hp
                    # Check if primary threat fainted this turn
                    if p1_hp <= 0 and not p1_primary_threat_has_fainted:
                        p1_primary_threat_has_fainted = True
                        p1_primary_threat_faint_turn = t
                
                if p2_name == p2_primary_threat_name and p2_primary_threat_name:
                    p2_primary_threat_hp_by_turn[t] = p2_hp
                    if p2_hp <= 0 and not p2_primary_threat_has_fainted:
                        p2_primary_threat_has_fainted = True
                        p2_primary_threat_faint_turn = t
                
                # record active names and statuses for this turn
                p1_name_by_turn[t] = p1_name
                p2_name_by_turn[t] = p2_name
                p1_status_by_turn[t] = p1_status
                p2_status_by_turn[t] = p2_status

                # --- Field effects handling (per-turn) ---
                # Effects is typically a list like ['reflect'] or ['noeffect']
                p1_effects = entry.get('p1_pokemon_state', {}).get('effects', []) or []
                p2_effects = entry.get('p2_pokemon_state', {}).get('effects', []) or []

                # Normalize and record P1 effects for this turn
                if isinstance(p1_effects, (list, tuple)):
                    for eff in p1_effects:
                        if not eff:
                            continue
                        try:
                            eff_l = str(eff).lower()
                        except Exception:
                            continue
                        # ignore explicit noeffect markers
                        if eff_l in ('noeffect', 'none', ''):
                            continue
                        p1_effects_by_turn[t] = p1_effects_by_turn.get(t, set())
                        p1_effects_by_turn[t].add(eff_l)
                        p1_effects_seen.add(eff_l)
                        p1_effects_total_count[eff_l] = p1_effects_total_count.get(eff_l, 0) + 1

                # Normalize and record P2 effects for this turn
                if isinstance(p2_effects, (list, tuple)):
                    for eff in p2_effects:
                        if not eff:
                            continue
                        try:
                            eff_l = str(eff).lower()
                        except Exception:
                            continue
                        if eff_l in ('noeffect', 'none', ''):
                            continue
                        p2_effects_by_turn[t] = p2_effects_by_turn.get(t, set())
                        p2_effects_by_turn[t].add(eff_l)
                        p2_effects_seen.add(eff_l)
                        p2_effects_total_count[eff_l] = p2_effects_total_count.get(eff_l, 0) + 1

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

                # === NEW: Track Entry Hazards ===
                # Check if moves set hazards
                if p1_move and isinstance(p1_move, dict):
                    move_name = str(p1_move.get('name', '')).lower()
                    if move_name in hazard_moves:
                        hazard_type = hazard_moves[move_name]
                        p1_hazards_active[hazard_type] = t  # P1 sets hazard on P2's side
                        p1_hazards_set += 1
                    # Check if P1 removes hazards from their own side
                    elif move_name in hazard_removal_moves:
                        p1_hazards_removed += 1
                        # Remove hazards from P1's side (set by P2)
                        p2_hazards_active.clear()
                
                if p2_move and isinstance(p2_move, dict):
                    move_name = str(p2_move.get('name', '')).lower()
                    if move_name in hazard_moves:
                        hazard_type = hazard_moves[move_name]
                        p2_hazards_active[hazard_type] = t  # P2 sets hazard on P1's side
                        p2_hazards_set += 1
                    # Check if P2 removes hazards from their own side
                    elif move_name in hazard_removal_moves:
                        p2_hazards_removed += 1
                        # Remove hazards from P2's side (set by P1)
                        p1_hazards_active.clear()
                
                # === NEW: Track PP Usage (Move Attrition) ===
                # Track usage of low-PP moves as proxy for attrition risk
                if p1_move and isinstance(p1_move, dict):
                    move_name = str(p1_move.get('name', '')).lower()
                    p1_total_move_count += 1
                    # Check if it's a low-PP move (PP <= 8)
                    base_pp = move_pp_database.get(move_name, 20)  # Default to 20 if unknown
                    if base_pp <= 8:
                        p1_low_pp_move_usage += 1
                
                if p2_move and isinstance(p2_move, dict):
                    move_name = str(p2_move.get('name', '')).lower()
                    p2_total_move_count += 1
                    base_pp = move_pp_database.get(move_name, 20)
                    if base_pp <= 8:
                        p2_low_pp_move_usage += 1
                
                # === NEW: Track Weather and Terrain ===
                # Check for weather-setting moves or abilities
                if p1_move and isinstance(p1_move, dict):
                    move_name = str(p1_move.get('name', '')).lower()
                    # Check for weather moves
                    if 'sunny day' in move_name or 'sun' in move_name:
                        weather_by_turn[t] = 'sun'
                        weather_setter_by_turn[t] = 'p1'
                    elif 'rain dance' in move_name or 'rain' in move_name:
                        weather_by_turn[t] = 'rain'
                        weather_setter_by_turn[t] = 'p1'
                    elif 'sandstorm' in move_name:
                        weather_by_turn[t] = 'sandstorm'
                        weather_setter_by_turn[t] = 'p1'
                    elif 'hail' in move_name:
                        weather_by_turn[t] = 'hail'
                        weather_setter_by_turn[t] = 'p1'
                    # Check for terrain moves
                    elif 'electric terrain' in move_name:
                        terrain_by_turn[t] = 'electric'
                        terrain_setter_by_turn[t] = 'p1'
                    elif 'grassy terrain' in move_name:
                        terrain_by_turn[t] = 'grassy'
                        terrain_setter_by_turn[t] = 'p1'
                    elif 'misty terrain' in move_name:
                        terrain_by_turn[t] = 'misty'
                        terrain_setter_by_turn[t] = 'p1'
                    elif 'psychic terrain' in move_name:
                        terrain_by_turn[t] = 'psychic'
                        terrain_setter_by_turn[t] = 'p1'
                
                if p2_move and isinstance(p2_move, dict):
                    move_name = str(p2_move.get('name', '')).lower()
                    # Check for weather moves
                    if 'sunny day' in move_name or 'sun' in move_name:
                        weather_by_turn[t] = 'sun'
                        weather_setter_by_turn[t] = 'p2'
                    elif 'rain dance' in move_name or 'rain' in move_name:
                        weather_by_turn[t] = 'rain'
                        weather_setter_by_turn[t] = 'p2'
                    elif 'sandstorm' in move_name:
                        weather_by_turn[t] = 'sandstorm'
                        weather_setter_by_turn[t] = 'p2'
                    elif 'hail' in move_name:
                        weather_by_turn[t] = 'hail'
                        weather_setter_by_turn[t] = 'p2'
                    # Check for terrain moves
                    elif 'electric terrain' in move_name:
                        terrain_by_turn[t] = 'electric'
                        terrain_setter_by_turn[t] = 'p2'
                    elif 'grassy terrain' in move_name:
                        terrain_by_turn[t] = 'grassy'
                        terrain_setter_by_turn[t] = 'p2'
                    elif 'misty terrain' in move_name:
                        terrain_by_turn[t] = 'misty'
                        terrain_setter_by_turn[t] = 'p2'
                    elif 'psychic terrain' in move_name:
                        terrain_by_turn[t] = 'psychic'
                        terrain_setter_by_turn[t] = 'p2'
                
                    

                
                # === NEW: Track Move Accuracy ===
                # Record accuracy of moves used to measure risk tolerance
                if p1_move and isinstance(p1_move, dict) and p1_move.get('name'):
                    p1_total_moves += 1
                    # Get accuracy (default to 100 if not specified, as many moves have perfect accuracy)
                    accuracy = p1_move.get('accuracy', 100)
                    if accuracy and accuracy != 'true':  # Some moves have accuracy: true (always hits)
                        try:
                            acc_val = float(accuracy)
                            p1_move_accuracies.append(acc_val)
                            if acc_val < 90.0:
                                p1_low_accuracy_moves += 1
                        except (ValueError, TypeError):
                            # If accuracy is 'true' or invalid, assume 100%
                            p1_move_accuracies.append(100.0)
                    else:
                        p1_move_accuracies.append(100.0)
                
                if p2_move and isinstance(p2_move, dict) and p2_move.get('name'):
                    p2_total_moves += 1
                    accuracy = p2_move.get('accuracy', 100)
                    if accuracy and accuracy != 'true':
                        try:
                            acc_val = float(accuracy)
                            p2_move_accuracies.append(acc_val)
                            if acc_val < 90.0:
                                p2_low_accuracy_moves += 1
                        except (ValueError, TypeError):
                            p2_move_accuracies.append(100.0)
                    else:
                        p2_move_accuracies.append(100.0)
                
                # === NEW: Track Specific Move Usage ===
                # Track usage of hyperbeam, lovelykiss, wrap, softboiled, thunderwave, psychic, icebeam
                if p1_move and isinstance(p1_move, dict) and p1_move.get('name'):
                    move_name = str(p1_move.get('name', '')).lower().replace(' ', '').replace('-', '')
                    
                    # Track Hyper Beam usage (high power, requires recharge)
                    if 'hyperbeam' in move_name or 'hyper beam' in str(p1_move.get('name', '')).lower():
                        p1_hyperbeam_usage += 1
                    
                    # Track Lovely Kiss usage (sleep-inducing move)
                    elif 'lovelykiss' in move_name or 'lovely kiss' in str(p1_move.get('name', '')).lower():
                        p1_lovelykiss_usage += 1
                    
                    # Track Wrap usage (trapping/binding move)
                    elif 'wrap' == move_name or str(p1_move.get('name', '')).lower().strip() == 'wrap':
                        p1_wrap_usage += 1
                    
                    # Track Softboiled usage (healing move, defensive strategy)
                    elif 'softboiled' in move_name or 'soft boiled' in str(p1_move.get('name', '')).lower():
                        p1_softboiled_usage += 1
                    
                    # Track Thunder Wave usage (paralysis-inducing move)
                    elif 'thunderwave' in move_name or 'thunder wave' in str(p1_move.get('name', '')).lower():
                        p1_thunderwave_usage += 1
                    
                    # Track Psychic usage (powerful psychic-type move)
                    elif 'psychic' in move_name or str(p1_move.get('name', '')).lower().strip() == 'psychic':
                        p1_psychic_usage += 1
                    
                    # Track Ice Beam usage (ice-type move with freeze chance)
                    elif 'icebeam' in move_name or 'ice beam' in str(p1_move.get('name', '')).lower():
                        p1_icebeam_usage += 1
                    
                    # Track Drill Peck usage (flying-type physical move)
                    elif 'drillpeck' in move_name or 'drill peck' in str(p1_move.get('name', '')).lower():
                        p1_drillpeck_usage += 1
                    
                    # Track Counter usage (fighting-type counter move)
                    elif 'counter' == move_name or str(p1_move.get('name', '')).lower().strip() == 'counter':
                        p1_counter_usage += 1
                    
                    # Track Clamp usage (water-type trapping move)
                    elif 'clamp' == move_name or str(p1_move.get('name', '')).lower().strip() == 'clamp':
                        p1_clamp_usage += 1
                    
                    # Track Earthquake usage (ground-type high power move)
                    elif 'earthquake' in move_name or str(p1_move.get('name', '')).lower().strip() == 'earthquake':
                        p1_earthquake_usage += 1
                    
                    # Track Slash usage (normal-type high crit move)
                    elif 'slash' == move_name or str(p1_move.get('name', '')).lower().strip() == 'slash':
                        p1_slash_usage += 1
                    
                    # Track Stun Spore usage (grass-type paralysis move)
                    elif 'stunspore' in move_name or 'stun spore' in str(p1_move.get('name', '')).lower():
                        p1_stunspore_usage += 1
                    
                    # Track Seismic Toss usage (fighting-type fixed damage move)
                    elif 'seismictoss' in move_name or 'seismic toss' in str(p1_move.get('name', '')).lower():
                        p1_seismictoss_usage += 1
                    
                    # Track Surf usage (water-type high power move)
                    elif 'surf' == move_name or str(p1_move.get('name', '')).lower().strip() == 'surf':
                        p1_surf_usage += 1
                    
                    # Track Night Shade usage (ghost-type fixed damage move)
                    elif 'nightshade' in move_name or 'night shade' in str(p1_move.get('name', '')).lower():
                        p1_nightshade_usage += 1
                    
                    # Track Razor Leaf usage (grass-type high crit move)
                    elif 'razorleaf' in move_name or 'razor leaf' in str(p1_move.get('name', '')).lower():
                        p1_razorleaf_usage += 1
                    
                    # Track Double Kick usage (fighting-type multi-hit move)
                    elif 'doublekick' in move_name or 'double kick' in str(p1_move.get('name', '')).lower():
                        p1_doublekick_usage += 1
                    
                    # Track Toxic usage (poison-type badly poison move)
                    elif 'toxic' == move_name or str(p1_move.get('name', '')).lower().strip() == 'toxic':
                        p1_toxic_usage += 1
                    
                    # Track Confuse Ray usage (ghost-type confusion move)
                    elif 'confuseray' in move_name or 'confuse ray' in str(p1_move.get('name', '')).lower():
                        p1_confuseray_usage += 1
                    
                    # Track Amnesia usage (psychic-type special defense boost)
                    elif 'amnesia' == move_name or str(p1_move.get('name', '')).lower().strip() == 'amnesia':
                        p1_amnesia_usage += 1
                    
                    # Track Double-Edge usage (normal-type high power recoil move)
                    elif 'doubleedge' in move_name or 'double edge' in str(p1_move.get('name', '')).lower() or 'double-edge' in str(p1_move.get('name', '')).lower():
                        p1_doubleedge_usage += 1
                    
                    # Track Rock Slide usage (rock-type flinch move)
                    elif 'rockslide' in move_name or 'rock slide' in str(p1_move.get('name', '')).lower():
                        p1_rockslide_usage += 1
                    
                    # Track Supersonic usage (normal-type confusion move)
                    elif 'supersonic' in move_name or str(p1_move.get('name', '')).lower().strip() == 'supersonic':
                        p1_supersonic_usage += 1
                    
                    # Track Sweet Kiss usage (fairy-type confusion move)
                    elif 'sweetkiss' in move_name or 'sweet kiss' in str(p1_move.get('name', '')).lower():
                        p1_sweetkiss_usage += 1
                    
                    # Track Dizzy Punch usage (normal-type confusion move)
                    elif 'dizzypunch' in move_name or 'dizzy punch' in str(p1_move.get('name', '')).lower():
                        p1_dizzypunch_usage += 1
                
                if p2_move and isinstance(p2_move, dict) and p2_move.get('name'):
                    move_name = str(p2_move.get('name', '')).lower().replace(' ', '').replace('-', '')
                    
                    # Track Hyper Beam usage (high power, requires recharge)
                    if 'hyperbeam' in move_name or 'hyper beam' in str(p2_move.get('name', '')).lower():
                        p2_hyperbeam_usage += 1
                    
                    # Track Lovely Kiss usage (sleep-inducing move)
                    elif 'lovelykiss' in move_name or 'lovely kiss' in str(p2_move.get('name', '')).lower():
                        p2_lovelykiss_usage += 1
                    
                    # Track Wrap usage (trapping/binding move)
                    elif 'wrap' == move_name or str(p2_move.get('name', '')).lower().strip() == 'wrap':
                        p2_wrap_usage += 1
                    
                    # Track Softboiled usage (healing move, defensive strategy)
                    elif 'softboiled' in move_name or 'soft boiled' in str(p2_move.get('name', '')).lower():
                        p2_softboiled_usage += 1
                    
                    # Track Thunder Wave usage (paralysis-inducing move)
                    elif 'thunderwave' in move_name or 'thunder wave' in str(p2_move.get('name', '')).lower():
                        p2_thunderwave_usage += 1
                    
                    # Track Psychic usage (powerful psychic-type move)
                    elif 'psychic' in move_name or str(p2_move.get('name', '')).lower().strip() == 'psychic':
                        p2_psychic_usage += 1
                    
                    # Track Ice Beam usage (ice-type move with freeze chance)
                    elif 'icebeam' in move_name or 'ice beam' in str(p2_move.get('name', '')).lower():
                        p2_icebeam_usage += 1
                    
                    # Track Drill Peck usage (flying-type physical move)
                    elif 'drillpeck' in move_name or 'drill peck' in str(p2_move.get('name', '')).lower():
                        p2_drillpeck_usage += 1
                    
                    # Track Counter usage (fighting-type counter move)
                    elif 'counter' == move_name or str(p2_move.get('name', '')).lower().strip() == 'counter':
                        p2_counter_usage += 1
                    
                    # Track Clamp usage (water-type trapping move)
                    elif 'clamp' == move_name or str(p2_move.get('name', '')).lower().strip() == 'clamp':
                        p2_clamp_usage += 1
                    
                    # Track Earthquake usage (ground-type high power move)
                    elif 'earthquake' in move_name or str(p2_move.get('name', '')).lower().strip() == 'earthquake':
                        p2_earthquake_usage += 1
                    
                    # Track Slash usage (normal-type high crit move)
                    elif 'slash' == move_name or str(p2_move.get('name', '')).lower().strip() == 'slash':
                        p2_slash_usage += 1
                    
                    # Track Stun Spore usage (grass-type paralysis move)
                    elif 'stunspore' in move_name or 'stun spore' in str(p2_move.get('name', '')).lower():
                        p2_stunspore_usage += 1
                    
                    # Track Seismic Toss usage (fighting-type fixed damage move)
                    elif 'seismictoss' in move_name or 'seismic toss' in str(p2_move.get('name', '')).lower():
                        p2_seismictoss_usage += 1
                    
                    # Track Surf usage (water-type high power move)
                    elif 'surf' == move_name or str(p2_move.get('name', '')).lower().strip() == 'surf':
                        p2_surf_usage += 1
                    
                    # Track Night Shade usage (ghost-type fixed damage move)
                    elif 'nightshade' in move_name or 'night shade' in str(p2_move.get('name', '')).lower():
                        p2_nightshade_usage += 1
                    
                    # Track Razor Leaf usage (grass-type high crit move)
                    elif 'razorleaf' in move_name or 'razor leaf' in str(p2_move.get('name', '')).lower():
                        p2_razorleaf_usage += 1
                    
                    # Track Double Kick usage (fighting-type multi-hit move)
                    elif 'doublekick' in move_name or 'double kick' in str(p2_move.get('name', '')).lower():
                        p2_doublekick_usage += 1
                    
                    # Track Toxic usage (poison-type badly poison move)
                    elif 'toxic' == move_name or str(p2_move.get('name', '')).lower().strip() == 'toxic':
                        p2_toxic_usage += 1
                    
                    # Track Confuse Ray usage (ghost-type confusion move)
                    elif 'confuseray' in move_name or 'confuse ray' in str(p2_move.get('name', '')).lower():
                        p2_confuseray_usage += 1
                    
                    # Track Amnesia usage (psychic-type special defense boost)
                    elif 'amnesia' == move_name or str(p2_move.get('name', '')).lower().strip() == 'amnesia':
                        p2_amnesia_usage += 1
                    
                    # Track Double-Edge usage (normal-type high power recoil move)
                    elif 'doubleedge' in move_name or 'double edge' in str(p2_move.get('name', '')).lower() or 'double-edge' in str(p2_move.get('name', '')).lower():
                        p2_doubleedge_usage += 1
                    
                    # Track Rock Slide usage (rock-type flinch move)
                    elif 'rockslide' in move_name or 'rock slide' in str(p2_move.get('name', '')).lower():
                        p2_rockslide_usage += 1
                    
                    # Track Supersonic usage (normal-type confusion move)
                    elif 'supersonic' in move_name or str(p2_move.get('name', '')).lower().strip() == 'supersonic':
                        p2_supersonic_usage += 1
                    
                    # Track Sweet Kiss usage (fairy-type confusion move)
                    elif 'sweetkiss' in move_name or 'sweet kiss' in str(p2_move.get('name', '')).lower():
                        p2_sweetkiss_usage += 1
                    
                    # Track Dizzy Punch usage (normal-type confusion move)
                    elif 'dizzypunch' in move_name or 'dizzy punch' in str(p2_move.get('name', '')).lower():
                        p2_dizzypunch_usage += 1
                
                # === NEW: Track "Hail Mary" Plays ===
                # Count high-risk, high-reward moves (accuracy < 80%) used at low HP (< 25%)
                # These are desperate plays showing a losing position
                if p1_move and isinstance(p1_move, dict) and p1_move.get('name'):
                    accuracy = p1_move.get('accuracy', 100)
                    move_power = p1_move.get('power', 0)  # Only count damaging moves
                    # Check if powerful, low-accuracy move used at low HP
                    if move_power and move_power != 'null':
                        try:
                            acc_val = float(accuracy) if accuracy and accuracy != 'true' else 100.0
                            power_val = float(move_power)
                            # Hail Mary: powerful move (>= 70 BP), low accuracy (< 80%), at low HP (< 25%)
                            if acc_val < 80.0 and power_val >= 70.0 and p1_hp < 25.0:
                                p1_hail_mary_attempts += 1
                        except (ValueError, TypeError):
                            pass
                
                if p2_move and isinstance(p2_move, dict) and p2_move.get('name'):
                    accuracy = p2_move.get('accuracy', 100)
                    move_power = p2_move.get('power', 0)
                    if move_power and move_power != 'null':
                        try:
                            acc_val = float(accuracy) if accuracy and accuracy != 'true' else 100.0
                            power_val = float(move_power)
                            # Hail Mary: powerful move (>= 70 BP), low accuracy (< 80%), at low HP (< 25%)
                            if acc_val < 80.0 and power_val >= 70.0 and p2_hp < 25.0:
                                p2_hail_mary_attempts += 1
                        except (ValueError, TypeError):
                            pass
                
                # === NEW: Track Last Move by Each Pokemon (for Sacrificial Play Detection) ===
                # Record when each pokemon last used a move
                if p1_name and p1_move and isinstance(p1_move, dict) and p1_move.get('name'):
                    p1_last_move_by_pokemon[p1_name] = t
                
                if p2_name and p2_move and isinstance(p2_move, dict) and p2_move.get('name'):
                    p2_last_move_by_pokemon[p2_name] = t

                # === NEW: Track Predictive Switches ===
                # Check if a switch successfully predicted opponent's move
                prev_t = t - 1
                if prev_t > 0:
                    # Check P1 switch
                    prev_p1_name = p1_name_by_turn.get(prev_t, '')
                    curr_p1_name = p1_name
                    if prev_p1_name and curr_p1_name and prev_p1_name != curr_p1_name:
                        # P1 switched - check if it was predictive
                        p1_total_switches_analyzed += 1
                        # Get P2's move on this turn
                        if p2_move and isinstance(p2_move, dict) and p2_move.get('type'):
                            move_type = str(p2_move.get('type')).lower()
                            # Get previous pokemon types (the one that switched out)
                            prev_types = p1_type_map.get(prev_p1_name, []) or p1_types
                            # Get new pokemon types (the one that switched in)
                            new_types = p1_type_map.get(curr_p1_name, []) or p1_types
                            
                            # Calculate effectiveness against both
                            eff_against_prev = average_type_multiplier([move_type], prev_types)
                            eff_against_new = average_type_multiplier([move_type], new_types)
                            
                            # Predictive switch: move would be super-effective against old, but resisted by new
                            if eff_against_prev > 1.0 and eff_against_new < 1.0:
                                p1_predictive_switches += 1
                    
                    # Check P2 switch
                    prev_p2_name = p2_name_by_turn.get(prev_t, '')
                    curr_p2_name = p2_name
                    if prev_p2_name and curr_p2_name and prev_p2_name != curr_p2_name:
                        # P2 switched - check if it was predictive
                        p2_total_switches_analyzed += 1
                        if p1_move and isinstance(p1_move, dict) and p1_move.get('type'):
                            move_type = str(p1_move.get('type')).lower()
                            prev_types = p2_type_map.get(prev_p2_name, []) or p2_types
                            new_types = p2_type_map.get(curr_p2_name, []) or p2_types
                            
                            eff_against_prev = average_type_multiplier([move_type], prev_types)
                            eff_against_new = average_type_multiplier([move_type], new_types)
                            
                            if eff_against_prev > 1.0 and eff_against_new < 1.0:
                                p2_predictive_switches += 1
                
                # === NEW: Track Forced Errors ===
                # Check if player's move forced opponent to switch on next turn
                next_t = t + 1
                if next_t <= max_turns and next_t in p1_name_by_turn and next_t in p2_name_by_turn:
                    # Check if P1 forced P2 to switch
                    if p2_name != p2_name_by_turn.get(next_t, p2_name):
                        # P2 switched on next turn - check if P1 dealt significant damage this turn
                        if prev_t > 0 and prev_t in p2_hp_by_turn:
                            hp_drop = p2_hp_by_turn.get(prev_t, p2_hp) - p2_hp
                            if hp_drop > 30:  # Significant damage threshold
                                p1_forced_errors += 1
                    
                    # Check if P2 forced P1 to switch
                    if p1_name != p1_name_by_turn.get(next_t, p1_name):
                        if prev_t > 0 and prev_t in p1_hp_by_turn:
                            hp_drop = p1_hp_by_turn.get(prev_t, p1_hp) - p1_hp
                            if hp_drop > 30:
                                p2_forced_errors += 1
                
                # === NEW: Track Missed KO Opportunities ===
                # Check if player failed to KO a low-HP opponent when they could have
                # Opportunity exists when opponent has <25% HP
                if p2_hp > 0 and p2_hp < 25:  # P2 is low HP
                    p1_ko_opportunities += 1
                    # Check if P1 used a damaging move
                    if p1_move and isinstance(p1_move, dict):
                        move_category = str(p1_move.get('category', '')).lower()
                        # If P1 used a non-damaging move or switched, it's a missed opportunity
                        if move_category not in ['physical', 'special']:
                            p1_missed_ko_opportunities += 1
                        # Also missed if P1 switched
                        if prev_t > 0 and p1_name_by_turn.get(prev_t, '') != p1_name:
                            p1_missed_ko_opportunities += 1
                
                if p1_hp > 0 and p1_hp < 25:  # P1 is low HP
                    p2_ko_opportunities += 1
                    if p2_move and isinstance(p2_move, dict):
                        move_category = str(p2_move.get('category', '')).lower()
                        if move_category not in ['physical', 'special']:
                            p2_missed_ko_opportunities += 1
                        if prev_t > 0 and p2_name_by_turn.get(prev_t, '') != p2_name:
                            p2_missed_ko_opportunities += 1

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
            # for stage in boost_stages:
            #     b1 = p1_boost_by_turn.get(t, {}).get(stage, 0) if isinstance(p1_boost_by_turn.get(t, {}), dict) else 0
            #     b2 = p2_boost_by_turn.get(t, {}).get(stage, 0) if isinstance(p2_boost_by_turn.get(t, {}), dict) else 0
            #     features[f'boost_diff_{stage}_turn_{t}'] = int(b1 - b2)
            # cumulative move effectiveness counts up to turn t
            features[f'p1_moves_super_up_to_{t}'] = cum['p1_super']
            features[f'p1_moves_normal_up_to_{t}'] = cum['p1_normal']
            features[f'p1_moves_notvery_up_to_{t}'] = cum['p1_notvery']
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

        # ============================================
        # === MOMENTUM/TREND FEATURES (NEW) ===
        # ============================================
        # Capture HP momentum and trends to identify comeback potential or collapse
        
        def compute_momentum_features(hp_by_turn):
            """
            Compute momentum and trend features from HP trajectory.
            Returns: dict with momentum, volatility, trend metrics
            """
            turns = sorted(hp_by_turn.keys())
            if len(turns) < 3:
                return {
                    'hp_momentum': 0.0,
                    'hp_volatility': 0.0,
                    'early_late_hp_diff': 0.0,
                    'hp_trend_acceleration': 0.0,
                    'hp_loss_rate_early': 0.0,
                    'hp_loss_rate_late': 0.0,
                    'hp_recovery_count': 0,
                    'hp_stable_turns': 0
                }
            
            hp_values = np.array([hp_by_turn[t] for t in turns], dtype=float)
            
            # 1. HP Momentum: difference between late-game and early-game average HP
            # Positive momentum = recovering/maintaining HP, Negative = collapsing
            mid_point = len(turns) // 2
            early_hp_avg = float(np.mean(hp_values[:mid_point])) if mid_point > 0 else hp_values[0]
            late_hp_avg = float(np.mean(hp_values[mid_point:])) if mid_point < len(hp_values) else hp_values[-1]
            hp_momentum = late_hp_avg - early_hp_avg
            
            # 2. HP Volatility: standard deviation of HP changes (turn-to-turn)
            hp_changes = np.diff(hp_values)
            hp_volatility = float(np.std(hp_changes)) if len(hp_changes) > 0 else 0.0
            
            # 3. Early vs Late HP differential (absolute positions)
            early_hp = hp_values[0] if len(hp_values) > 0 else 0.0
            late_hp = hp_values[-1] if len(hp_values) > 0 else 0.0
            early_late_hp_diff = late_hp - early_hp
            
            # 4. Trend Acceleration: is HP loss accelerating or decelerating?
            # Compare first half slope vs second half slope
            if len(turns) >= 4:
                first_half_turns = turns[:mid_point]
                second_half_turns = turns[mid_point:]
                first_half_hp = hp_values[:mid_point]
                second_half_hp = hp_values[mid_point:]
                
                first_slope = float(np.polyfit(first_half_turns, first_half_hp, 1)[0]) if len(first_half_turns) >= 2 else 0.0
                second_slope = float(np.polyfit(second_half_turns, second_half_hp, 1)[0]) if len(second_half_turns) >= 2 else 0.0
                hp_trend_acceleration = second_slope - first_slope  # Positive = slowing HP loss (recovering)
            else:
                hp_trend_acceleration = 0.0
            
            # 5. HP Loss Rate (early vs late)
            early_turns_count = mid_point if mid_point > 0 else 1
            late_turns_count = len(turns) - mid_point if mid_point < len(turns) else 1
            
            early_hp_loss = early_hp - early_hp_avg
            late_hp_loss = late_hp_avg - late_hp
            
            hp_loss_rate_early = early_hp_loss / early_turns_count if early_turns_count > 0 else 0.0
            hp_loss_rate_late = late_hp_loss / late_turns_count if late_turns_count > 0 else 0.0
            
            # 6. HP Recovery Count: number of turns where HP increased
            hp_recovery_count = int(np.sum(hp_changes > 0)) if len(hp_changes) > 0 else 0
            
            # 7. HP Stable Turns: number of turns where HP didn't change much (<5% change)
            hp_stable_turns = int(np.sum(np.abs(hp_changes) < 0.05)) if len(hp_changes) > 0 else 0
            
            return {
                'hp_momentum': float(hp_momentum),
                'hp_volatility': float(hp_volatility),
                'early_late_hp_diff': float(early_late_hp_diff),
                'hp_trend_acceleration': float(hp_trend_acceleration),
                'hp_loss_rate_early': float(hp_loss_rate_early),
                'hp_loss_rate_late': float(hp_loss_rate_late),
                'hp_recovery_count': hp_recovery_count,
                'hp_stable_turns': hp_stable_turns
            }
        
        # Compute momentum features for both players
        p1_momentum = compute_momentum_features(p1_hp_by_turn)
        p2_momentum = compute_momentum_features(p2_hp_by_turn)
        
        # Add P1 momentum features
        features['p1_hp_momentum'] = p1_momentum['hp_momentum']
        features['p1_hp_volatility'] = p1_momentum['hp_volatility']
        features['p1_early_late_hp_diff'] = p1_momentum['early_late_hp_diff']
        features['p1_hp_trend_acceleration'] = p1_momentum['hp_trend_acceleration']
        features['p1_hp_loss_rate_early'] = p1_momentum['hp_loss_rate_early']
        features['p1_hp_loss_rate_late'] = p1_momentum['hp_loss_rate_late']
        features['p1_hp_recovery_count'] = p1_momentum['hp_recovery_count']
        features['p1_hp_stable_turns'] = p1_momentum['hp_stable_turns']
        
        # Add P2 momentum features
        features['p2_hp_momentum'] = p2_momentum['hp_momentum']
        features['p2_hp_volatility'] = p2_momentum['hp_volatility']
        features['p2_early_late_hp_diff'] = p2_momentum['early_late_hp_diff']
        features['p2_hp_trend_acceleration'] = p2_momentum['hp_trend_acceleration']
        features['p2_hp_loss_rate_early'] = p2_momentum['hp_loss_rate_early']
        features['p2_hp_loss_rate_late'] = p2_momentum['hp_loss_rate_late']
        features['p2_hp_recovery_count'] = p2_momentum['hp_recovery_count']
        features['p2_hp_stable_turns'] = p2_momentum['hp_stable_turns']
        
        # Add differential momentum features (P1 vs P2)
        features['hp_momentum_diff'] = p1_momentum['hp_momentum'] - p2_momentum['hp_momentum']
        features['hp_volatility_diff'] = p1_momentum['hp_volatility'] - p2_momentum['hp_volatility']
        features['hp_trend_acceleration_diff'] = p1_momentum['hp_trend_acceleration'] - p2_momentum['hp_trend_acceleration']
        features['hp_loss_rate_early_diff'] = p1_momentum['hp_loss_rate_early'] - p2_momentum['hp_loss_rate_early']
        features['hp_loss_rate_late_diff'] = p1_momentum['hp_loss_rate_late'] - p2_momentum['hp_loss_rate_late']
        features['hp_recovery_count_diff'] = p1_momentum['hp_recovery_count'] - p2_momentum['hp_recovery_count']
        
        # Comeback indicator features (derived from momentum)
        # Positive value = P1 has comeback momentum (losing early but recovering)
        # Negative value = P1 is collapsing (winning early but losing momentum)
        features['comeback_momentum_indicator'] = (
            p1_momentum['hp_momentum'] * -1.0 if p1_momentum['early_late_hp_diff'] < 0 else p1_momentum['hp_momentum']
        )
        features['collapse_risk_indicator'] = (
            -1.0 * p1_momentum['hp_momentum'] if p1_momentum['hp_momentum'] < 0 and p1_momentum['early_late_hp_diff'] > 0 else 0.0
        )
        
        # ============================================
        # === COMEBACK-SPECIFIC FEATURES (NEW - PRIORITY 1) ===
        # ============================================
        # These features specifically target comeback battle prediction (strong comeback battles: 75.7% accuracy)
        
        def compute_comeback_features(hp_by_turn, name='p1'):
            """
            Compute comeback-specific features from HP trajectory.
            Identifies momentum reversal points and comeback difficulty.
            """
            turns = sorted(hp_by_turn.keys())
            if len(turns) < 10:
                return {
                    'momentum_reversal_turn': 0,
                    'comeback_probability': 0.0,
                    'endgame_momentum_score': 0.0,
                    'mid_to_late_hp_recovery': 0.0,
                    'comeback_difficulty': 0.0,
                    'worst_hp_position': 0.0,
                    'worst_hp_turn': 0,
                    'recovery_from_worst': 0.0
                }
            
            hp_values = np.array([hp_by_turn[t] for t in turns], dtype=float)
            
            # 1. MOMENTUM REVERSAL TURN
            # Find the turn where HP trajectory changes from declining to improving
            # Use derivative/slope of HP trajectory
            hp_changes = np.diff(hp_values)
            
            momentum_reversal_turn = 0
            max_reversal_strength = 0.0
            
            # Look for sign changes in HP changes (from negative to positive)
            for i in range(1, len(hp_changes)):
                if hp_changes[i-1] < 0 and hp_changes[i] > 0:
                    # Found a reversal point (was losing HP, now gaining)
                    reversal_strength = abs(hp_changes[i] - hp_changes[i-1])
                    if reversal_strength > max_reversal_strength:
                        max_reversal_strength = reversal_strength
                        momentum_reversal_turn = turns[i]
            
            # 2. COMEBACK PROBABILITY
            # Based on mid-game HP deficit and late-game recovery
            # Uses hp_momentum (already computed) and hp_diff at mid-game
            mid_point = len(turns) // 2
            mid_turn = turns[mid_point] if mid_point < len(turns) else turns[-1]
            hp_mid = hp_values[mid_point] if mid_point < len(hp_values) else hp_values[-1]
            hp_final = hp_values[-1]
            hp_early = hp_values[0]
            
            # Comeback probability is high when:
            # - Mid-game HP is low (was losing)
            # - Final HP is higher than mid-game (recovered)
            # - HP momentum is positive (trending upward)
            hp_momentum = hp_final - hp_mid
            comeback_probability = 0.0
            
            if hp_mid < 50.0:  # Was behind at mid-game
                recovery_amount = hp_final - hp_mid
                if recovery_amount > 0:
                    # Normalize: stronger comeback if recovered from deeper deficit
                    comeback_probability = (recovery_amount / (100.0 - hp_mid + 1.0)) * 100.0
                    # Cap at 100
                    comeback_probability = min(100.0, comeback_probability)
            
            # 3. ENDGAME MOMENTUM SCORE
            # Late-game HP trajectory slope (turns 20-30)
            # Positive = recovering/winning, Negative = collapsing
            endgame_start_idx = next((i for i, t in enumerate(turns) if t >= 20), len(turns) - 10)
            endgame_turns = turns[endgame_start_idx:]
            endgame_hp = hp_values[endgame_start_idx:]
            
            endgame_momentum_score = 0.0
            if len(endgame_turns) >= 2:
                # Linear regression slope for endgame HP
                endgame_momentum_score = float(np.polyfit(endgame_turns, endgame_hp, 1)[0])
            
            # 4. MID TO LATE HP RECOVERY
            # HP gain from mid-game (turn 15) to end-game (turn 30)
            mid_to_late_hp_recovery = hp_final - hp_mid
            
            # 5. COMEBACK DIFFICULTY
            # Absolute HP deficit at mid-game
            # Higher values = harder comeback (was further behind)
            comeback_difficulty = abs(50.0 - hp_mid) if hp_mid < 50.0 else 0.0
            
            # 6. WORST HP POSITION (additional)
            # Track the lowest HP reached during battle (closest to losing)
            worst_hp_position = float(np.min(hp_values))
            worst_hp_turn = turns[np.argmin(hp_values)]
            
            # 7. RECOVERY FROM WORST
            # HP gained from worst position to final position
            recovery_from_worst = hp_final - worst_hp_position
            
            return {
                'momentum_reversal_turn': int(momentum_reversal_turn),
                'comeback_probability': float(comeback_probability),
                'endgame_momentum_score': float(endgame_momentum_score),
                'mid_to_late_hp_recovery': float(mid_to_late_hp_recovery),
                'comeback_difficulty': float(comeback_difficulty),
                'worst_hp_position': float(worst_hp_position),
                'worst_hp_turn': int(worst_hp_turn),
                'recovery_from_worst': float(recovery_from_worst)
            }
        
        # Compute comeback features for both players
        p1_comeback = compute_comeback_features(p1_hp_by_turn, 'p1')
        p2_comeback = compute_comeback_features(p2_hp_by_turn, 'p2')


        # Add P1 comeback features
        features['p1_momentum_reversal_turn'] = p1_comeback['momentum_reversal_turn']
        features['p1_comeback_probability'] = p1_comeback['comeback_probability']
        features['p1_endgame_momentum_score'] = p1_comeback['endgame_momentum_score']
        features['p1_mid_to_late_hp_recovery'] = p1_comeback['mid_to_late_hp_recovery']
        features['p1_comeback_difficulty'] = p1_comeback['comeback_difficulty']
        features['p1_worst_hp_position'] = p1_comeback['worst_hp_position']
        features['p1_worst_hp_turn'] = p1_comeback['worst_hp_turn']
        features['p1_recovery_from_worst'] = p1_comeback['recovery_from_worst']
        
        # Add P2 comeback features
        features['p2_momentum_reversal_turn'] = p2_comeback['momentum_reversal_turn']
        features['p2_comeback_probability'] = p2_comeback['comeback_probability']
        features['p2_endgame_momentum_score'] = p2_comeback['endgame_momentum_score']
        features['p2_mid_to_late_hp_recovery'] = p2_comeback['mid_to_late_hp_recovery']
        features['p2_comeback_difficulty'] = p2_comeback['comeback_difficulty']
        features['p2_worst_hp_position'] = p2_comeback['worst_hp_position']
        features['p2_worst_hp_turn'] = p2_comeback['worst_hp_turn']
        features['p2_recovery_from_worst'] = p2_comeback['recovery_from_worst']
        
        # Add differential comeback features (P1 vs P2)
        features['comeback_probability_diff'] = p1_comeback['comeback_probability'] - p2_comeback['comeback_probability']
        features['endgame_momentum_diff'] = p1_comeback['endgame_momentum_score'] - p2_comeback['endgame_momentum_score']
        features['mid_to_late_recovery_diff'] = p1_comeback['mid_to_late_hp_recovery'] - p2_comeback['mid_to_late_hp_recovery']
        features['comeback_difficulty_diff'] = p1_comeback['comeback_difficulty'] - p2_comeback['comeback_difficulty']
        features['recovery_from_worst_diff'] = p1_comeback['recovery_from_worst'] - p2_comeback['recovery_from_worst']
        
        # Interaction features for comeback prediction
        # High comeback probability + positive endgame momentum = strong comeback victory
        features['p1_comeback_strength'] = p1_comeback['comeback_probability'] * p1_comeback['endgame_momentum_score']
        features['p2_comeback_strength'] = p2_comeback['comeback_probability'] * p2_comeback['endgame_momentum_score']
        
        # Comeback vs Dominance indicator
        # Positive = P1 made comeback, Negative = P1 dominated (no comeback needed)
        features['p1_comeback_vs_dominance'] = (
            p1_comeback['comeback_probability'] if p1_comeback['comeback_difficulty'] > 0 
            else -1.0 * abs(p1_comeback['endgame_momentum_score'])
        )
        
        # ============================================
        # === END COMEBACK-SPECIFIC FEATURES ===
        # ============================================

        # Enhance speed related features
        def add_speed_interactions(df):
            # Speed advantage when ahead
            df['speed_when_ahead'] = df['team_speed_advantage'] * (df['base_hp_diff'] > 0)
            
            # Speed disadvantage when behind (comeback potential)
            df['speed_when_behind'] = df['team_speed_advantage'] * (df['base_hp_diff'] < 0)
            
            return df
        
        features = add_speed_interactions(features)

        # Add Defense Vulnerability Features
        def add_defense_vulnerability(df):
            # Defense relative to HP (glass cannon indicator)
            df['hp_loss_rate_late_diff'] = (df['p1_base_def_sum'] / (df['p1_base_hp_sum'] + 1))
          
            return df
        features = add_defense_vulnerability(features)

        # Add stage-specific features
        def add_stage_features(df):
            # Separate stats by battle phase
            df['early_damage_potential'] = df['p1_base_atk_sum'] * df['lead_speed_diff']
            df['late_game_survivability'] = df['p1_base_def_sum'] * df['p1_base_hp_sum']
            
            return df
        features = add_stage_features(features)

        # ============================================
        # === BOOST/STAT STAGE FEATURES (NEW) ===
        # ============================================
        # Extract comprehensive boost stage features from collected boost data
        
        # Helper function to compute boost statistics
        def compute_boost_stats(boost_by_turn, stat_name):
            """Compute statistics for a specific boost stat across all turns"""
            if not boost_by_turn:
                return {
                    'sum': 0, 'mean': 0.0, 'max': 0, 'min': 0, 
                    'positive_turns': 0, 'negative_turns': 0, 'neutral_turns': 0
                }
            
            values = []
            positive_count = 0
            negative_count = 0
            neutral_count = 0
            
            for turn_boosts in boost_by_turn.values():
                if isinstance(turn_boosts, dict):
                    val = turn_boosts.get(stat_name, 0)
                    values.append(val)
                    if val > 0:
                        positive_count += 1
                    elif val < 0:
                        negative_count += 1
                    else:
                        neutral_count += 1
            
            if not values:
                return {
                    'sum': 0, 'mean': 0.0, 'max': 0, 'min': 0,
                    'positive_turns': 0, 'negative_turns': 0, 'neutral_turns': 0
                }
            
            return {
                'sum': int(sum(values)),
                'mean': float(np.mean(values)),
                'max': int(max(values)),
                'min': int(min(values)),
                'positive_turns': positive_count,
                'negative_turns': negative_count,
                'neutral_turns': neutral_count
            }
        
        # 1. PER-STAT BOOST FEATURES
        # For each boost stat (atk, def, spa, spd, spe), compute aggregations
        critical_boosts = ['atk', 'spa', 'spd', 'spe']
        
        for stat in critical_boosts:
            p1_stats = compute_boost_stats(p1_boost_by_turn, stat)
            p2_stats = compute_boost_stats(p2_boost_by_turn, stat)
            
            # P1 boost features
            features[f'p1_{stat}_boost_sum'] = p1_stats['sum']
            features[f'p1_{stat}_boost_mean'] = p1_stats['mean']
            features[f'p1_{stat}_boost_positive_turns'] = p1_stats['positive_turns']
            
            # P2 boost features
            features[f'p2_{stat}_boost_sum'] = p2_stats['sum']
            features[f'p2_{stat}_boost_mean'] = p2_stats['mean']
            features[f'p2_{stat}_boost_positive_turns'] = p2_stats['positive_turns']
            
            # Differential features
            features[f'{stat}_boost_sum_diff'] = p1_stats['sum'] - p2_stats['sum']
            features[f'{stat}_boost_mean_diff'] = p1_stats['mean'] - p2_stats['mean']
        
        # 2. AGGREGATE BOOST FEATURES
        # Total boosts across all offensive stats (atk, spa, spe)
        p1_total_offensive_boosts = sum([
            compute_boost_stats(p1_boost_by_turn, s)['sum'] 
            for s in ['atk', 'spa', 'spe']
        ])
        p2_total_offensive_boosts = sum([
            compute_boost_stats(p2_boost_by_turn, s)['sum'] 
            for s in ['atk', 'spa', 'spe']
        ])
        
        features['p1_total_offensive_boosts'] = int(p1_total_offensive_boosts)
        features['p2_total_offensive_boosts'] = int(p2_total_offensive_boosts)
        features['offensive_boost_advantage'] = int(p1_total_offensive_boosts - p2_total_offensive_boosts)
        
        # Total boosts across all defensive stats (def, spd)
        p1_total_defensive_boosts = sum([
            compute_boost_stats(p1_boost_by_turn, s)['sum'] 
            for s in ['def', 'spd']
        ])
        p2_total_defensive_boosts = sum([
            compute_boost_stats(p2_boost_by_turn, s)['sum'] 
            for s in ['def', 'spd']
        ])
        
        features['p1_total_defensive_boosts'] = int(p1_total_defensive_boosts)
        features['p2_total_defensive_boosts'] = int(p2_total_defensive_boosts)
        features['defensive_boost_advantage'] = int(p1_total_defensive_boosts - p2_total_defensive_boosts)
        
        # Net boost score (all positive boosts - all negative boosts)
        def compute_net_boost_score(boost_by_turn):
            """Sum of all positive boosts minus sum of all negative boosts"""
            total_positive = 0
            total_negative = 0
            
            for turn_boosts in boost_by_turn.values():
                if isinstance(turn_boosts, dict):
                    for stat in critical_boosts:
                        val = turn_boosts.get(stat, 0)
                        if val > 0:
                            total_positive += val
                        elif val < 0:
                            total_negative += abs(val)
            
            return total_positive, total_negative, total_positive - total_negative
        
        p1_pos, p1_neg, p1_net = compute_net_boost_score(p1_boost_by_turn)
        p2_pos, p2_neg, p2_net = compute_net_boost_score(p2_boost_by_turn)
        
        features['p1_total_positive_boosts'] = int(p1_pos)
        features['p1_total_negative_boosts'] = int(p1_neg)
        features['p1_net_boost_score'] = int(p1_net)
        features['p2_total_positive_boosts'] = int(p2_pos)
        features['p2_total_negative_boosts'] = int(p2_neg)
        features['p2_net_boost_score'] = int(p2_net)
        features['net_boost_advantage'] = int(p1_net - p2_net)
        
        # 3. BOOST MOMENTUM FEATURES
        # How many turns did each player have net positive boosts?
        p1_boost_control_turns = 0
        p2_boost_control_turns = 0
        
        for t in range(1, max_turns + 1):
            p1_boosts_t = p1_boost_by_turn.get(t, {})
            p2_boosts_t = p2_boost_by_turn.get(t, {})
            
            if isinstance(p1_boosts_t, dict) and isinstance(p2_boosts_t, dict):
                p1_sum = sum([p1_boosts_t.get(s, 0) for s in critical_boosts])
                p2_sum = sum([p2_boosts_t.get(s, 0) for s in critical_boosts])
                
                if p1_sum > 0:
                    p1_boost_control_turns += 1
                if p2_sum > 0:
                    p2_boost_control_turns += 1
        
        features['p1_boost_control_turns'] = p1_boost_control_turns
        features['p2_boost_control_turns'] = p2_boost_control_turns
        features['boost_control_diff'] = p1_boost_control_turns - p2_boost_control_turns
        
        # 4. SETUP SWEEPER INDICATORS
        # Did player reach high boost thresholds? (e.g., +2 or higher in offensive stats)
        p1_reached_plus2 = 0
        p2_reached_plus2 = 0
        p1_reached_plus3 = 0
        p2_reached_plus3 = 0
        
        for turn_boosts in p1_boost_by_turn.values():
            if isinstance(turn_boosts, dict):
                for stat in ['atk', 'spa', 'spe']:
                    val = turn_boosts.get(stat, 0)
                    if val >= 2:
                        p1_reached_plus2 = 1
                    if val >= 3:
                        p1_reached_plus3 = 1
        
        for turn_boosts in p2_boost_by_turn.values():
            if isinstance(turn_boosts, dict):
                for stat in ['atk', 'spa', 'spe']:
                    val = turn_boosts.get(stat, 0)
                    if val >= 2:
                        p2_reached_plus2 = 1
                    if val >= 3:
                        p2_reached_plus3 = 1
        
        features['p1_reached_plus2_boost'] = p1_reached_plus2
        features['p2_reached_plus2_boost'] = p2_reached_plus2
        features['p1_reached_plus3_boost'] = p1_reached_plus3
        features['p2_reached_plus3_boost'] = p2_reached_plus3
        features['setup_sweeper_advantage'] = (p1_reached_plus2 + p1_reached_plus3) - (p2_reached_plus2 + p2_reached_plus3)
        
        # 5. DEBUFF EFFECTIVENESS
        # How many negative boosts did each player inflict on opponent?
        p1_debuffs_inflicted = max(0, p2_neg)  # P2's negative boosts came from P1
        p2_debuffs_inflicted = max(0, p1_neg)  # P1's negative boosts came from P2
        
        features['p1_debuffs_inflicted'] = int(p1_debuffs_inflicted)
        features['p2_debuffs_inflicted'] = int(p2_debuffs_inflicted)
        features['debuff_advantage'] = int(p1_debuffs_inflicted - p2_debuffs_inflicted)
        
        # 6. BOOST STABILITY
        # Variance/volatility in boost stages (unstable boosts = getting debuffed or switching)
        def compute_boost_volatility(boost_by_turn):
            """Compute standard deviation of total boost stages across battle"""
            total_boosts_by_turn = []
            for turn_boosts in boost_by_turn.values():
                if isinstance(turn_boosts, dict):
                    total = sum([turn_boosts.get(s, 0) for s in critical_boosts])
                    total_boosts_by_turn.append(total)
            
            if len(total_boosts_by_turn) < 2:
                return 0.0
            return float(np.std(total_boosts_by_turn))
        
        features['p1_boost_volatility'] = compute_boost_volatility(p1_boost_by_turn)
        features['p2_boost_volatility'] = compute_boost_volatility(p2_boost_by_turn)
        
        # 7. EARLY GAME SETUP
        # Did player establish boosts early? (turns 1-10)
        p1_early_boosts = 0
        p2_early_boosts = 0
        
        for t in range(1, min(11, max_turns + 1)):
            p1_boosts_t = p1_boost_by_turn.get(t, {})
            p2_boosts_t = p2_boost_by_turn.get(t, {})
            
            if isinstance(p1_boosts_t, dict):
                p1_early_boosts += sum([max(0, p1_boosts_t.get(s, 0)) for s in critical_boosts])
            if isinstance(p2_boosts_t, dict):
                p2_early_boosts += sum([max(0, p2_boosts_t.get(s, 0)) for s in critical_boosts])
        
        features['p1_early_game_boosts'] = int(p1_early_boosts)
        features['p2_early_game_boosts'] = int(p2_early_boosts)
        features['early_game_boost_advantage'] = int(p1_early_boosts - p2_early_boosts)
    
        
        # 10. FINAL BOOST STATE
        # What were the boost stages at the end of battle?
        last_turn = max_turns
        p1_final_boosts = p1_boost_by_turn.get(last_turn, {})
        p2_final_boosts = p2_boost_by_turn.get(last_turn, {})
        
        if not isinstance(p1_final_boosts, dict):
            p1_final_boosts = {}
        if not isinstance(p2_final_boosts, dict):
            p2_final_boosts = {}
        
        for stat in critical_boosts:
            features[f'p1_final_{stat}_boost'] = int(p1_final_boosts.get(stat, 0))
            features[f'p2_final_{stat}_boost'] = int(p2_final_boosts.get(stat, 0))
            features[f'final_{stat}_boost_diff'] = int(p1_final_boosts.get(stat, 0) - p2_final_boosts.get(stat, 0))
        
        # ============================================
        # === END BOOST FEATURES ===
        # ============================================

        # ============================================
        # === FIELD EFFECTS AGGREGATION (NEW) ===
        # ============================================
        # Common field effects to track explicitly
        common_effects = ['reflect', 'light_screen']

        # Per-player counts for common effects
        for eff in common_effects:
            features[f'p1_effect_{eff}_turns'] = int(sum(1 for effs in p1_effects_by_turn.values() if isinstance(effs, set) and eff in effs))
            features[f'p2_effect_{eff}_turns'] = int(sum(1 for effs in p2_effects_by_turn.values() if isinstance(effs, set) and eff in effs))

        # Totals of unique effects seen
        features['p1_unique_effects_count'] = int(len(p1_effects_seen))
        features['p2_unique_effects_count'] = int(len(p2_effects_seen))

        # Total effect usage (sum of all effect turn counts)
        features['p1_total_effect_turns'] = int(sum(p1_effects_total_count.values()))
        features['p2_total_effect_turns'] = int(sum(p2_effects_total_count.values()))

        # Aggregate defensive effect usage (reflect + light_screen) as defensive coverage
        features['p1_defensive_effect_turns'] = int(features.get('p1_effect_reflect_turns', 0) + features.get('p1_effect_light_screen_turns', 0))
        features['p2_defensive_effect_turns'] = int(features.get('p2_effect_reflect_turns', 0) + features.get('p2_effect_light_screen_turns', 0))

        # Effect coverage ratio (unique effects / max possible tracked effects)
        max_tracked = max(1, len(common_effects))
        features['p1_effect_coverage_ratio'] = float(len(p1_effects_seen)) / float(max_tracked)
        features['p2_effect_coverage_ratio'] = float(len(p2_effects_seen)) / float(max_tracked)

        # ============================================
        # === END FIELD EFFECTS AGGREGATION ===
        # ============================================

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
        for s in ['par', 'brn', 'psn', 'tox', 'frz', 'slp', 'nostatus']:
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
        
        # === NEW: Battle Pace Index ===
        # Measures if battle is hyper offense (high damage, few switches) or stall (low damage, many switches)
        # High index = aggressive/offensive, Low index = defensive/stall
        total_damage = features['p1_total_damage_dealt_est'] + features['p2_total_damage_dealt_est']
        total_switches = features['p1_switches'] + features['p2_switches']
        # Add small epsilon to avoid division by zero
        eps = 1e-6
        features['battle_pace_index'] = float(total_damage) / (float(total_switches) + eps)
        
        # === NEW: Comeback Potential Score ===
        # Measures momentum swings and volatility between mid-game (turn 15) and end-game (turn 30)
        # Compare fainted count and HP advantage at turn 15 vs turn 30
        turn_15_hp_diff = p1_hp_by_turn.get(15, 50.0) - p2_hp_by_turn.get(15, 50.0)
        turn_30_hp_diff = p1_hp_by_turn.get(30, 50.0) - p2_hp_by_turn.get(30, 50.0)
        
        # Count fainted at turn 15 and turn 30
        # We need to track which pokemon were fainted at each turn
        # Since we don't have per-turn fainted tracking, we'll use HP-based proxy
        # A Pokemon is considered fainted at turn T if its HP at turn T is 0
        # But we only track active pokemon HP, not all team members
        # Instead, use the final fainted counts as proxy for turn 30
        turn_15_fainted_p1 = 0
        turn_15_fainted_p2 = 0
        turn_30_fainted_p1 = len(p1_fainted)
        turn_30_fainted_p2 = len(p2_fainted)
        
        # Estimate fainted at turn 15 by checking if pokemon in fainted set had HP <= 0 by turn 15
        # This is approximate since we only track active pokemon HP
        # Better proxy: use proportion of battle completed (15/30 = 0.5)
        # Assume linear progression of faints (rough approximation)
        if turn_30_fainted_p1 > 0 or turn_30_fainted_p2 > 0:
            # Rough estimate: half the final fainted count by turn 15
            turn_15_fainted_p1 = int(turn_30_fainted_p1 * 0.5)
            turn_15_fainted_p2 = int(turn_30_fainted_p2 * 0.5)
        
        turn_15_fainted_diff = turn_15_fainted_p1 - turn_15_fainted_p2
        turn_30_fainted_diff = turn_30_fainted_p1 - turn_30_fainted_p2
        
        # Comeback factor: change in fainted advantage from turn 15 to turn 30
        # Positive = P1 improved position, Negative = P1 lost ground
        features['comeback_factor_fainted'] = float(turn_30_fainted_diff - turn_15_fainted_diff)
        
        # Also track HP-based comeback
        features['comeback_factor_hp'] = float(turn_30_hp_diff - turn_15_hp_diff)
        
        # Combined comeback score (weighted average of both factors)
        features['comeback_score'] = (features['comeback_factor_fainted'] * 10.0 + features['comeback_factor_hp']) / 2.0

        # === Counter-switch success rate ===
        # For each switch by a player, check if the incoming pokemon's types are super-effective
        # against the opponent's active pokemon at that turn.
        def counter_switch_success_rate(name_by_turn, opp_name_by_turn, own_type_map, opp_type_map, default_opp_types):
            turns = sorted(name_by_turn.keys())
            if not turns:
                return 0.0, 0
            total_switches = 0
            successful = 0
            prev = name_by_turn.get(turns[0], '')
            for tt in turns[1:]:
                cur = name_by_turn.get(tt, prev)
                if cur != prev and cur != '' and prev != '':
                    total_switches += 1
                    # incoming pokemon types
                    incoming_types = own_type_map.get(cur, [])
                    # opponent active pokemon at same turn
                    opp_name = opp_name_by_turn.get(tt, '')
                    opp_types = opp_type_map.get(opp_name, []) or default_opp_types
                    # if any combination yields multiplier >1 => successful counter
                    if incoming_types and opp_types:
                        mult = average_type_multiplier(incoming_types, opp_types)
                        if mult > 1.0:
                            successful += 1
                prev = cur
            rate = float(successful) / float(total_switches) if total_switches > 0 else 0.0
            return rate, total_switches

        p1_counter_rate, p1_counter_count = counter_switch_success_rate(
            p1_name_by_turn, p2_name_by_turn, p1_type_map, p2_type_map, p2_types
        )
        p2_counter_rate, p2_counter_count = counter_switch_success_rate(
            p2_name_by_turn, p1_name_by_turn, p2_type_map, p1_type_map, p1_types
        )

        features['p1_counter_switch_success_rate'] = p1_counter_rate
        # features['p2_counter_switch_success_rate'] = p2_counter_rate
        features['p1_counter_switchs'] = int(p1_counter_count)
        features['p2_counter_switchs'] = int(p2_counter_count)

        # === Threat Score & Threat Management ===
        # For each turn, compute how threatening the active pokemon is to the opponent's remaining team.
        # Threat score for active pokemon = average of max type multiplier vs each known opponent pokemon types.
        def compute_turn_threat(active_name_by_turn, own_type_map, opp_team_map, opp_seen_names, default_opp_types):
            turns = sorted(active_name_by_turn.keys())
            if not turns:
                return []
            threat_by_turn = []
            # Build list of opponent known pokemon names (from team details); if empty, use default types
            opp_known_names = list(opp_team_map.keys()) if opp_team_map else []
            for tt in turns:
                active_name = active_name_by_turn.get(tt, '')
                active_types = own_type_map.get(active_name, [])
                if not active_types:
                    # fallback to neutral threat
                    threat_by_turn.append(1.0)
                    continue
                # evaluate against each opponent known pokemon types
                opp_types_list = []
                if opp_known_names:
                    for on in opp_known_names:
                        opp_types_list.append(opp_team_map.get(on, []) or default_opp_types)
                else:
                    opp_types_list.append(default_opp_types)

                # for each opponent mon, compute max multiplier of active_types vs that mon (if multiple attacker types)
                per_opp_scores = []
                for opp_t in opp_types_list:
                    per_opp_scores.append(float(average_type_multiplier(active_types, opp_t)))

                # threat is average across opponent mons
                if per_opp_scores:
                    threat_by_turn.append(float(np.mean(per_opp_scores)))
                else:
                    threat_by_turn.append(1.0)

            return threat_by_turn

        p1_threats = compute_turn_threat(p1_name_by_turn, p1_type_map, p2_type_map if p2_team else {}, set(), p2_types)
        p2_threats = compute_turn_threat(p2_name_by_turn, p2_type_map, p1_type_map if p1_team else {}, set(), p1_types)

        features['p1_avg_threat_score'] = float(np.mean(p1_threats)) if p1_threats else 1.0
        # features['p2_avg_threat_score'] = float(np.mean(p2_threats)) if p2_threats else 1.0

        # === NEW: Entry Hazard Features ===
        # Calculate hazard uptime (turns hazards were active)
        p1_hazard_uptime = 0  # Turns P1's hazards were active on P2's side
        p2_hazard_uptime = 0  # Turns P2's hazards were active on P1's side
        
        for hazard, set_turn in p1_hazards_active.items():
            # Hazard remains active from set_turn to end of battle (turn 30)
            p1_hazard_uptime += max(0, max_turns - set_turn + 1)
        
        for hazard, set_turn in p2_hazards_active.items():
            p2_hazard_uptime += max(0, max_turns - set_turn + 1)
        
       
        # Estimate hazard damage based on number of switches and hazard types
        # Stealth Rock: ~12.5% avg, Spikes: ~12.5% per layer, Toxic Spikes: status damage
        p1_hazard_damage_est = 0.0
        p2_hazard_damage_est = 0.0
        
        # For each switch by P2, they take damage from P1's hazards
        p2_switch_count = features.get('p2_switches', 0)
        if 'stealthrock' in p1_hazards_active:
            p1_hazard_damage_est += p2_switch_count * 12.5  # Average % damage
        if 'spikes' in p1_hazards_active:
            p1_hazard_damage_est += p2_switch_count * 12.5  # Assume 1 layer
        
        # For each switch by P1, they take damage from P2's hazards
        p1_switch_count = features.get('p1_switches', 0)
        if 'stealthrock' in p2_hazards_active:
            p2_hazard_damage_est += p1_switch_count * 12.5
        if 'spikes' in p2_hazards_active:
            p2_hazard_damage_est += p1_switch_count * 12.5
    
        # === NEW: Move Attrition (PP Stall Proxy) ===
        # Track usage of low-PP moves as indicator of attrition risk
        p1_low_pp_ratio = float(p1_low_pp_move_usage) / float(p1_total_move_count) if p1_total_move_count > 0 else 0.0
        p2_low_pp_ratio = float(p2_low_pp_move_usage) / float(p2_total_move_count) if p2_total_move_count > 0 else 0.0
        
        features['p1_low_pp_move_usage'] = int(p1_low_pp_move_usage)
        features['p2_low_pp_move_usage'] = int(p2_low_pp_move_usage)
        features['low_pp_move_usage_diff'] = int(p1_low_pp_move_usage - p2_low_pp_move_usage)
        features['p1_low_pp_ratio'] = p1_low_pp_ratio
        features['p2_low_pp_ratio'] = p2_low_pp_ratio
        features['low_pp_ratio_diff'] = float(p1_low_pp_ratio - p2_low_pp_ratio)
        
        # === NEW: Hail Mary Play Features ===
        # High-risk, high-reward moves used at low HP show desperation/losing position
        # features['p1_hail_mary_attempts'] = int(p1_hail_mary_attempts)
        # features['p2_hail_mary_attempts'] = int(p2_hail_mary_attempts)
        # features['hail_mary_diff'] = int(p1_hail_mary_attempts - p2_hail_mary_attempts)
        
        # === NEW: Sacrificial Play Features ===
        # Pokemon that faint without moving on final turn indicate strategic sacrifice
        features['p1_sacrificial_ko_count'] = int(p1_sacrificial_ko_count)
        features['p2_sacrificial_ko_count'] = int(p2_sacrificial_ko_count)
        features['sacrificial_ko_diff'] = int(p1_sacrificial_ko_count - p2_sacrificial_ko_count)
   
        # === NEW: Weather and Terrain Control Features ===
        # Count turns each weather/terrain was active
        weather_uptime = {'sun': 0, 'rain': 0, 'sandstorm': 0, 'hail': 0}
        terrain_uptime = {'electric': 0, 'grassy': 0, 'misty': 0, 'psychic': 0}
        
        # Weather typically lasts 5 turns (8 with item)
        for turn, weather in weather_by_turn.items():
            # Assume 5 turn duration from activation
            duration = min(5, max_turns - turn + 1)
            weather_uptime[weather] = weather_uptime.get(weather, 0) + duration
        
        # Terrain lasts 5 turns (8 with item)
        for turn, terrain in terrain_by_turn.items():
            duration = min(5, max_turns - turn + 1)
            terrain_uptime[terrain] = terrain_uptime.get(terrain, 0) + duration
        
        # Weather control: count turns where player's set weather was beneficial
        # Simplified: just count who set weather/terrain more often
        p1_weather_control_turns = sum(1 for setter in weather_setter_by_turn.values() if setter == 'p1')
        p2_weather_control_turns = sum(1 for setter in weather_setter_by_turn.values() if setter == 'p2')
        p1_terrain_control_turns = sum(1 for setter in terrain_setter_by_turn.values() if setter == 'p1')
        p2_terrain_control_turns = sum(1 for setter in terrain_setter_by_turn.values() if setter == 'p2')
        
        features['p1_weather_control_turns'] = int(p1_weather_control_turns)
        features['p2_weather_control_turns'] = int(p2_weather_control_turns)
    
        # Total field control (weather + terrain)
        features['p1_field_control_turns'] = int(p1_weather_control_turns + p1_terrain_control_turns)
        features['p2_field_control_turns'] = int(p2_weather_control_turns + p2_terrain_control_turns)
        features['field_control_diff'] = int(features['p1_field_control_turns'] - features['p2_field_control_turns'])
        # === NEW: Move Accuracy Features (High-Risk Move Preference) ===
        # Average move accuracy measures risk tolerance
        features['p1_avg_move_accuracy'] = float(np.mean(p1_move_accuracies)) if p1_move_accuracies else 100.0
        features['p2_avg_move_accuracy'] = float(np.mean(p2_move_accuracies)) if p2_move_accuracies else 100.0
        features['avg_move_accuracy_diff'] = float(features['p1_avg_move_accuracy'] - features['p2_avg_move_accuracy'])
        
        # Count of low-accuracy moves (<90%) indicates aggressive/risky playstyle
        features['p1_low_accuracy_move_count'] = int(p1_low_accuracy_moves)
        features['p2_low_accuracy_move_count'] = int(p2_low_accuracy_moves)
        features['low_accuracy_move_diff'] = int(p1_low_accuracy_moves - p2_low_accuracy_moves)
        
        # === NEW: Specific Move Usage Features ===
        # Track usage of strategically important moves
        features['p1_hyperbeam_usage'] = int(p1_hyperbeam_usage)
        features['p2_hyperbeam_usage'] = int(p2_hyperbeam_usage)
        features['hyperbeam_usage_diff'] = int(p1_hyperbeam_usage - p2_hyperbeam_usage)
        
        features['p1_lovelykiss_usage'] = int(p1_lovelykiss_usage)
        features['p2_lovelykiss_usage'] = int(p2_lovelykiss_usage)
        features['lovelykiss_usage_diff'] = int(p1_lovelykiss_usage - p2_lovelykiss_usage)
        
        features['p1_wrap_usage'] = int(p1_wrap_usage)
        features['p2_wrap_usage'] = int(p2_wrap_usage)
        features['wrap_usage_diff'] = int(p1_wrap_usage - p2_wrap_usage)
        
        features['p1_softboiled_usage'] = int(p1_softboiled_usage)
        features['p2_softboiled_usage'] = int(p2_softboiled_usage)
        features['softboiled_usage_diff'] = int(p1_softboiled_usage - p2_softboiled_usage)
        
        features['p1_thunderwave_usage'] = int(p1_thunderwave_usage)
        features['p2_thunderwave_usage'] = int(p2_thunderwave_usage)
        features['thunderwave_usage_diff'] = int(p1_thunderwave_usage - p2_thunderwave_usage)
        
        features['p1_psychic_usage'] = int(p1_psychic_usage)
        features['p2_psychic_usage'] = int(p2_psychic_usage)
        features['psychic_usage_diff'] = int(p1_psychic_usage - p2_psychic_usage)
        
        features['p1_icebeam_usage'] = int(p1_icebeam_usage)
        features['p2_icebeam_usage'] = int(p2_icebeam_usage)
        features['icebeam_usage_diff'] = int(p1_icebeam_usage - p2_icebeam_usage)
        
        features['p1_drillpeck_usage'] = int(p1_drillpeck_usage)
        features['p2_drillpeck_usage'] = int(p2_drillpeck_usage)
        features['drillpeck_usage_diff'] = int(p1_drillpeck_usage - p2_drillpeck_usage)
        
        features['p1_counter_usage'] = int(p1_counter_usage)
        features['p2_counter_usage'] = int(p2_counter_usage)
        features['counter_usage_diff'] = int(p1_counter_usage - p2_counter_usage)
        
        features['p1_clamp_usage'] = int(p1_clamp_usage)
        features['p2_clamp_usage'] = int(p2_clamp_usage)
        features['clamp_usage_diff'] = int(p1_clamp_usage - p2_clamp_usage)
        
        features['p1_earthquake_usage'] = int(p1_earthquake_usage)
        features['p2_earthquake_usage'] = int(p2_earthquake_usage)
        features['earthquake_usage_diff'] = int(p1_earthquake_usage - p2_earthquake_usage)
        
        features['p1_slash_usage'] = int(p1_slash_usage)
        features['p2_slash_usage'] = int(p2_slash_usage)
        features['slash_usage_diff'] = int(p1_slash_usage - p2_slash_usage)
        
        features['p1_stunspore_usage'] = int(p1_stunspore_usage)
        features['p2_stunspore_usage'] = int(p2_stunspore_usage)
        features['stunspore_usage_diff'] = int(p1_stunspore_usage - p2_stunspore_usage)
        
        features['p1_seismictoss_usage'] = int(p1_seismictoss_usage)
        features['p2_seismictoss_usage'] = int(p2_seismictoss_usage)
        features['seismictoss_usage_diff'] = int(p1_seismictoss_usage - p2_seismictoss_usage)
        
        features['p1_surf_usage'] = int(p1_surf_usage)
        features['p2_surf_usage'] = int(p2_surf_usage)
        features['surf_usage_diff'] = int(p1_surf_usage - p2_surf_usage)
        
        features['p1_nightshade_usage'] = int(p1_nightshade_usage)
        features['p2_nightshade_usage'] = int(p2_nightshade_usage)
        features['nightshade_usage_diff'] = int(p1_nightshade_usage - p2_nightshade_usage)
        
        features['p1_razorleaf_usage'] = int(p1_razorleaf_usage)
        features['p2_razorleaf_usage'] = int(p2_razorleaf_usage)
        features['razorleaf_usage_diff'] = int(p1_razorleaf_usage - p2_razorleaf_usage)
        
        features['p1_doublekick_usage'] = int(p1_doublekick_usage)
        features['p2_doublekick_usage'] = int(p2_doublekick_usage)
        features['doublekick_usage_diff'] = int(p1_doublekick_usage - p2_doublekick_usage)
        
        features['p1_toxic_usage'] = int(p1_toxic_usage)
        features['p2_toxic_usage'] = int(p2_toxic_usage)
        features['toxic_usage_diff'] = int(p1_toxic_usage - p2_toxic_usage)
        
        features['p1_confuseray_usage'] = int(p1_confuseray_usage)
        features['p2_confuseray_usage'] = int(p2_confuseray_usage)
        features['confuseray_usage_diff'] = int(p1_confuseray_usage - p2_confuseray_usage)
        
        features['p1_amnesia_usage'] = int(p1_amnesia_usage)
        features['p2_amnesia_usage'] = int(p2_amnesia_usage)
        features['amnesia_usage_diff'] = int(p1_amnesia_usage - p2_amnesia_usage)
        
        features['p1_doubleedge_usage'] = int(p1_doubleedge_usage)
        features['p2_doubleedge_usage'] = int(p2_doubleedge_usage)
        features['doubleedge_usage_diff'] = int(p1_doubleedge_usage - p2_doubleedge_usage)
        
        features['p1_rockslide_usage'] = int(p1_rockslide_usage)
        features['p2_rockslide_usage'] = int(p2_rockslide_usage)
        features['rockslide_usage_diff'] = int(p1_rockslide_usage - p2_rockslide_usage)
        
        features['p1_supersonic_usage'] = int(p1_supersonic_usage)
        features['p2_supersonic_usage'] = int(p2_supersonic_usage)
        features['supersonic_usage_diff'] = int(p1_supersonic_usage - p2_supersonic_usage)
        
        features['p1_sweetkiss_usage'] = int(p1_sweetkiss_usage)
        features['p2_sweetkiss_usage'] = int(p2_sweetkiss_usage)
        features['sweetkiss_usage_diff'] = int(p1_sweetkiss_usage - p2_sweetkiss_usage)
        
        features['p1_dizzypunch_usage'] = int(p1_dizzypunch_usage)
        features['p2_dizzypunch_usage'] = int(p2_dizzypunch_usage)
        features['dizzypunch_usage_diff'] = int(p1_dizzypunch_usage - p2_dizzypunch_usage)
        
        # === NEW: Predictive Switch Features ===
        # Measures player skill in anticipating opponent moves and switching defensively
        p1_predictive_switch_rate = float(p1_predictive_switches) / float(p1_total_switches_analyzed) if p1_total_switches_analyzed > 0 else 0.0
        p2_predictive_switch_rate = float(p2_predictive_switches) / float(p2_total_switches_analyzed) if p2_total_switches_analyzed > 0 else 0.0
        
        features['p1_predictive_switch_rate'] = p1_predictive_switch_rate
        #features['p2_predictive_switch_rate'] = p2_predictive_switch_rate
        features['predictive_switch_rate_diff'] = float(p1_predictive_switch_rate - p2_predictive_switch_rate)
        features['p1_predictive_switches'] = int(p1_predictive_switches)
        #features['p2_predictive_switches'] = int(p2_predictive_switches)
        
        # === NEW: Missed KO Opportunity Features ("Finish Him" Rate) ===
        # Measures tactical prioritization - failing to KO low-HP opponents is suboptimal
        p1_missed_ko_rate = float(p1_missed_ko_opportunities) / float(p1_ko_opportunities) if p1_ko_opportunities > 0 else 0.0
        p2_missed_ko_rate = float(p2_missed_ko_opportunities) / float(p2_ko_opportunities) if p2_ko_opportunities > 0 else 0.0
        
        features['p1_missed_ko_opportunities'] = int(p1_missed_ko_opportunities)
        features['p2_missed_ko_opportunities'] = int(p2_missed_ko_opportunities)
        features['missed_ko_diff'] = int(p1_missed_ko_opportunities - p2_missed_ko_opportunities)
        features['p1_missed_ko_rate'] = p1_missed_ko_rate
        features['p2_missed_ko_rate'] = p2_missed_ko_rate
        features['missed_ko_rate_diff'] = float(p1_missed_ko_rate - p2_missed_ko_rate)
        
        # === NEW: Move Effectiveness Features ===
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
        # Cap damage efficiency ratio to prevent extreme values
        raw_dmg_ratio = p1_dmg / (p2_dmg + eps)
        features['damage_efficiency_ratio'] = float(np.clip(raw_dmg_ratio, 0.1, 10.0))

        p1_inf = float(features.get('p1_status_inflictions', 0.0))
        p2_inf = float(features.get('p2_status_inflictions', 0.0))
        # Cap ratio to prevent extreme values (max 10x advantage is sufficient signal)
        raw_ratio = p1_inf / (p2_inf + eps)
        features['status_control_ratio'] = float(np.clip(raw_ratio, 0.1, 10.0))

        # === NEW: Late-Game State Features (Turns 20-30) ===
        # Recalculate damage efficiency and status control for only the late game
        # This captures who took control when it mattered most
        
        # Late-game damage dealt (turns 20-30 only)
        def total_damage_to_late_game(opponent_hp_by_turn, start_turn=20, end_turn=30):
            turns = sorted([t for t in opponent_hp_by_turn.keys() if start_turn <= t <= end_turn])
            if not turns:
                return 0.0
            dmg = 0.0
            prev = opponent_hp_by_turn.get(turns[0], 50.0)  # Default to 50% if not found
            for tt in turns[1:]:
                cur = opponent_hp_by_turn.get(tt, prev)
                delta = float(prev - cur)
                if delta > 0:
                    dmg += delta
                prev = cur
            return float(dmg)
        
        p1_late_dmg = total_damage_to_late_game(p2_hp_by_turn)
        p2_late_dmg = total_damage_to_late_game(p1_hp_by_turn)
        features['p1_late_game_damage'] = p1_late_dmg
        features['p2_late_game_damage'] = p2_late_dmg
        features['late_game_damage_efficiency_ratio'] = p1_late_dmg / (p2_late_dmg + eps)
        
        # Late-game status inflictions (turns 20-30 only)
        def count_inflictions_late_game(status_by_turn, start_turn=20, end_turn=30):
            turns = sorted([t for t in status_by_turn.keys() if start_turn <= t <= end_turn])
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
        
        p1_late_inf = count_inflictions_late_game(p2_status_by_turn)
        p2_late_inf = count_inflictions_late_game(p1_status_by_turn)
        features['p1_late_game_status_inflictions'] = p1_late_inf
        features['p2_late_game_status_inflictions'] = p2_late_inf
        # Cap late game status control ratio
        raw_late_ratio = float(p1_late_inf) / (float(p2_late_inf) + eps)
        features['late_game_status_control_ratio'] = float(np.clip(raw_late_ratio, 0.1, 10.0))

        p1_sw = float(features.get('p1_switches', 0.0))
        p2_sw = float(features.get('p2_switches', 0.0))
        # Cap switch ratio
        raw_switch_ratio = p1_sw / (p2_sw + eps)
        features['switch_ratio'] = float(np.clip(raw_switch_ratio, 0.1, 10.0))

        # === STATUS TIMING FEATURES ===
        # Captures WHEN statuses were inflicted (early pressure vs late-game clutch)
        # and HOW they relate to game events (switch punishes, multi-status overlap)
        
        def extract_status_timing(status_by_turn, total_turns):
            """Extract timing information about status inflictions"""
            turns = sorted(status_by_turn.keys())
            if not turns:
                return {
                    'infliction_turns': [],
                    'avg_infliction_turn': 0.0,
                    'earliest_infliction_turn': 0.0,
                    'latest_infliction_turn': 0.0,
                    'status_duration_total': 0,
                    'multi_status_count': 0
                }
            
            infliction_turns = []
            status_duration = 0
            multi_status_count = 0
            prev_status = status_by_turn.get(turns[0], 'nostatus')
            current_status_start = None
            
            for i, tt in enumerate(turns[1:], start=1):
                cur_status = status_by_turn.get(tt, prev_status)
                
                # Status infliction detected
                if cur_status != prev_status and cur_status != 'nostatus':
                    infliction_turns.append(tt)
                    
                    # If already had a different status, this is multi-status
                    if prev_status != 'nostatus':
                        multi_status_count += 1
                    
                    current_status_start = tt
                
                # Count duration of current status
                if cur_status != 'nostatus':
                    status_duration += 1
                
                prev_status = cur_status
            
            # Normalize turn numbers to [0, 1] range
            norm_turns = [t / max(total_turns, 1) for t in infliction_turns]
            
            return {
                'infliction_turns': infliction_turns,
                'avg_infliction_turn': np.mean(norm_turns) if norm_turns else 0.0,
                'earliest_infliction_turn': min(norm_turns) if norm_turns else 0.0,
                'latest_infliction_turn': max(norm_turns) if norm_turns else 0.0,
                'status_duration_total': status_duration,
                'multi_status_count': multi_status_count
            }
        
        # Extract timing for both players (note: p1 inflicts on p2, p2 inflicts on p1)
        p1_status_timing = extract_status_timing(p2_status_by_turn, max_turns)  # P1's inflictions on P2
        p2_status_timing = extract_status_timing(p1_status_by_turn, max_turns)  # P2's inflictions on P1
        
        # Average turn when status was inflicted (normalized 0-1)
        # Early infliction (0.0-0.3) = early pressure
        # Late infliction (0.7-1.0) = clutch status for finish
        features['p1_status_infliction_turn_avg'] = float(p1_status_timing['avg_infliction_turn'])
        features['p2_status_infliction_turn_avg'] = float(p2_status_timing['avg_infliction_turn'])
        
        # Multi-status overlap: times a new status was inflicted while target already had one
        # Indicates status spam/pressure or poor status timing
        features['p1_multi_status_overlap_count'] = int(p1_status_timing['multi_status_count'])
        features['p2_multi_status_overlap_count'] = int(p2_status_timing['multi_status_count'])
        
        # Total turns opponent spent under status effect (measure of status effectiveness)
        features['p1_status_duration_total'] = int(p1_status_timing['status_duration_total'])
        features['p2_status_duration_total'] = int(p2_status_timing['status_duration_total'])
        
        # Status immediately after switch: count times status was inflicted within 1 turn of opponent switching
        # This captures punishing switches with status moves (common competitive strategy)
        def count_status_after_switch(status_by_turn, name_by_turn):
            turns = sorted(set(status_by_turn.keys()) & set(name_by_turn.keys()))
            if len(turns) < 2:
                return 0
            
            status_after_switch = 0
            prev_name = name_by_turn.get(turns[0], '')
            prev_status = status_by_turn.get(turns[0], 'nostatus')
            
            for tt in turns[1:]:
                cur_name = name_by_turn.get(tt, prev_name)
                cur_status = status_by_turn.get(tt, prev_status)
                
                # Switch detected on previous turn, status inflicted this turn
                if cur_name != prev_name and prev_name != '' and cur_name != '':
                    # Check if status was inflicted within next turn
                    next_turn = tt + 1 if tt + 1 in status_by_turn else tt
                    next_status = status_by_turn.get(next_turn, cur_status)
                    if next_status != cur_status and next_status != 'nostatus':
                        status_after_switch += 1
                
                prev_name = cur_name
                prev_status = cur_status
            
            return int(status_after_switch)
        
        # P1 inflicting status on P2 after P2 switches
        features['p1_status_immediately_after_switch'] = count_status_after_switch(p2_status_by_turn, p2_name_by_turn)
        # P2 inflicting status on P1 after P1 switches
        features['p2_status_immediately_after_switch'] = count_status_after_switch(p1_status_by_turn, p1_name_by_turn)
        
        # Derived timing features
        # Early status pressure: did player inflict status in first 30% of battle?
        features['p1_early_status_pressure'] = int(p1_status_timing['earliest_infliction_turn'] < 0.3 and p1_status_timing['earliest_infliction_turn'] > 0)
        features['p2_early_status_pressure'] = int(p2_status_timing['earliest_infliction_turn'] < 0.3 and p2_status_timing['earliest_infliction_turn'] > 0)
        
        # Late status clutch: did player inflict status in last 30% of battle?
        features['p1_late_status_clutch'] = int(p1_status_timing['latest_infliction_turn'] > 0.7)
        features['p2_late_status_clutch'] = int(p2_status_timing['latest_infliction_turn'] > 0.7)
        
        # Status timing difference: who inflicted status earlier in the battle?
        # Negative = P1 inflicted earlier (offensive advantage)
        # Positive = P2 inflicted earlier
        if p1_status_timing['avg_infliction_turn'] > 0 and p2_status_timing['avg_infliction_turn'] > 0:
            features['status_timing_difference'] = float(p1_status_timing['avg_infliction_turn'] - p2_status_timing['avg_infliction_turn'])
        else:
            features['status_timing_difference'] = 0.0

        # --- HP momentum: change in HP advantage over the last 5 turns ---
        # default turn indices (max_turns defined earlier)
        t_end = max_turns
        t_start = max(1, max_turns - 5)
        hp_end = features.get(f'hp_adv_turn_{t_end}', 0.0)
        hp_start = features.get(f'hp_adv_turn_{t_start}', 0.0)
        features['hp_adv_momentum_last_5_turns'] = float(hp_end - hp_start)

        # Consolidate hp_adv_turn_X features into early, mid, and late-game averages
        early_game_turns = range(1, 11)
        mid_game_turns = range(11, 21)
        late_game_turns = range(21, 31)

        features['avg_hp_adv_turns_1_10'] = np.mean([features.get(f'hp_adv_turn_{t}', 0.0) for t in early_game_turns])
        features['avg_hp_adv_turns_11_20'] = np.mean([features.get(f'hp_adv_turn_{t}', 0.0) for t in mid_game_turns])
        features['avg_hp_adv_turns_21_30'] = np.mean([features.get(f'hp_adv_turn_{t}', 0.0) for t in late_game_turns])

        # Optionally, remove the original hp_adv_turn_X features to reduce noise
        for t in range(1, 31):
            features.pop(f'hp_adv_turn_{t}', None)

        # --- NEW HIGH-IMPACT FEATURES ---
        
        # 1. Turns with HP Lead - sustained dominance
        p1_turns_with_hp_lead = sum(1 for t in range(1, max_turns + 1) 
                                     if p1_hp_by_turn.get(t, 0.0) > p2_hp_by_turn.get(t, 0.0))
        features['p1_turns_with_hp_lead'] = p1_turns_with_hp_lead
        features['p1_hp_lead_ratio'] = p1_turns_with_hp_lead / max_turns if max_turns > 0 else 0.0

        # 2. Maximum Momentum Swing - critical moments
        hp_adv_swings = []
        prev_hp_adv = 0.0
        for t in range(1, max_turns + 1):
            curr_hp_adv = p1_hp_by_turn.get(t, 0.0) - p2_hp_by_turn.get(t, 0.0)
            if t > 1:
                hp_adv_swings.append(abs(curr_hp_adv - prev_hp_adv))
            prev_hp_adv = curr_hp_adv
        features['max_hp_adv_swing'] = max(hp_adv_swings) if hp_adv_swings else 0.0
        features['avg_hp_adv_swing'] = np.mean(hp_adv_swings) if hp_adv_swings else 0.0

        # 3. Forced Switches - defensive signals
        p1_forced_switches = 0
        p2_forced_switches = 0
        for t in range(2, max_turns + 1):
            p1_curr_name = p1_name_by_turn.get(t, '')
            p1_prev_name = p1_name_by_turn.get(t-1, '')
            p2_curr_name = p2_name_by_turn.get(t, '')
            p2_prev_name = p2_name_by_turn.get(t-1, '')
            
            # Check if switched after taking damage
            if p1_curr_name and p1_prev_name and p1_curr_name != p1_prev_name:
                if p1_hp_by_turn.get(t-1, 100) < p1_hp_by_turn.get(t-2, 100):
                    p1_forced_switches += 1
            
            if p2_curr_name and p2_prev_name and p2_curr_name != p2_prev_name:
                if p2_hp_by_turn.get(t-1, 100) < p2_hp_by_turn.get(t-2, 100):
                    p2_forced_switches += 1
        
        features['p1_forced_switches'] = p1_forced_switches
        features['p2_forced_switches'] = p2_forced_switches

        # 4. Team Power Score
        if p1_team:
            p1_total_base_stats = sum(
                sum(p.get(stat, 0) for stat in ['base_hp', 'base_atk', 'base_def', 'base_spa', 'base_spd', 'base_spe'])
                for p in p1_team
            )
            p1_avg_team_speed = np.mean([p.get('base_spe', 0) for p in p1_team])
            p1_avg_team_atk = np.mean([p.get('base_atk', 0) for p in p1_team])
            p1_avg_team_def = np.mean([p.get('base_def', 0) for p in p1_team])
        else:
            p1_total_base_stats = 0
            p1_avg_team_speed = 0.0
            p1_avg_team_atk = 0.0
            p1_avg_team_def = 0.0
        
        features['p1_total_base_stats_sum'] = p1_total_base_stats
        features['p1_avg_team_speed'] = p1_avg_team_speed
        features['p1_avg_team_atk'] = p1_avg_team_atk
        features['p1_avg_team_def'] = p1_avg_team_def

        # 5. Lead Matchup Score - combined advantage
        lead_speed_diff = features.get('lead_speed_diff', 0.0)
        lead_total_stat_diff = sum(
            features.get(f'{stat}_diff', 0.0)
            for stat in ['base_hp', 'base_atk', 'base_def', 'base_spa', 'base_spd', 'base_spe']
        )
        lead_type_adv_score = features.get('lead_type_advantage', 0.0)
        
        # Normalized lead matchup score
        features['lead_matchup_score'] = (lead_speed_diff / 50.0) + (lead_total_stat_diff / 300.0) + lead_type_adv_score

        # 6. Move Effectiveness Features
        p1_move_effectiveness = []
        p2_move_effectiveness = []
        
        for t, entry in timeline_by_turn.items():
            p1_move = entry.get('p1_move_details', {})
            p2_move = entry.get('p2_move_details', {})
            
            # P1 move effectiveness
            if p1_move and isinstance(p1_move, dict):
                move_type = p1_move.get('type', '').lower()
                if move_type:
                    p2_active_name = p2_name_by_turn.get(t, '')
                    p2_active_types = p2_type_map.get(p2_active_name, []) or p2_types
                    if p2_active_types:
                        mult = average_type_multiplier([move_type], p2_active_types)
                        p1_move_effectiveness.append(mult)
            
            # P2 move effectiveness
            if p2_move and isinstance(p2_move, dict):
                move_type = p2_move.get('type', '').lower()
                if move_type:
                    p1_active_name = p1_name_by_turn.get(t, '')
                    p1_active_types = p1_type_map.get(p1_active_name, []) or p1_types
                    if p1_active_types:
                        mult = average_type_multiplier([move_type], p1_active_types)
                        p2_move_effectiveness.append(mult)
        
        features['p1_avg_move_effectiveness'] = np.mean(p1_move_effectiveness) if p1_move_effectiveness else 1.0
        features['p2_avg_move_effectiveness'] = np.mean(p2_move_effectiveness) if p2_move_effectiveness else 1.0
        features['p1_max_move_effectiveness'] = max(p1_move_effectiveness) if p1_move_effectiveness else 1.0
        features['p2_max_move_effectiveness'] = max(p2_move_effectiveness) if p2_move_effectiveness else 1.0
        
        # Strategic move rates
        p1_super_moves = sum(1 for m in p1_move_effectiveness if m > 1.0)
        p2_super_moves = sum(1 for m in p2_move_effectiveness if m > 1.0)
        p1_total_moves = len(p1_move_effectiveness)
        p2_total_moves = len(p2_move_effectiveness)
        
        features['p1_super_effective_rate'] = p1_super_moves / p1_total_moves if p1_total_moves > 0 else 0.0
        features['p2_super_effective_rate'] = p2_super_moves / p2_total_moves if p2_total_moves > 0 else 0.0

        # 7. HP Trajectory Features
        features['p1_hp_variance'] = np.var([p1_hp_by_turn.get(t, 0.0) for t in range(1, max_turns + 1)])
        features['p2_hp_variance'] = np.var([p2_hp_by_turn.get(t, 0.0) for t in range(1, max_turns + 1)])
        
        # 8. Interaction Features - powerful combinations
        features['atk_speed_interaction'] = features.get('base_atk_diff', 0) * features.get('base_spe_diff', 0)
        features['def_hp_interaction'] = features.get('base_def_diff', 0) * features.get('base_hp_diff', 0)
        features['type_adv_speed'] = features.get('lead_type_advantage', 0) * features.get('lead_speed_diff', 0)
        features['damage_hp_interaction'] = features.get('p1_total_damage_dealt_est', 0) * features.get('p1_hp_avg', 0)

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

        # === ADVANCED FEATURES ===
        
        # 9. Type Coverage - How many opponent types can each team hit super-effectively
        all_types = ['normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 
                     'ground', 'flying', 'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel', 'fairy']
        
        def calculate_type_coverage(team):
            """Calculate how many types the team can hit super-effectively"""
            if not team:
                return 0
            covered_types = set()
            for pokemon in team:
                pokemon_types = [t.lower() for t in pokemon.get('types', []) if isinstance(t, str)]
                for poke_type in pokemon_types:
                    for target_type in all_types:
                        mult = type_multiplier(poke_type, target_type)
                        if mult >= 2.0:  # Super effective
                            covered_types.add(target_type)
            return len(covered_types)
        
        features['p1_type_coverage'] = calculate_type_coverage(p1_team)
        p2_type_coverage = calculate_type_coverage(p2_team) if p2_team else 0
        features['type_coverage_diff'] = features['p1_type_coverage'] - p2_type_coverage
        
        # 10. Defensive Type Coverage - How many types resist common attacking types
        def calculate_defensive_coverage(team):
            """Calculate defensive resistances"""
            if not team:
                return 0
            common_attack_types = ['normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'ground', 'flying', 'rock']
            resistance_count = 0
            for pokemon in team:
                pokemon_types = [t.lower() for t in pokemon.get('types', []) if isinstance(t, str)]
                for attack_type in common_attack_types:
                    for poke_type in pokemon_types:
                        mult = type_multiplier(attack_type, poke_type)
                        if mult <= 0.5:  # Resistant or immune
                            resistance_count += 1
                            break  # Count once per pokemon per attack type
            return resistance_count
        
        features['p1_defensive_coverage'] = calculate_defensive_coverage(p1_team)
        p2_defensive_coverage = calculate_defensive_coverage(p2_team) if p2_team else 0

        # 11. Speed Tier Advantages - How many opponent pokemon are outsped
        def count_speed_advantages(team1, team2):
            """Count how many pokemon in team2 are slower than each pokemon in team1"""
            if not team1 or not team2:
                return 0
            advantage_count = 0
            for p1_mon in team1:
                p1_speed = p1_mon.get('base_stats', {}).get('spe', 0)
                for p2_mon in team2:
                    p2_speed = p2_mon.get('base_stats', {}).get('spe', 0)
                    if p1_speed > p2_speed:
                        advantage_count += 1
            return advantage_count
        
        if p2_team:
            p1_speed_advantages = count_speed_advantages(p1_team, p2_team)
            p2_speed_advantages = count_speed_advantages(p2_team, p1_team)
        else:
            p1_speed_advantages = 0
            p2_speed_advantages = 0
            speed_advantage_diff = 0
        

         # 12. Stat Balance/Diversity - Coefficient of variation for offensive stats
        def calculate_stat_diversity(team):
            """Calculate how balanced/diverse the team's stats are"""
            if not team:
                return 0.0
            atk_stats = [p.get('base_stats', {}).get('atk', 0) for p in team]
            spatk_stats = [p.get('base_stats', {}).get('spa', 0) for p in team]
            speed_stats = [p.get('base_stats', {}).get('spe', 0) for p in team]
            
            all_offensive_stats = atk_stats + spatk_stats + speed_stats
            if not all_offensive_stats or np.mean(all_offensive_stats) == 0:
                return 0.0
            # Coefficient of variation
            return float(np.std(all_offensive_stats) / np.mean(all_offensive_stats))
        
        p1_stat_diversity = calculate_stat_diversity(p1_team)
        p2_stat_diversity = calculate_stat_diversity(p2_team) if p2_team else 0.0
        
        
        # 14. Momentum Features - Consecutive turns maintaining advantage
        def calculate_momentum_streaks(hp_by_turn, opp_hp_by_turn):
            """Calculate longest streak of maintaining HP advantage"""
            turns = sorted(set(hp_by_turn.keys()) & set(opp_hp_by_turn.keys()))
            if not turns:
                return 0, 0  # max_streak, avg_streak
            
            current_streak = 0
            max_streak = 0
            streaks = []
            
            for turn in turns:
                my_hp = hp_by_turn.get(turn, 0)
                opp_hp = opp_hp_by_turn.get(turn, 0)
                
                if my_hp > opp_hp:
                    current_streak += 1
                    max_streak = max(max_streak, current_streak)
                else:
                    if current_streak > 0:
                        streaks.append(current_streak)
                    current_streak = 0
            
            if current_streak > 0:
                streaks.append(current_streak)
            
            avg_streak = float(np.mean(streaks)) if streaks else 0.0
            return max_streak, avg_streak
        
        p1_max_streak, p1_avg_streak = calculate_momentum_streaks(p1_hp_by_turn, p2_hp_by_turn)
        p2_max_streak, p2_avg_streak = calculate_momentum_streaks(p2_hp_by_turn, p1_hp_by_turn)
        
        features['p1_max_momentum_streak'] = p1_max_streak
        features['p1_avg_momentum_streak'] = p1_avg_streak
        features['p2_max_momentum_streak'] = p2_max_streak
        features['p2_avg_momentum_streak'] = p2_avg_streak
        features['momentum_streak_diff'] = p1_max_streak - p2_max_streak
        
        # 16. Early Game Dominance (first 5 turns)
        def calculate_early_game_performance(hp_by_turn):
            """Calculate average HP in early game (turns 1-5)"""
            early_turns = [hp_by_turn.get(t, 0) for t in range(1, 6)]
            return float(np.mean(early_turns)) if early_turns else 0.0
        
        p1_early_hp = calculate_early_game_performance(p1_hp_by_turn)
        p2_early_hp = calculate_early_game_performance(p2_hp_by_turn)
        features['p1_early_game_hp'] = p1_early_hp
        features['p2_early_game_hp'] = p2_early_hp
        features['early_game_hp_advantage'] = p1_early_hp - p2_early_hp
        
        # 17. Late Game Endurance (last 5 turns)
        def calculate_late_game_performance(hp_by_turn):
            """Calculate average HP in late game (last 5 turns)"""
            all_turns = sorted(hp_by_turn.keys())
            if not all_turns:
                return 0.0
            late_turns = all_turns[-5:] if len(all_turns) >= 5 else all_turns
            late_hp = [hp_by_turn.get(t, 0) for t in late_turns]
            return float(np.mean(late_hp)) if late_hp else 0.0
        
        p1_late_hp = calculate_late_game_performance(p1_hp_by_turn)
        p2_late_hp = calculate_late_game_performance(p2_hp_by_turn)
        features['p1_late_game_hp'] = p1_late_hp
        features['p2_late_game_hp'] = p2_late_hp
        features['late_game_hp_advantage'] = p1_late_hp - p2_late_hp
        
        # 20. Team Synergy Score - Type coverage + defensive coverage + speed distribution
        features['p1_team_synergy'] = (
            features['p1_type_coverage'] * 0.3 +
            features['p1_defensive_coverage'] * 0.3 +
            p1_stat_diversity * 10 +  # Scale up since it's a small number
            p1_speed_advantages * 0.2
        )
        
        p2_team_synergy = (
            p2_type_coverage * 0.3 +
            p2_defensive_coverage * 0.3 +
            p2_stat_diversity * 10 +
            p2_speed_advantages * 0.2
        )
        
        features['team_synergy_diff'] = features['p1_team_synergy'] - p2_team_synergy

        # === MORE ADVANCED FEATURES ===
        
        # 24. Turn Efficiency - Damage per turn ratio
        battle_turns = len(set(e.get('turn', 0) for e in timeline if e.get('turn', 0) > 0))
        if battle_turns > 0:
            features['p1_damage_per_turn'] = features.get('p1_total_damage_dealt_est', 0) / battle_turns
            features['p2_damage_per_turn'] = features.get('p2_total_damage_dealt_est', 0) / battle_turns
        else:
            features['p1_damage_per_turn'] = 0.0
            features['p2_damage_per_turn'] = 0.0
        
        features['damage_per_turn_ratio'] = (
            features['p1_damage_per_turn'] / features['p2_damage_per_turn'] 
            if features['p2_damage_per_turn'] > 0 else 1.0
        )
        
        # 26. HP Stability - How stable was HP throughout battle (low variance = stable)
        def calculate_hp_stability(hp_by_turn):
            """Lower variance = more stable HP"""
            hp_values = [hp_by_turn.get(t, 0) for t in sorted(hp_by_turn.keys())]
            if len(hp_values) < 2:
                return 0.0
            return float(1.0 / (1.0 + np.std(hp_values)))  # Inverse std (higher = more stable)
        
        features['p1_hp_stability'] = calculate_hp_stability(p1_hp_by_turn)
        features['p2_hp_stability'] = calculate_hp_stability(p2_hp_by_turn)
        
        
        # 28. Type Weakness Exploitation - How well did each player exploit weaknesses
        features['p1_weakness_exploitation'] = (
            features.get('p1_super_effective_rate', 0) * features.get('p1_total_damage_dealt_est', 0)
        )
        features['p2_weakness_exploitation'] = (
            features.get('p2_super_effective_rate', 0) * features.get('p2_total_damage_dealt_est', 0)
        )
        
        # 29. Battle Pace - Early, mid, or late game focused
        early_turns = [t for t in p1_hp_by_turn.keys() if t <= 10]
        mid_turns = [t for t in p1_hp_by_turn.keys() if 10 < t <= 20]
        late_turns = [t for t in p1_hp_by_turn.keys() if t > 20]
        
        if len(early_turns) > 0:
            features['p1_early_hp_loss'] = (
                p1_hp_by_turn.get(min(early_turns), 100) - 
                p1_hp_by_turn.get(max(early_turns), 100)
            )
        else:
            features['p1_early_hp_loss'] = 0.0
        
        if len(late_turns) > 0:
            features['p1_late_hp_remaining'] = p1_hp_by_turn.get(max(late_turns), 0)
        else:
            features['p1_late_hp_remaining'] = 0.0
        
        # 32. Battle Control Score - Combined metric of momentum, damage, and HP advantage (strong feature)
        # Normalize by actual battle length (number of turns with HP data)
        actual_turns = max(1, len(p1_hp_by_turn))  # At least 1 to avoid division by zero
        
        p1_battle_control_raw = (
            features.get('p1_max_momentum_streak', 0) * 0.3 +
            features.get('p1_turns_with_hp_lead', 0) * 0.3 +
            (features.get('damage_efficiency_ratio', 1.0) - 1.0) * 10 +
            features.get('p1_max_pressure_window', 0) * 0.2
        )
        
        damage_eff_ratio = features.get('damage_efficiency_ratio', 1.0)
        if damage_eff_ratio > 0:
            p2_damage_factor = (1.0 / damage_eff_ratio - 1.0) * 10
        else:
            p2_damage_factor = -10.0
        
        p2_battle_control_raw = (
            features.get('p2_max_momentum_streak', 0) * 0.3 +
            features.get('p2_turns_with_hp_lead', 0) * 0.3 +
            p2_damage_factor +
            features.get('p2_max_pressure_window', 0) * 0.2
        )
        
        # Normalize by turn count to make comparable across battles of different lengths
        features['p1_battle_control'] = float(p1_battle_control_raw / actual_turns)
        features['p2_battle_control'] = float(p2_battle_control_raw / actual_turns)
        features['battle_control_diff'] = features['p1_battle_control'] - features['p2_battle_control']
        
        # Add control momentum: how control changed over time
        # Calculate control per phase (early/mid/late) to capture momentum shifts
        early_control_p1 = (
            features.get('p1_early_game_boosts', 0) * 0.5 +
            features.get('early_game_hp_advantage', 0) * 0.5
        )
        early_control_p2 = (
            features.get('p2_early_game_boosts', 0) * 0.5 +
            features.get('early_game_hp_advantage', 0) * -0.5  # Negative for P2
        )
        
        late_control_p1 = (
            features.get('p1_late_game_damage', 0) * 0.01 +  # Scale down damage
            features.get('late_game_hp_advantage', 0) * 0.5
        )
        late_control_p2 = (
            features.get('p2_late_game_damage', 0) * 0.01 +
            features.get('late_game_hp_advantage', 0) * -0.5
        )
        
        # Control momentum: late - early (positive = gaining control, negative = losing control)
        features['p1_control_momentum'] = float(late_control_p1 - early_control_p1)
        features['p2_control_momentum'] = float(late_control_p2 - early_control_p2)
        features['control_momentum_diff'] = features['p1_control_momentum'] - features['p2_control_momentum']
        
        # Control volatility: how much control fluctuated (high volatility = back-and-forth battle)
        if len(p1_hp_by_turn) > 3:
            hp_leads_p1 = [1 if p1_hp_by_turn.get(t, 0) > p2_hp_by_turn.get(t, 0) else 0 
                          for t in sorted(p1_hp_by_turn.keys())]
            # Count lead changes
            lead_changes = sum(1 for i in range(1, len(hp_leads_p1)) 
                             if hp_leads_p1[i] != hp_leads_p1[i-1])
            features['control_volatility'] = float(lead_changes / len(hp_leads_p1))
        else:
            features['control_volatility'] = 0.0
        
        
        # 34. Critical Moment Performance - Performance in close HP situations
        def calculate_clutch_performance(hp_by_turn, opp_hp_by_turn, damage_dealt):
            """Performance when both players had low HP"""
            clutch_situations = 0
            
            for turn in hp_by_turn.keys():
                my_hp = hp_by_turn.get(turn, 0)
                opp_hp = opp_hp_by_turn.get(turn, 0)
                
                # Clutch = both below 30% HP
                if my_hp < 30 and opp_hp < 30:
                    clutch_situations += 1
            
            if clutch_situations > 0:
                return float(damage_dealt / clutch_situations)
            return 0.0
        
        features['p1_clutch_performance'] = calculate_clutch_performance(
            p1_hp_by_turn, p2_hp_by_turn, features.get('p1_total_damage_dealt_est', 0)
        )
        features['p2_clutch_performance'] = calculate_clutch_performance(
            p2_hp_by_turn, p1_hp_by_turn, features.get('p2_total_damage_dealt_est', 0)
        )

        # ============================================
        # === PRIMARY THREAT FEATURES ===
        # ============================================
        # Aggregate primary threat tracking data
        # Get HP at final turn (turn 30 or last recorded turn)
        if p1_primary_threat_hp_by_turn:
            last_recorded_turn = max(p1_primary_threat_hp_by_turn.keys())
            p1_primary_threat_final_hp = p1_primary_threat_hp_by_turn[last_recorded_turn]
        else:
            p1_primary_threat_final_hp = 0.0  # Never appeared
        
        if p2_primary_threat_hp_by_turn:
            last_recorded_turn = max(p2_primary_threat_hp_by_turn.keys())
            p2_primary_threat_final_hp = p2_primary_threat_hp_by_turn[last_recorded_turn]
        else:
            p2_primary_threat_final_hp = 0.0
        
        features['p1_primary_threat_hp_at_turn_30'] = float(p1_primary_threat_final_hp)
        # features['p2_primary_threat_hp_at_turn_30'] = float(p2_primary_threat_final_hp)
        features['primary_threat_hp_diff'] = float(p1_primary_threat_final_hp - p2_primary_threat_final_hp)
        
        # Faint status (binary)
        features['p1_primary_threat_has_fainted'] = int(p1_primary_threat_has_fainted)
        # features['p2_primary_threat_has_fainted'] = int(p2_primary_threat_has_fainted)
        
        features['primary_threat_faint_diff'] = int(p2_primary_threat_has_fainted) - int(p1_primary_threat_has_fainted)
        
        # Faint turn (1-30 if fainted, 31 if survived)
        features['p1_primary_threat_faint_turn'] = int(p1_primary_threat_faint_turn)
        # features['p2_primary_threat_faint_turn'] = int(p2_primary_threat_faint_turn)
        features['primary_threat_faint_turn_diff'] = int(p1_primary_threat_faint_turn - p2_primary_threat_faint_turn)
        
        # Survival advantage: if P1's threat survived longer (higher faint turn = better)
        # features['p1_threat_survival_advantage'] = int(p1_primary_threat_faint_turn > p2_primary_threat_faint_turn)
        
        # ============================================
        # === POKEMON IDENTITY FEATURES (NEW) ===
        # ============================================
        # Extract Pokemon names from teams
        p1_pokemon_names = [p.get('name', '').lower() for p in p1_team if p.get('name')]
        p2_lead_name = p2_lead.get('name', '').lower() if p2_lead else ''
        
        # Top Pokemon in Gen 1 RBY OU meta
        top_pokemon = [
            'chansey', 'tauros', 'exeggutor', 'snorlax', 'alakazam', 'starmie',
            'jynx', 'gengar', 'zapdos', 'rhydon', 'cloyster', 'jolteon',
            'golem', 'lapras', 'slowbro', 'articuno', 'victreebel', 'dragonite',
            'persian', 'charizard'
        ]
        
        # 2. Tier counts
        top_tier_s = ['tauros', 'snorlax', 'chansey', 'exeggutor', 'alakazam', 'starmie']
        top_tier_a = ['jynx', 'gengar', 'zapdos', 'rhydon', 'cloyster']
        
        features['p1_s_tier_count'] = sum(1 for p in top_tier_s if p in p1_pokemon_names)
        features['p1_a_tier_count'] = sum(1 for p in top_tier_a if p in p1_pokemon_names)
        features['p2_lead_is_s_tier'] = int(p2_lead_name in top_tier_s)
        features['p2_lead_is_a_tier'] = int(p2_lead_name in top_tier_a)
        
        # 3. Role counts
        sweepers = ['alakazam', 'starmie', 'tauros', 'jynx', 'jolteon', 'gengar', 'zapdos']
        walls = ['chansey', 'snorlax', 'exeggutor', 'lapras', 'slowbro', 'cloyster']
        
        features['p1_sweeper_count'] = sum(1 for p in sweepers if p in p1_pokemon_names)
        features['p1_wall_count'] = sum(1 for p in walls if p in p1_pokemon_names)
        features['p2_lead_is_sweeper'] = int(p2_lead_name in sweepers)
        features['p2_lead_is_wall'] = int(p2_lead_name in walls)
        
        # 5. Team synergy features
        has_tauros = 'tauros' in p1_pokemon_names
        has_snorlax = 'snorlax' in p1_pokemon_names
        has_chansey = 'chansey' in p1_pokemon_names
        has_exeggutor = 'exeggutor' in p1_pokemon_names
        has_alakazam = 'alakazam' in p1_pokemon_names
        has_starmie = 'starmie' in p1_pokemon_names
        
        features['p1_has_big3_core'] = int(has_tauros and has_snorlax and (has_chansey or has_exeggutor))
        features['p1_has_psychic_core'] = int(has_alakazam and has_starmie and has_exeggutor)
        
        # Count psychic-type Pokemon (proxy for standard/offensive teams)
        psychic_pokemon = ['alakazam', 'exeggutor', 'starmie', 'jynx', 'abra', 'kadabra', 'drowzee', 'hypno', 'slowpoke', 'slowbro', 'mewtwo', 'mew']
        p1_psychic_count = sum(1 for p in psychic_pokemon if p in p1_pokemon_names)
        features['p1_psychic_type_count'] = p1_psychic_count
        
        # Standard team pattern: teams with 2+ psychic types (Big 3 special attacker core)
        p1_is_standard_team = p1_psychic_count >= 2
        
        # Problematic P2 leads vs standard teams (higher misprediction rates)
        problematic_leads = ['alakazam', 'jynx', 'starmie']
        features['psychic_p2_vs_standard_p1'] = int(p2_lead_name in problematic_leads and p1_is_standard_team)
        
        # Individual features for each problematic lead
        features['alakazam_p2_vs_standard_p1'] = int(p2_lead_name == 'alakazam' and p1_is_standard_team)
        features['jynx_p2_vs_standard_p1'] = int(p2_lead_name == 'jynx' and p1_is_standard_team)
        features['starmie_p2_vs_standard_p1'] = int(p2_lead_name == 'starmie' and p1_is_standard_team)
        
        # 6. Speed control
        fast_pokemon = ['alakazam', 'starmie', 'jolteon', 'tauros', 'jynx', 'persian']
        fast_count = sum(1 for p in fast_pokemon if p in p1_pokemon_names)
        features['p1_speed_control_count'] = fast_count
        features['p2_lead_outspeeds_team'] = int(p2_lead_name in fast_pokemon and fast_count == 0)
        
        # 7. Lead quality
        common_leads = ['starmie', 'alakazam', 'jynx', 'gengar', 'tauros', 'exeggutor']
        features['p2_lead_is_common'] = int(p2_lead_name in common_leads)
        
        # 8. Specific matchup features (Jynx vs Alakazam)
        # Check actual Pokemon that appeared in battle from timeline (not just team composition)
        p1_pokemon_seen = set()
        p2_pokemon_seen = set()
        
        # Collect all Pokemon names that appeared in battle timeline
        for t in range(1, 31):  # Check turns 1-30
            if t in p1_name_by_turn and p1_name_by_turn[t]:
                p1_pokemon_seen.add(p1_name_by_turn[t].lower())
            if t in p2_name_by_turn and p2_name_by_turn[t]:
                p2_pokemon_seen.add(p2_name_by_turn[t].lower())
        
        # Jynx vs Alakazam matchups (psychic type speed tier battles)
        p1_used_jynx = 'jynx' in p1_pokemon_seen
        p1_used_alakazam = 'alakazam' in p1_pokemon_seen
        p2_used_jynx = 'jynx' in p2_pokemon_seen
        p2_used_alakazam = 'alakazam' in p2_pokemon_seen
        
        # P1 Jynx vs P2 Alakazam (P1 has speed advantage, both are psychic sweepers)
        features['p1_jynx_vs_p2_alakazam'] = int(p1_used_jynx and p2_used_alakazam)
        
        # P1 Alakazam vs P2 Jynx (P2 has speed advantage) 
        features['p1_alakazam_vs_p2_jynx'] = int(p1_used_alakazam and p2_used_jynx)
        
        # 8.5. Advanced Pokemon Matchup Features
        # Based on battle analysis - most dominant, challenging, and favorable matchups
        
        # Most DOMINANT direct matchups for P1 (high win rates)
        p1_used_gengar = 'gengar' in p1_pokemon_seen
        p2_used_dragonite = 'dragonite' in p2_pokemon_seen
        p2_used_charizard = 'charizard' in p2_pokemon_seen
        p1_used_golem = 'golem' in p1_pokemon_seen
        p2_used_jolteon = 'jolteon' in p2_pokemon_seen
        p1_used_starmie = 'starmie' in p1_pokemon_seen
        p1_used_exeggutor = 'exeggutor' in p1_pokemon_seen
        p2_used_slowbro = 'slowbro' in p2_pokemon_seen
        
        # Top dominant matchups (>65% P1 win rate with good sample size)
        features['p1_alakazam_vs_p2_charizard'] = int(p1_used_alakazam and p2_used_charizard)  # 82.7%
        features['p1_gengar_vs_p2_dragonite'] = int(p1_used_gengar and p2_used_dragonite)    # 81.6%
        features['p1_golem_vs_p2_jolteon'] = int(p1_used_golem and p2_used_jolteon)          # 69.0%
        features['p1_starmie_vs_p2_dragonite'] = int(p1_used_starmie and p2_used_dragonite)  # 68.8%
        features['p1_exeggutor_vs_p2_slowbro'] = int(p1_used_exeggutor and p2_used_slowbro)  # 67.7%
        
        # Most CHALLENGING direct matchups for P1 (low win rates)
        p2_used_gengar = 'gengar' in p2_pokemon_seen
        p1_used_dragonite = 'dragonite' in p1_pokemon_seen
        p1_used_slowbro = 'slowbro' in p1_pokemon_seen
        p2_used_rhydon = 'rhydon' in p2_pokemon_seen
        p1_used_lapras = 'lapras' in p1_pokemon_seen
        p2_used_zapdos = 'zapdos' in p2_pokemon_seen
        
        # Top challenging matchups (<30% P1 win rate with good sample size)
        features['p1_dragonite_vs_p2_gengar'] = int(p1_used_dragonite and p2_used_gengar)    # 13.4%
        features['p1_slowbro_vs_p2_rhydon'] = int(p1_used_slowbro and p2_used_rhydon)        # 20.7%
        features['p1_lapras_vs_p2_jolteon'] = int(p1_used_lapras and p2_used_jolteon)        # 25.8%
        features['p1_slowbro_vs_p2_zapdos'] = int(p1_used_slowbro and p2_used_zapdos)        # 27.1%
        
        # Most FAVORABLE team presence matchups for P1 (when both Pokemon are on teams)
        p1_used_cloyster = 'cloyster' in p1_pokemon_seen
        
        # Top favorable team matchups (>65% P1 win rate with 100+ battles)
        features['p1_starmie_vs_p2_dragonite_team'] = int(p1_used_starmie and p2_used_dragonite)  # 69.9%
        features['p1_cloyster_vs_p2_rhydon_team'] = int(p1_used_cloyster and p2_used_rhydon)      # 67.6%
        features['p1_starmie_vs_p2_slowbro_team'] = int(p1_used_starmie and p2_used_slowbro)      # 67.2%
        features['p1_cloyster_vs_p2_slowbro_team'] = int(p1_used_cloyster and p2_used_slowbro)    # 66.9%
        features['p1_jynx_vs_p2_slowbro_team'] = int(p1_used_jynx and p2_used_slowbro)            # 66.4%
        
        # Aggregate matchup advantage features
        dominant_matchups = [
            features['p1_alakazam_vs_p2_charizard'],
            features['p1_gengar_vs_p2_dragonite'],
            features['p1_golem_vs_p2_jolteon'],
            features['p1_starmie_vs_p2_dragonite'],
            features['p1_exeggutor_vs_p2_slowbro']
        ]
        
        challenging_matchups = [
            features['p1_dragonite_vs_p2_gengar'],
            features['p1_slowbro_vs_p2_rhydon'],
            features['p1_lapras_vs_p2_jolteon'],
            features['p1_slowbro_vs_p2_zapdos']
        ]
        
        favorable_team_matchups = [
            features['p1_starmie_vs_p2_dragonite_team'],
            features['p1_cloyster_vs_p2_rhydon_team'],
            features['p1_starmie_vs_p2_slowbro_team'],
            features['p1_cloyster_vs_p2_slowbro_team'],
            features['p1_jynx_vs_p2_slowbro_team']
        ]
        
        # Count and ratio features
        features['p1_dominant_matchup_count'] = sum(dominant_matchups)
        features['p1_challenging_matchup_count'] = sum(challenging_matchups)
        features['p1_favorable_team_matchup_count'] = sum(favorable_team_matchups)
        
        total_special_matchups = sum(dominant_matchups) + sum(challenging_matchups) + sum(favorable_team_matchups)
        if total_special_matchups > 0:
            features['p1_matchup_advantage_ratio'] = (sum(dominant_matchups) + sum(favorable_team_matchups)) / total_special_matchups
        else:
            features['p1_matchup_advantage_ratio'] = 0.5  # Neutral when no special matchups
        
        # 9. Team Composition Features (High/Low Performance Teams)
        # Based on win rate analysis from 30+ battle teams
        
        def get_team_composition(team_details):
            """Get normalized team composition as sorted tuple"""
            if not team_details:
                return tuple()
            pokemon_names = []
            for pokemon in team_details:
                name = pokemon.get('name')
                if name:
                    pokemon_names.append(name.lower())
            return tuple(sorted(pokemon_names))
        
        # Get P1 team composition
        p1_team = get_team_composition(battle.get('p1_team_details', []))
        
        # High-performing teams (>60% win rate)
        high_perf_teams = [
            tuple(sorted(['alakazam', 'chansey', 'exeggutor', 'rhydon', 'snorlax', 'starmie'])),  # 93.0%
            tuple(sorted(['alakazam', 'exeggutor', 'gengar', 'jolteon', 'rhydon', 'tauros'])),    # 82.1%
            tuple(sorted(['alakazam', 'articuno', 'cloyster', 'exeggutor', 'golem', 'tauros'])), # 76.2%
            tuple(sorted(['chansey', 'cloyster', 'exeggutor', 'jynx', 'snorlax', 'tauros'])),     # 72.2%
            # Additional teams (37.0% - 35.6% win rate - moving from low to high performance)
            tuple(sorted(['alakazam', 'chansey', 'rhydon', 'snorlax', 'starmie', 'tauros'])),    # 37.0%
            tuple(sorted(['chansey', 'jolteon', 'jynx', 'snorlax', 'starmie', 'tauros'])),       # 36.8%
            tuple(sorted(['chansey', 'exeggutor', 'golem', 'lapras', 'starmie', 'tauros'])),     # 36.4%
            tuple(sorted(['chansey', 'exeggutor', 'golem', 'snorlax', 'starmie', 'tauros'])),    # 36.0%
            tuple(sorted(['chansey', 'exeggutor', 'jynx', 'slowbro', 'snorlax', 'tauros'])),     # 35.6%
            tuple(sorted(['alakazam', 'chansey', 'exeggutor', 'slowbro', 'snorlax', 'tauros']))  # 35.6%
        ]
        
        # Low-performing teams (<35% win rate - keeping only the truly worst performers)
        low_perf_teams = [
            tuple(sorted(['chansey', 'gengar', 'snorlax', 'starmie', 'tauros', 'zapdos'])),      # 29.8%
            tuple(sorted(['chansey', 'exeggutor', 'golem', 'jynx', 'snorlax', 'tauros'])),      # 31.0%
            tuple(sorted(['alakazam', 'chansey', 'exeggutor', 'golem', 'snorlax', 'tauros'])),  # 34.7%
            tuple(sorted(['alakazam', 'chansey', 'gengar', 'snorlax', 'starmie', 'tauros']))    # 35.2%
        ]
        
        # P1 team performance indicators
        features['p1_high_performance_team'] = int(p1_team in high_perf_teams)
        features['p1_low_performance_team'] = int(p1_team in low_perf_teams)
        
        # Specific high-performing team indicators
        features['p1_team_alakazam_chansey_rhydon_starmie'] = int(p1_team == high_perf_teams[0])  # Best team
        features['p1_team_alakazam_gengar_jolteon_rhydon'] = int(p1_team == high_perf_teams[1])   # 2nd best
        features['p1_team_alakazam_articuno_cloyster_golem'] = int(p1_team == high_perf_teams[2]) # 3rd best
        features['p1_team_chansey_cloyster_jynx_tauros'] = int(p1_team == high_perf_teams[3])     # 4th best
        
        # Specific low-performing team indicators
        features['p1_team_chansey_gengar_zapdos'] = int(p1_team == low_perf_teams[0])             # Worst team
        features['p1_team_chansey_golem_jynx'] = int(p1_team == low_perf_teams[1])                # 2nd worst
        features['p1_team_alakazam_chansey_golem'] = int(p1_team == low_perf_teams[2])            # 3rd worst
        features['p1_team_alakazam_gengar_starmie'] = int(p1_team == low_perf_teams[3])           # 4th worst
        
        # ============================================
        # === POKEMON META SCORING SYSTEM ===
        # ============================================
        # Based on usage data analysis from pokemon_moves_analysis.txt
        # Scores reflect competitive viability and usage rates
        
        meta_score_map = {
            # S-Tier (Meta defining Pokemon - 90-100 points)
            'chansey': 100,    # 9452 battles - Ultimate wall
            'snorlax': 98,     # 9225 battles - Best mixed attacker/tank
            'exeggutor': 95,   # 8889 battles - Top special attacker
            'tauros': 92,      # 8510 battles - Premier physical sweeper
            'alakazam': 90,    # 6622 battles - Elite special attacker
            
            # A-Tier (Core competitive Pokemon - 70-89 points)
            'starmie': 85,     # 6417 battles - Fast special attacker/spinner
            'jynx': 75,        # 4000 battles - Sleep inducer/special attacker
            'gengar': 78,      # 3796 battles - Fast special attacker
            'rhydon': 72,      # 3706 battles - Physical wall/attacker
            'zapdos': 80,      # 3552 battles - Electric powerhouse
            
            # B-Tier (Viable specialist Pokemon - 50-69 points)
            'cloyster': 65,    # 2181 battles - Explosive physical tank
            'golem': 55,       # 1909 battles - Explosive physical tank
            'lapras': 68,      # 1777 battles - Bulky water/ice type
            'slowbro': 70,     # 1725 battles - Physical wall
            'jolteon': 62,     # 1474 battles - Fast electric attacker
            
            # C-Tier (Niche Pokemon - 30-49 points)
            'victreebel': 45,  # 661 battles - Sleep powder support
            'dragonite': 40,   # 561 battles - Late game setup sweeper
            'articuno': 35,    # 544 battles - Defensive ice type
            'persian': 30,     # 487 battles - Fast normal type
            
            # D-Tier (Rarely used - 10-29 points)
            'charizard': 20,   # 153 battles - Fire type with many weaknesses
        }
        
        # Calculate P1 team meta scores
        p1_team_details = battle.get('p1_team_details', [])
        p1_team_meta_scores = []
        
        for pokemon in p1_team_details:
            pokemon_name = pokemon.get('name', '').lower()
            meta_score = meta_score_map.get(pokemon_name, 25)  # Default score for unknown Pokemon
            p1_team_meta_scores.append(meta_score)
        
        # Team average meta score
        features['p1_team_avg_meta_score'] = np.mean(p1_team_meta_scores) if p1_team_meta_scores else 25.0
        
        # Calculate remaining meta score (unfainted Pokemon by turn 30)
        # This requires tracking which Pokemon have fainted
        remaining_meta_score = 0
        fainted_pokemon = set()
        
        # Track fainted Pokemon from battle timeline
        timeline = battle.get('battle_timeline', [])
        for turn_data in timeline:
            turn_num = turn_data.get('turn', 0)
            if turn_num > 30:  # Only consider up to turn 30
                break
                
            # Check P1 Pokemon state for fainting indicators
            p1_state = turn_data.get('p1_pokemon_state', {})
            if p1_state:
                # If HP percentage is 0 or status indicates fainting
                if (p1_state.get('hp_pct', 1.0) == 0.0 or 
                    p1_state.get('status') == 'fnt'):
                    pokemon_name = p1_state.get('name', '').lower()
                    if pokemon_name:
                        fainted_pokemon.add(pokemon_name)
        
        # Calculate remaining meta score (team score - fainted Pokemon scores)
        total_team_score = sum(p1_team_meta_scores)
        fainted_score = sum(meta_score_map.get(name, 25) for name in fainted_pokemon)
        features['p1_remaining_meta_score'] = total_team_score - fainted_score
        
        # Additional meta scoring features
        features['p1_team_total_meta_score'] = total_team_score
        features['p1_fainted_meta_score'] = fainted_score
        features['p1_meta_score_retention_rate'] = (features['p1_remaining_meta_score'] / total_team_score) if total_team_score > 0 else 1.0
        
        # Team composition quality indicators
        features['p1_has_s_tier_pokemon'] = int(any(meta_score_map.get(pokemon.get('name', '').lower(), 0) >= 90 
                                                   for pokemon in p1_team_details))
        features['p1_s_tier_pokemon_count'] = sum(1 for pokemon in p1_team_details 
                                                 if meta_score_map.get(pokemon.get('name', '').lower(), 0) >= 90)
        features['p1_top_tier_pokemon_count'] = sum(1 for pokemon in p1_team_details 
                                                   if meta_score_map.get(pokemon.get('name', '').lower(), 0) >= 80)
        
        # Meta score variance (team diversity indicator)
        if len(p1_team_meta_scores) > 1:
            features['p1_team_meta_score_variance'] = np.var(p1_team_meta_scores)
        else:
            features['p1_team_meta_score_variance'] = 0.0
        
        # ============================================
        # === END POKEMON META SCORING SYSTEM ===
        # ============================================
        
        # ============================================
        # === STRATEGIC MOVE CATEGORIZATION SYSTEM ===
        # ============================================
        """
        Strategic Move Archetypes - Categorizing moves by competitive purpose
        
        Instead of treating individual moves as separate features, we group them
        by strategic function to capture higher-level competitive concepts.
        """
        
        # Define strategic move categories based on competitive purpose
        SETUP_MOVES = [
            'amnesia',        # Special defense boost for special sweepers
            'swordsdance',    # Attack boost for physical sweepers  
            'agility',        # Speed boost for faster sweeping
            'growth',         # Attack + Special boost for mixed sweepers
            'sharpen',        # Attack boost
            'harden',         # Defense boost for setup
            'withdraw',       # Defense boost
            'barrier'         # Special defense boost
        ]
        
        RECOVERY_MOVES = [
            'recover',        # Alakazam's main recovery
            'softboiled',     # Chansey's signature recovery
            'rest',           # Universal recovery + status cure
            'roost'           # Flying-type recovery (if present)
        ]
        
        HIGH_PRIORITY_STATUS_MOVES = [
            'sleeppowder',    # Sleep - most powerful status
            'lovelykiss',     # Jynx's sleep move
            'hypnosis',       # Gengar's sleep move
            'thunderwave',    # Paralysis - speed control
            'stunspore',      # Paralysis from grass types
            'bodyslam',       # Paralysis chance + damage
            'glare',          # Paralysis from Dunsparce/Arbok
            'sing',           # Sleep (less accurate)
            'toxic',          # Poison for stall strategies
            'poisonpowder'    # Regular poison
        ]
        
        GAME_CHANGING_SACRIFICE_MOVES = [
            'explosion',      # Ultimate sacrifice for massive damage
            'selfdestruct',   # Lesser sacrifice move
            'destinybond'     # Gengar's revenge move
        ]
        
        TRAPPING_MOVES = [
            'wrap',           # Partial trapping
            'bind',           # Partial trapping
            'clamp',          # Cloyster's signature trap
            'firespin'        # Fire-type trapping
        ]
        
        DEFENSIVE_MOVES = [
            'reflect',        # Physical defense boost
            'lightscreen',    # Special defense boost
            'haze',           # Stat reset
            'mist',           # Stat protection
            'substitute'      # Damage absorption
        ]
        
        # Extract team movesets for P1 from battle timeline
        p1_team_movesets = {}
        
        # Collect all moves used by each Pokemon during the battle
        timeline = battle.get('battle_timeline', [])
        for turn_data in timeline:
            # Check P1 moves
            if 'p1_move_details' in turn_data and turn_data['p1_move_details']:
                move_details = turn_data['p1_move_details']
                if 'name' in move_details:
                    move_name = move_details['name'].lower()
                    
                    # Get the active Pokemon name
                    if 'p1_pokemon_state' in turn_data and turn_data['p1_pokemon_state']:
                        pokemon_name = turn_data['p1_pokemon_state'].get('name', '').lower()
                        if pokemon_name:
                            if pokemon_name not in p1_team_movesets:
                                p1_team_movesets[pokemon_name] = []
                            if move_name not in p1_team_movesets[pokemon_name]:
                                p1_team_movesets[pokemon_name].append(move_name)
        
        # Strategic archetype detection
        def has_moves_from_category(team_movesets, move_category):
            """Check if any Pokemon on team has moves from the given category"""
            for pokemon_moves in team_movesets.values():
                if any(move in move_category for move in pokemon_moves):
                    return True
            return False
        
        def count_pokemon_with_moves(team_movesets, move_category):
            """Count Pokemon that have moves from the given category"""
            count = 0
            for pokemon_moves in team_movesets.values():
                if any(move in move_category for move in pokemon_moves):
                    count += 1
            return count
        
        def get_pokemon_with_moves(team_movesets, move_category):
            """Get list of Pokemon names that have moves from category"""
            pokemon_list = []
            for pokemon_name, pokemon_moves in team_movesets.items():
                if any(move in move_category for move in pokemon_moves):
                    pokemon_list.append(pokemon_name)
            return pokemon_list
        
        # Core strategic features
        features['p1_has_setup_sweeper'] = int(has_moves_from_category(p1_team_movesets, SETUP_MOVES))
        features['p1_recovery_users_remaining'] = count_pokemon_with_moves(p1_team_movesets, RECOVERY_MOVES)
        features['p1_has_exploder_available'] = int(has_moves_from_category(p1_team_movesets, GAME_CHANGING_SACRIFICE_MOVES))
        features['p1_status_threat_count'] = count_pokemon_with_moves(p1_team_movesets, HIGH_PRIORITY_STATUS_MOVES)
        features['p1_trapping_users'] = count_pokemon_with_moves(p1_team_movesets, TRAPPING_MOVES)
        features['p1_defensive_support_count'] = count_pokemon_with_moves(p1_team_movesets, DEFENSIVE_MOVES)
        
        # Advanced strategic features - Survival tracking by turn 30
        setup_sweepers = get_pokemon_with_moves(p1_team_movesets, SETUP_MOVES)
        recovery_users = get_pokemon_with_moves(p1_team_movesets, RECOVERY_MOVES)
        exploders = get_pokemon_with_moves(p1_team_movesets, GAME_CHANGING_SACRIFICE_MOVES)
        
        # Track which strategic Pokemon are still alive at turn 30
        features['p1_setup_sweeper_is_alive'] = 0
        features['p1_recovery_users_alive'] = 0
        features['p1_exploder_is_alive'] = 0
        
        # Check survival status using corrected fainting detection
        for pokemon_name in setup_sweepers:
            if pokemon_name not in fainted_pokemon:
                features['p1_setup_sweeper_is_alive'] = 1
                break  # Only need one alive setup sweeper
        
        for pokemon_name in recovery_users:
            if pokemon_name not in fainted_pokemon:
                features['p1_recovery_users_alive'] += 1
        
        for pokemon_name in exploders:
            if pokemon_name not in fainted_pokemon:
                features['p1_exploder_is_alive'] = 1
                break  # Only need one alive exploder
        
        # Strategic team composition ratios
        team_size = len(p1_team_details)
        if team_size > 0:
            features['p1_status_coverage_ratio'] = features['p1_status_threat_count'] / team_size
            features['p1_recovery_coverage_ratio'] = features['p1_recovery_users_remaining'] / team_size
            features['p1_defensive_coverage_ratio'] = features['p1_defensive_support_count'] / team_size
        else:
            features['p1_status_coverage_ratio'] = 0.0
            features['p1_recovery_coverage_ratio'] = 0.0
            features['p1_defensive_coverage_ratio'] = 0.0
        
        # Strategic win condition indicators
        features['p1_has_stall_setup'] = int(
            features['p1_recovery_users_remaining'] >= 2 and 
            features['p1_status_threat_count'] >= 2
        )
        features['p1_has_setup_sweep_potential'] = int(
            features['p1_has_setup_sweeper'] and 
            features['p1_setup_sweeper_is_alive']
        )
        features['p1_has_explosive_endgame'] = int(
            features['p1_has_exploder_available'] and 
            features['p1_exploder_is_alive']
        )
        
        # ============================================
        # === COMEBACK POTENTIAL SCORING SYSTEM ===
        # ============================================
        """
        Comeback Potential Score - A comprehensive indicator of comeback ability
        
        This feature identifies when a player who is behind can still win through
        specific strategic advantages that create comeback potential.
        """
        
        # Extract P2 strategic move data for comparison
        p2_team_movesets = {}
        p2_team_details = battle.get('p2_team_details', [])
        
        # For P2, we need to infer team from battle timeline (since we only have P2 lead)
        # Collect all P2 Pokemon observed during battle
        p2_pokemon_seen = set()
        for turn_data in timeline:
            if 'p2_pokemon_state' in turn_data and turn_data['p2_pokemon_state']:
                pokemon_name = turn_data['p2_pokemon_state'].get('name', '').lower()
                if pokemon_name:
                    p2_pokemon_seen.add(pokemon_name)
                    
            # Collect P2 moves used
            if 'p2_move_details' in turn_data and turn_data['p2_move_details']:
                move_details = turn_data['p2_move_details']
                if 'name' in move_details:
                    move_name = move_details['name'].lower()
                    
                    if 'p2_pokemon_state' in turn_data and turn_data['p2_pokemon_state']:
                        pokemon_name = turn_data['p2_pokemon_state'].get('name', '').lower()
                        if pokemon_name:
                            if pokemon_name not in p2_team_movesets:
                                p2_team_movesets[pokemon_name] = []
                            if move_name not in p2_team_movesets[pokemon_name]:
                                p2_team_movesets[pokemon_name].append(move_name)
        
        # Track P2 fainted Pokemon (same logic as P1)
        p2_fainted_pokemon = set()
        for turn_data in timeline:
            turn_num = turn_data.get('turn', 0)
            if turn_num > 30:
                break
                
            p2_state = turn_data.get('p2_pokemon_state', {})
            if p2_state:
                if (p2_state.get('hp_pct', 1.0) == 0.0 or 
                    p2_state.get('status') == 'fnt'):
                    pokemon_name = p2_state.get('name', '').lower()
                    if pokemon_name:
                        p2_fainted_pokemon.add(pokemon_name)
        
        # Calculate P2 strategic features for comparison
        p2_setup_sweepers = get_pokemon_with_moves(p2_team_movesets, SETUP_MOVES)
        p2_exploders = get_pokemon_with_moves(p2_team_movesets, GAME_CHANGING_SACRIFICE_MOVES)
        
        # P2 strategic survival tracking
        p2_setup_sweeper_is_alive = 0
        p2_exploder_is_alive = 0
        
        for pokemon_name in p2_setup_sweepers:
            if pokemon_name not in p2_fainted_pokemon:
                p2_setup_sweeper_is_alive = 1
                break
                
        for pokemon_name in p2_exploders:
            if pokemon_name not in p2_fainted_pokemon:
                p2_exploder_is_alive = 1
                break
        
        # Speed advantage calculation (late game advantage)
        # Use existing speed features if available, otherwise calculate basic speed advantage
        p1_late_game_speed_advantage = 0
        if 'base_spe_diff' in features and features['base_spe_diff'] > 0:
            p1_late_game_speed_advantage = 1
        elif 'team_speed_advantage' in features and features['team_speed_advantage'] > 0:
            p1_late_game_speed_advantage = 1
        
        # Calculate the Comeback Potential Score
        comeback_score = 0
        
        # Core comeback mechanisms (weighted by importance)
        comeback_score += features['p1_setup_sweeper_is_alive'] * 3    # Setup sweeper alive (highest value)
        comeback_score += features['p1_exploder_is_alive'] * 2         # Exploder available (sacrifice play)
        comeback_score += p1_late_game_speed_advantage * 1             # Speed advantage (tempo control)
        
        # Subtract opponent's comeback threats (defensive scoring)
        comeback_score -= p2_setup_sweeper_is_alive * 3               # Opponent setup sweeper reduces our comeback potential
        comeback_score -= p2_exploder_is_alive * 1                    # Opponent exploder (less threatening to us)
        
        # Additional comeback factors (smaller weights)
        comeback_score += (features['p1_recovery_users_alive'] >= 2) * 1  # Multiple recovery users alive
        comeback_score += features['p1_has_stall_setup'] * 1          # Stall setup potential
        comeback_score -= (len(p2_fainted_pokemon) == 0) * 1          # Opponent hasn't lost anyone (harder comeback)
        
        features['p1_comeback_potential_score'] = comeback_score
        
        # Additional contextual comeback features
        # Fainted count difference (negative means P1 is behind)
        p1_fainted_count = len(fainted_pokemon)
        p2_fainted_count = len(p2_fainted_pokemon)
        fainted_count_diff = p1_fainted_count - p2_fainted_count
        
        # Comeback necessity indicator (P1 is behind in fainted count)
        features['p1_needs_comeback'] = int(fainted_count_diff > 0)
        
        # Comeback potential when behind (high-value indicator)
        features['p1_comeback_when_behind'] = 0
        if fainted_count_diff > 0:  # P1 is behind
            features['p1_comeback_when_behind'] = max(0, comeback_score)  # Only positive comeback score matters when behind
        
        # Strategic disadvantage score (inverse of comeback potential)
        features['p1_strategic_disadvantage'] = max(0, -comeback_score)
        
        # Meta scoring interaction with comeback potential
        if 'p1_remaining_meta_score' in features and 'p1_fainted_meta_score' in features:
            # When behind but with high remaining meta score + comeback tools = powerful combination
            meta_comeback_interaction = (features['p1_remaining_meta_score'] / 100.0) * max(0, comeback_score)
            features['p1_meta_comeback_interaction'] = meta_comeback_interaction
        else:
            features['p1_meta_comeback_interaction'] = 0
        
        # ============================================
        # === END COMEBACK POTENTIAL SCORING ===
        # ============================================
        
        # ============================================
        # === END STRATEGIC MOVE CATEGORIZATION ===
        # ============================================
        
        # ============================================
        # === END POKEMON IDENTITY FEATURES ===
        # ============================================

        features['battle_id'] = battle.get('battle_id')
        if 'player_won' in battle:
            features['player_won'] = int(battle['player_won'])
            
        feature_list.append(features)

    return pd.DataFrame(feature_list).fillna(0)


def add_interaction_features(df):
    """
    Add interaction features between top important features.
    These capture multiplicative and synergistic effects between key features.
    
    Based on feature importance analysis, we create interactions between:
    - Battle control features
    - Damage/HP features
    - Status control features
    - Type advantage features
    """
    print("Adding interaction features...")
    
    # Top features for interactions based on importance analysis
    top_features = [
        'status_control_ratio', 'p2_battle_control', 'damage_per_turn_ratio',
        'damage_efficiency_ratio', 'battle_control_diff', 'p1_battle_control',
        'p2_status_inflictions', 'damage_hp_interaction', 'switch_ratio',
        'p2_clutch_performance', 'fainted_count_diff', 'p1_status_inflictions',
        'p1_hp_stability', 'p2_total_damage_dealt_est', 'p1_total_damage_dealt_est',
        'p1_clutch_performance', 'lead_type_advantage', 'base_spe_diff'
    ]
    
    # Ensure features exist before creating interactions
    available_features = [f for f in top_features if f in df.columns]
    
    # 1. Battle Control × Damage Efficiency (control leads to efficient damage)
    if 'battle_control_diff' in df.columns and 'damage_efficiency_ratio' in df.columns:
        df['control_x_damage_eff'] = df['battle_control_diff'] * df['damage_efficiency_ratio']
    
    # 2. Status Control × Battle Control (status enables control)
    # Use log-scaled version to prevent extreme values (was causing 87M outliers)
    if 'status_control_ratio' in df.columns and 'battle_control_diff' in df.columns:
        # Log transform status_control_ratio to compress extreme values
        # log(10) ≈ 2.3, log(0.1) ≈ -2.3, so range is roughly [-2.3, 2.3]
        status_log = np.log(df['status_control_ratio'].clip(lower=0.01))
        df['status_x_control'] = status_log * df['battle_control_diff']
    
    # 3. Type Advantage × Speed Advantage (faster + super effective)
    if 'lead_type_advantage' in df.columns and 'base_spe_diff' in df.columns:
        df['type_x_speed'] = df['lead_type_advantage'] * df['base_spe_diff']
    
    # 4. HP Stability × Damage Dealt (survivability + offense)
    if 'p1_hp_stability' in df.columns and 'p1_total_damage_dealt_est' in df.columns:
        df['p1_stability_x_damage'] = df['p1_hp_stability'] * df['p1_total_damage_dealt_est']
    
    # 5. Clutch Performance × Battle Control (performing under pressure)
    if 'p1_clutch_performance' in df.columns and 'p1_battle_control' in df.columns:
        df['p1_clutch_x_control'] = df['p1_clutch_performance'] * df['p1_battle_control']
    if 'p2_clutch_performance' in df.columns and 'p2_battle_control' in df.columns:
        df['p2_clutch_x_control'] = df['p2_clutch_performance'] * df['p2_battle_control']
    
    # 6. Status Inflictions × Damage (damage amplification via status)
    if 'p1_status_inflictions' in df.columns and 'p1_total_damage_dealt_est' in df.columns:
        df['p1_status_x_damage'] = df['p1_status_inflictions'] * df['p1_total_damage_dealt_est']
    if 'p2_status_inflictions' in df.columns and 'p2_total_damage_dealt_est' in df.columns:
        df['p2_status_x_damage'] = df['p2_status_inflictions'] * df['p2_total_damage_dealt_est']
    
    # 7. Damage Per Turn × Battle Control (sustained pressure)
    if 'damage_per_turn_ratio' in df.columns and 'battle_control_diff' in df.columns:
        df['dpt_x_control'] = df['damage_per_turn_ratio'] * df['battle_control_diff']
    
    # 8. Switch Ratio × Battle Control (switching strategy effectiveness)
    # Use log-scaled version to prevent extreme values (was causing 9M outliers)
    if 'switch_ratio' in df.columns and 'battle_control_diff' in df.columns:
        # Log transform switch_ratio to compress extreme values
        switch_log = np.log(df['switch_ratio'].clip(lower=0.01))
        df['switch_x_control'] = switch_log * df['battle_control_diff']
    
    # 9. Fainted Diff × Damage Efficiency (finishing power)
    if 'fainted_count_diff' in df.columns and 'damage_efficiency_ratio' in df.columns:
        df['fainted_x_eff'] = df['fainted_count_diff'] * df['damage_efficiency_ratio']
    
    # 10. Combined Battle Dominance (P1 control + P1 damage - P2 control - P2 damage)
    if all(f in df.columns for f in ['p1_battle_control', 'p1_total_damage_dealt_est', 
                                       'p2_battle_control', 'p2_total_damage_dealt_est']):
        df['battle_dominance'] = (
            df['p1_battle_control'] + df['p1_total_damage_dealt_est'] / 1000 -
            df['p2_battle_control'] - df['p2_total_damage_dealt_est'] / 1000
        )
    
    # 11. Polynomial features for top 5 features (squared terms)
    poly_features = ['status_control_ratio', 'battle_control_diff', 'damage_efficiency_ratio',
                     'damage_per_turn_ratio', 'p1_battle_control']
    for feat in poly_features:
        if feat in df.columns:
            df[f'{feat}_squared'] = df[feat] ** 2
    
    # 12. Ratio interactions (one feature divided by another)
    if 'p1_total_damage_dealt_est' in df.columns and 'p2_total_damage_dealt_est' in df.columns:
        df['p1_p2_damage_ratio'] = np.where(
            df['p2_total_damage_dealt_est'] != 0,
            df['p1_total_damage_dealt_est'] / df['p2_total_damage_dealt_est'],
            0
        )
    
    # 13. Three-way interactions (most important combinations)
    if all(f in df.columns for f in ['status_control_ratio', 'battle_control_diff', 'damage_efficiency_ratio']):
        df['status_control_damage_interaction'] = (
            df['status_control_ratio'] * df['battle_control_diff'] * df['damage_efficiency_ratio']
        )
    
    # 14. Momentum indicator (control + damage + status combined)
    if all(f in df.columns for f in ['battle_control_diff', 'damage_per_turn_ratio', 'status_control_ratio']):
        df['momentum_score'] = (
            df['battle_control_diff'] * 0.4 +
            df['damage_per_turn_ratio'] * 0.4 +
            df['status_control_ratio'] * 0.2
        )
    
    # 15. Defensive-Offensive Balance
    if 'p1_hp_stability' in df.columns and 'p1_total_damage_dealt_est' in df.columns:
        df['p1_balance_score'] = np.where(
            df['p1_total_damage_dealt_est'] != 0,
            df['p1_hp_stability'] / (df['p1_total_damage_dealt_est'] / 1000 + 1),
            0
        )
    
    interaction_count = len([c for c in df.columns if c not in available_features + ['battle_id', 'player_won']])
    print(f"Added {interaction_count} interaction features")
    
    return df