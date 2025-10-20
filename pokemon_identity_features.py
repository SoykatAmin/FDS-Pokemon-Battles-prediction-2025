"""
Pokemon Identity Features Module

Adds categorical features for specific Pokemon presence on teams.
This is crucial for Gen 1 RBY OU battles where only ~20 Pokemon are viable
and specific Pokemon matchups are highly predictive.
"""

import pandas as pd
import numpy as np

# Top Pokemon in Gen 1 RBY OU meta (from analysis)
TOP_POKEMON = [
    'chansey', 'tauros', 'exeggutor', 'snorlax', 'alakazam', 'starmie',
    'jynx', 'gengar', 'zapdos', 'rhydon', 'cloyster', 'jolteon',
    'golem', 'lapras', 'slowbro', 'articuno', 'victreebel', 'dragonite',
    'persian', 'charizard'
]

def add_pokemon_identity_features(features_dict, battle):
    """
    Add Pokemon identity features to the feature dictionary.
    
    Features added:
    - Binary indicators for each top Pokemon on P1 team
    - Binary indicator for P2 lead Pokemon
    - Pokemon role counts (sweeper, wall, tank, etc.)
    - Pokemon tier counts (S-tier, A-tier, B-tier)
    - Synergy scores between common Pokemon pairs
    """
    
    # Get team details
    p1_team = battle.get('p1_team_details', [])
    p2_lead = battle.get('p2_lead_details', {})
    
    # Extract Pokemon names
    p1_pokemon_names = [p.get('name', '').lower() for p in p1_team]
    p2_lead_name = p2_lead.get('name', '').lower() if p2_lead else ''
    
    # ============================================
    # 1. BINARY PRESENCE FEATURES
    # ============================================
    # For each top Pokemon, check if P1 has it on team
    for pokemon in TOP_POKEMON:
        features_dict[f'p1_has_{pokemon}'] = int(pokemon in p1_pokemon_names)
        features_dict[f'p2_lead_is_{pokemon}'] = int(pokemon == p2_lead_name)
    
    # Count how many top-tier Pokemon P1 has
    top_tier_s = ['tauros', 'snorlax', 'chansey', 'exeggutor', 'alakazam', 'starmie']
    top_tier_a = ['jynx', 'gengar', 'zapdos', 'rhydon', 'cloyster']
    
    features_dict['p1_s_tier_count'] = sum(1 for p in top_tier_s if p in p1_pokemon_names)
    features_dict['p1_a_tier_count'] = sum(1 for p in top_tier_a if p in p1_pokemon_names)
    features_dict['p2_lead_is_s_tier'] = int(p2_lead_name in top_tier_s)
    features_dict['p2_lead_is_a_tier'] = int(p2_lead_name in top_tier_a)
    
    # ============================================
    # 2. POKEMON ROLE FEATURES
    # ============================================
    # Classify Pokemon by their competitive role
    sweepers = ['alakazam', 'starmie', 'tauros', 'jynx', 'jolteon', 'gengar', 'zapdos']
    walls = ['chansey', 'snorlax', 'exeggutor', 'lapras', 'slowbro', 'cloyster']
    physical_attackers = ['tauros', 'snorlax', 'rhydon', 'golem', 'dragonite']
    special_attackers = ['alakazam', 'starmie', 'exeggutor', 'jynx', 'gengar', 'zapdos']
    
    features_dict['p1_sweeper_count'] = sum(1 for p in sweepers if p in p1_pokemon_names)
    features_dict['p1_wall_count'] = sum(1 for p in walls if p in p1_pokemon_names)
    features_dict['p1_physical_attacker_count'] = sum(1 for p in physical_attackers if p in p1_pokemon_names)
    features_dict['p1_special_attacker_count'] = sum(1 for p in special_attackers if p in p1_pokemon_names)
    
    features_dict['p2_lead_is_sweeper'] = int(p2_lead_name in sweepers)
    features_dict['p2_lead_is_wall'] = int(p2_lead_name in walls)
    features_dict['p2_lead_is_physical'] = int(p2_lead_name in physical_attackers)
    features_dict['p2_lead_is_special'] = int(p2_lead_name in special_attackers)
    
    # ============================================
    # 3. POKEMON MATCHUP FEATURES
    # ============================================
    # Known favorable/unfavorable matchups in Gen 1 RBY
    
    # Chansey counters
    if 'chansey' in p1_pokemon_names:
        chansey_counters = ['alakazam', 'exeggutor', 'gengar']
        features_dict['p1_chansey_vs_counter'] = int(p2_lead_name in chansey_counters)
    else:
        features_dict['p1_chansey_vs_counter'] = 0
    
    # Alakazam counters
    if 'alakazam' in p1_pokemon_names:
        alakazam_counters = ['chansey', 'snorlax', 'starmie', 'exeggutor']
        features_dict['p1_alakazam_vs_counter'] = int(p2_lead_name in alakazam_counters)
    else:
        features_dict['p1_alakazam_vs_counter'] = 0
    
    # Tauros counters
    if 'tauros' in p1_pokemon_names:
        tauros_counters = ['rhydon', 'golem', 'gengar', 'cloyster']
        features_dict['p1_tauros_vs_counter'] = int(p2_lead_name in tauros_counters)
    else:
        features_dict['p1_tauros_vs_counter'] = 0
    
    # Exeggutor counters
    if 'exeggutor' in p1_pokemon_names:
        exeggutor_counters = ['alakazam', 'starmie', 'jynx', 'articuno']
        features_dict['p1_exeggutor_vs_counter'] = int(p2_lead_name in exeggutor_counters)
    else:
        features_dict['p1_exeggutor_vs_counter'] = 0
    
    # Snorlax counters
    if 'snorlax' in p1_pokemon_names:
        snorlax_counters = ['alakazam', 'exeggutor', 'gengar', 'rhydon']
        features_dict['p1_snorlax_vs_counter'] = int(p2_lead_name in snorlax_counters)
    else:
        features_dict['p1_snorlax_vs_counter'] = 0
    
    # ============================================
    # 4. TEAM COMPOSITION SYNERGY
    # ============================================
    # Check for powerful Pokemon combinations
    
    # "Big 3" core (Tauros + Snorlax + Chansey/Exeggutor)
    has_tauros = 'tauros' in p1_pokemon_names
    has_snorlax = 'snorlax' in p1_pokemon_names
    has_chansey = 'chansey' in p1_pokemon_names
    has_exeggutor = 'exeggutor' in p1_pokemon_names
    
    features_dict['p1_has_big3_core'] = int(has_tauros and has_snorlax and (has_chansey or has_exeggutor))
    
    # Psychic core (Alakazam + Starmie + Exeggutor)
    has_alakazam = 'alakazam' in p1_pokemon_names
    has_starmie = 'starmie' in p1_pokemon_names
    
    features_dict['p1_has_psychic_core'] = int(has_alakazam and has_starmie and has_exeggutor)
    
    # Physical wall + Special wall combo
    has_physical_wall = any(p in p1_pokemon_names for p in ['rhydon', 'golem', 'cloyster'])
    has_special_wall = any(p in p1_pokemon_names for p in ['chansey', 'snorlax', 'exeggutor'])
    
    features_dict['p1_has_wall_synergy'] = int(has_physical_wall and has_special_wall)
    
    # Speed control (multiple fast Pokemon)
    fast_pokemon = ['alakazam', 'starmie', 'jolteon', 'tauros', 'jynx', 'persian']
    fast_count = sum(1 for p in fast_pokemon if p in p1_pokemon_names)
    features_dict['p1_speed_control_count'] = fast_count
    features_dict['p2_lead_outspeeds_team'] = int(p2_lead_name in fast_pokemon and fast_count == 0)
    
    # ============================================
    # 5. LEAD MATCHUP QUALITY
    # ============================================
    # Evaluate how good P2's lead is against P1's likely leads
    
    # Common leads in Gen 1 RBY
    common_leads = ['starmie', 'alakazam', 'jynx', 'gengar', 'tauros', 'exeggutor']
    
    # Check if P1 has common leads
    p1_has_common_lead = any(p in common_leads for p in p1_pokemon_names)
    features_dict['p1_has_common_lead'] = int(p1_has_common_lead)
    
    # Check if P2 lead is a common lead
    features_dict['p2_lead_is_common'] = int(p2_lead_name in common_leads)
    
    # Lead advantage: if P2 lead counters P1's likely leads
    if p2_lead_name == 'chansey':
        # Chansey beats physical attackers
        features_dict['p2_lead_advantage_score'] = sum(1 for p in ['tauros', 'snorlax', 'rhydon'] if p in p1_pokemon_names)
    elif p2_lead_name == 'alakazam':
        # Alakazam beats slower special walls
        features_dict['p2_lead_advantage_score'] = sum(1 for p in ['chansey', 'snorlax', 'exeggutor'] if p in p1_pokemon_names)
    elif p2_lead_name == 'starmie':
        # Starmie beats physical attackers and Exeggutor
        features_dict['p2_lead_advantage_score'] = sum(1 for p in ['tauros', 'rhydon', 'golem', 'exeggutor'] if p in p1_pokemon_names)
    elif p2_lead_name == 'tauros':
        # Tauros beats faster threats and walls without Tauros
        features_dict['p2_lead_advantage_score'] = sum(1 for p in ['alakazam', 'gengar', 'jynx'] if p in p1_pokemon_names)
    elif p2_lead_name == 'exeggutor':
        # Exeggutor beats physical walls and Starmie
        features_dict['p2_lead_advantage_score'] = sum(1 for p in ['rhydon', 'golem', 'cloyster', 'starmie'] if p in p1_pokemon_names)
    else:
        features_dict['p2_lead_advantage_score'] = 0
    
    # ============================================
    # 6. POKEMON DIVERSITY SCORE
    # ============================================
    # More diverse teams have more options
    features_dict['p1_unique_pokemon_count'] = len(set(p1_pokemon_names))
    
    # Check if team has duplicate Pokemon (shouldn't happen but good sanity check)
    features_dict['p1_has_duplicates'] = int(len(p1_pokemon_names) != len(set(p1_pokemon_names)))
    
    return features_dict


def integrate_pokemon_features(df, battles):
    """
    Add Pokemon identity features to an existing features DataFrame.
    
    Args:
        df: DataFrame with existing features (must have 'battle_id')
        battles: List of battle dictionaries
    
    Returns:
        DataFrame with added Pokemon identity features
    """
    # Create mapping of battle_id to battle
    battle_map = {b.get('battle_id'): b for b in battles if 'battle_id' in b}
    
    # Add features for each row
    for idx, row in df.iterrows():
        battle_id = row.get('battle_id')
        if battle_id in battle_map:
            battle = battle_map[battle_id]
            features_dict = {}
            add_pokemon_identity_features(features_dict, battle)
            
            # Add new features to DataFrame
            for key, value in features_dict.items():
                df.at[idx, key] = value
    
    return df
