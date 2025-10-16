#!/usr/bin/env python3
"""
scripts/design_surrogate_structures.py

key_motifs.jsonで定義されたキーモチーフを効率的に再現する、
計算コストの低い単純な結晶構造（代理構造）を自動設計・探索し、
最適な構造をPOSCAR形式で出力するスクリプト。
"""
import sys
import json
from pathlib import Path
import argparse
import numpy as np
from itertools import combinations, product, permutations
import shutil
from collections import defaultdict
from typing import Dict, List, Tuple
from tqdm import tqdm

# --- ASE (Atomic Simulation Environment) のインポート ---
try:
    from ase import Atoms
    from ase.build import bulk
    from ase.io import write
    from ase.data import covalent_radii, atomic_numbers
    # ▼▼▼【修正点】構造緩和に必要なモジュールをインポート ▼▼▼
    from ase.calculators.lj import LennardJones
    from ase.optimize import BFGS
    from ase.filters import ExpCellFilter
except ImportError:
    print("Error: ASE is required for this script. Please install it (`pip install ase`).", file=sys.stderr)
    sys.exit(1)

# --- プロジェクトルートを解決し、sys.pathに追加 ---
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp import config as hdnnp_config

# --- ANSIカラーコード ---
RESET = "\033[0m"
BOLD = "\033[1m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"

def log(message, level="INFO"):
    colors = {"INFO": GREEN, "WARN": YELLOW, "ERROR": RED}
    print(f"{colors.get(level, RESET)}[{level}]{RESET} {message}", file=sys.stderr)

def get_geometry_from_atoms(atoms: Atoms) -> Tuple[Dict[str, List[float]], Dict[str, List[float]]]:
    """
    ASE Atomsオブジェクトから原子間距離と結合角を計算する。
    """
    distances = defaultdict(list)
    angles = defaultdict(list)
    symbols = atoms.get_chemical_symbols()
    n_atoms = len(atoms)

    all_dists = atoms.get_all_distances(mic=True)
    for i, j in combinations(range(n_atoms), 2):
        pair_name = "-".join(sorted([symbols[i], symbols[j]]))
        distances[pair_name].append(all_dists[i, j])

    for j in range(n_atoms):
        neighbors = [i for i in range(n_atoms) if i != j]
        if len(neighbors) < 2:
            continue
        for i, k in combinations(neighbors, 2):
            angle = atoms.get_angle(i, j, k, mic=True)
            center_species = symbols[j]
            neighbor_species = sorted([symbols[i], symbols[k]])
            triplet_name = f"{'-'.join(neighbor_species)}-({center_species})"
            angles[triplet_name].append(angle)
    return distances, angles

def score_structure(atoms: Atoms, target_motifs: dict) -> float:
    """
    候補構造がターゲットモチーフをどれだけ含んでいるかに基づいてスコアを計算する。
    原子が近すぎる構造にはペナルティを課す。
    """
    if len(atoms) == 0:
        return 0.0
        
    distances, angles = get_geometry_from_atoms(atoms)
    score = 0.0

    # --- 原子間距離が近すぎる場合にペナルティを追加 ---
    all_dists = atoms.get_all_distances(mic=True)
    symbols = atoms.get_chemical_symbols()
    min_dist_penalty = 0.0
    for i, j in combinations(range(len(atoms)), 2):
        # 共有結合半径の和の85%をしきい値とする
        min_allowed_dist = (covalent_radii[atomic_numbers[symbols[i]]] + covalent_radii[atomic_numbers[symbols[j]]]) * 0.85
        if all_dists[i, j] < min_allowed_dist:
            # 距離が近いほど大きなペナルティ
            min_dist_penalty += 100 * (min_allowed_dist - all_dists[i, j])
    
    if min_dist_penalty > 0:
        log(f"Applying penalty for close atoms: {-min_dist_penalty:.2f}", level="DEBUG")
    score -= min_dist_penalty
    # --- ペナルティ追加ここまで ---

    for motif in target_motifs.get("target_distances", []):
        count = sum(1 for d in distances.get(motif["pair"], []) if motif["range"][0] <= d < motif["range"][1])
        if count > 0: score += motif["score"] * count
    for motif in target_motifs.get("target_angles", []):
        count = sum(1 for a in angles.get(motif["triplet"], []) if motif["range"][0] <= a < motif["range"][1])
        if count > 0: score += motif["score"] * count
        
    return score / len(atoms) if len(atoms) > 0 else 0.0

# ▼▼▼【修正点】候補生成ジェネレータを分離 ▼▼▼
def generate_multi_component_candidates(species_list: List[str]):
    """
    2成分および3成分系の結晶構造テンプレートに基づいて候補構造を生成するジェネレータ。
    """
    lattice_constants = np.linspace(2.5, 6.0, 18)

    if len(species_list) >= 2:
        log("Generating 2-component candidates...", level="DEBUG")
        for (el1, el2), a in product(combinations(species_list, 2), lattice_constants):
            for crystal_type in ['L1_2', 'B2', 'L1_0', 'A15', 'C14', 'C15']:
                stoichiometries = []
                if crystal_type in ['L1_2', 'A15']: stoichiometries = [f'{el1}3{el2}', f'{el2}3{el1}']
                elif crystal_type in ['C14', 'C15']: stoichiometries = [f'{el1}{el2}2', f'{el2}{el1}2']
                elif crystal_type in ['B2', 'L1_0']: stoichiometries = [f'{el1}{el2}']
                
                for stoich in stoichiometries:
                    try:
                        ase_name = 'l10' if crystal_type == 'L1_0' else 'fcc' if crystal_type == 'L1_2' else 'bcc' if crystal_type == 'B2' else crystal_type
                        if crystal_type == 'C14':
                            atoms = bulk(stoich, crystalstructure=ase_name, a=a, c=a*1.633)
                        else:
                            atoms = bulk(stoich, crystalstructure=ase_name, a=a)
                        yield atoms, f"{stoich}_{crystal_type}_a{a:.2f}"
                    except Exception: continue

    if len(species_list) >= 3:
        log("Generating 3-component candidates...", level="DEBUG")
        for (el1, el2, el3), a in product(permutations(species_list, 3), lattice_constants):
            try:
                yield bulk(f'{el1}2{el2}{el3}', 'L2_1', a=a), f"{el1}2{el2}{el3}_L21_a{a:.2f}"
            except Exception: continue
            try:
                yield bulk(f'{el1}{el2}{el3}', 'C1b', a=a), f"{el1}{el2}{el3}_C1b_a{a:.2f}"
            except Exception: continue

def generate_single_component_candidates(species_list: List[str]):
    """
    単成分系の結晶構造テンプレートに基づいて候補構造を生成するジェネレータ。
    """
    crystal_structures = ['fcc', 'bcc', 'hcp', 'sc', 'diamond']
    lattice_constants = np.linspace(2.5, 6.0, 18)

    log("Generating 1-component candidates...", level="DEBUG")
    for crystal, element, a in product(crystal_structures, species_list, lattice_constants):
        try:
            if crystal == 'hcp':
                for ca_ratio in [1.633, 1.5, 1.8]:
                    atoms = bulk(element, 'hcp', a=a, c=a*ca_ratio)
                    yield atoms, f"{element}_{crystal}_a{a:.2f}_c{a*ca_ratio:.2f}"
            else:
                atoms = bulk(element, crystalstructure=crystal, a=a, cubic=True)
                yield atoms, f"{element}_{crystal}_a{a:.2f}"
        except Exception: continue


def get_covalent_radius(symbol: str) -> float:
    try: return covalent_radii[atomic_numbers[symbol]]
    except (KeyError, IndexError): return 1.2

def build_cluster_from_motifs(top_motifs: List[Dict], box_size: float = 20.0, max_atoms: int = 50) -> Tuple[Atoms, str]:
    """
    スコア上位の複数のキーモチーフを順次満たすようにクラスタを生成する。
    """
    log("Building cluster directly from top motifs...", level="INFO")
    if not top_motifs: raise ValueError("Top motifs list is empty.")

    atoms = Atoms(cell=[box_size, box_size, box_size], pbc=True)
    name_parts = []

    # 1. 最初のモチーフ（最高スコア）を配置
    initial_motif = top_motifs[0]
    if initial_motif['type'] == 'distance':
        pair = initial_motif["pair"]; dist = np.mean(initial_motif["range"]); el1, el2 = pair.split('-')
        atoms.extend(Atoms([el1, el2], positions=[(0, 0, 0), (dist, 0, 0)])); name_parts.append(f"{pair}_d{dist:.2f}")
    elif initial_motif['type'] == 'angle':
        triplet_str = initial_motif["triplet"]; angle_deg = np.mean(initial_motif["range"]); angle_rad = np.deg2rad(angle_deg)
        parts = triplet_str.replace('(', '').replace(')', '').split('-'); center_el, neighbor_els = parts[-1], parts[:-1]
        d = np.mean([get_covalent_radius(s) for s in [center_el] + neighbor_els]) * 2
        pos1 = [d, 0, 0]; pos2 = [d * np.cos(angle_rad), d * np.sin(angle_rad), 0]
        atoms.extend(Atoms([neighbor_els[0], center_el, neighbor_els[1]], positions=[pos1, (0, 0, 0), pos2])); name_parts.append(f"{triplet_str}_a{angle_deg:.1f}")

    # 2. 残りのモチーフを貪欲法的に追加
    for motif in top_motifs[1:]:
        if len(atoms) >= max_atoms: break
        added = False
        for _ in range(50):
            if not len(atoms): continue
            anchor_idx = np.random.randint(len(atoms)); anchor_symbol = atoms.get_chemical_symbols()[anchor_idx]
            pos_to_add, new_atom_symbol = None, None
            if motif['type'] == 'distance':
                pair = motif['pair'].split('-')
                if anchor_symbol == pair[0]: new_atom_symbol = pair[1]
                elif anchor_symbol == pair[1]: new_atom_symbol = pair[0]
                else: continue
                dist = np.mean(motif['range']); rand_vec = np.random.randn(3); rand_vec /= np.linalg.norm(rand_vec)
                pos_to_add = atoms.positions[anchor_idx] + rand_vec * dist
            elif motif['type'] == 'angle':
                triplet = motif['triplet'].replace('(', '').replace(')', '').split('-'); center_el, neighbor_els = triplet[-1], triplet[:-1]
                if anchor_symbol != center_el: continue
                neighbors = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s in neighbor_els and i != anchor_idx]
                if not neighbors: continue
                neighbor_idx = random.choice(neighbors)
                new_atom_symbol = next((s for s in neighbor_els if s != atoms.get_chemical_symbols()[neighbor_idx]), neighbor_els[0])
                angle_deg = np.mean(motif['range']); dist = np.mean(motif.get('range', [2.5]))
                v1 = atoms.positions[neighbor_idx] - atoms.positions[anchor_idx]
                v_perp = np.cross(v1, np.random.randn(3)); norm_v_perp = np.linalg.norm(v_perp)
                if norm_v_perp < 1e-6: v_perp = np.cross(v1, [0,0,1]); norm_v_perp = np.linalg.norm(v_perp)
                if norm_v_perp > 1e-6: v_perp /= norm_v_perp
                else: continue
                pos_to_add = atoms.positions[anchor_idx] + dist * (v1 / np.linalg.norm(v1) * np.cos(np.deg2rad(angle_deg)) + v_perp * np.sin(np.deg2rad(angle_deg)))
            if pos_to_add is not None and new_atom_symbol is not None:
                min_dist_allowed = 0.8 * (get_covalent_radius(new_atom_symbol) + get_covalent_radius(anchor_symbol))
                if not any(np.linalg.norm(pos_to_add - p) < min_dist_allowed for p in atoms.positions):
                    atoms.append(new_atom_symbol); atoms.positions[-1] = pos_to_add; added = True; break
        if added: name_parts.append(motif.get('pair', motif.get('triplet')))
    name = "cluster_from_" + "_".join(name_parts[:3]).replace('(','').replace(')','')
    return atoms, name

def main():
    parser = argparse.ArgumentParser(description="Design surrogate structures to match key motifs.")
    parser.add_argument('--checkpoint-dir', '-c', type=Path, required=True, help="Path to the experiment's checkpoint directory containing key_motifs.json.")
    args = parser.parse_args()

    key_motifs_path = args.checkpoint_dir / "key_motifs.json"
    output_dir = args.checkpoint_dir / "dft_candidates"
    output_dir.mkdir(parents=True, exist_ok=True)
    if not key_motifs_path.exists(): sys.exit(log(f"Error: key_motifs.json not found in '{args.checkpoint_dir}'. Please run extract_key_motifs.py first.", level="ERROR"))
    with open(key_motifs_path, 'r') as f: target_motifs = json.load(f)
    with open(args.checkpoint_dir / "config_used.json", 'r') as f: config_data = json.load(f)
    SPECIES = config_data.get('SPECIES', [])
    if not SPECIES: sys.exit(log("Error: SPECIES not defined in config_used.json.", level="ERROR"))

    log("Starting surrogate structure design and search...")
    
    # ▼▼▼【修正点】探索ロジックを多成分系優先に変更 ▼▼▼

    best_template_structure, best_template_score, best_template_name = None, -1.0, ""

    # --- ステップ1: まず多成分系のテンプレート候補を探索 ---
    log("Step 1: Searching multi-component crystal templates...", "INFO")
    multi_component_generator = generate_multi_component_candidates(SPECIES)
    for atoms, name in tqdm(multi_component_generator, desc="Scoring multi-component templates"):
        try:
            atoms.calc = LennardJones()
            uf = ExpCellFilter(atoms)
            opt = BFGS(uf, logfile=None)
            opt.run(fmax=1.0, steps=15)
        except Exception as e:
            log(f"Pre-relaxation failed for {name}: {e}", level="WARN")
        
        score = score_structure(atoms, target_motifs)
        if score > best_template_score:
            best_template_score = score; best_template_structure = atoms; best_template_name = name
    
    log(f"Best score from multi-component templates: {best_template_score:.4f} ({best_template_name})", "INFO")

    # --- ステップ2: キーモチーフから直接クラスタを生成し、スコアを比較 ---
    log("Step 2: Building and scoring a direct cluster from key motifs...", "INFO")
    best_cluster_structure, best_cluster_score, best_cluster_name = None, -1.0, ""
    all_motifs = target_motifs.get("target_distances", []) + target_motifs.get("target_angles", [])
    if not all_motifs:
        log("No key motifs found. Cannot generate a cluster.", level="WARN")
    else:
        all_motifs.sort(key=lambda x: x.get("score", 0), reverse=True)
        try:
            cluster_structure, cluster_name = build_cluster_from_motifs(all_motifs[:10], max_atoms=30)
            
            try:
                cluster_structure.calc = LennardJones()
                opt = BFGS(cluster_structure, logfile=None)
                opt.run(fmax=1.0, steps=20)
            except Exception as e:
                log(f"Pre-relaxation failed for cluster {cluster_name}: {e}", level="WARN")
            
            cluster_score = score_structure(cluster_structure, target_motifs)
            log(f"Score for directly built cluster '{cluster_name}': {cluster_score:.4f}")
            best_cluster_structure, best_cluster_score, best_cluster_name = cluster_structure, cluster_score, cluster_name
        except Exception as e:
            log(f"Failed to build cluster directly: {e}", level="ERROR")

    # --- ステップ3: 最終的な構造の選択ロジックを修正 ---
    log("Step 3: Selecting the best candidate structure...", "INFO")

    # クラスタのスコアが正であり、テンプレート構造のスコアを上回っていればクラスタを優先
    if best_cluster_score > 0 and best_cluster_score >= best_template_score:
        log("Directly built cluster is the best candidate and is selected.", level="INFO")
        best_structure, best_name, best_score = best_cluster_structure, best_cluster_name, best_cluster_score
    # そうでなければ、これまでに見つかった最高のテンプレート構造を選択
    elif best_template_score > 0:
        log("Best structure found from multi-component templates.", level="INFO")
        best_structure, best_name, best_score = best_template_structure, best_template_name, best_template_score
    # 多成分系からもクラスタからも良い構造が見つからなかった場合、最後の手段として単成分系を探索
    else:
        log("No suitable multi-component or cluster structure found. Falling back to single-component search.", level="WARN")
        single_component_generator = generate_single_component_candidates(SPECIES)
        for atoms, name in tqdm(single_component_generator, desc="Scoring single-component templates"):
            try:
                atoms.calc = LennardJones()
                uf = ExpCellFilter(atoms)
                opt = BFGS(uf, logfile=None)
                opt.run(fmax=1.0, steps=15)
            except Exception as e:
                log(f"Pre-relaxation failed for {name}: {e}", level="WARN")

            score = score_structure(atoms, target_motifs)
            if score > best_template_score:
                best_template_score = score; best_template_structure = atoms; best_template_name = name
        
        if best_template_score > 0:
             log("Best structure found from single-component templates as a fallback.", level="INFO")
             best_structure, best_name, best_score = best_template_structure, best_template_name, best_template_score
        else:
            best_structure = None

    if best_structure is None:
        log("No suitable surrogate structure could be generated.", level="ERROR"); sys.exit(1)

    log(f"Best structure found: '{best_name}' with score {best_score:.4f}")
    output_poscar_path = output_dir / f"best_surrogate_{best_name}.poscar"
    
    try:
        write(output_poscar_path, best_structure, format='vasp', vasp5=True, sort=True)
        log(f"Saved best surrogate structure to: {output_poscar_path}")
        print(f"\n>>>> Next Action: Please perform DFT relaxation (e.g., ISIF=2) on:\n{output_poscar_path.resolve()}\n")
    except Exception as e:
        log(f"Error saving POSCAR file: {e}", level="ERROR")

if __name__ == '__main__':
    main()