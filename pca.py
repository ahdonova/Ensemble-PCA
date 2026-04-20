"""
RMSD-based conformational population analysis of a PDB ensemble.

Align all structures on a user-defined alignment region, then cluster and
visualise the mobile (analysis) region.

Usage
python pca.py \
    --pdb_dir   /path/to/pdbs \
    --align_range  1 49 \
    --mobile       50 75 \
    --chain     A \
    --out_dir   ./results

Arguments
--pdb_dir        Directory containing *.pdb files (flat layout).
--align_range    Start and end residue numbers used for structural alignment
                 (e.g. the stable scaffold region).
--mobile         Start and end residue numbers of the mobile / analysis region
                 (inclusive). RMSD is computed here after alignment.
--chain          Chain ID (default: A).
--out_dir        Output directory (created if absent). Default: ./results
--atoms          Atom selection for RMSD/alignment:
                   backbone (default) | calpha | heavy
--n_states       Expected number of conformational states (default: 2).
                 The script auto-detects the optimal number and warns if it
                 differs from this value.
--prefix         Optional filename prefix for all output files.

Additional arguments (--compare mode)
--compare        Flag: activates multi-group comparison mode.
--groups         2–4 directories, one per source group.
--labels         Short label for each group (same order as --groups).

Outputs
  pca_scatter.png            PCA of RMSD distances, coloured by cluster.
  cluster_report.txt         Population percentages, medoid filenames,
                             within-cluster RMSD statistics, and PC1 extremes.
  cluster_<N>_medoid.pdb     One representative PDB per cluster.
  pc1_neg_1st.pdb            Structure with the most negative PC1 score.
  pc1_neg_2nd.pdb            Structure with the second-most negative PC1 score.
  pc1_pos_1st.pdb            Structure with the most positive PC1 score.
  pc1_pos_2nd.pdb            Structure with the second-most positive PC1 score.
  pc2_neg_1st.pdb            Structure with the most negative PC2 score.
  pc2_neg_2nd.pdb            Structure with the second-most negative PC2 score.
  pc2_pos_1st.pdb            Structure with the most positive PC2 score.
  pc2_pos_2nd.pdb            Structure with the second-most positive PC2 score.

Additional outputs (--compare mode)
  joint_pca_scatter.png           PC1 vs PC2 side-by-side panels per group: colour = cluster
  comparison_report.txt           Per-group population breakdown across joint clusters + statistical summary.
  
**Code adapted from FastConformation PCA analyis. Anthropic's Claude used for debugging and coding support.**
"""
  
import os
import sys
import glob
import argparse
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster, cophenet
from sklearn.decomposition import PCA

#MDanalysis
try:
    import MDAnalysis as mda
    from MDAnalysis.analysis import align
except ImportError:
    sys.exit(
        "MDAnalysis is not installed."
    )

warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Argument parsing
def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "RMSD-based conformational population analysis of a PDB ensemble. "
            "Run without --compare for single-dataset mode; add --compare, "
            "--groups, and --labels for multi-group comparison mode."
        )
    )
    p.add_argument("--align_range", required=True, nargs=2, type=int,
                   metavar=("START", "END"),
                   help="Residue range used for structural alignment (stable scaffold).")
    p.add_argument("--mobile", required=True, nargs=2, type=int,
                   metavar=("START", "END"),
                   help="Residue range of the mobile / analysis region (inclusive).")
    p.add_argument("--chain",   default="A",
                   help="Chain ID (default: A).")
    p.add_argument("--out_dir", default="./results",
                   help="Output directory (default: ./results).")
    p.add_argument("--atoms",   default="backbone",
                   choices=["backbone", "calpha", "heavy"],
                   help="Atom set for alignment and RMSD (default: backbone).")
    p.add_argument("--n_states", default=2, type=int,
                   help="Expected number of conformational states (default: 2).")
    p.add_argument("--prefix",  default="",
                   help="Optional filename prefix.")

    p.add_argument("--pdb_dir", default=None,
                   help="[Single mode] Directory containing .pdb files.")
    p.add_argument("--compare", action="store_true",
                   help="Activate multi-group comparison mode.")
    p.add_argument("--groups", nargs="+", default=None,
                   help="[Compare mode] 2–4 directories, one per source group.")
    p.add_argument("--labels", nargs="+", default=None,
                   help="[Compare mode] Short label per group (same order as --groups).")

    args = p.parse_args()

    if args.compare:
        if not args.groups or not args.labels:
            p.error("--compare requires both --groups and --labels.")
        if len(args.groups) != len(args.labels):
            p.error("--groups and --labels must have the same number of entries.")
        if not (2 <= len(args.groups) <= 4):
            p.error("--compare supports 2–4 groups.")
    else:
        if not args.pdb_dir:
            p.error("Single-dataset mode requires --pdb_dir.")

    return args

#atom selection helpers
ATOM_KEYWORDS = {
    "backbone": "backbone",    # N, CA, C, O
    "calpha":   "name CA",
    "heavy":    "not name H*",
}

def _sel(chain, start, end, atom_kw):
    """MDAnalysis selection string for a residue range on a chain."""
    # Try segid first; fall back to chainID for common PDB conventions.
    return f"(segid {chain} or chainID {chain}) and resnum {start}:{end} and {atom_kw}"

def mobile_sel(chain, start, end, atom_kw):
    return _sel(chain, start, end, atom_kw)

def align_sel(chain, start, end, atom_kw):
    return _sel(chain, start, end, atom_kw)


#Load structures
def load_universes(pdb_dir):
    """Return sorted list of (basename, MDAnalysis.Universe) tuples."""
    pdbs = sorted(glob.glob(os.path.join(pdb_dir, "*.pdb")))
    if not pdbs:
        sys.exit(f"[ERROR] No .pdb files found in {pdb_dir}")
    print(f"[INFO] Found {len(pdbs)} PDB files in {pdb_dir}.")
    universes = []
    for path in pdbs:
        try:
            u = mda.Universe(path)
            universes.append((os.path.basename(path), u))
        except Exception as e:
            print(f"[WARN] Skipping {path}: {e}")
    if len(universes) < 2:
        sys.exit("[ERROR] Need at least 2 valid structures.")
    return universes


def validate_selection(universes, sel_str, label):
    """
    Verify every structure has the same non-zero atom count for sel_str.
    Returns (expected_count, set_of_valid_basenames).
    """
    counts = {}
    for fname, u in universes:
        counts[fname] = len(u.select_atoms(sel_str))

    ref_count = next(iter(counts.values()))
    if ref_count == 0:
        sys.exit(
            f"[ERROR] Selection '{sel_str}' returned 0 atoms in the first structure.\n"
            f"        Check --chain, --align_range / --mobile, and --atoms."
        )

    ok = {f for f, c in counts.items() if c == ref_count}
    bad = {f: c for f, c in counts.items() if c != ref_count}
    if bad:
        print(f"[WARN] Atom-count mismatch in '{label}' selection "
              f"(expected {ref_count}):")
        for f, c in bad.items():
            print(f"       {f}: {c} atoms")
    print(f"[INFO] '{label}' selection: {ref_count} atoms × {len(ok)} structures.")
    return ref_count, ok


#alignment and pairwise RMSD
def compute_rmsd_matrix(universes, mob_sel_str, aln_sel_str):
    """
    1. Align every structure onto the first structure using aln_sel_str
       (the stable scaffold / alignment range).
    2. Compute the full pairwise RMSD matrix on mob_sel_str (the mobile region)
       using the Kabsch-rotated coordinates.

    Returns:
        rmsd_matrix  : (N, N) float32 array
        mobile_coords: list of (n_atoms, 3) aligned coordinate arrays
    """
    n = len(universes)
    print(f"[INFO] Aligning {n} structures on alignment range …")

    ref_fname, ref_u = universes[0]
    ref_aln  = ref_u.select_atoms(aln_sel_str)
    ref_mob  = ref_u.select_atoms(mob_sel_str)

    # Centre reference alignment selection
    ref_aln_pos = ref_aln.positions - ref_aln.center_of_mass()
    ref_mob_pos = ref_mob.positions - ref_aln.center_of_mass()

    mobile_coords = []   # aligned mobile-region coords for each structure

    for i, (fname, u) in enumerate(universes):
        aln_ag = u.select_atoms(aln_sel_str)
        mob_ag = u.select_atoms(mob_sel_str)

        aln_com = aln_ag.center_of_mass()
        aln_pos = aln_ag.positions - aln_com
        mob_pos = mob_ag.positions - aln_com

        try:
            R, _ = align.rotation_matrix(aln_pos, ref_aln_pos)
            aligned_mob = mob_pos @ R.T + ref_aln.center_of_mass()
        except Exception as e:
            print(f"[WARN] Alignment failed for {fname}: {e}. Using raw coords.")
            aligned_mob = mob_ag.positions.copy()

        mobile_coords.append(aligned_mob)

        if (i + 1) % 50 == 0 or (i + 1) == n:
            print(f"       aligned {i+1}/{n}", end="\r")

    print()

    # Pairwise RMSD on aligned mobile-region coordinates
    print("[INFO] Computing pairwise RMSD matrix …")
    rmsd_matrix = np.zeros((n, n), dtype=np.float32)

    for i in range(n):
        for j in range(i + 1, n):
            diff = mobile_coords[i] - mobile_coords[j]
            val  = float(np.sqrt((diff ** 2).sum(axis=1).mean()))
            rmsd_matrix[i, j] = val
            rmsd_matrix[j, i] = val

        if (i + 1) % 50 == 0 or (i + 1) == n:
            print(f"       row {i+1}/{n}", end="\r")

    print()
    return rmsd_matrix, mobile_coords


# hierarchical clustering
def cluster_rmsd(rmsd_matrix, n_expected, out_dir, prefix):
    """
    Average-linkage hierarchical clustering on the condensed RMSD matrix.
    Auto-cut heuristic: largest gap between successive merge distances.

    Returns: labels (1-based, len=N), Z (linkage), n_clusters (int),
             cophenetic_r (float), auto_cut (float)
    """
    condensed = squareform(rmsd_matrix, checks=False)
    Z = linkage(condensed, method="average")

    cophenetic_r, _ = cophenet(Z, condensed)
    print(f"[INFO] Cophenetic correlation: {cophenetic_r:.4f}  (>0.7 is good)")

    merge_dists = Z[:, 2]
    gaps        = np.diff(merge_dists)
    cut_idx     = int(np.argmax(gaps))
    auto_cut    = (merge_dists[cut_idx] + merge_dists[cut_idx + 1]) / 2.0

    labels_auto = fcluster(Z, t=auto_cut, criterion="distance")
    n_auto      = int(len(np.unique(labels_auto)))

    print(f"[INFO] Auto-detected clusters : {n_auto}")
    print(f"[INFO] User-expected clusters : {n_expected}")
    if n_auto != n_expected:
        print(f"[WARN] Data suggest {n_auto} state(s), not {n_expected}.")

    labels = labels_auto

    return labels, Z, n_auto, cophenetic_r, auto_cut



#PCA scatter (single dataset)

CLUSTER_COLOURS = [
    "#3274A1", "#E1812C", "#3A923A", "#C03D3E",
    "#9372B2", "#845B53", "#D684BD", "#7F7F7F",
]


def plot_pca_single(rmsd_matrix, labels, out_dir, prefix):
    """
    Classical MDS / PCA on the RMSD distance matrix.
    Plots PC1 vs PC2, coloured by cluster, with centroid markers.
    """
    coords, ev = _rmsd_pca(rmsd_matrix)

    unique_labels = np.unique(labels)
    clr = {lbl: CLUSTER_COLOURS[i % len(CLUSTER_COLOURS)]
           for i, lbl in enumerate(unique_labels)}

    fig, ax = plt.subplots(figsize=(7, 6))
    for lbl in unique_labels:
        mask = labels == lbl
        col  = clr[lbl]
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=[col], s=40, alpha=0.75,
                   edgecolors="none", zorder=4,
                   label=f"Cluster {lbl}  (n={mask.sum()},  "
                         f"{100*mask.sum()/len(labels):.1f}%)")
        cx, cy = coords[mask, 0].mean(), coords[mask, 1].mean()
        ax.scatter(cx, cy, s=160, color=col, marker="X",
                   edgecolors="white", linewidths=1.5, zorder=6)
        ax.annotate(f"Cl.{lbl}", xy=(cx, cy), xytext=(9, 9),
                    textcoords="offset points",
                    fontsize=8, fontweight="bold", color=col,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white",
                              ec=col, alpha=0.82, lw=0.9), zorder=8)

    ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}% var)", fontsize=10)
    ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}% var)", fontsize=10)
    ax.set_title("PCA of RMSD distance matrix — mobile region\n"
                 "(X = cluster centroid)", fontsize=11)
    ax.legend(fontsize=8, framealpha=0.9)
    ax.grid(True, lw=0.35, alpha=0.35)
    fig.tight_layout()
    path = os.path.join(out_dir, f"{prefix}pca_scatter.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[INFO] PCA scatter → {path}")
    return coords, ev

# Medoid extraction
def find_medoid(indices, rmsd_matrix):
    """Index (into the full array) with lowest mean RMSD to all other cluster members."""
    sub        = rmsd_matrix[np.ix_(indices, indices)]
    mean_dists = sub.mean(axis=1)
    return indices[int(np.argmin(mean_dists))]

def save_medoids(universes, labels, rmsd_matrix, out_dir, prefix):
    """Write one representative PDB per cluster. Returns {label: (path, src_fname)}."""
    medoid_files = {}
    for lbl in np.unique(labels):
        idx     = np.where(labels == lbl)[0]
        med_idx = find_medoid(idx, rmsd_matrix)
        fname, u = universes[med_idx]
        out_path = os.path.join(out_dir, f"{prefix}cluster_{lbl}_medoid.pdb")
        with mda.Writer(out_path, u.atoms.n_atoms) as W:
            W.write(u.atoms)
        medoid_files[lbl] = (out_path, fname)
        print(f"[INFO] Cluster {lbl} medoid ({fname}) → {out_path}")
    return medoid_files

# PC1 / PC2 extremes
def save_pc_extremes(universes, pca_coords, out_dir, prefix, n=2):
    """
    Save the n structures furthest in each direction along PC1 and PC2
    (the two principal components of greatest variation).

    Outputs (with n=2, the default) — 8 PDB files total:
        <prefix>pc1_neg_1st.pdb   — most negative PC1
        <prefix>pc1_neg_2nd.pdb   — second-most negative PC1
        <prefix>pc1_pos_1st.pdb   — most positive PC1
        <prefix>pc1_pos_2nd.pdb   — second-most positive PC1
        <prefix>pc2_neg_1st.pdb   — most negative PC2
        <prefix>pc2_neg_2nd.pdb   — second-most negative PC2
        <prefix>pc2_pos_1st.pdb   — most positive PC2
        <prefix>pc2_pos_2nd.pdb   — second-most positive PC2

    Returns a dict keyed by ('pc1'|'pc2', 'negative'|'positive'), each a list
    of (rank, pc_score, src_filename, out_path) tuples (rank is 1-based).
    """
    results = {}

    for pc_idx, pc_label in enumerate(["pc1", "pc2"]):
        scores = pca_coords[:, pc_idx]
        order  = np.argsort(scores)          # ascending: most negative first

        neg_indices = order[:n]              # n most-negative
        pos_indices = order[-n:][::-1]       # n most-positive (largest first)

        for direction, indices in [("negative", neg_indices), ("positive", pos_indices)]:
            key = (pc_label, direction)
            results[key] = []
            for rank, idx in enumerate(indices, start=1):
                fname, u = universes[idx]
                suffix = "st" if rank == 1 else "nd" if rank == 2 else "th"
                out_path = os.path.join(
                    out_dir,
                    f"{prefix}{pc_label}_{'neg' if direction=='negative' else 'pos'}_{rank}{suffix}.pdb"
                )
                with mda.Writer(out_path, u.atoms.n_atoms) as W:
                    W.write(u.atoms)
                results[key].append((rank, float(scores[idx]), fname, out_path))
                print(f"[INFO] {pc_label.upper()} extreme ({direction} #{rank}): "
                      f"{fname}  {pc_label.upper()}={scores[idx]:.4f}  → {out_path}")

    return results


#cluster report
def write_single_report(universes, labels, rmsd_matrix, medoid_files,
                        n_clusters, cophenetic_r, pca_ev,
                        mobile_start, mobile_end,
                        align_start, align_end,
                        chain, atoms, auto_n, n_expected,
                        out_dir, prefix,
                        pc1_extremes=None):

    n_total    = len(labels)
    report_path = os.path.join(out_dir, f"{prefix}cluster_report.txt")

    with open(report_path, "w") as f:
        def w(line=""):
            f.write(line + "\n")

        w("=" * 68)
        w("  CONFORMATIONAL POPULATION ANALYSIS — CLUSTER REPORT")
        w("=" * 68)
        w()
        w("  SETTINGS")
        w(f"    Chain              : {chain}")
        w(f"    Alignment range    : residues {align_start}–{align_end}")
        w(f"    Mobile region      : residues {mobile_start}–{mobile_end}")
        w(f"    Atom selection     : {atoms}")
        w(f"    Clustering         : average-linkage hierarchical, auto-cut")
        w(f"    Total structures   : {n_total}")
        w()
        w("  QUALITY")
        w(f"    Cophenetic correlation : {cophenetic_r:.4f}  (>0.7 is good)")
        w(f"    PCA PC1 variance       : {pca_ev[0]*100:.1f}%")
        w(f"    PCA PC2 variance       : {pca_ev[1]*100:.1f}%")
        w(f"    PC1 + PC2              : {(pca_ev[0]+pca_ev[1])*100:.1f}%")
        w()
        w("  CLUSTERING RESULT")
        w(f"    Auto-detected clusters : {auto_n}")
        w(f"    User-expected clusters : {n_expected}")
        if auto_n != n_expected:
            w(f"    *** MISMATCH — data suggest {auto_n} state(s), "
              f"not {n_expected}. ***")
        w()
        w("  POPULATIONS")
        col_head = (f"    {'Cluster':>10}  {'N':>6}  {'%':>7}  "
                    f"{'Mean intra-RMSD (Å)':>22}  Medoid file")
        w(col_head)
        w("    " + "-" * 68)

        for lbl in sorted(np.unique(labels)):
            idx  = np.where(labels == lbl)[0]
            n_cl = len(idx)
            pct  = 100.0 * n_cl / n_total
            sub  = rmsd_matrix[np.ix_(idx, idx)]
            intra = (sub[np.triu_indices(len(idx), k=1)].mean()
                     if len(idx) > 1 else 0.0)
            med_fname = os.path.basename(medoid_files[lbl][0])
            w(f"    {lbl:>10}  {n_cl:>6}  {pct:>6.1f}%  "
              f"{intra:>22.3f}  {med_fname}")

        global_mean = rmsd_matrix[rmsd_matrix > 0].mean()
        w()
        w(f"    Global mean pairwise RMSD : {global_mean:.3f} Å")
        w()

        if pc1_extremes is not None:
            w("  PC EXTREME STRUCTURES  (structures furthest along each principal component)")
            for pc_label in ["pc1", "pc2"]:
                w()
                w(f"    {pc_label.upper()}")
                w(f"    {'Direction':>12}  {'Rank':>6}  {'Score':>10}  Source file  ->  Output file")
                w("    " + "-" * 78)
                for direction in ["negative", "positive"]:
                    for rank, score, src, out_path in pc1_extremes.get((pc_label, direction), []):
                        w(f"    {direction:>12}  {rank:>6}  {score:>10.4f}  {src}  ->  {os.path.basename(out_path)}")
            w()

        w("  PER-STRUCTURE ASSIGNMENTS")
        w(f"    {'Structure file':>40}  {'Cluster':>8}")
        w("    " + "-" * 52)
        for i, (fname, _) in enumerate(universes):
            w(f"    {fname:>40}  {labels[i]:>8}")
        w()
        w("=" * 68)

    print(f"[INFO] Cluster report → {report_path}")

#MAIN -- single dataset mode
def run_single(args):
    os.makedirs(args.out_dir, exist_ok=True)
    prefix = (args.prefix + "_") if args.prefix else ""

    mobile_start, mobile_end = args.mobile
    align_start,  align_end  = args.align_range
    chain   = args.chain
    atom_kw = ATOM_KEYWORDS[args.atoms]

    mob_sel_str = mobile_sel(chain, mobile_start, mobile_end, atom_kw)
    aln_sel_str = align_sel(chain,  align_start,  align_end,  atom_kw)

    print(f"[INFO] Alignment selection : {aln_sel_str}")
    print(f"[INFO] Mobile selection    : {mob_sel_str}")

    universes = load_universes(args.pdb_dir)

    _, ok_mob = validate_selection(universes, mob_sel_str, "mobile")
    _, ok_aln = validate_selection(universes, aln_sel_str, "alignment")
    ok_both   = ok_mob & ok_aln

    if len(ok_both) < len(universes):
        n_excl    = len(universes) - len(ok_both)
        print(f"[WARN] Excluding {n_excl} structure(s) with mismatched atom counts.")
        universes = [(f, u) for f, u in universes if f in ok_both]

    if len(universes) < 2:
        sys.exit("[ERROR] Fewer than 2 valid structures remain after validation.")

    rmsd_matrix, _ = compute_rmsd_matrix(universes, mob_sel_str, aln_sel_str)

    np.save(os.path.join(args.out_dir, f"{prefix}rmsd_matrix.npy"), rmsd_matrix)
    _print_rmsd_stats(rmsd_matrix)

    labels, Z, auto_n, cophenetic_r, _ = cluster_rmsd(
        rmsd_matrix, args.n_states, args.out_dir, prefix
    )

    coords, ev = plot_pca_single(rmsd_matrix, labels, args.out_dir, prefix)
    medoid_files = save_medoids(universes, labels, rmsd_matrix,
                                args.out_dir, prefix)

    print("\n[INFO] Saving PC1 / PC2 extreme structures …")
    pc1_extremes = save_pc_extremes(universes, coords, args.out_dir, prefix)

    write_single_report(
        universes, labels, rmsd_matrix, medoid_files,
        auto_n, cophenetic_r, ev,
        mobile_start, mobile_end, align_start, align_end,
        chain, args.atoms, auto_n, args.n_states,
        args.out_dir, prefix,
        pc1_extremes=pc1_extremes,
    )
    print(f"\n[DONE] All outputs written to: {args.out_dir}")

#multigroup load & merge
def load_groups(group_dirs, group_labels):
    """
    Load PDB files from each group directory.
    Returns:
        all_universes : list of (basename, Universe) — combined, ordered by group
        group_ids     : np.int array, 0-based group index per structure
    """
    all_universes = []
    group_ids     = []

    for g_idx, (gdir, glabel) in enumerate(zip(group_dirs, group_labels)):
        print(f"\n[INFO] Loading group '{glabel}' from {gdir}")
        pdbs = sorted(glob.glob(os.path.join(gdir, "*.pdb")))
        if not pdbs:
            sys.exit(f"[ERROR] No .pdb files found in {gdir}")
        loaded = 0
        for path in pdbs:
            try:
                u = mda.Universe(path)
                all_universes.append((os.path.basename(path), u))
                group_ids.append(g_idx)
                loaded += 1
            except Exception as e:
                print(f"[WARN] Skipping {path}: {e}")
        print(f"[INFO] Loaded {loaded} structures from '{glabel}'.")

    return all_universes, np.array(group_ids, dtype=int)



#join PCA scatter (compare mode)
GROUP_COLOURS = ["#3274A1", "#E1812C", "#3A923A", "#C03D3E"]

def _rmsd_pca(rmsd_matrix, n_components=10):
    """Classical MDS: double-centre D², run PCA, return (coords, ev_ratio)."""
    n  = rmsd_matrix.shape[0]
    D2 = rmsd_matrix.astype(float) ** 2
    J  = np.eye(n) - np.ones((n, n)) / n
    B  = -0.5 * J @ D2 @ J
    pca    = PCA(n_components=min(n, n_components))
    coords = pca.fit_transform(B)
    return coords, pca.explained_variance_ratio_

def plot_joint_pca(rmsd_matrix, cluster_labels, group_ids,
                   group_labels, out_dir, prefix):
    """
    Joint PCA: one panel per group with identical axes, cluster colour,
    centroid X marker, and population bar-chart inset.
    """
    from matplotlib.patches import Patch

    coords, ev      = _rmsd_pca(rmsd_matrix)
    unique_clusters = np.unique(cluster_labels)
    unique_groups   = np.unique(group_ids)
    n_groups        = len(unique_groups)

    clr  = {c: CLUSTER_COLOURS[i % len(CLUSTER_COLOURS)]
            for i, c in enumerate(unique_clusters)}
    gcol = {g: GROUP_COLOURS[g % len(GROUP_COLOURS)]
            for g in unique_groups}

    xpad = (coords[:, 0].max() - coords[:, 0].min()) * 0.14
    ypad = (coords[:, 1].max() - coords[:, 1].min()) * 0.14
    xlim = (coords[:, 0].min() - xpad, coords[:, 0].max() + xpad)
    ylim = (coords[:, 1].min() - ypad, coords[:, 1].max() + ypad)

    fig, axes = plt.subplots(1, n_groups,
                             figsize=(6.5 * n_groups, 6), sharey=True)
    if n_groups == 1:
        axes = [axes]

    for panel_idx, g in enumerate(unique_groups):
        ax     = axes[panel_idx]
        mask_g = group_ids == g
        n_g    = int(mask_g.sum())

        for c in unique_clusters:
            mask_gc = mask_g & (cluster_labels == c)
            pts     = coords[mask_gc, :2]
            col     = clr[c]
            if len(pts) == 0:
                continue
            ax.scatter(pts[:, 0], pts[:, 1],
                       s=30, color=col, alpha=0.6,
                       edgecolors="none", zorder=4)
            if len(pts) >= 1:
                cx, cy = pts.mean(axis=0)
                ax.scatter(cx, cy, s=140, color=col, zorder=6,
                           edgecolors="white", linewidths=1.5, marker="X")
                ax.annotate(
                    f"Cl.{c}",
                    xy=(cx, cy), xytext=(9, 9),
                    textcoords="offset points",
                    fontsize=8, fontweight="bold", color=col,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white",
                              ec=col, alpha=0.82, lw=0.9),
                    zorder=8,
                )

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}% var)", fontsize=9)
        if panel_idx == 0:
            ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}% var)", fontsize=9)
        ax.set_title(f"{group_labels[g]}  (n={n_g})",
                     fontsize=11, fontweight="bold", color=gcol[g])
        ax.grid(True, lw=0.35, alpha=0.35)
        ax.tick_params(labelsize=8)

        # Population bar-chart inset
        inset = ax.inset_axes([0.68, 0.70, 0.30, 0.28])
        bar_x = np.arange(len(unique_clusters))
        bar_h = [100.0 * ((cluster_labels == c) & mask_g).sum() / n_g
                 if n_g > 0 else 0.0 for c in unique_clusters]
        inset.bar(bar_x, bar_h, color=[clr[c] for c in unique_clusters],
                  width=0.6, zorder=3)
        inset.set_xticks(bar_x)
        inset.set_xticklabels([f"Cl.{c}" for c in unique_clusters],
                              fontsize=6.5)
        inset.set_ylabel("%", fontsize=6.5)
        inset.set_ylim(0, 115)
        inset.tick_params(axis="y", labelsize=6)
        inset.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda v, _: f"{v:.0f}"))
        inset.grid(axis="y", lw=0.3, alpha=0.5)
        inset.set_facecolor("white")
        inset.patch.set_alpha(0.85)
        for v, x in zip(bar_h, bar_x):
            inset.text(x, v + 3, f"{v:.0f}%", ha="center",
                       fontsize=5.5, color="#333333")

    legend_handles = [
        Patch(facecolor=clr[c], edgecolor=clr[c], alpha=0.7,
              label=f"Cluster {c}  (X = centroid)")
        for c in unique_clusters
    ]
    fig.legend(handles=legend_handles, loc="lower center",
               ncol=len(unique_clusters), fontsize=8, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(
        "Joint PCA — mobile region conformational space\n"
        "Axes identical across panels — positions are directly comparable",
        fontsize=11, y=1.01,
    )
    fig.tight_layout()
    scatter_path = os.path.join(out_dir, f"{prefix}joint_pca_scatter.png")
    fig.savefig(scatter_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Joint PCA scatter → {scatter_path}")

    return coords, ev



#comparison report
def write_comparison_report(all_universes, group_ids, group_labels,
                             cluster_labels, rmsd_matrix,
                             pca_ev,
                             mobile_start, mobile_end,
                             align_start, align_end,
                             chain, atoms,
                             auto_n, n_expected,
                             out_dir, prefix):

    n_total       = len(cluster_labels)
    unique_groups = np.unique(group_ids)
    unique_clust  = np.unique(cluster_labels)

    #comparison_report.txt 
    rep_path = os.path.join(out_dir, f"{prefix}comparison_report.txt")
    with open(rep_path, "w") as f:
        def w(line=""):
            f.write(line + "\n")

        w("=" * 72)
        w("  MULTI-GROUP CONFORMATIONAL COMPARISON REPORT")
        w("=" * 72)
        w()
        w("  SETTINGS")
        w(f"    Chain              : {chain}")
        w(f"    Alignment range    : residues {align_start}–{align_end}")
        w(f"    Mobile region      : residues {mobile_start}–{mobile_end}")
        w(f"    Atom selection     : {atoms}")
        w(f"    Clustering         : average-linkage hierarchical, auto-cut")
        w(f"    Auto-detected clusters : {auto_n}")
        w(f"    User-expected clusters : {n_expected}")
        if auto_n != n_expected:
            w(f"    *** MISMATCH — data suggest {auto_n} state(s), not {n_expected}. ***")
        w(f"    Total structures   : {n_total}")
        w()

        w("  GROUP SIZES")
        for g in unique_groups:
            n_g = int(np.sum(group_ids == g))
            w(f"    {group_labels[g]:>20} : {n_g:>5} structures  "
              f"({100*n_g/n_total:.1f}%)")
        w()

        w("  POPULATION BREAKDOWN  (rows = groups, columns = clusters)")
        w()
        header = (f"    {'Group':>20} |" +
                  "".join(f"  Cl.{c:>2} (%)" for c in unique_clust) +
                  "  | Total")
        w(header)
        w("    " + "-" * (len(header) - 4))
        for g in unique_groups:
            mask_g = group_ids == g
            n_g    = int(mask_g.sum())
            row    = f"    {group_labels[g]:>20} |"
            for c in unique_clust:
                n_gc = int(((cluster_labels == c) & mask_g).sum())
                pct  = 100.0 * n_gc / n_g if n_g > 0 else 0.0
                row += f"  {n_gc:>4} ({pct:>4.1f}%)"
            row += f"  | {n_g}"
            w(row)
        w()

        w("  INTER-GROUP MEAN RMSD (Å)")
        hdr = (f"    {'':>20} |" +
               "".join(f"  {group_labels[g2]:>12}" for g2 in unique_groups))
        w(hdr)
        w("    " + "-" * len(hdr))
        for g1 in unique_groups:
            idx1 = np.where(group_ids == g1)[0]
            row  = f"    {group_labels[g1]:>20} |"
            for g2 in unique_groups:
                idx2 = np.where(group_ids == g2)[0]
                sub  = rmsd_matrix[np.ix_(idx1, idx2)]
                if g1 == g2:
                    vals   = sub[~np.eye(len(idx1), dtype=bool)]
                    mean_r = vals.mean() if len(vals) > 0 else 0.0
                else:
                    mean_r = sub.mean()
                row += f"  {mean_r:>12.3f}"
            w(row)
        w()

        w("  JOINT PCA QUALITY")
        w(f"    PC1 variance : {pca_ev[0]*100:.1f}%")
        w(f"    PC2 variance : {pca_ev[1]*100:.1f}%")
        w(f"    PC1+PC2      : {(pca_ev[0]+pca_ev[1])*100:.1f}%  "
          f"({'good' if (pca_ev[0]+pca_ev[1]) > 0.5 else 'moderate — consider PC3'})")
        w()

        w("  PER-STRUCTURE ASSIGNMENTS")
        w(f"    {'File':>40}  {'Group':>14}  {'Cluster':>8}")
        w("    " + "-" * 68)
        for i, (fname, _) in enumerate(all_universes):
            glabel = group_labels[group_ids[i]]
            w(f"    {fname:>40}  {glabel:>14}  {cluster_labels[i]:>8}")
        w()
        w("=" * 72)

    print(f"[INFO] Comparison report → {rep_path}")

#MAIN — comparison mode
def run_compare(args):
    os.makedirs(args.out_dir, exist_ok=True)
    prefix = (args.prefix + "_") if args.prefix else ""

    mobile_start, mobile_end = args.mobile
    align_start,  align_end  = args.align_range
    chain   = args.chain
    atom_kw = ATOM_KEYWORDS[args.atoms]

    mob_sel_str = mobile_sel(chain, mobile_start, mobile_end, atom_kw)
    aln_sel_str = align_sel(chain,  align_start,  align_end,  atom_kw)

    print(f"\n[INFO] MULTI-GROUP COMPARISON MODE")
    print(f"[INFO] Groups          : {', '.join(args.labels)}")
    print(f"[INFO] Alignment sel   : {aln_sel_str}")
    print(f"[INFO] Mobile sel      : {mob_sel_str}")

    #  load & validate 
    all_universes, group_ids = load_groups(args.groups, args.labels)

    _, ok_mob = validate_selection(all_universes, mob_sel_str, "mobile")
    _, ok_aln = validate_selection(all_universes, aln_sel_str, "alignment")
    ok_both   = ok_mob & ok_aln

    if len(ok_both) < len(all_universes):
        n_excl        = len(all_universes) - len(ok_both)
        print(f"[WARN] Excluding {n_excl} structure(s) with mismatched atom counts.")
        keep          = [i for i, (f, _) in enumerate(all_universes) if f in ok_both]
        all_universes = [all_universes[i] for i in keep]
        group_ids     = group_ids[keep]

    if len(all_universes) < 2:
        sys.exit("[ERROR] Fewer than 2 valid structures remain after validation.")

    print()
    for g, lbl in enumerate(args.labels):
        n_g = int(np.sum(group_ids == g))
        print(f"[INFO] '{lbl}': {n_g} structures after validation.")

    # combined RMSD matrix 
    print(f"\n[INFO] Computing joint RMSD matrix "
          f"({len(all_universes)} structures) …")
    rmsd_matrix, _ = compute_rmsd_matrix(all_universes, mob_sel_str, aln_sel_str)

    matrix_path = os.path.join(args.out_dir,
                               f"{prefix}combined_rmsd_matrix.npy")
    np.save(matrix_path, rmsd_matrix)
    _print_rmsd_stats(rmsd_matrix)

    # joint clustering 
    print("\n[INFO] Clustering joint dataset …")
    cluster_labels, Z, auto_n, cophenetic_r, _ = cluster_rmsd(
        rmsd_matrix, args.n_states, args.out_dir, f"{prefix}combined"
    )

    # medoids 
    medoid_files = save_medoids(all_universes, cluster_labels, rmsd_matrix,
                                args.out_dir, prefix)

    # joint PCA scatter 
    print("\n[INFO] Computing joint PCA …")
    pca_coords, pca_ev = plot_joint_pca(
        rmsd_matrix, cluster_labels, group_ids,
        args.labels, args.out_dir, prefix
    )

    # PC1 extreme structures 
    print("\n[INFO] Saving PC1 / PC2 extreme structures …")
    save_pc_extremes(all_universes, pca_coords, args.out_dir, prefix)

    # comparison report
    write_comparison_report(
        all_universes, group_ids, args.labels,
        cluster_labels, rmsd_matrix,
        pca_ev,
        mobile_start, mobile_end, align_start, align_end,
        chain, args.atoms, auto_n, args.n_states,
        args.out_dir, prefix
    )

    print(f"\n[DONE] All comparison outputs written to: {args.out_dir}")

def _print_rmsd_stats(rmsd_matrix):
    vals = rmsd_matrix[rmsd_matrix > 0]
    print(f"[INFO] RMSD range : {vals.min():.3f} – {vals.max():.3f} Å  |  "
          f"mean {vals.mean():.3f} Å")

#MAIN
def main():
    args = parse_args()
    if args.compare:
        run_compare(args)
    else:
        run_single(args)

if __name__ == "__main__":
    main()
