# -*- coding: utf-8 -*-
"""
1_fem_pipeline.py  (pipeline step 1; faithful copy of fem_pipeline.py + output-folder scheme)
=============================================================================================
FILE CHECK: v2.8 (2026-12-15). This line (line 4) must start with "FILE CHECK".
If python throws a SyntaxError mentioning non-English text near the top, you are running a
stale copy -- replace it with this file.
CHANGELOG v2.8: (a) two 3-pit jobs of the v2.7 run (a=2.0 mm, r=1.0 and r=2.0) were written to the
CSV with ALL stresses = 0 (gauge max 0, Kt_root 0) although Abaqus reported no failure -- the ODB
held no stress (the solve did not finish). A job whose maximum principal stress is not > 0 is now
REJECTED on the Abaqus side (no CSV row -> it is reported as FAILED), and any such row already in a
CSV is removed at the start of the next run, so those jobs are simply rerun (resume keeps the rest).
(b) the root-mesh ladder gained a fourth seed (0.0625 mm): with the 0.25 mm corner radius the seeds
0.5 / 0.25 do not yet resolve the fillet (increments +0.9 % then +2.7 % are still growing), so the
ladder must reach about rho/4 before convergence can be claimed. Resume keeps the first three runs.
CHANGELOG v2.7: the v2.6 rounding NEVER ran -- every pit job logged "'Part' object has no
attribute 'filletEdges'" and fell back to the sharp pit (fillet_mm = 0, Kt unchanged
1.94/2.36/3.22). Abaqus has no Part.filletEdges; the method is Part.Round(radius, edgeList).
The Abaqus side now uses Part.Round (several argument forms are tried, each verified by volume).
Because a silently sharp row is worthless, (a) migrate_pit_csv_for_fillet now ALSO archives any
pit CSV that contains a fillet_mm <= 0 row (otherwise the resume logic would skip the old sharp
jobs, whose job names already carry "f0p25"), and (b) the batch / mesh study STOP right after
the first job whose fillet was not applied (override: --allow-sharp). Nothing else changed.
CHANGELOG v2.6: the pit-root corner is ROUNDED (PIT_ALLOW_SHARP = '--allow-sharp' in sys.argv   # v2.7: default = abort when a pit job could not be rounded
PIT_CORNER_RADIUS_MM = 0.25 mm, applied with
Part.Round on the root circle edges and verified by volume). The earlier SHARP flat-bottom
pit has a 270-degree material corner at the root: the elastic stress there is singular, so
Kt grows with mesh refinement and never converges (observed ladder 1.94 -> 2.36 -> 3.22 for
root seeds 0.5 -> 0.25 -> 0.125 mm) -- that Kt is not a reportable quantity. With the constant
corner radius the curvature is finite and the root mesh study becomes a well-posed convergence
question. Job names now carry the fillet tag (f0p25) and the pit CSVs carry a fillet_mm column;
existing sharp-corner CSVs are archived automatically as *_sharp.csv so the rounded geometry
reruns cleanly (--pits reruns all 20 jobs; --pits-mesh-study reruns the 3-job ladder).
CHANGELOG v2.5: --pits-mesh-study now runs the BATCH configuration (global seed = 1.0 mm,
C3D10) and refines the PIT ROOT seed across [0.5, 0.25, 0.125] mm. The earlier globally
refined ladder hung > 4 h on one job (0.5 mm global C3D10 mesh) -- notch-root convergence
studies refine the notch locally, never the whole model. In mode '3' line 4 of
run_params.txt now carries the ROOT seed (the Abaqus side remaps it); the CSV keeps it in
mesh_size_mm, which is what panel (b) of fig_pit_kt plots. Batch runs are untouched.
CHANGELOG v2.4: pit mode now meshes EXPLICITLY (C3D10 quadratic tets on a TET/FREE layout,
C3D4 fallback). On this Abaqus build the default hex meshing returns without error but
leaves ZERO elements on the boolean-cut plate with holes, so every --pits job died at
"No element found in the gauge region". Mesh counts and the gauge-failure report are now
also written to pit_cut_debug.log. Uniform modes and the pit grid are untouched; only the
pit mesh-study sizes move to [2.0, 1.0, 0.5] (a 0.25 mm global seed is out of reach with
quadratic tets on a laptop).
CHANGELOG v2.3: pit-grid coverage note added from the source papers (no functional change;
the uniform-loss grid and the pit grid are untouched).

One file, two modes -- it detects where it is running:

  1) Plain Python (terminal):           python 1_fem_pipeline.py
                                         python 1_fem_pipeline.py --mesh-study   # [Q4] mesh convergence
                                         python 1_fem_pipeline.py --figs-only    # without running FEA, only
                                            # redraw the FEM verification figure
       -> BATCH DRIVER: for every (corrosion, stress) pair it writes run_params.txt and runs
          `abaqus cae noGUI=1_fem_pipeline.py`. Resume support: jobs already present in
          Results/fem_results_raw.csv are skipped. After the batch / mesh study it draws
          Figures/fig_fem_verification.png/.pdf from the two CSVs in Results/.

  1b) PIT MODE (--pits): the plate keeps its FULL thickness and cylindrical pits (depth a,
      radius r, n pits symmetric about the gauge centre) are cut into the face z = +thickness.
      For every (a, r, n) job the notch-root peak stress is extracted and reported as the
      stress-concentration factor Kt = sigma_root / sigma_nominal -- the input that the
      defect-based fatigue routes (El Haddad 1979; Murakami 2002) consume in block 12 of
      4_reanalysis.py. Results -> Results/pit_fem_results.csv (+ pit mesh study ->
      Results/pit_fem_mesh_study.csv); figure -> Figures/fig_pit_kt.*. The uniform-loss mode is
      untouched and remains the default; pit jobs use a 9-line run_params.txt (modes '2'/'3').
      Flags: --pits (batch), --pits-mesh-study (root convergence), --pits-figs (figure only).
      References for the pit modelling (full citations where used downstream):
        - Kt definition and notch-fatigue context: Pilkey, W.D., Pilkey, D.F., "Peterson's
          Stress Concentration Factors", 3rd ed., Wiley, 2008.
        - FEM stress concentration of corrosion pits and the pit-SHAPE effect (a straight
          cylindrical cut with a flat bottom is the conservative upper bound; real pits are
          blunter): Cerit, H., Genel, K., Eksi, S. (2009), "Numerical investigation on stress
          concentration of corrosion pit", Engineering Failure Analysis 16(10):3167-3172.
        - Linear elasticity: Kt is load-independent (superposition) -- hence one stress level on
          the (a, r, n) grid plus a two-stress linearity check on one geometry.
        - Downstream use of Kt/a: El Haddad, Smith, Topper (1979), ASME J. Eng. Mater. Technol.
          101:42-46; Murakami (2002), "Metal Fatigue", Elsevier; pit-to-crack equivalence:
          Kondo (1989), Corrosion 45(1):7-11 -- full citations in block 12 of 4_reanalysis.py.

  2) Inside Abaqus (the command above calls it itself): the "ABAQUS MODE" section below runs --
       the previously working FEA + extraction code unchanged; only parameter reading and the
       CSV path changed.

NOTE: why the earlier 1_fem_pipeline.py broke (lesson kept for the record):
   `abaqus cae noGUI=script.py` executes the script with exec(), and in that exec context the
   Python `__file__` variable does not exist -> NameError. Therefore the ABAQUS MODE section of
   this script never uses `__file__`; the driver (plain Python, where `__file__` exists) passes
   all paths to Abaqus mode through run_params.txt. A script-folder path containing spaces is
   not a problem either: the noGUI argument is only the file name (no spaces), and Abaqus always
   writes files in the CWD -- the earlier fem_pipeline.py ran exactly this way in this folder.

Output scheme (the only modification relative to fem_pipeline.py):
   - fem_results_raw.csv / fem_mesh_study.csv        ->  <script folder>/Results/
   - per-job .odb/.dat/.msg/.log/.lck/... and abaqus.rpy ->  <script folder>/Abaqus/
   - CSV and job files left in the root from the fem_pipeline.py era are moved/merged
     automatically on the first run -- nothing is deleted; completed runs of earlier eras
     are skipped on resume.

NOTE: no f-strings or type hints are used, for Python 2.7/Abaqus compatibility.
"""
from __future__ import print_function
try:
    from abaqus import *
    from abaqusConstants import *
    INSIDE_ABAQUS = True
except ImportError:
    INSIDE_ABAQUS = False

import sys
import os
import csv
import glob
import shutil
import itertools
import subprocess

# ---------------------------------------------------------------
# Shared config (visible to both modes; grid identical to fem_pipeline.py -- 21x6=126 runs)
# ---------------------------------------------------------------
# NOTE: the grid 0-2.0 mm (rho_A ~ 0-37.5%) stays inside the Liu Table 4 coverage (rho_A <= 41%).
# The earlier 1.0 mm limit existed because of the broken published equation; the law fitted from
# our own data does not need it, and at 0-1.0 mm the corrosion effect is very mild (~x0.75).
# Completed runs from earlier eras are skipped on resume.
CORROSION_DEPTHS_MM = [round(0.1 * i, 1) for i in range(0, 21)]
STRESS_AMPLITUDES_MPA = [290, 320, 350, 380, 410, 430]
PARAMS_FILE = 'run_params.txt'
RESULTS_BASENAME = 'fem_results_raw.csv'     # goes into the Results/ folder
MESH_BASENAME = 'fem_mesh_study.csv'         # goes into the Results/ folder
DEFAULT_MESH_MM = 1.0
MESH_CASES = [(0.0, 350), (1.0, 350), (2.0, 350)]    # (depth mm, stress MPa)
MESH_SIZES_MM = [2.0, 1.0, 0.5]

# ---- PIT MODE config (used only by --pits / --pits-mesh-study; the uniform-loss grid above is untouched) ----
PIT_RESULTS_BASENAME = 'pit_fem_results.csv'
PIT_MESH_BASENAME = 'pit_fem_mesh_study.csv'
PIT_DEPTHS_MM = [0.5, 1.0, 2.0]      # pit depth a (cut into the face z = +thickness)
PIT_RADII_MM = [0.5, 1.0, 2.0]       # pit radius r; the sharpness a/r spans 0.25 .. 4
PIT_N_PITS = [1, 3]                  # pits in the gauge section (1 = isolated pit, 3 = interaction)
PIT_SPACING_MM = 6.0                 # centre-to-centre spacing; positions symmetric about the gauge centre
PIT_STRESS_MPA = 350.0               # single stress level: Kt is load-independent in linear elasticity
PIT_LINEARITY_CASES = [(1.0, 1.0, 1)]    # (depth, radius, n) re-run at two stresses to VERIFY linearity
PIT_LINEARITY_STRESSES = [350.0, 175.0]
PIT_MESH_CASE = (1.0, 1.0, 1)        # (depth, radius, n) for the root mesh-convergence study
PIT_MESH_GLOBAL_MM = 1.0             # --pits-mesh-study global seed: the BATCH configuration itself
PIT_ROOT_SEEDS_MM = [0.5, 0.25, 0.125, 0.0625]  # the convergence ladder refines the PIT ROOT only; the earlier
                                     # globally refined C3D10 ladder (down to 0.5 mm global) ran > 4 h
                                     # on one job on the laptop, and root-Kt convergence never needed it
PIT_ROOT_SEED_MM = 0.25              # default local root seed for the batch (mode '2'; mode '3' overrides it)
PIT_CORNER_RADIUS_MM = 0.25          # v2.6: radius of the rounded pit-root corner, CONSTANT across
                                     # the whole grid (min(a, r) = 0.5 mm >= 2 x 0.25, so the fillet
                                     # is geometrically valid at every grid point). It removes the
                                     # stress singularity of the sharp flat-bottom corner so that
                                     # Kt converges under root-seed refinement.
PIT_CUT_FLIP = False                 # if the runtime check reports "cut removed no material", set True
# Pit-grid coverage vs the source papers (checked 2026-12-03): the sharpness span a/r = 0.25..4
# brackets every measured pit/notch geometry of the dataset -- Li2021 prefabricated wire pits
# (H = 0.4-3.0 mm, W = 3-5 mm on D = 5: a/c up to 1.5-2), Wang2020 semi-ellipsoidal notches
# (a = 0.6-1.2 mm, 2c = 3-7 mm on D = 7: a/c 0.17-0.8), Jiang2018 wire pits (a ~ 0.16-0.71 mm),
# Yang2026 scanned pits (published Kt-equivalent 1.27-1.83 as the benchmark). No grid extension
# is needed; --pits-mesh-study roots the convergence at (a, r, n) = (1.0, 1.0, 1).


# ================================================================
# DRIVER MODE helpers (run only in plain Python)
# ================================================================
def ensure_dir(path):
    """Python 2.7-safe makedirs-if-missing"""
    if not os.path.isdir(path):
        os.makedirs(path)


ARTIFACT_EXTRA_PATTERNS = ('abaqus.rpy*', 'abaqus.rec*')


def harvest_artifacts(abaqus_dir, job_name=None):
    """Move Abaqus artifacts left in the script folder (launch CWD) into the Abaqus/ folder.
    With job_name: that job's files + abaqus.rpy; without: all job_* files + abaqus.rpy.
    Deletes nothing -- only moves (on the same name the older file is replaced, the new one kept)."""
    ensure_dir(abaqus_dir)
    if job_name:
        patterns = [job_name + '.*'] + list(ARTIFACT_EXTRA_PATTERNS)
    else:
        patterns = ['job_*.*'] + list(ARTIFACT_EXTRA_PATTERNS)
    moved = 0
    for pat in patterns:
        for fname in glob.glob(pat):
            if not os.path.isfile(fname):
                continue
            dest = os.path.join(abaqus_dir, fname)
            if os.path.exists(dest):
                try:
                    os.remove(dest)
                except OSError:
                    pass
            try:
                shutil.move(fname, abaqus_dir)
                moved += 1
            except (OSError, IOError) as e_mv:
                print("  (harvest move failed: %s -- %s)" % (fname, e_mv))
    return moved


def get_completed_job_names(results_file):
    if not os.path.exists(results_file):
        return set()
    done = set()
    with open(results_file, 'r') as f:
        for row in csv.DictReader(f):
            if row.get('job_name'):
                done.add(row['job_name'])
    return done


def _csv_has_sharp_rows(results_file):
    """True if the CSV lacks the fillet_mm column or has any row with fillet_mm <= 0 / empty."""
    try:
        with open(results_file, 'r') as f:
            rd = csv.DictReader(f)
            if 'fillet_mm' not in (rd.fieldnames or []):
                return True
            for row in rd:
                try:
                    if not float(row.get('fillet_mm') or 0.0) > 0.0:
                        return True
                except ValueError:
                    return True
    except Exception:
        return False
    return False


def migrate_pit_csv_for_fillet(results_file):
    """v2.7: archive a pit CSV that holds ANY sharp-corner row (no fillet_mm column, or a row with
    fillet_mm <= 0) as *_sharp.csv (never overwriting an earlier archive), so the rounded-corner
    batch starts clean. Without this the resume logic would skip the old sharp jobs: their job
    names already carry the fillet tag although their geometry was sharp."""
    if not os.path.exists(results_file):
        return
    if not _csv_has_sharp_rows(results_file):
        return
    backup = results_file.replace('.csv', '_sharp.csv')
    k = 2
    while os.path.exists(backup):
        backup = results_file.replace('.csv', '_sharp_%d.csv' % k)
        k += 1
    try:
        os.replace(results_file, backup)
        print("v2.7: archived the sharp-corner CSV -> %s "
              "(the rounded-corner pit runs start from scratch)" % os.path.basename(backup))
    except OSError as e:
        raise SystemExit("could not archive %s (%s) -- move it away manually, then rerun."
                         % (results_file, e))


def purge_invalid_pit_rows(results_file):
    """v2.8: remove CSV rows whose stresses are not positive (a job whose solve did not finish wrote
    zeros). Their job names then count as not done, so the resume logic reruns exactly those jobs."""
    if not os.path.exists(results_file):
        return
    try:
        with open(results_file, 'r') as f:
            rd = csv.DictReader(f)
            fields = rd.fieldnames
            rows = list(rd)
    except Exception:
        return
    def _bad(r):
        try:
            return not (float(r.get('kt_root') or 0.0) > 0.0 and
                        float(r.get('gauge_max_principal_stress_mpa') or 0.0) > 0.0)
        except ValueError:
            return True
    good = [r for r in rows if not _bad(r)]
    if len(good) == len(rows) or not fields:
        return
    bad_names = [r.get('job_name') for r in rows if _bad(r)]
    with open(results_file, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(good)
    print("v2.8: removed %d invalid row(s) (stress = 0, the solve did not finish) -> they will be rerun: %s"
          % (len(bad_names), ', '.join(bad_names)))


def job_fillet_mm(results_file, job_name):
    """fillet_mm recorded for a job (nan if the job / column is missing)."""
    try:
        with open(results_file, 'r') as f:
            for row in csv.DictReader(f):
                if row.get('job_name') == job_name:
                    return float(row.get('fillet_mm') or 'nan')
    except Exception:
        pass
    return float('nan')


def stop_if_sharp(results_file, job_name):
    """True (= stop the batch) when the job ran but its pit corner was NOT rounded."""
    fl = job_fillet_mm(results_file, job_name)
    if fl == fl and fl > 0.0:
        return False
    if fl != fl:
        return False          # job missing from the CSV: the normal FAILED branch reports it
    print("  !! %s: the pit-root fillet was NOT applied (fillet_mm = 0) -- this row is a SHARP-corner pit" % job_name)
    print("     whose Kt is singular. See pit_cut_debug.log ('root fillet ...' lines of this job).")
    if PIT_ALLOW_SHARP:
        print("     (--allow-sharp given: continuing; the row stays marked fillet_mm = 0)")
        return False
    print("     STOPPING the batch. The sharp row stays in the CSV and is archived automatically on the")
    print("     next run. Fix the cause (see the log), or pass --allow-sharp to run sharp on purpose.")
    return True


def merge_legacy_csv(src_path, dst_path):
    """Append the entries of an old root-level CSV into the Results/ CSV (dedupe by job_name).
    Returns: the number of entries added."""
    with open(src_path, 'r') as f:
        src_lines = [l for l in f.readlines() if l.strip()]
    with open(dst_path, 'r') as f:
        dst_lines = [l for l in f.readlines() if l.strip()]
    if not src_lines:
        return 0
    dst_jobs = set(l.split(',')[0].strip() for l in dst_lines[1:])
    added = 0
    with open(dst_path, 'a') as f:
        for line in src_lines[1:]:
            jname = line.split(',')[0].strip()
            if jname and jname not in dst_jobs:
                f.write(line if line.endswith('\n') else line + '\n')
                added += 1
    return added


def migrate_legacy_outputs(script_dir, results_dir, abaqus_dir):
    """Tidy up files from the fem_pipeline.py era (nothing is deleted):
    - root-level fem_results_raw.csv / fem_mesh_study.csv -> Results/ (with entry merge)
    - job_*.* and abaqus.rpy* scattered in the root -> Abaqus/"""
    ensure_dir(results_dir)
    ensure_dir(abaqus_dir)
    for base in (RESULTS_BASENAME, MESH_BASENAME):
        src = os.path.join(script_dir, base)
        dst = os.path.join(results_dir, base)
        if not os.path.isfile(src):
            continue
        if not os.path.isfile(dst) or os.path.getsize(dst) == 0:
            if os.path.isfile(dst):
                os.remove(dst)
            shutil.move(src, dst)
            print("LEGACY: moved old %s -> Results/ (earlier runs will be skipped on resume)" % base)
        else:
            n = merge_legacy_csv(src, dst)
            archive = os.path.join(abaqus_dir, 'legacy_' + base)
            if os.path.exists(archive):
                try:
                    os.remove(archive)
                except OSError:
                    pass
            shutil.move(src, archive)
            if n:
                print("LEGACY: merged %d entries of old %s into Results/ "
                      "(original file archived as Abaqus/legacy_%s)" % (base, n, base))
            else:
                print("LEGACY: old %s contained nothing new (archived as Abaqus/legacy_%s)" % (base, base))
    n = harvest_artifacts(abaqus_dir)   # old job files scattered in the root also go to Abaqus/
    if n:
        print("LEGACY: moved %d old Abaqus files from the root into the Abaqus/ folder" % n)


def fea_sanity_summary(results_file):
    """Quick check of whether the FEA adds any real information: gauge mean stress / applied stress"""
    if not os.path.exists(results_file):
        return
    ratios = []
    with open(results_file, 'r') as f:
        for row in csv.DictReader(f):
            try:
                ratios.append(float(row['mean_principal_stress_mpa']) / float(row['applied_stress_mpa']))
            except (KeyError, ValueError, ZeroDivisionError):
                pass
    if ratios:
        print("FEA CHECK: gauge-mean / applied stress = %.4f .. %.4f (n=%d)" % (min(ratios), max(ratios), len(ratios)))
        print("  (a value ~1.000 means the pressure BC produces uniform stress -- depth has no")
        print("   effect on stress; the corrosion effect enters only through rho_A in the S-N law.")


def make_fem_figure():
    """Draw the fig_fem_verification figure directly from the two CSVs in Results/
    (fem_results_raw.csv + fem_mesh_study.csv) -- no separate script or style file needed.
    (a) stress-mapping grid: peak/applied principal stress vs corrosion depth (all batch jobs)
    (b) mesh refinement study: peak stress above nominal vs element size
    If matplotlib is missing, skip with a warning -- the FEA results stay untouched."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    p_raw = os.path.join(script_dir, 'Results', RESULTS_BASENAME)
    p_mesh = os.path.join(script_dir, 'Results', MESH_BASENAME)
    if not (os.path.exists(p_raw) and os.path.exists(p_mesh)):
        print("Figure skipped: Results/%s or Results/%s missing -- the figure is drawn after the FEA runs"
              % (RESULTS_BASENAME, MESH_BASENAME))
        return
    raw, mesh = [], []
    with open(p_raw, 'r') as fh:
        for r in csv.DictReader(fh):
            try:
                raw.append(dict(depth=float(r['corrosion_depth_mm']), S=float(r['applied_stress_mpa']),
                                pk=float(r['max_principal_stress_mpa'])))
            except (KeyError, ValueError):
                pass
    with open(p_mesh, 'r') as fh:
        for r in csv.DictReader(fh):
            try:
                mesh.append(dict(depth=float(r['corrosion_depth_mm']), h=float(r['mesh_size_mm']),
                                 pk=float(r['max_principal_stress_mpa']), S=float(r['applied_stress_mpa'])))
            except (KeyError, ValueError):
                pass
    if not raw or not mesh:
        print("Figure skipped: FEA CSV empty")
        return
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as e_imp:
        print("matplotlib missing -- fig_fem_verification skipped (%s)" % e_imp)
        return
    plt.rcParams.update({
        'font.size': 9, 'axes.titlesize': 10.5, 'axes.labelsize': 10,
        'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 8,
        'axes.linewidth': 0.8, 'lines.linewidth': 1.4, 'savefig.dpi': 300,
        'figure.constrained_layout.use': True, 'axes.unicode_minus': False,
    })
    fig_dir = os.path.join(script_dir, 'Figures')
    if not os.path.isdir(fig_dir):
        os.makedirs(fig_dir)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0))
    try:
        fig.get_layout_engine().set(wspace=0.30)
    except Exception:
        pass

    # (a) stress-mapping grid: peak/applied vs uniform corrosion depth (all batch jobs)
    # band = max deviation over all FEA verification jobs (grid + mesh refinement)
    ratios = [r['pk'] / r['S'] for r in raw if r['S']]
    ratios_m = [r['pk'] / r['S'] for r in mesh if r['S']]
    dev = max(abs(v - 1.0) for v in ratios + ratios_m)
    ax = axs[0]
    for S, col in ((430.0, '#e68a2e'), (290.0, '#1f3a93')):   # 290 drawn last -- stays visible on top
        pts = sorted((r['depth'], r['pk'] / r['S']) for r in raw if abs(r['S'] - S) < 1e-6)
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], lw=1.6, color=col,
                    solid_capstyle='round', label='%d MPa' % int(S))
    ax.axhline(1.0, ls='--', color='0.5', lw=0.9)
    ax.text(0.5, 0.94, 'band: \u00b1%.2f%%' % (100 * dev), transform=ax.transAxes,
            ha='center', va='top', fontsize=9)
    ax.set_ylim(1.0 - 2.2 * dev, 1.0 + 3.8 * dev)
    ax.set_xlabel('Uniform corrosion depth (mm)')
    ax.set_ylabel('Peak / applied principal stress')
    ax.set_title('(a) Stress-mapping grid (126 jobs)', fontweight='bold', pad=5)
    ax.legend(fontsize=8, loc='lower right', framealpha=0.9, borderaxespad=0.3)

    # (b) mesh refinement: peak stress above nominal vs element size
    ax = axs[1]
    cols = ('#1f77b4', '#ff7f0e', '#2ca02c')
    ys_b = []
    for i, dep in enumerate(sorted(set(r['depth'] for r in mesh))):
        pts = sorted(((r['h'], r['pk'] - r['S']) for r in mesh if r['depth'] == dep), reverse=True)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker='o', ms=4.5, lw=1.4,
                color=cols[i % 3], label='depth %g mm' % dep)
        ys_b.extend(p[1] for p in pts)
    ax.axhline(0.0, ls='--', color='0.5', lw=0.9)
    if ys_b:
        span = max(ys_b) - 0.0
        ax.set_ylim(-0.10 * span, 1.16 * max(ys_b))
    ax.invert_xaxis()
    ax.set_xlabel('Element size (mm)')
    ax.set_ylabel('Peak stress above nominal (MPa)')
    ax.set_title('(b) Mesh refinement study', fontweight='bold', pad=5)
    ax.legend(fontsize=8, loc='lower right', framealpha=0.9, borderaxespad=0.3, handletextpad=0.4)

    out = []
    for ext in ('.png', '.pdf'):
        p = os.path.join(fig_dir, 'fig_fem_verification' + ext)
        fig.savefig(p)
        out.append(os.path.basename(p))
    plt.close(fig)
    print("Figure saved: %s" % ", ".join(out))


def run_batch():
    # --- paths: everything relative to the script folder (no matter where python is launched) ---
    # __file__ is safe only here (plain Python) -- ABAQUS MODE has no __file__.
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    results_dir = os.path.join(script_dir, 'Results')
    abaqus_dir = os.path.join(script_dir, 'Abaqus')
    results_file = os.path.join(results_dir, RESULTS_BASENAME)

    print("Folder scheme: CSV -> %s" % results_file)
    print("               Abaqus artifacts -> %s" % abaqus_dir)
    migrate_legacy_outputs(script_dir, results_dir, abaqus_dir)

    completed = get_completed_job_names(results_file)
    if completed:
        print("Found %d already-completed jobs in Results/%s -- these will be skipped." % (len(completed), RESULTS_BASENAME))
    total = len(CORROSION_DEPTHS_MM) * len(STRESS_AMPLITUDES_MPA)
    print("Total planned runs: %d" % total)
    skipped, failed, count = 0, [], 0
    for depth, stress in itertools.product(CORROSION_DEPTHS_MM, STRESS_AMPLITUDES_MPA):
        count += 1
        job_name = "job_c%s_s%s" % (str(depth).replace('.', 'p'), str(stress))
        if job_name in completed:
            skipped += 1
            print("[%d/%d] SKIP (already done): %s" % (count, total, job_name))
            continue
        print("[%d/%d] RUNNING: corrosion=%.2fmm, stress=%dMPa (%s)" % (count, total, depth, stress, job_name))
        # run_params.txt (6 lines): depth, stress, job_name, mesh_size, Results folder, mesh-study flag
        # Abaqus mode cannot use __file__, so the absolute Results-folder path is passed from here.
        with open(PARAMS_FILE, 'w') as f:
            f.write("%s\n%s\n%s\n%s\n%s\n0\n" % (depth, stress, job_name, DEFAULT_MESH_MM, results_dir))
        try:
            subprocess.check_call("abaqus cae noGUI=%s" % os.path.basename(__file__), shell=True)
        except subprocess.CalledProcessError as e:
            print("  !! Abaqus error (returncode %s): %s" % (getattr(e, 'returncode', '?'), job_name))
        except OSError as e_cmd:
            print("  !! could not run the 'abaqus' command: %s" % e_cmd)
            print("     run from the Abaqus command window, or check that abaqus.bat is on PATH.")
            return
        # all files of this job (.odb/.dat/.msg/.log/.lck/...) + abaqus.rpy -> Abaqus/ folder
        harvest_artifacts(abaqus_dir, job_name)
        if job_name not in get_completed_job_names(results_file):
            failed.append(job_name)
            print("  !! FAILED: %s -- result entry not found in Results/%s." % (job_name, RESULTS_BASENAME))
            print("     To find the cause: Abaqus/%s.msg, Abaqus/%s.log (solver error)," % (job_name, job_name))
            print("     or the last lines of Abaqus/abaqus.rpy (Python/script error).")
    print("\n===== BATCH COMPLETE =====")
    print("Total planned : %d | Skipped (resume): %d | Failed: %d" % (total, skipped, len(failed)))
    if failed:
        print("Failed job names: %r" % (failed,))
        print("(running `python 1_fem_pipeline.py` again will re-run only these)")
    fea_sanity_summary(results_file)
    print("Next step: python 2_build_dataset.py   (the CSV is now in Results/%s)" % RESULTS_BASENAME)


def run_mesh_study():
    """[Q4] mesh convergence: a few cases at three mesh sizes. Results go to Results/fem_mesh_study.csv (training data untouched)."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    results_dir = os.path.join(script_dir, 'Results')
    abaqus_dir = os.path.join(script_dir, 'Abaqus')
    mesh_file = os.path.join(results_dir, MESH_BASENAME)

    print("Folder scheme: CSV -> %s | Abaqus artifacts -> %s" % (mesh_file, abaqus_dir))
    migrate_legacy_outputs(script_dir, results_dir, abaqus_dir)
    done = get_completed_job_names(mesh_file)
    for (depth, stress), msize in itertools.product(MESH_CASES, MESH_SIZES_MM):
        job_name = "mesh_c%s_s%s_m%s" % (str(depth).replace('.', 'p'), str(stress), str(msize).replace('.', 'p'))
        if job_name in done:
            print("SKIP (already done): %s" % job_name)
            continue
        print("MESH RUN: depth=%.1f stress=%d mesh=%.2f (%s)" % (depth, stress, msize, job_name))
        with open(PARAMS_FILE, 'w') as f:
            f.write("%s\n%s\n%s\n%s\n%s\n1\n" % (depth, stress, job_name, msize, results_dir))
        try:
            subprocess.check_call("abaqus cae noGUI=%s" % os.path.basename(__file__), shell=True)
        except subprocess.CalledProcessError as e:
            print("  !! Abaqus error (returncode %s): %s" % (getattr(e, 'returncode', '?'), job_name))
        except OSError as e_cmd:
            print("  !! could not run the 'abaqus' command: %s" % e_cmd)
            return
        harvest_artifacts(abaqus_dir, job_name)
        if job_name not in get_completed_job_names(mesh_file):
            print("  !! FAILED: %s -- see Abaqus/%s.msg / Abaqus/abaqus.rpy" % (job_name, job_name))
        elif stop_if_sharp(mesh_file, job_name):
            return
    print("Mesh study results: Results/%s  (next: python 2_build_dataset.py -- shown in its report)" % MESH_BASENAME)


# ================================================================
# PIT MODE driver (plain Python): pit grid, linearity check, root mesh study, figure
# ================================================================
def pit_positions(n_pits, spacing):
    """Pit centre positions (global X), symmetric about the gauge centre. Symmetric placement is
    deliberate: a mirrored sketch-coordinate mapping maps the pit set onto itself, so the cut is
    robust to whichever sketch orientation makeSketchTransform picks."""
    cx = 0.5 * LENGTH
    if n_pits <= 1:
        return [cx]
    offs = [(i - (n_pits - 1) / 2.0) * spacing for i in range(n_pits)]
    return [cx + o for o in offs]


def pit_sanity_summary(results_file):
    """Kt range over all pit jobs + the two-stress linearity check (Kt must be identical in
    linear elasticity -- superposition; Peterson's Stress Concentration Factors, Pilkey & Pilkey)."""
    if not os.path.exists(results_file):
        return
    rows = []
    with open(results_file, 'r') as f:
        for r in csv.DictReader(f):
            try:
                fl = float(r.get('fillet_mm') or 'nan')
            except (KeyError, ValueError):
                fl = float('nan')
            try:
                rows.append(dict(a=float(r['pit_depth_mm']), r=float(r['pit_radius_mm']),
                                 n=int(float(r['n_pits'])), S=float(r['applied_stress_mpa']),
                                 kt=float(r['kt_root']), found=int(float(r.get('root_found') or 0)),
                                 fillet=fl))
            except (KeyError, ValueError):
                pass
    if not rows:
        return
    # v2.6: rounded-corner rows are the paper data; sharp-corner rows (fillet failed or legacy)
    # must never be mixed into the Kt range -- their root stress is singular.
    fillet_rows = [t for t in rows if t['fillet'] == t['fillet'] and t['fillet'] > 0]
    if fillet_rows:
        sharp_n = len(rows) - len(fillet_rows)
        rows = fillet_rows
        if sharp_n:
            print("NOTE: %d sharp-corner row(s) in the CSV are EXCLUDED from this summary "
                  "(the Kt map is the rounded-corner geometry)." % sharp_n)
    else:
        print("WARNING: no rounded-corner (fillet_mm > 0) rows found -- every row is the SHARP "
              "flat-bottom pit whose root stress is singular (Kt does not converge). "
              "Check pit_cut_debug.log for the fillet report of each job.")
    kts = [t['kt'] for t in rows]
    print("PIT CHECK: kt_root = %.3f .. %.3f (n=%d jobs; %d with a root element set; fillet=%.2f mm)"
          % (min(kts), max(kts), len(kts), sum(t['found'] for t in rows), rows[0]['fillet']))
    by_geom = {}
    for t in rows:
        by_geom.setdefault((t['a'], t['r'], t['n']), []).append(t)
    for (a, r, n), ts in sorted(by_geom.items()):
        sts = sorted(ts, key=lambda t: t['S'])
        if len(sts) >= 2 and abs(sts[0]['S'] - sts[-1]['S']) > 1e-6:
            k1, k2 = sts[0]['kt'], sts[-1]['kt']
            dev = abs(k1 / k2 - 1.0) if k2 > 0 else float('nan')
            print("  linearity %s: Kt@%.0f=%.3f vs Kt@%.0f=%.3f -> deviation %.2f%% %s"
                  % ((a, r, n), sts[0]['S'], k1, sts[-1]['S'], k2, 100 * dev,
                     '(OK, linear)' if dev < 0.02 else '(WARNING: check the model)'))


def make_pit_figure():
    """Draw Figures/fig_pit_kt.* from Results/pit_fem_results.csv (+ pit mesh study):
    (a) Kt_root vs pit sharpness a/r for n=1 and n=3 pits; (b) root mesh convergence."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    p_raw = os.path.join(script_dir, 'Results', PIT_RESULTS_BASENAME)
    p_mesh = os.path.join(script_dir, 'Results', PIT_MESH_BASENAME)
    raw, mesh = [], []
    if os.path.exists(p_raw):
        with open(p_raw, 'r') as fh:
            for r in csv.DictReader(fh):
                try:
                    raw.append(dict(a=float(r['pit_depth_mm']), r=float(r['pit_radius_mm']),
                                    n=int(float(r['n_pits'])), S=float(r['applied_stress_mpa']),
                                    kt=float(r['kt_root']),
                                    fillet=float(r.get('fillet_mm') or 'nan')))
                except (KeyError, ValueError):
                    pass
    if os.path.exists(p_mesh):
        with open(p_mesh, 'r') as fh:
            for r in csv.DictReader(fh):
                try:
                    mesh.append(dict(h=float(r['mesh_size_mm']), kt=float(r['kt_root']),
                                     fillet=float(r.get('fillet_mm') or 'nan')))
                except (KeyError, ValueError):
                    pass
    # v2.6: plot ONLY the rounded-corner geometry when the CSV carries it -- sharp rows
    # (fillet failed) are singular and would sit next to converged values as if comparable.
    raw_f = [t for t in raw if t['fillet'] == t['fillet'] and t['fillet'] > 0]
    mesh_f = [t for t in mesh if t['fillet'] == t['fillet'] and t['fillet'] > 0]
    if raw_f:
        raw = raw_f
    if mesh_f:
        mesh = mesh_f
    if not raw:
        print("Pit figure skipped: Results/%s missing or empty" % PIT_RESULTS_BASENAME)
        return
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as e_imp:
        print("matplotlib missing -- fig_pit_kt skipped (%s)" % e_imp)
        return
    plt.rcParams.update({
        'font.size': 9, 'axes.titlesize': 10.5, 'axes.labelsize': 10,
        'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 8,
        'axes.linewidth': 0.8, 'lines.linewidth': 1.4, 'savefig.dpi': 300,
        'figure.constrained_layout.use': True, 'axes.unicode_minus': False,
    })
    fig_dir = os.path.join(script_dir, 'Figures')
    if not os.path.isdir(fig_dir):
        os.makedirs(fig_dir)
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.0))
    try:
        fig.get_layout_engine().set(wspace=0.30)
    except Exception:
        pass
    # (a) Kt vs sharpness a/r, grouped by pit count (grid jobs only, single stress level)
    ax = axs[0]
    cols = {1: '#1f3a93', 3: '#e68a2e'}
    for npits in sorted(set(t['n'] for t in raw)):
        pts = sorted((t['a'] / t['r'], t['kt']) for t in raw
                     if t['n'] == npits and abs(t['S'] - PIT_STRESS_MPA) < 1e-6)
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker='o', ms=4.5, lw=1.4,
                    color=cols.get(npits, '0.4'), label='%d pit%s' % (npits, 's' if npits > 1 else ''))
    ax.set_xlabel('pit sharpness  a / r')
    ax.set_ylabel('Kt = sigma_root / sigma_nom')
    ax.set_title('(a) stress concentration vs pit sharpness', fontweight='bold', pad=5)
    ax.legend(fontsize=8, loc='best', framealpha=0.9)
    # (b) root mesh convergence
    ax = axs[1]
    if mesh:
        pts = sorted((t['h'], t['kt']) for t in mesh)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker='o', ms=4.5, lw=1.4, color='#1f3a93')
        ax.invert_xaxis()
        ax.set_xlabel('Element size (mm)')
        ax.set_ylabel('Kt (root)')
        ax.set_title('(b) root mesh convergence', fontweight='bold', pad=5)
    else:
        ax.axis('off')
        ax.text(0.1, 0.5, 'mesh study not run:\n--pits-mesh-study', transform=ax.transAxes,
                fontsize=9, color='0.35')
    out = []
    for ext in ('.png', '.pdf'):
        p = os.path.join(fig_dir, 'fig_pit_kt' + ext)
        fig.savefig(p)
        out.append(os.path.basename(p))
    plt.close(fig)
    print("Figure saved: %s" % ", ".join(out))


def run_pit_batch():
    """PIT batch: for every (depth, radius, n_pits) write a 9-line run_params.txt and call Abaqus.
    One stress level on the grid (Kt is load-independent in linear elasticity) plus a two-stress
    linearity check on one geometry. Resume support via Results/pit_fem_results.csv."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    results_dir = os.path.join(script_dir, 'Results')
    abaqus_dir = os.path.join(script_dir, 'Abaqus')
    results_file = os.path.join(results_dir, PIT_RESULTS_BASENAME)
    print("PIT batch: CSV -> %s" % results_file)
    migrate_legacy_outputs(script_dir, results_dir, abaqus_dir)
    migrate_pit_csv_for_fillet(results_file)
    purge_invalid_pit_rows(results_file)
    completed = get_completed_job_names(results_file)
    jobs = [(a, r, n, PIT_STRESS_MPA) for a in PIT_DEPTHS_MM for r in PIT_RADII_MM for n in PIT_N_PITS]
    jobs += [(a, r, n, s) for (a, r, n) in PIT_LINEARITY_CASES for s in PIT_LINEARITY_STRESSES]
    total = len(jobs)
    print("Total planned pit runs: %d grid + %d linearity checks"
          % (len(PIT_DEPTHS_MM) * len(PIT_RADII_MM) * len(PIT_N_PITS),
             len(PIT_LINEARITY_CASES) * len(PIT_LINEARITY_STRESSES)))
    skipped, failed, count = 0, [], 0
    for depth, radius, npits, stress in jobs:
        count += 1
        rho_eff = min(PIT_CORNER_RADIUS_MM, 0.5 * min(depth, radius))
        job_name = "pit_a%s_r%s_n%d_f%s_s%d" % (str(depth).replace('.', 'p'), str(radius).replace('.', 'p'),
                                                npits, str(rho_eff).replace('.', 'p'), int(round(stress)))
        if job_name in completed:
            skipped += 1
            print("[%d/%d] SKIP (already done): %s" % (count, total, job_name))
            continue
        print("[%d/%d] RUNNING: a=%.2f r=%.2f n=%d stress=%.0f (%s)"
              % (count, total, depth, radius, npits, stress, job_name))
        # 9-line run_params.txt: pit_depth, stress, job_name, mesh, results_dir, mode('2'),
        # radius, n_pits, spacing -- Abaqus mode has no __file__, all paths come from here.
        with open(PARAMS_FILE, 'w') as f:
            f.write("%s\n%s\n%s\n%s\n%s\n2\n%s\n%s\n%s\n" % (depth, stress, job_name, DEFAULT_MESH_MM,
                                                             results_dir, radius, npits, PIT_SPACING_MM))
        try:
            subprocess.check_call("abaqus cae noGUI=%s" % os.path.basename(__file__), shell=True)
        except subprocess.CalledProcessError as e:
            print("  !! Abaqus error (returncode %s): %s" % (getattr(e, 'returncode', '?'), job_name))
        except OSError as e_cmd:
            print("  !! could not run the 'abaqus' command: %s" % e_cmd)
            return
        harvest_artifacts(abaqus_dir, job_name)
        if job_name not in get_completed_job_names(results_file):
            failed.append(job_name)
            print("  !! FAILED: %s -- see Abaqus/%s.msg / Abaqus/abaqus.rpy" % (job_name, job_name))
        elif stop_if_sharp(results_file, job_name):
            return
    print("\n===== PIT BATCH COMPLETE =====")
    print("Total planned: %d | Skipped (resume): %d | Failed: %d" % (total, skipped, len(failed)))
    if failed:
        print("Failed job names: %r" % (failed,))
    pit_sanity_summary(results_file)


def run_pit_mesh_study():
    """PIT root mesh convergence: the BATCH configuration (global seed = PIT_MESH_GLOBAL_MM) with
    the pit ROOT seed refined over PIT_ROOT_SEEDS_MM -- notch-root convergence studies refine
    the notch locally, not the whole model. Results -> Results/pit_fem_mesh_study.csv (the
    batch CSV stays untouched)."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    results_dir = os.path.join(script_dir, 'Results')
    abaqus_dir = os.path.join(script_dir, 'Abaqus')
    mesh_file = os.path.join(results_dir, PIT_MESH_BASENAME)
    print("PIT mesh study: CSV -> %s" % mesh_file)
    migrate_legacy_outputs(script_dir, results_dir, abaqus_dir)
    migrate_pit_csv_for_fillet(mesh_file)
    purge_invalid_pit_rows(mesh_file)
    done = get_completed_job_names(mesh_file)
    depth, radius, npits = PIT_MESH_CASE
    for rseed in PIT_ROOT_SEEDS_MM:
        rho_eff = min(PIT_CORNER_RADIUS_MM, 0.5 * min(depth, radius))
        job_name = "pitmesh_a%s_r%s_n%d_f%s_rs%s" % (str(depth).replace('.', 'p'), str(radius).replace('.', 'p'),
                                                     npits, str(rho_eff).replace('.', 'p'),
                                                     str(rseed).replace('.', 'p'))
        if job_name in done:
            print("SKIP (already done): %s" % job_name)
            continue
        print("PIT MESH RUN: a=%.2f r=%.2f n=%d root_seed=%.3f global=%.2f (%s)"
              % (depth, radius, npits, rseed, PIT_MESH_GLOBAL_MM, job_name))
        # mode '3': line 4 carries the PIT ROOT seed (the Abaqus side remaps it; the global seed
        # is fixed at PIT_MESH_GLOBAL_MM). The CSV records it in mesh_size_mm, which is what the
        # convergence panel of fig_pit_kt plots.
        with open(PARAMS_FILE, 'w') as f:
            f.write("%s\n%s\n%s\n%s\n%s\n3\n%s\n%s\n%s\n" % (depth, PIT_STRESS_MPA, job_name, rseed,
                                                             results_dir, radius, npits, PIT_SPACING_MM))
        try:
            subprocess.check_call("abaqus cae noGUI=%s" % os.path.basename(__file__), shell=True)
        except subprocess.CalledProcessError as e:
            print("  !! Abaqus error (returncode %s): %s" % (getattr(e, 'returncode', '?'), job_name))
        except OSError as e_cmd:
            print("  !! could not run the 'abaqus' command: %s" % e_cmd)
            return
        harvest_artifacts(abaqus_dir, job_name)
        if job_name not in get_completed_job_names(mesh_file):
            print("  !! FAILED: %s -- see Abaqus/%s.msg / Abaqus/abaqus.rpy" % (job_name, job_name))
    print("Pit mesh study results: Results/%s" % PIT_MESH_BASENAME)


if not INSIDE_ABAQUS:
    if '--figs-only' in sys.argv:
        make_fem_figure()
    elif '--mesh-study' in sys.argv:
        run_mesh_study()
        make_fem_figure()
    elif '--pits' in sys.argv:
        run_pit_batch()
        make_pit_figure()
    elif '--pits-mesh-study' in sys.argv:
        run_pit_mesh_study()
        make_pit_figure()
    elif '--pits-figs' in sys.argv:
        make_pit_figure()
    else:
        run_batch()
        make_fem_figure()
    sys.exit(0)

# =====================================================================
# ABAQUS MODE -- all code below this point runs only inside Abaqus
#
# NOTE: `__file__` must not be used in this section: `abaqus cae noGUI=...` executes the
#    script with exec(), and in that context `__file__` does not exist (the earlier version
#    hit exactly this NameError). All paths come from run_params.txt, which the
#    driver writes before each job (6 lines for the uniform modes, 9 lines for the pit modes).
# =====================================================================
import regionToolset
import mesh  # ElemType for the explicit pit-mode meshing

# =============== configuration ===============
USE_PLASTICITY = False   # set True to add the bilinear hardening of the Q550 steel
# ===========================================

# ---------------------------------------------------------------
# 1. Read the parameter file -- the driver writes it before each job.
#    Uniform modes (6 lines):
#    line 1: corrosion depth (mm)   line 2: stress amplitude (MPa)
#    line 3: job name               line 4: mesh size (mm)
#    line 5: absolute path of the Results folder (the CSV must be written there)
#    line 6: MODE: '0' = normal batch, '1' = mesh study (old files: mesh-study flag -- same meaning)
#    Pit modes (9 lines): lines 1-5 as above, then
#    line 6: MODE: '2' = pit batch, '3' = pit mesh study
#    line 7: pit radius (mm)   line 8: n_pits   line 9: pit spacing (mm)
#    In pit modes line 1 carries the PIT DEPTH (the plate keeps its full thickness).
# ---------------------------------------------------------------
PARAMS_FILE = 'run_params.txt'

if not os.path.exists(PARAMS_FILE):
    raise RuntimeError(
        "\n\n"
        "=====================================================\n"
        "Could not find '%s' in this folder: %s\n\n"
        "Do not run this script directly -- run it through the driver:\n"
        "  python 1_fem_pipeline.py\n"
        "(the driver writes run_params.txt before every job)\n"
        "=====================================================\n" % (PARAMS_FILE, os.getcwd())
    )

with open(PARAMS_FILE, 'r') as f:
    lines = [line.strip() for line in f.readlines() if line.strip()]

if len(lines) < 6:
    raise RuntimeError(
        "'%s' needs at least 6 lines (depth, stress, job_name, mesh_size, results_dir, "
        "mode), found %d lines: %r\n"
        "Most likely a run_params.txt in the old format is sitting here -- running "
        "`python 1_fem_pipeline.py` again makes the driver write a fresh file." % (PARAMS_FILE, len(lines), lines)
    )

try:
    corrosion_depth_mm = float(lines[0])
    stress_amplitude_mpa = float(lines[1])
    job_name = lines[2]
    mesh_size = float(lines[3])
    results_dir_param = lines[4]
    mode_raw = lines[5]
except ValueError:
    raise RuntimeError(
        "lines 1, 2 and 4 must be numbers; found: %r" % (lines[:5],)
    )

# line 6 is the MODE: '0' = uniform-loss batch, '1' = uniform mesh study,
# '2' = pit batch, '3' = pit mesh study. Old 6-line files carry only '0'/'1' -- same meaning.
# Pit jobs (modes '2'/'3') use a 9-line file: lines 7-9 = radius (mm), n_pits, spacing (mm).
if mode_raw in ('0', '1', '2', '3'):
    run_mode = mode_raw
else:
    run_mode = '1' if mode_raw == '1' else '0'    # defensive; never reached with a driver-written file
pit_mode = run_mode in ('2', '3')
pit_radius_mm = pit_n = pit_spacing = 0.0
if pit_mode:
    if len(lines) < 9:
        raise RuntimeError(
            "a pit job (mode '%s') needs 9 lines (depth, stress, job_name, mesh_size, results_dir, "
            "mode, radius, n_pits, spacing), found %d: %r" % (run_mode, len(lines), lines)
        )
    pit_radius_mm = float(lines[6])
    pit_n = int(float(lines[7]))
    pit_spacing = float(lines[8])
mesh_study = run_mode in ('1', '3')
# Mode '3' (pit mesh study): line 4 carries the PIT ROOT seed and the global seed is fixed at
# the BATCH value -- the convergence ladder refines the notch root only, never the whole model
# (the globally refined C3D10 ladder ran > 4 h on a single job). Modes '0'/'1'/'2' keep the
# original meaning of line 4.
pit_root_seed = PIT_ROOT_SEED_MM
global_seed_mm = mesh_size
if run_mode == '3':
    pit_root_seed = mesh_size
    global_seed_mm = PIT_MESH_GLOBAL_MM

# CSV destination: the Results/ folder (absolute path sent by the driver)
if run_mode == '1':
    results_file = os.path.join(results_dir_param, MESH_BASENAME)
elif run_mode == '2':
    results_file = os.path.join(results_dir_param, PIT_RESULTS_BASENAME)
elif run_mode == '3':
    results_file = os.path.join(results_dir_param, PIT_MESH_BASENAME)
else:
    results_file = os.path.join(results_dir_param, RESULTS_BASENAME)
if not os.path.isdir(results_dir_param):
    os.makedirs(results_dir_param)

print("PARSED PARAMS: depth=%.3f, stress=%.3f, job_name=%s, mesh=%.2f, mode=%s%s" % (
    corrosion_depth_mm, stress_amplitude_mpa, job_name, mesh_size, run_mode,
    (", radius=%.2f, n=%d, spacing=%.2f" % (pit_radius_mm, pit_n, pit_spacing)) if pit_mode else ""))
print("RESULT FILE: %s" % results_file)

# ---------------------------------------------------------------
# 2. Geometry
# ---------------------------------------------------------------
ORIGINAL_THICKNESS = 10.0
LENGTH = 100.0
WIDTH = 20.0

# Uniform modes: the plate is thinned uniformly (corrosion_depth_mm = section loss).
# Pit modes: the plate keeps its FULL thickness -- the pits are LOCAL notches; line 1 of the
# parameter file carries the PIT DEPTH, not a section loss (documented in the driver).
if pit_mode:
    pit_depth_mm = corrosion_depth_mm
    effective_thickness = ORIGINAL_THICKNESS
    if not (0.0 < pit_depth_mm < ORIGINAL_THICKNESS):
        raise ValueError("pit depth must be inside (0, thickness): got %.3f" % pit_depth_mm)
else:
    pit_depth_mm = 0.0
    effective_thickness = ORIGINAL_THICKNESS - corrosion_depth_mm
    if effective_thickness <= 0:
        raise ValueError("corrosion_depth > plate thickness")

model_name = 'CorrosionFatigueModel'
mdb.Model(name=model_name, modelType=STANDARD_EXPLICIT)
myModel = mdb.models[model_name]

# --- sketch + part ---
s = myModel.ConstrainedSketch(name='plate_sketch', sheetSize=200.0)
s.rectangle(point1=(0.0, 0.0), point2=(LENGTH, WIDTH))
part = myModel.Part(name='CorrodedPlate', dimensionality=THREE_D, type=DEFORMABLE_BODY)
part.BaseSolidExtrude(sketch=s, depth=effective_thickness)

# --- PIT MODE: cut cylindrical pits into the face z = +thickness -------------------------------
# Geometry choice (documented): a straight cylindrical cut with a flat bottom ROUNDED at the
# root corner (v2.6, radius PIT_CORNER_RADIUS_MM). The earlier SHARP flat-bottom cut is the
# theoretical upper bound of Kt, but its 270-degree material corner is a stress singularity:
# the root stress grows without bound as the mesh is refined (observed ladder Kt = 1.94 / 2.36 /
# 3.22 for root seeds 0.5 / 0.25 / 0.125 mm), so a sharp-corner Kt is not a convergent quantity
# and no FEM run can report one. The constant corner radius keeps the curvature finite (the mesh
# study then converges) and the shape stays more blunt -- closer to the semi-ellipsoidal pits of
# Cerit, Genel, Eksi 2009, Eng. Fail. Anal. 16(10):3167-3172 -- than a sharp cylinder, i.e. it
# remains a conservative-but-physical pit shape.
#
# Cutting strategy (hardened against the API quirks of the user's build, version 2307, exactly
# as recorded in pit_cut_debug.log):
#   1. PRIMARY: assembly-level boolean with a cutter solid built at GLOBAL coordinates. The
#      debug log proves for this build: Model.PartFromBooleanCut does not exist;
#      InstanceFromBooleanCut rejects the keyword instanceToCut= but accepts name= and
#      cuttingInstances=; and the positional call rejects a single instance as arg2
#      ("arg2 ... expecting tuple") -> here the signature is
#      InstanceFromBooleanCut(name, cuttingInstances, originalInstance). The method docstring
#      is probed at runtime, logged, and the kwargs are built from the probed names, so the
#      call adapts to whatever this build accepts; both documented positional orders stay as
#      backups. Every candidate result is verified (volume sanity + pit-root circle edges at
#      the EXPECTED centres) BEFORE it is accepted, and rejected results are deleted again.
#   2. FALLBACK: CutExtrude. This build rejects the keyword flipExtrudeDir, and without a flip
#      the extrusion follows the sketch-plane normal (+z at the top face -> "Cut extrude
#      feature failed" because the tool goes into the empty space above the plate). Direction
#      is therefore controlled by the plane itself: a 3-point datum plane whose normal points
#      DOWN (-z) into the plate cuts where the principal XY datum cannot, and a negative-depth
#      variant covers the opposite convention. Sketch coordinate signs (ysign) are tried both
#      ways; a cut that succeeded at the WRONG place (rejected by the root-edge check) is
#      removed again so the part never keeps stray holes. Every attempt is logged to
#      pit_cut_debug.log in the Codes folder (cae stdout is not forwarded by the driver).
PIT_ROOT_SETS = []
PIT_X_POSITIONS = []
if pit_mode:
    try:
        vol0 = part.getVolume()          # Part.getVolume(): guarded -- not every build has it
    except Exception:
        vol0 = None
    PIT_X_POSITIONS = pit_positions(pit_n, pit_spacing)
    cx, cy = 0.5 * LENGTH, 0.5 * WIDTH
    asm = myModel.rootAssembly

    PIT_DEBUG_LOG = os.path.join(os.getcwd(), 'pit_cut_debug.log')

    def _plog(msg):
        # cae-subprocess stdout does NOT reach the driver console -- diagnostics go to a file
        try:
            with open(PIT_DEBUG_LOG, 'a') as lf:
                lf.write('[%s] %s\n' % (job_name, msg))
        except Exception:
            pass

    _plog('job start: a=%.2f r=%.2f n=%d (cut depth %.2f mm)' % (
        pit_depth_mm, pit_radius_mm, pit_n, pit_depth_mm))
    try:
        _plog('abaqus version: %s' % mdb.version)
    except Exception:
        pass

    def _param_names(method):
        # The first line of an Abaqus method docstring is the exact signature of THIS build,
        # e.g. "InstanceFromBooleanCut(name, cuttingInstances, originalInstance)".
        try:
            doc = (method.__doc__ or '').strip()
            line1 = doc.splitlines()[0]
            i, j = line1.find('('), line1.rfind(')')
            if i < 0 or j <= i:
                return []
            names = []
            for piece in line1[i + 1:j].split(','):
                piece = piece.strip().split('=')[0].strip()
                if piece:
                    names.append(piece)
            return names
        except Exception:
            return []

    # --- runtime API probing: if anything still fails, the next debug log states the truth ---
    try:
        _plog('has Model.PartFromBooleanCut: %s' % hasattr(myModel, 'PartFromBooleanCut'))
    except Exception:
        pass
    try:
        _plog('InstanceFromBooleanCut signature: %s' %
              ','.join(_param_names(asm.InstanceFromBooleanCut)))
    except Exception:
        pass
    try:
        _plog('CutExtrude signature: %s' % ','.join(_param_names(part.CutExtrude)))
    except Exception:
        pass

    def _volume_of(p):
        try:
            return p.getVolume()
        except Exception:
            return None

    def _root_edges_on(p):
        # geometry check (independent of getVolume): a successful pit cut leaves circle edges
        # at z = thickness - a for EVERY pit, AT the expected centres -- this also rejects a
        # cut that landed somewhere else (sketch mapping)
        try:
            for xp in PIT_X_POSITIONS:
                reds = p.edges.getByBoundingBox(
                    xMin=xp - pit_radius_mm - 0.05, xMax=xp + pit_radius_mm + 0.05,
                    yMin=cy - pit_radius_mm - 0.05, yMax=cy + pit_radius_mm + 0.05,
                    zMin=ORIGINAL_THICKNESS - pit_depth_mm - 0.01,
                    zMax=ORIGINAL_THICKNESS - pit_depth_mm + 0.01)
                if len(reds) == 0:
                    return False
            return True
        except Exception:
            return False

    def _part_looks_cut(p):
        # volume sanity: a little below the plate volume -- this also rejects a boolean that
        # went the wrong way (plate used as the cutting tool: result volume ~ 0)
        v_ok = True
        try:
            v = p.getVolume()
            if vol0 is not None and v is not None:
                v_ok = (v < vol0 - 1e-9) and (v > 0.5 * vol0)
        except Exception:
            pass
        return bool(v_ok) and _root_edges_on(p)

    def _cut_succeeded():
        return _part_looks_cut(part)

    _CUT_PARAMS = _param_names(part.CutExtrude)

    def _cut_kwargs(plane, up_edge, up_face, sketch, depth, side, flip=None):
        # build a CutExtrude argument dict from the parameters THIS build really has
        kw = {}
        if 'sketchPlane' in _CUT_PARAMS:
            kw['sketchPlane'] = plane
        if 'sketchUpEdge' in _CUT_PARAMS and up_edge is not None:
            kw['sketchUpEdge'] = up_edge
        elif 'sketchUpFace' in _CUT_PARAMS and up_face is not None:
            kw['sketchUpFace'] = up_face
        if side is not None and 'sketchPlaneSide' in _CUT_PARAMS:
            kw['sketchPlaneSide'] = side
        if 'sketchOrientation' in _CUT_PARAMS:
            kw['sketchOrientation'] = RIGHT
        if 'sketch' in _CUT_PARAMS:
            kw['sketch'] = sketch
        if 'depth' in _CUT_PARAMS:
            kw['depth'] = depth
        if flip is not None and 'flipExtrudeDir' in _CUT_PARAMS:
            kw['flipExtrudeDir'] = flip
        return kw

    _feat_counter = [0]

    def _feature_names(p):
        try:
            return list(p.features.keys())
        except Exception:
            return []

    def _remove_new_features(p, before):
        # a cut that SUCCEEDED at the wrong place (sketch mapping) must not pollute the part
        new_feats = [n for n in _feature_names(p) if n not in before]
        for n in new_feats:
            try:
                del p.features[n]
            except Exception:
                try:
                    p.deleteFeatures((n,))
                except Exception:
                    pass
        if new_feats:
            _plog('removed wrongly-placed cut feature(s): %s' % ', '.join(new_feats))

    def _pit_sketch(tag, ysign):
        sc = myModel.ConstrainedSketch(name='pit_sketch_%s_%d' % (tag, _feat_counter[0]),
                                       sheetSize=200.0)
        for xp in PIT_X_POSITIONS:
            sc.CircleByCenterPerimeter(center=(xp, ysign * cy),
                                       point1=(xp + pit_radius_mm, ysign * cy))
        return sc

    def _boolean_cut():
        # PRIMARY route: cutter solid at GLOBAL coordinates + assembly boolean. The method
        # signature is probed at runtime; kwargs are built from the probed names and the two
        # documented positional orders are kept as backups. Every candidate result is verified
        # (volume sanity + root edges at the expected centres) BEFORE it is accepted.
        cutter = myModel.Part(name='PitCutter', dimensionality=THREE_D, type=DEFORMABLE_BODY)
        sc = myModel.ConstrainedSketch(name='cutter_sketch', sheetSize=200.0)
        for xp in PIT_X_POSITIONS:
            sc.CircleByCenterPerimeter(center=(xp, cy), point1=(xp + pit_radius_mm, cy))
        cutter.BaseSolidExtrude(sketch=sc, depth=pit_depth_mm)   # occupies z in [0, pit_depth]
        bool_sig = _param_names(asm.InstanceFromBooleanCut)
        _plog('boolean: probed signature (%s)' % (','.join(bool_sig) or 'unreadable'))

        def _resolve_result(ret):
            if ret is not None and hasattr(ret, 'getVolume'):
                return ret, getattr(ret, 'name', 'PlateCut')      # Model-level API: returns the Part
            if ret is not None and hasattr(ret, 'partName'):
                return myModel.parts[ret.partName], ret.partName  # assembly API: returns an Instance
            try:
                return myModel.parts['PlateCut'], 'PlateCut'
            except Exception:
                for pn in list(myModel.parts.keys()):
                    if pn not in ('CorrodedPlate', 'PitCutter'):
                        return myModel.parts[pn], pn
            raise RuntimeError('boolean result part not found')

        for plate_dep, cutter_dep in ((OFF, OFF), (ON, ON), (ON, OFF), (OFF, ON)):
            for iname in ('PlateForCut', 'CutterForCut', 'PlateCut'):
                for repo in (asm.features, asm.instances):
                    try:
                        del repo[iname]
                    except Exception:
                        pass
            asm.regenerate()
            asm.Instance(name='PlateForCut', part=part, dependent=plate_dep)
            asm.Instance(name='CutterForCut', part=cutter, dependent=cutter_dep)
            # move the cutter to the top face: z in [thickness - depth, thickness]
            asm.instances['CutterForCut'].translate(vector=(0.0, 0.0, ORIGINAL_THICKNESS - pit_depth_mm))
            asm.regenerate()
            plate_i = asm.instances['PlateForCut']
            cutter_i = asm.instances['CutterForCut']
            attempts = []
            # (1) docstring-driven kwargs -- built from the names this build actually documents
            kw = {}
            if 'name' in bool_sig:
                kw['name'] = 'PlateCut'
            for k in ('originalInstance', 'instanceToCut'):
                if k in bool_sig:
                    kw[k] = plate_i
                    break
            if 'cuttingInstances' in bool_sig:
                kw['cuttingInstances'] = (cutter_i,)
            elif 'cuttingInstance' in bool_sig:
                kw['cuttingInstance'] = cutter_i
            if len(kw) >= 3:
                attempts.append(('kwargs(%s)' % ','.join(sorted(kw.keys())),
                                 lambda: asm.InstanceFromBooleanCut(**kw)))
            # (2) positional (name, cuttingInstances, originalInstance) -- matches the observed
            #     parser behaviour of this build ("arg2 ... expecting tuple")
            attempts.append(('positional(name, cutters, original)',
                             lambda: asm.InstanceFromBooleanCut('PlateCut', (cutter_i,), plate_i)))
            # (3) legacy positional order, last resort
            attempts.append(('positional(name, original, cutters)',
                             lambda: asm.InstanceFromBooleanCut('PlateCut', plate_i, (cutter_i,))))
            # (4) model-level PartFromBooleanCut, only if this build has it
            if hasattr(myModel, 'PartFromBooleanCut'):
                m_sig = _param_names(myModel.PartFromBooleanCut)
                mkw = {}
                if 'name' in m_sig:
                    mkw['name'] = 'PlateCut'
                for k in ('instanceToCut', 'originalInstance'):
                    if k in m_sig:
                        mkw[k] = plate_i
                        break
                if 'cuttingInstances' in m_sig:
                    mkw['cuttingInstances'] = (cutter_i,)
                if len(mkw) >= 3:
                    attempts.append(('model kwargs(%s)' % ','.join(sorted(mkw.keys())),
                                     lambda: myModel.PartFromBooleanCut(**mkw)))
            errs = []
            ok_part = None
            for tag, fn in attempts:
                try:
                    cand, cand_name = _resolve_result(fn())
                    if _part_looks_cut(cand):
                        ok_part = cand
                        _plog('boolean cut ok via %s (dependent %s/%s)' % (
                            tag, plate_dep, cutter_dep))
                        break
                    _plog('boolean result REJECTED by the geometry check (%s): volume=%s, '
                          'root_edges=%s' % (tag, _volume_of(cand), _root_edges_on(cand)))
                    for repo in (asm.features, asm.instances):
                        try:
                            del repo['PlateCut']
                        except Exception:
                            pass
                    try:
                        del myModel.parts[cand_name]
                    except Exception:
                        pass
                except Exception as e:
                    errs.append('repr=%r str=%s' % (e, e))
            for fname in ('PlateForCut', 'CutterForCut', 'PlateCut'):
                for repo in (asm.features, asm.instances):
                    try:
                        del repo[fname]
                    except Exception:
                        pass
            if ok_part is not None:
                for leftover in ('CorrodedPlate', 'PitCutter'):
                    try:
                        if leftover != ok_part.name:
                            del myModel.parts[leftover]
                    except Exception:
                        pass
                return ok_part, True
            if errs:
                _plog('boolean cut failed (dependent %s/%s): %s' % (
                    plate_dep, cutter_dep, ' | '.join(errs)))
        return part, False

    def _datum_cut_attempt():
        # FALLBACK route 1: sketch on a datum plane at z = thickness with GLOBAL coordinates.
        # D1: principal XY plane (normal +z) -- covers builds whose cut follows the -normal.
        # D2: 3-point plane whose normal points DOWN (-z) -- on builds without the
        #     flipExtrudeDir keyword the extrusion follows the plane normal, so D2 cuts INTO
        #     the plate where D1 would cut into the empty space above it.
        try:
            d1 = part.DatumPlaneByPrincipalPlane(principalPlane=XYPLANE, offset=ORIGINAL_THICKNESS)
            dp1 = part.datums[d1.id]
        except Exception as e:
            _plog('datum plane 1 (principal XY) creation failed: %r' % e)
            dp1 = None
        try:
            # point order chosen so the plane normal points DOWN into the plate (right-hand rule)
            d2 = part.DatumPlaneBy3Points(point1=(0.0, 0.0, ORIGINAL_THICKNESS),
                                          point2=(0.0, WIDTH, ORIGINAL_THICKNESS),
                                          point3=(LENGTH, 0.0, ORIGINAL_THICKNESS))
            dp2 = part.datums[d2.id]
        except Exception as e:
            _plog('datum plane 2 (3-point, normal down) creation failed: %r' % e)
            dp2 = None
        try:
            da_ret = part.DatumAxisByPrincipalAxis(principalAxis=XAXIS)
            da = part.datums[da_ret.id]
        except Exception as e:
            _plog('datum axis creation failed: %r' % e)
            da = None
        top_faces = part.faces.getByBoundingBox(xMin=-0.01, xMax=LENGTH + 0.01, yMin=-0.01, yMax=WIDTH + 0.01,
                                                zMin=ORIGINAL_THICKNESS - 0.01, zMax=ORIGINAL_THICKNESS + 0.01)
        up_face = top_faces[0] if len(top_faces) else None
        if dp1 is None and dp2 is None:
            return False
        for plane, ptag in ((dp1, 'principal'), (dp2, 'normaldown')):
            if plane is None:
                continue
            for ysign in (1.0, -1.0):
                for side in (SIDE1, SIDE2):
                    # direction variants: the flip kwarg if the build supports it, else +/- depth
                    if 'flipExtrudeDir' in _CUT_PARAMS:
                        variants = [(pit_depth_mm, False, 'flip=OFF'), (pit_depth_mm, True, 'flip=ON')]
                    else:
                        variants = [(pit_depth_mm, None, 'depth+'), (-pit_depth_mm, None, 'depth-')]
                    for depth_v, flip_v, vtag in variants:
                        _feat_counter[0] += 1
                        sk = _pit_sketch('datum_%s' % ptag, ysign)
                        before = _feature_names(part)
                        try:
                            part.CutExtrude(**_cut_kwargs(plane, da, up_face, sk, depth_v, side, flip_v))
                        except Exception as e:
                            _plog('CutExtrude (datum %s ysign=%g side=%s %s) failed: repr=%r str=%s' % (
                                ptag, ysign, side, vtag, e, e))
                            continue
                        if _cut_succeeded():
                            _plog('datum-plane cut ok (%s, ysign=%g, side=%s, %s)' % (
                                ptag, ysign, side, vtag))
                            return True
                        _remove_new_features(part, before)
        return False

    def _plain_cut_attempt():
        # FALLBACK route 2: plain sketch projected on the top face itself. The face-relative
        # sketch-origin convention differs between builds, hence the three coordinate tags:
        # 'global'/'global-yflip' assume the origin at (0, 0), 'centered' the plate centre.
        # A cut that succeeded at the wrong place fails the root-edge check and its feature
        # is removed again, so the part never keeps stray holes.
        top_faces = part.faces.getByBoundingBox(xMin=-0.01, xMax=LENGTH + 0.01, yMin=-0.01, yMax=WIDTH + 0.01,
                                                zMin=ORIGINAL_THICKNESS - 0.01, zMax=ORIGINAL_THICKNESS + 0.01)
        if len(top_faces) == 0:
            return False
        top_face = top_faces[0]
        up_edges = part.edges.getByBoundingBox(xMin=-0.01, xMax=LENGTH + 0.01, yMin=-0.01, yMax=0.01,
                                               zMin=ORIGINAL_THICKNESS - 0.01, zMax=ORIGINAL_THICKNESS + 0.01)
        if len(up_edges) == 0:
            up_edges = top_face.edges
        if len(up_edges) == 0:
            return False
        up_edge = up_edges[0]
        for coord_tag, centre_of in (('global', lambda xp: (xp, cy)),
                                     ('global-yflip', lambda xp: (xp, -cy)),
                                     ('centered', lambda xp: (xp - cx, 0.0))):
            for side in (SIDE1, SIDE2):
                if 'flipExtrudeDir' in _CUT_PARAMS:
                    variants = [(pit_depth_mm, False, 'flip=OFF'), (pit_depth_mm, True, 'flip=ON')]
                else:
                    variants = [(pit_depth_mm, None, 'depth+'), (-pit_depth_mm, None, 'depth-')]
                for depth_v, flip_v, vtag in variants:
                    _feat_counter[0] += 1
                    sk = myModel.ConstrainedSketch(name='pit_sketch_face_%s_%d' % (
                        coord_tag.replace('-', '_'), _feat_counter[0]), sheetSize=200.0)
                    for xp in PIT_X_POSITIONS:
                        c = centre_of(xp)
                        sk.CircleByCenterPerimeter(center=c, point1=(c[0] + pit_radius_mm, c[1]))
                    before = _feature_names(part)
                    try:
                        part.CutExtrude(**_cut_kwargs(top_face, up_edge, top_face, sk, depth_v, side, flip_v))
                    except Exception as e:
                        _plog('CutExtrude (on-face %s side=%s %s) failed: repr=%r str=%s' % (
                            coord_tag, side, vtag, e, e))
                        continue
                    if _cut_succeeded():
                        _plog('on-face cut ok (%s coords, side=%s, %s)' % (coord_tag, side, vtag))
                        return True
                    _remove_new_features(part, before)
        return False

    part_bool, bool_ok = _boolean_cut()
    if bool_ok:
        part = part_bool
    if not _cut_succeeded():
        _plog('boolean route did not yield a cut -- trying datum-plane CutExtrude')
        _datum_cut_attempt()
    if not _cut_succeeded():
        _plog('datum route did not yield a cut -- trying on-face CutExtrude variants')
        _plain_cut_attempt()
    if not _cut_succeeded():
        raise RuntimeError("PIT MODE: the pit cut failed with every available method "
                           "(assembly boolean, datum-plane CutExtrude, on-face CutExtrude). "
                           "Open pit_cut_debug.log in the Codes folder -- it records the probed "
                           "API signatures and the exact error of every attempt on this Abaqus "
                           "version; send it back.")
    _plog('final: volume %s -> %s' % (vol0, _volume_of(part)))
    # --- v2.6: round the sharp pit-root corner (remove the re-entrant-corner singularity) -------
    # A flat-bottom cylindrical pit has a 270-degree material corner at (r, thickness - a); the
    # elastic stress there is singular, so Kt grows with mesh refinement without converging.
    # A constant corner radius makes the curvature finite and the mesh study well-posed. The
    # fillet is applied to the root circle edges the cut leaves at z = thickness - a, then
    # VERIFIED by volume: on a concave (reflex) material edge a fillet ADDS material, so the
    # volume must increase slightly while staying below the plate volume. A rejected fillet
    # falls back to the sharp pit and the CSV row records fillet_mm = 0 -- never mistake a
    # sharp row for a rounded one.
    PIT_FILLET_INFO = {'applied': False, 'rho': 0.0}
    _rho_f = min(PIT_CORNER_RADIUS_MM, 0.5 * min(pit_depth_mm, pit_radius_mm))
    _root_fillet_edges = []
    _root_fillet_arrays = []
    try:
        for _xp in PIT_X_POSITIONS:
            _e = part.edges.getByBoundingBox(
                xMin=_xp - pit_radius_mm - 0.05, xMax=_xp + pit_radius_mm + 0.05,
                yMin=cy - pit_radius_mm - 0.05, yMax=cy + pit_radius_mm + 0.05,
                zMin=ORIGINAL_THICKNESS - pit_depth_mm - 0.01,
                zMax=ORIGINAL_THICKNESS - pit_depth_mm + 0.01)
            if len(_e) == 0:
                _root_fillet_edges = []
                _root_fillet_arrays = []
                break
            _root_fillet_edges.extend(list(_e))
            _root_fillet_arrays.append(_e)
    except Exception as e_coll:
        _plog('root edge collection for the fillet failed: %r' % e_coll)
        _root_fillet_edges = []
        _root_fillet_arrays = []
    if _root_fillet_edges and _rho_f > 0:
        # v2.7: Abaqus has NO Part.filletEdges (v2.6 failed on exactly that). The fillet method of
        # a Part is Part.Round(radius, edgeList). The accepted form of edgeList differs between
        # builds/recorded macros (flat tuple of Edge objects vs tuple of edge sequences), so the
        # forms are tried in turn; each attempt is VERIFIED by volume and rolled back if it fails.
        _round = getattr(part, 'Round', None)
        if _round is None:
            _plog('Part has no Round method (attributes with "ound"/"illet": %s)'
                  % ','.join([n for n in dir(part) if 'ound' in n or 'illet' in n]))
        else:
            try:
                _plog('Round signature: %s' % (','.join(_param_names(_round)) or 'unreadable'))
            except Exception:
                pass
            _attempts = [
                ('kw radius, edgeList=tuple(edges)',
                 lambda: _round(radius=_rho_f, edgeList=tuple(_root_fillet_edges))),
                ('kw radius, edgeList=tuple(edge sequences)',
                 lambda: _round(radius=_rho_f, edgeList=tuple(_root_fillet_arrays))),
                ('positional radius, tuple(edges)',
                 lambda: _round(_rho_f, tuple(_root_fillet_edges))),
                ('positional radius, tuple(edge sequences)',
                 lambda: _round(_rho_f, tuple(_root_fillet_arrays))),
            ]
            for _label, _call in _attempts:
                _v_pre = _volume_of(part)
                _feat_pre = _feature_names(part)
                try:
                    _call()
                    _v_post = _volume_of(part)
                    _fil_ok = False
                    try:
                        _fil_ok = (_v_post is not None and _v_pre is not None
                                   and _v_post > _v_pre + 1e-9 and _v_post < vol0)
                    except Exception:
                        pass
                    if _fil_ok:
                        PIT_FILLET_INFO['applied'] = True
                        PIT_FILLET_INFO['rho'] = _rho_f
                        _plog('root fillet ok via Round [%s]: rho=%.3f mm, volume %s -> %s '
                              '(corner singularity removed)' % (_label, _rho_f, _v_pre, _v_post))
                        break
                    _plog('root fillet REJECTED [%s] (volume %s -> %s is not a material-adding fillet)'
                          % (_label, _v_pre, _v_post))
                    _remove_new_features(part, _feat_pre)
                except Exception as e_f:
                    _plog('root fillet attempt [%s] failed: %r' % (_label, e_f))
                    try:
                        _remove_new_features(part, _feat_pre)
                    except Exception:
                        pass
            if not PIT_FILLET_INFO['applied']:
                _plog('root fillet: all Round forms failed -- sharp pit kept, fillet_mm=0')
    else:
        _plog('root fillet skipped (root edges=%d, rho=%.3f) -- sharp pit kept, fillet_mm=0'
              % (len(_root_fillet_edges), _rho_f))
    print("PIT MODE: %d pit cut(s): depth=%.2f mm, radius=%.2f mm, X=%s (mm)%s" % (
        pit_n, pit_depth_mm, pit_radius_mm, ['%.1f' % v for v in PIT_X_POSITIONS],
        (', root corner rounded at %.2f mm' % PIT_FILLET_INFO['rho']) if PIT_FILLET_INFO['applied']
        else ' (SHARP corner -- the fillet failed, see pit_cut_debug.log)'))

# ---------------------------------------------------------------
# 3. Material (with / without plasticity)
#
# NOTE correction: the material data of Wang et al. (2025) was used before, but the
# fatigue-life model (compute_fatigue_life.py) uses the Q550E steel of Liu et al. (2021)
# -- two different papers/grades were being mixed. Now everything is taken consistently
# from the same source (Liu et al. 2021).
#
# Source: Liu, X., Xiao, L., Cai, C.S., Zhang, J., Wang, L. (2021). "Fatigue
# Properties Investigation of Corroded High-Performance Steel Specimens."
# Journal of Materials in Civil Engineering, 33(1), 04020410. Table 3
# ("Mechanical properties"), Q550E uncorroded reference plate:
#   Yield (f_y) = 639.0 MPa (engineering), UTS (f_u) = 696.8 MPa (engineering)
#   DOI: 10.1061/(ASCE)MT.1943-5533.0003508
#
# @article{liu2021fatigue,
#   author = {Liu, Xinhua and Xiao, Linfa and Cai, C. S. and Zhang, Jianren and Wang, Lei},
#   title = {Fatigue Properties Investigation of Corroded High-Performance Steel Specimens},
#   journal = {Journal of Materials in Civil Engineering},
#   volume = {33}, number = {1}, pages = {04020410}, year = {2021},
#   doi = {10.1061/(ASCE)MT.1943-5533.0003508}
# }
#
# NOTE UNVERIFIED PLACEHOLDER: the elongation (A_gt) data of Liu et al. (2021) is not
# available in the information extracted so far -- only yield/UTS were obtained. The
# plastic-strain point of the hardening curve is therefore still a placeholder
# (elongation=15% assumed, a typical range for HSLA steels, not Liu's own value).
# Before setting USE_PLASTICITY=True, replace this value with the actual elongation
# extracted from the Liu et al. paper.
#
# Engineering -> TRUE stress/plastic-strain conversion:
#   true_stress = eng_stress * (1 + eng_strain)
#   true_plastic_strain = ln(1+eng_strain) - true_stress/E
#   At the yield point the strain is negligible (~0.3%), so true ~= engineering (639.0->640.9, a negligible difference)
#   At the UTS point (placeholder elong=15%): true_stress=801.32 MPa, true_plastic_strain=0.1359
#
# E = 210000 MPa, nu = 0.3 -- verified by convention (universal constants for structural
#   steels, 200-210 GPa range, valid across grades)
#
# Limitation (documentation): this script runs a static
# single-load-step FEA -- it does not simulate cyclic fatigue; it extracts the static
# peak/mean stress and feeds an empirical S-N (Basquin) equation outside (stress-life approach).
#
# Limitation (documentation): no convergence study at mesh size=1.0 mm was carried out --
# a separate mesh-refinement sensitivity run is recommended before use.
# ---------------------------------------------------------------
mat = myModel.Material(name='Q550_Steel')
mat.Elastic(table=((210000.0, 0.3), ))
if USE_PLASTICITY:
    mat.Plastic(table=((640.94, 0.0), (801.32, 0.1359)))  # true stress/plastic strain; UTS-strain point is placeholder, see note above

myModel.HomogeneousSolidSection(name='PlateSection', material='Q550_Steel', thickness=None)
part.SectionAssignment(region=(part.cells,), sectionName='PlateSection')

# ---------------------------------------------------------------
# 4. Assembly, mesh, and gauge section set
# ---------------------------------------------------------------
a = myModel.rootAssembly
inst = a.Instance(name='PlateInstance', part=part, dependent=ON)

part.seedPart(size=global_seed_mm, deviationFactor=0.1)
if pit_mode:
    # local refinement at the pit root: the root circle edges of each pit (v2.6: the TWO tangent
    # circles that bound the corner-fillet band, z = thickness-a .. thickness-a+rho). The root
    # stress converges slowest there; the global seed alone under-resolves it.
    try:
        zt = ORIGINAL_THICKNESS
        rho_f = PIT_FILLET_INFO['rho'] if PIT_FILLET_INFO.get('applied') else 0.0
        root_edges = part.edges.getByBoundingBox(xMin=-0.01, xMax=LENGTH + 0.01, yMin=-0.01, yMax=WIDTH + 0.01,
                                                 zMin=zt - pit_depth_mm - 0.01,
                                                 zMax=zt - pit_depth_mm + rho_f + 0.01)
        if len(root_edges):
            part.seedEdgeBySize(edges=root_edges, size=pit_root_seed, constraint=FINER,
                                deviationFactor=0.1)
            print("PIT MODE: %d root edge(s) seeded at %.3f mm (global seed %.2f mm, fillet %.2f mm)"
                  % (len(root_edges), pit_root_seed, global_seed_mm, rho_f))
    except Exception as e_seed:
        print("PIT MODE: root edge seeding skipped (%s) -- the global seed still applies" % e_seed)
if pit_mode:
    # The boolean-cut solid (plate with cylindrical holes) is NOT meshable with this build's
    # default hex technique: generateMesh() returns WITHOUT raising but leaves ZERO elements
    # (every --pits job of the 2026-12-04 run died at "No element found in the gauge region"
    # with an empty part.elements). Pit mode therefore meshes explicitly with quadratic
    # tetrahedra (C3D10 on a FREE tet layout) -- the standard choice for notch-root stress
    # fields, and tet free meshing cannot fail on this geometry the way hex does. A C3D4
    # fallback covers the pathological case, and the element/node counts go to
    # pit_cut_debug.log so a failure is diagnosable without the (invisible) cae stdout.
    try:
        part.setMeshControls(regions=part.cells, elemShape=TET, technique=FREE)
    except Exception as e_mc:
        _plog('setMeshControls(TET, FREE) failed: %r' % e_mc)
    try:
        et1 = mesh.ElemType(elemCode=C3D10, elemLibrary=STANDARD)
        et2 = mesh.ElemType(elemCode=C3D10, elemLibrary=STANDARD)
        et3 = mesh.ElemType(elemCode=C3D10, elemLibrary=STANDARD)
        part.setElementType(regions=(part.cells,), elemTypes=(et1, et2, et3))
    except Exception as e_et:
        _plog('setElementType(C3D10) failed: %r' % e_et)
    part.generateMesh()
    try:
        _plog('mesh (C3D10/TET, global seed %.2f): %d elements, %d nodes' % (
            global_seed_mm, len(part.elements), len(part.nodes)))
    except Exception:
        pass
    if len(part.elements) == 0:
        # last resort: linear tets always mesh (at the cost of a stiffer notch-root response)
        try:
            part.clearMesh()
        except Exception:
            pass
        try:
            lt1 = mesh.ElemType(elemCode=C3D4, elemLibrary=STANDARD)
            lt2 = mesh.ElemType(elemCode=C3D4, elemLibrary=STANDARD)
            lt3 = mesh.ElemType(elemCode=C3D4, elemLibrary=STANDARD)
            part.setElementType(regions=(part.cells,), elemTypes=(lt1, lt2, lt3))
            part.generateMesh()
            _plog('C3D4 fallback mesh: %d elements' % len(part.elements))
        except Exception as e_fb:
            _plog('C3D4 fallback failed: %r' % e_fb)
else:
    part.generateMesh()

a.regenerate()

all_elements = inst.elements
print("DIAGNOSTIC: total elements in instance = %d" % len(all_elements))

GAUGE_X_MIN = LENGTH * 0.25
GAUGE_X_MAX = LENGTH * 0.75

gauge_elements = inst.elements.getByBoundingBox(
    xMin=GAUGE_X_MIN, xMax=GAUGE_X_MAX,
    yMin=-1, yMax=WIDTH + 1,
    zMin=-1, zMax=effective_thickness + 1
)
print("DIAGNOSTIC: gauge_elements found via inst.elements = %d" % len(gauge_elements))

if len(gauge_elements) == 0:
    print("DIAGNOSTIC: retrying with part.elements instead of inst.elements ...")
    gauge_elements = part.elements.getByBoundingBox(
        xMin=GAUGE_X_MIN, xMax=GAUGE_X_MAX,
        yMin=-1, yMax=WIDTH + 1,
        zMin=-1, zMax=effective_thickness + 1
    )
    print("DIAGNOSTIC: gauge_elements found via part.elements = %d" % len(gauge_elements))

if len(gauge_elements) == 0:
    # full failure report -> pit_cut_debug.log (the cae stdout never reaches the driver console)
    try:
        _nx = [n.coordinates[0] for n in inst.nodes]
        _nx_txt = ('%.3f to %.3f' % (min(_nx), max(_nx))) if _nx else 'EMPTY'
    except Exception as e_nx:
        _nx_txt = 'unavailable (%r)' % e_nx
    print("DIAGNOSTIC: instance node X range = %s" % _nx_txt)
    if pit_mode:
        _plog('FATAL: no gauge elements (X %.2f..%.2f): part.elements=%d, inst.elements=%d, '
              'part.nodes=%d, instance node X range = %s'
              % (GAUGE_X_MIN, GAUGE_X_MAX, len(part.elements), len(inst.elements),
                 len(part.nodes), _nx_txt))
    raise RuntimeError(
        "No element found in the gauge region (X range: %.2f to %.2f), "
        "for either the instance or the part. See the DIAGNOSTIC lines above%s."
        % (GAUGE_X_MIN, GAUGE_X_MAX, " and pit_cut_debug.log" if pit_mode else "")
    )

a.Set(elements=gauge_elements, name='GaugeSet')
print("Gauge set created with %d elements (X: %.1f to %.1f)" % (
    len(gauge_elements), GAUGE_X_MIN, GAUGE_X_MAX))

# --- PIT MODE: element sets around each pit root (notch-root stress extraction) ----------------
# The root of a cut of depth a sits at z = thickness - a. A generous bounding box around each
# root is taken; if a box comes up empty (coarse mesh), that pit is skipped and the CSV carries
# the global gauge maximum as fallback with root_found = 0 (the figure/summary flags it).
if pit_mode:
    for i, xp in enumerate(PIT_X_POSITIONS):
        pad = max(pit_radius_mm, pit_depth_mm, 0.5)
        root_box = inst.elements.getByBoundingBox(
            xMin=xp - pad, xMax=xp + pad,
            yMin=0.5 * WIDTH - pad, yMax=0.5 * WIDTH + pad,
            zMin=ORIGINAL_THICKNESS - pit_depth_mm - pad, zMax=ORIGINAL_THICKNESS - 0.05)
        if len(root_box):
            a.Set(elements=root_box, name='PITROOTSET%d' % i)
            PIT_ROOT_SETS.append('PITROOTSET%d' % i)
    print("PIT MODE: root element sets: %s" % (PIT_ROOT_SETS or 'NONE (fallback to the gauge maximum)'))

# ---------------------------------------------------------------
# 5. Step, boundary conditions, load
# ---------------------------------------------------------------
myModel.StaticStep(name='LoadStep', previous='Initial',
                   initialInc=0.1, minInc=1e-08, maxInc=0.1)

fixed_faces = inst.faces.getByBoundingBox(xMin=-0.01, xMax=0.01,
                                           yMin=-1, yMax=WIDTH + 1,
                                           zMin=-1, zMax=effective_thickness + 1)
loaded_faces = inst.faces.getByBoundingBox(xMin=LENGTH - 0.01, xMax=LENGTH + 0.01,
                                            yMin=-1, yMax=WIDTH + 1,
                                            zMin=-1, zMax=effective_thickness + 1)

# --- NEW: Create a node set from fixed_faces for diagnostic reaction-force check ---
a.Set(faces=fixed_faces, name='FixedFaceSet')

myModel.EncastreBC(name='FixedEnd', createStepName='Initial',
                    region=regionToolset.Region(faces=fixed_faces))

a.Surface(name='LoadSurf', side1Faces=loaded_faces)
myModel.Pressure(name='AxialLoad', createStepName='LoadStep',
                  region=a.surfaces['LoadSurf'],
                  magnitude=-stress_amplitude_mpa)

# ---------------------------------------------------------------
# 6. Job creation, submission and monitoring
# ---------------------------------------------------------------
myModel.rootAssembly.regenerate()

job = mdb.Job(name=job_name, model=model_name, description='')
job.submit()
job.waitForCompletion()

# ---------------------------------------------------------------
# 7. Extract results (from the gauge section, retrieving the Set from the ODB)
# ---------------------------------------------------------------
odb_path = job_name + '.odb'
if not os.path.exists(odb_path):
    # NOTE correction: previously glob('*.odb')[0] opened any ODB -- results of a wrong job
    # could silently slip in. Now only this job's own ODB is accepted.
    msg_file = job_name + '.msg'
    if os.path.exists(msg_file):
        with open(msg_file, 'r') as f:
            msg_content = f.read()
        if "THE ANALYSIS HAS BEEN COMPLETED" in msg_content:
            raise RuntimeError("Analysis completed but ODB '%s' not found. "
                               "Check field output settings." % odb_path)
        else:
            raise RuntimeError("Job failed. Last lines from .msg:\n%s" % msg_content[-2000:])
    else:
        raise RuntimeError("ODB file '%s' not found and no .msg file exists." % odb_path)

from odbAccess import openOdb
odb = openOdb(path=odb_path)
step = odb.steps['LoadStep']

if not step.frames:
    raise RuntimeError("No frames in step 'LoadStep'.")

last_frame = step.frames[-1]
stress_field = last_frame.fieldOutputs['S']

try:
    gauge_set = odb.rootAssembly.elementSets['GAUGESET']
except KeyError:
    raise RuntimeError(
        "'GaugeSet' not found in the ODB. Available element sets: %r" %
        (list(odb.rootAssembly.elementSets.keys()),)
    )

gauge_stress = stress_field.getSubset(region=gauge_set)
stress_values = [v.maxPrincipal for v in gauge_stress.values]

if not stress_values:
    raise RuntimeError("No stress values found in the gauge set.")

max_stress = max(stress_values)
mean_stress = sum(stress_values) / len(stress_values)

print("GAUGE-SECTION STRESS: max=%.2f MPa, mean=%.2f MPa (n=%d values)" % (
    max_stress, mean_stress, len(stress_values)))

# --- NEW DIAGNOSTIC BLOCK: reaction force check (before odb.close) ---
try:
    rf_field = last_frame.fieldOutputs['RF']
    fixed_node_set = odb.rootAssembly.nodeSets['FIXEDFACESET']
    rf_subset = rf_field.getSubset(region=fixed_node_set)
    total_rf1 = sum(v.data[0] for v in rf_subset.values)  # axial (X) direction
    loaded_area_actual = WIDTH * effective_thickness
    implied_stress_from_force = abs(total_rf1) / loaded_area_actual

    print("DIAGNOSTIC: total axial reaction force = %.3f N" % total_rf1)
    print("DIAGNOSTIC: applied_stress = %.3f | stress-from-RF/actual-area = %.3f" % (
        stress_amplitude_mpa, implied_stress_from_force))
except Exception as e:
    print("DIAGNOSTIC: reaction force check failed: %s" % e)

# --- PIT MODE: notch-root stress and Kt ---------------------------------------------------------
# Kt = sigma_root / sigma_nominal: the stress-concentration factor (definition per Peterson's
# Stress Concentration Factors, Pilkey & Pilkey, 3rd ed., Wiley 2008). In linear elasticity Kt
# is independent of the load level (superposition); the driver's two-stress jobs verify this.
# Fallback: the global gauge maximum, flagged with root_found = 0 in the CSV.
root_max_stress = max_stress
root_found = 0
if pit_mode:
    root_vals = []
    for sname in PIT_ROOT_SETS:
        try:
            rset = odb.rootAssembly.elementSets[sname]
            sub = stress_field.getSubset(region=rset)
            vals = [v.maxPrincipal for v in sub.values]
            if vals:
                root_vals.append(max(vals))
        except KeyError:
            pass
    if root_vals:
        root_max_stress = max(root_vals)
        root_found = 1
kt_root = root_max_stress / stress_amplitude_mpa if stress_amplitude_mpa > 0 else float('nan')
kt_gauge = max_stress / stress_amplitude_mpa if stress_amplitude_mpa > 0 else float('nan')
if pit_mode:
    print("PIT MODE: root stress=%.2f MPa (root set found=%d) -> Kt_root=%.3f | Kt_gauge_max=%.3f"
          % (root_max_stress, root_found, kt_root, kt_gauge))
    if not (max_stress > 0.0 and root_max_stress > 0.0):
        # v2.8: an ODB without stress (unfinished solve) must NOT become a CSV row of zeros
        print("PIT MODE ERROR: maximum principal stress = %.3f MPa (not > 0) -- the solve did not "
              "finish; no result row written for this job" % max_stress)
        odb.close()
        sys.exit(1)

odb.close()

# ---------------------------------------------------------------
# 8. Write the results to the output file (Results/ folder -- path sent by the driver)
# ---------------------------------------------------------------
if pit_mode:
    # pit results go to their own files (uniform-loss CSVs stay untouched)
    header = ("job_name,pit_depth_mm,pit_radius_mm,n_pits,spacing_mm,applied_stress_mpa,mesh_size_mm,"
              "root_max_principal_stress_mpa,kt_root,gauge_max_principal_stress_mpa,kt_gauge_max,"
              "mean_principal_stress_mpa,fillet_mm,root_found\n")
    result_line = "%s,%.4f,%.4f,%d,%.3f,%.4f,%.4f,%.4f,%.5f,%.4f,%.5f,%.4f,%.3f,%d\n" % (
        job_name, pit_depth_mm, pit_radius_mm, pit_n, pit_spacing, stress_amplitude_mpa, mesh_size,
        root_max_stress, kt_root, max_stress, kt_gauge, mean_stress,
        PIT_FILLET_INFO['rho'] if PIT_FILLET_INFO.get('applied') else 0.0, root_found)
elif mesh_study:
    # mesh-study results go to a separate file (the training data stays clean)
    header = ("job_name,corrosion_depth_mm,applied_stress_mpa,mesh_size_mm,n_elements,"
              "max_principal_stress_mpa,mean_principal_stress_mpa\n")
    result_line = "%s,%.4f,%.4f,%.4f,%d,%.4f,%.4f\n" % (
        job_name, corrosion_depth_mm, stress_amplitude_mpa, mesh_size, len(all_elements), max_stress, mean_stress)
else:
    header = ("job_name,corrosion_depth_mm,applied_stress_mpa,effective_thickness_mm,"
              "max_principal_stress_mpa,mean_principal_stress_mpa\n")
    result_line = "%s,%.4f,%.4f,%.4f,%.4f,%.4f\n" % (
        job_name, corrosion_depth_mm, stress_amplitude_mpa, effective_thickness, max_stress, mean_stress)

write_header = not os.path.exists(results_file)
with open(results_file, 'a') as f:
    if write_header:
        f.write(header)
    f.write(result_line)

print("DONE: %s -> max=%.2f MPa, mean=%.2f MPa (written to %s)" % (
    job_name, max_stress, mean_stress, results_file))
