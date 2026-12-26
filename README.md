# PC-3143 · Outward Particle Flux in the Outer Pellet Deposition Zone Under ELM Suppression

Partial result toward **PC-3143** (`PC-003143`, *research_frontier*, `plasma` / `fusion-plasmas`), posed from Yoshida et al., *Nucl. Fusion* **65**(3), 033001 (2025), [`doi:10.1088/1741-4326/ad8ced`](https://doi.org/10.1088/1741-4326/ad8ced) (Section 2.4.3.3, pp. 15–16).

## Contents

| Path | Description |
| --- | --- |
| [`proof.md`](proof.md) | Four verified theorems on the physical radial particle-continuity PDE, experimental comparisons (MAST `#24743` uniform-$D$ and matched $D_{\mathrm{out}}$ scans; DIII-D `n=2` RMP scan), illustrative ITER 15 MA / 5.3 T / `Q=10` pellet-cycle regime map, and forensic audit of the earlier `fam18` `solve.cpp` surrogate. |
| [`model.py`](model.py) | Pure-stdlib dimensional SI 1D flux-surface continuity solver (Scharfetter–Gummel finite volumes, exact half-cell outer Dirichlet BC, exact analytic tridiagonal Newton nonlinear BE solver, Kahan particle balance, asymmetric critical-gradient TEM + two-zone screened RMP closure). |
| [`verify.py`](verify.py) | Pure-stdlib verifier for Theorems 1–4 (including corrected Theorem 3 corollary and counterexample), MAST uniform-$D$/$D_{\mathrm{out}}$ scans, DIII-D scan, ITER 15 MA reference case + 12-config refinement archive + 30-cell $(D_0, s_{\mathrm{RMP}})$ sign-reversal scan, `--refinement`, and `--tamper` suite (13 adversarial checks). |
| [`verify.sh`](verify.sh) | Deterministic entry point (`PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1`). |
| [`check_output.txt`](check_output.txt) | Byte-identical output of `sh verify.sh`. |
| [`data/mast_24743_garzotti2014.json`](data/mast_24743_garzotti2014.json) | Exact IDL vector coordinates extracted from `arXiv:1403.6005` (`fig2ter.epsi`, 624 markers; `integrals_ter.epsi`, 8 points) plus Table 1 verbatim from Garzotti et al. (2014). |
| [`data/diiid_rmp_hu2019.json`](data/diiid_rmp_hu2019.json) | Tick-calibrated 300-dpi digitization of Hu et al. (2019) Fig. 5a (4 DIII-D ISS `n=2` RMP pump-out shots vs TM1) with axis-calibration residuals and error bars. |
| [`data/iter_polevoi2018_fig5.json`](data/iter_polevoi2018_fig5.json) | Tick-calibrated 300-dpi digitization of Yoshida et al. (2025) Fig. 5 (ITER 15 MA / 5.3 T / `Q=10` pre- and post-pellet `90 mm^3` profiles, reproduced from Polevoi et al.). |
| [`data/iter_convergence_pc3143.json`](data/iter_convergence_pc3143.json) | Full 12-configuration grid (`N = 64, 128, 256`), time-step (`100–800` steps/cycle), and spin-up (`20–60` cycles) refinement archive with `tol = 1e-12` analytic Newton, legacy 3-pass Picard residual audit, and Theorem 3 corollary/counterexample checks. |
| [`data/round2_scans_pc3143.json`](data/round2_scans_pc3143.json) | Revision-2 sensitivity scans: MAST `#24743` uniform-$D$ (`0.0175–2.0`) and matched asymmetric $D_{\mathrm{out}}$ (`0.1–2.0`, $D_{\mathrm{in}}=0.0175$) scans (`tol=1e-10`), plus 30-cell ITER $(D_0, s_{\mathrm{RMP}})$ periodic-steady-state regime map (`out/pel = 1.00000`, `tol=1e-12`). |
| [`data/surrogate_audit_pc3143.json`](data/surrogate_audit_pc3143.json) | SHA-256-fingerprinted summary of all 4,096 realizations (8 cases × 512 reps) from the archived `PC-3143` `fam18` `edge()` prototype (raw 226.76 MB shards not redistributed). |
| [`log.md`](log.md) | Concise chronological research and verification log. |
| [`trace/events.jsonl`](trace/events.jsonl) | Redacted, timestamped development trajectory. |
| [`LICENSE`](LICENSE) | Apache-2.0 (code) / CC BY 4.0 (text, proofs, extracted datasets). |

## Quick Reproduction

Requires only Python 3 (zero third-party packages):

```sh
sh verify.sh
PYTHONDONTWRITEBYTECODE=1 python3 verify.py --tamper
```

`sh verify.sh` exits `0` deterministically (~38–42 s on a single CPU thread) and reproduces `check_output.txt` byte-for-byte. Run `PYTHONDONTWRITEBYTECODE=1 python3 verify.py --refinement` to recompute the live grid/time-step refinement subset (`N=64, 128`, `steps=100, 200`).

## Scope & Open Status

**PC-3143 remains open.** This partial result provides a reduced 1D physical model benchmarked against DIII-D `n=2` RMP pump-out (1 fitted scalar) and MAST `#24743` relaxation sensitivity scans (which favor moderate $D_{\mathrm{out}} \sim 0.7\text{ m}^2/\text{s}$ on profile shape but uniform $D \sim 0.2\text{–}0.3\text{ m}^2/\text{s}$ on core fueling, rather than validating fixed $D_{\mathrm{out}} = 2.0, D_{\mathrm{in}} = 0.0175$), four certified analytical/numerical results, and an illustrative ITER `(D_0, s_RMP)` regime map showing both amplification (`ratio > 1`) and attenuation (`ratio < 1`) of the pulsing pedestal penalty; it does **not** supply full-$f$ global electromagnetic gyrokinetic turbulence simulations, nonlinear 3D plasma-response MHD coupled dynamically to pellet ablation/plasmoid drift, or unified multi-machine experiments measuring simultaneous shallow-pellet deposition and full RMP ELM suppression.
