# LightUnfoldPY

> **Status:** Early research prototype (work in progress). APIs, file formats, and module structure are still evolving.
>
> **AI USAGE:** No AI-generated codes are used in the code.

**LightUnfoldPY** is a lightweight band-unfolding tool for **Quantum ESPRESSO (QE)** supercell calculations, designed for large systems—especially with **spin-orbit coupling (SOC)**—where loading all wavefunctions and band data into memory at once is impractical.

## Why LightUnfoldPY?

Tools such as `BandUPpy` can require substantial RAM on large supercells or SOC runs. `LightUnfoldPY` takes a streaming-style approach:

* **K-point-by-k-point loading:** Loads wavefunctions (`load_WF`) and energies (`load_energy`) one supercell k-point at a time rather than holding the full dataset in memory simultaneously.
* **Lower peak memory for large / SOC cells:** Reduces memory pressure when unfolding bands on larger cells or spinor calculations.
* **Direct primitive k-path unfolding:** Generates primitive-cell k-paths (`Generate_kpts_from_path`), maps them onto unique supercell k-points (`Generate_Klist_sc`), and computes spectral weights per primitive k-point.

## Current Structure

* `Generate_kpts_from_path(paths, weights)` — Builds primitive-cell k-point paths in crystal coordinates.
* `Unfold` — Maps primitive k-points to supercell k-points, computes unfolding weights (`Compute_Spectral_k`), and writes `unfolded_bandstructure.dat` (or `unfolded_bandstructure_bo.dat` when `band_ordered=True`).
* `ParseQE` (`Bands`) — Interface to Quantum ESPRESSO output/data (`prefix`, `outdir`, `tr_mat`).

## Planned Work (TODO)

* Band-by-band output formatting helper and plotting scripts
* Orbital / atomic projection support
* Memory and runtime benchmarks against `BandUPpy` on large SOC systems
* Packaging, tests, and CLI entry points
