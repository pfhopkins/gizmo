# subcloud_unit

Tests of SUBCLOUD, the molecular-cloud finder (`structure/subcloud/`). The standalone driver `subcloud_driver.cc` runs
the same pipeline as GIZMO (`subcloud_run.h`) on particles from a file; `subcloud_check.py` reads the output with h5py
and numpy only. Bars were written down before the first run. Units: pc, km/s, Msun.

Run in a batch job: `module load gcc openmpi hdf5-mpi; python3 test/subcloud_unit/test_subcloud_unit.py` (or pytest).

## T-C1 kernels (`test_subcloud_unit.cc`)
- Linking with a per-cell radius equals a brute-force union-find for 3,000 cells whose radii span a factor 30, open and
  across a periodic edge; groups numbered by decreasing size; a set spanning half the box is refused.
- A pair at 0.999 of the pair length (the larger of the two radii) links, at 1.001 it does not.
- Nearest-point search equals brute force.
- Lineage rule: an ancestor counts only for a child born after the previous output (child bit at or above the member's
  generation then); a sibling split off earlier and its children get no entry.

## T-C2 planted clouds
Lattice spheres (spacing 0.3 pc, kernel radius 0.6 pc) in 5,000 unselected background cells, 41 stars, a cluster file.

| sphere | cells | cell mass | f_H2 | group, subhalo | expected |
|---|---|---|---|---|---|
| S1 | 2,000 | 1 | 0.9 | 0, 0 | cloud; 30 stars inside; clusters 0 and 2 inside |
| S2 | 800 | 1 | 0.9 | 0, 0 | cloud |
| S3 | 300 | 1 | 0.9 | 0, 1 | cloud |
| S4 | 100 | 1 | 0.9 | 1, 2 | cloud; 1 star inside |
| S5 | 40 | 3 | 0.9 | 0, 1 | cloud (120 Msun) |
| X1 | 20 | 1 | 0.9 | 0, 0 | none: below 32 cells |
| X2 | 60 | 1 | 0.1 | 0, 0 | none: below the H2 cut |
| X3 | 50 | 1 | 0.9 | 0, 0 | none: 50 Msun, below 100 Msun |

Bars: exactly 5 clouds; each cloud's member keys = exactly the planted cells; CloudMass and CloudMassH2 to 1e-12;
centre of mass to 1e-10; rms radius, velocity dispersion, kinetic energy to 1e-10 and potential energy to 1e-9 of direct
sums; thermal energy, mean density, temperature, metallicity to 1e-12; virial parameter of S1 within 15% of the uniform
sphere; host subhalo, group, mass fraction 1 and most-bound key; the 30 + 1 stars listed, the 10 far stars not;
clusters: [S1, none, S1] (20 of 25, 4 of 9, 5 of 5 member stars inside S1); header counts (3,310 selected cells,
3 search sets, 7 linked sets). The same input permuted gives an identical file. The same set in comoving coordinates
(a = 0.5) with S1 across the edge of a periodic box, and with a fixed linking length of 0.5 pc, gives the same clouds
and physical properties. With S5 split 28 / 12 cells between subhalo 1 and no subhalo and the whole group searched:
5 clouds, S5 hosted by subhalo 1 with mass fraction 0.7. (Reported, no bar: the same searched per host.)

Correction of the bar text of the study (section 15) before any run: S5 has cells of 3 Msun (40 cells of 1 Msun are
below the 100 Msun minimum), and X3 was added for the mass minimum.

## T-C5 cloud trees: three outputs, links by hand
Cells of 4 Msun on lattices (spacing 0.5 pc, kernel radius 1 pc), all in one group and subhalo. Keys follow the code's
rule (a split or spawn gives the newborn child + 2^generation; both generations rise by one).

Output 0, clouds: A 40 cells, B 50, C 40, D 40, F 100, G 40 (five cells of 4.5 Msun), H 60, I 40, J 40. Outside:
a sibling of A's first cell from an earlier split (12 Msun, not selected) and a star that A's second cell spawned
earlier.

Changes to output 1: B and C merge; D falls below the density cut; E forms (40 new cells) and takes up the old sibling
of A's cell; F fragments into F1 (60 cells) and F2 (40); in G five cells of 4.5 Msun absorb five of 4 Msun and five
cells split into halves; in H 15 cells turn into stars, 10 cells spawn a star (cell 4 -> 3 Msun; stars of 1 Msun, one
of 20 Msun, born exactly at the time of output 0: star formation runs after the output in a step, so it counts); one
cell of I moves to J; the old sibling of A's cell spawns a star of 7 Msun (no entry: the cleared bit is below the
member's generation, so A forms 0).

| previous | descendant | shared mass | gas surviving | stars formed |
|---|---|---|---|---|
| A (160) | A | 160 | 160 | 0 (the old star does not count) |
| B (200) | BC | 200 | 200 | 0 |
| C (160) | BC | 160 | 160 | 0 |
| D (160) | none | - | 160 | 0 |
| F (400) | F1 | 240 | 400 | 0 |
| G (162.5) | G | 142.5 = 5 x 4.5 + 25 x 4 + 10 x 2 | 142.5 | 0 |
| H (240) | H | 170 = 35 x 4 + 10 x 3 | 170 | 89 = 15 x 4 + 9 x 1 + 20 |
| I (160) | I | 156 | 160 | 0 |
| J (160) | J | 160 | 160 | 0 |

| current | main progenitor | shared mass |
|---|---|---|
| A (160) | A | 160 |
| BC (360) | B (the larger share) | 200; progenitor chain: B and C in increasing number |
| E (172) | none (the old sibling of A's cell is no link) | - |
| F1 (240), F2 (160) | F, F | 240, 160; descendant chain of F: F1 and F2 in increasing number |
| G (162.5) | G | 142.5 |
| H (170) | H | 170 |
| I (156) | I | 156 |
| J (164) | J | 160 |

Members linked through an ancestor: 5 (the split children in G); by their own key: 390.

Changes to output 2: A and E merge without the old sibling (80 cells); F1 falls below the density cut; the rest stays.
Descendants: A -> AE (160), E -> AE (160), BC -> BC (360), F1 -> none, F2 (160), G (162.5), H (170), I (156), J (164).
Main progenitor of AE: E (equal shared mass 160; E is the more massive previous cloud, 172 against 160). No stars
formed (the stars of output 1 are older than output 1), no member linked through an ancestor. One key with child bit
30 set is counted in the header.

Bars: every cloud number, descendant, main progenitor and chain entry equals the tables; masses to 1e-12 (one weight is
a quotient); the permuted inputs give identical catalogue and link files; control with the lineage rule off: G shares
132.5 and H forms 60.

## Check tool
`subcloud_check.py structure <outdir> <num>`, `snapshot <outdir> <num> <snapshot>`, `same <a> <b>`; see its header.
