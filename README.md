# Six young asteroid families found by crowding and confirmed by their angles

**Shrish Premkrishna** · 23 December 2026

[Read the paper](paper/paper.pdf) · [LaTeX source](paper/paper.tex) · [Member list](data/members.csv) · [Expected objections](OBJECTIONS.md) · [Checksums](SHA256SUMS)

When two asteroids collide, the pieces stay on nearly the same orbit but slowly turn to point in all directions. We looked for tight crowds of asteroids in orbit size, shape and tilt, and then wound the directions back as a separate test. In six crowds that we could not find in any published list of asteroid families, they come together within the last few million years. Asteroids that were not in the search catalogue fit too.

The search builds on the catalogue and the family lists of D. Nesvorný and co-workers and complements their own search for young families. On synthetic families younger than 1 million years ours finds about the same share as theirs at its standard link length, and a longer link finds more. At 2–5 million years thermal drift spreads the members, and a longer link in their search or the separate angle test in ours each finds about twice as many as the standard link (31 and 32 of 91, against 14). Theirs also works for groups of three or four asteroids; ours needs five.

| How sure | What |
|---|---|
| Well supported | Six young families: (2431) Skovoroda, (21096), (1925) Franklin-Adams, (159088), (4284) Kaho, (17517) |
| Likely | (2431) broke up about 0.7 million years ago, and (21096), (159088), (4284) and (17517) about 2 million, good to a factor of 1.7 in two cases out of three |
| Unproven | A seventh group around (25952), a candidate; 17 more knots that pass the first tests only; that nobody has reported the six before (we found no earlier report) |

**This work was done by AI agents (Claude, Anthropic) under the author's direction. No human expert has reviewed it.**

## Rebuild

```sh
sh rebuild.sh
```

This downloads the public inputs (about 330 MB, two files at a time, since the lists sit on a scientist's own web pages), repeats the search, the angle test, the test on asteroids that were not in the catalogue, the check against the Belgrade elements and the scoring of the synthetic families, then remakes the tables, the figures and the PDF. It needs Python 3.12 with the packages in `requirements.txt`, a C compiler with OpenMP (on a Mac: `brew install libomp`), and `pdflatex` or [Tectonic](https://tectonic-typesetting.github.io). It takes about 15 minutes on 8 cores; `FAM_CORES=4 sh rebuild.sh` uses fewer.

* `sh rebuild.sh quick` downloads only the catalogue and the family list, and remakes the tables, figures and PDF from the results stored in `data/`.
* `sh rebuild.sh full` also repeats the orbit integrations behind the synthetic families and the ages (several hours). In the other modes these are read from `data/`.
* On another processor the last digits of anything integrated will differ, and chaotic orbits can differ by more, so expect some stored files not to match their checksums exactly. The synthetic runs over 1.2 million years, with and without drift, and the ages of our groups and of the published families come from a Linux machine, everything else, including the 5-million-year elements of all 480 synthetic families, from an Apple M4 Pro. Those ages were then repeated on the Mac (ours: `data/age_ours8_repeat.csv`).
* Not repeatable from here: the first round of the tests, which the paper mentions, and the cutting of the orbit files from the Minor Planet Center file of 21 December 2026, which is not kept online.

## What is where

* `code/search.py`: crowding, then the angle test. `code/blur.py`: how many knots appear without small-scale structure. `code/newbodies.py`: the test on asteroids that were not in the catalogue. `code/afp.py`: the same crowding in independent elements.
* `code/synth.py`, `code/detect.py`: synthetic families and what each of the two searches finds. `code/remeasure.py`, `code/nodrift.py`, `code/realism.py`: checks that the comparison is fair, and what limits it.
* `code/recipe.py`: the published 5D recipe on the real catalogue.
* `code/tracks.py`, `code/age.py`: ages, and their checks on synthetic and published families.
* `code/wh.c`, `code/null.c`: the orbit integrator and the counting loop of the angle test. `code/check_*.py`: self-checks.
* `data/knots.csv`: every knot with its test result; `data/knots_more_draws.csv`: the unlisted ones near the limit, tested with 20 times the draws. `data/members.csv`: members of the seven groups.
* `data/orbits_census.csv`: orbits of the 47 published families of 0.3–5 million years used to check the ages: members of their knots with orbit code 5 or better, the 20 nearest the centre. (22766), (51866) and (481085) are left out because fewer than six such orbits remain.
* `code/make_inputs.py`: how the shipped orbit files were cut from the Minor Planet Center file of 21 December 2026, which changes daily and is not kept online.

## Sources

* Proper elements, angles, the census of 335 families and the young-family lists: D. Nesvorný and co-workers, Southwest Research Institute (ApJS 274, 25; ApJS 283, 63; Icarus 443, 116768). The 153 families of the first paper are also in the NASA Planetary Data System, [doi:10.26033/5hyq-6k90](https://doi.org/10.26033/5hyq-6k90).
* Independent elements and families: Asteroid Families Portal, University of Belgrade (Radović et al. 2017).
* Orbits: data provided by the International Astronomical Union's Minor Planet Center. Planet positions: JPL Horizons.

## Licences

* Paper and figures: [CC BY 4.0](LICENSE-PAPER.txt). Code: [MIT](LICENSE-CODE.txt).
* `data/`: our own derived tables are CC BY 4.0. The excerpts from other sources keep their terms: orbits (`orbits_*.csv`) from the Minor Planet Center, catalogue rows in `members.csv` from Nesvorný et al. (2024), planet positions (`planets.npz`) from JPL.
