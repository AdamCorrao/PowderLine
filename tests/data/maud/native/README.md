# Native `maud.rietveld` test fixtures (MAUD 3.09)

Hand-derived recipes for the native MAUD schema and the writer's goldens.
The data arrays are the LaB6 example's (`examples/example_LaB6/input.json`,
NSLS-II 28-ID-1, λ = 0.1665 Å, 4096 points from 0.647° to 15.867° 2θ); the
values are worked out as below.

| Fixture | What it is |
|---|---|
| `lab6_rietveld.json` | LaB6 calibrant, Bragg-Brentano: I₀, a power-series background, the Caglioti W and U, η, the crystallite size and the microstrain refined; cell and atoms fixed. Leaves out the volume fraction, the absorption, the asymmetry and every setting, so it gives the four default warnings |
| `lab6_corrections.json` | LaB6 with every correction and model the writer has: a refined 2θ offset, a sample displacement with the goniometer radius, a sample layer, asymmetry, a two-term η, a Chebyshev background and a background peak, March-Dollase texture, La as `La3+`, La's Uaniso refined as one tie group, the crystallite size alone, d-spacing limits and every setting stated. The fit window is open at the top, so the writer adds a padding point. Exercises the writer; not a physical model |
| `ties_multiphase.json` | Compute only (iterations 0): three phases with symmetry ties (MgZn₂ in `P 63/m m c`: Zn2 on 6h with y = 2x − 1, Zn1's Uaniso on 2a with U22 = U11 and U12 = U11/2; a `P -3 m 1` phase with O on 6i, y = −x; a `C 1 2 1` phase, which MAUD needs as `C2:b1`), Debye-Scherrer, two wavelength lines, xraylib's atomic data, and nothing that may be left out stated. The window starts at the data's first point |
| `scale_path.json` | The scale path: every volume fraction fixed (LaB6 0.9 and the `P -3 m 1` phase of `ties_multiphase` 0.1, summing to exactly 1), I₀ fixed at 1, each phase's `scale` stated and refined from 1, with `lab6_rietveld`'s other refinements; 5 iterations. MAUD refines the scales and keeps I₀ and the fractions as written. The second phase is not in the data, so its scale falls towards 0; not a physical model |

## Derivations

- **Data.** `lab6_rietveld`: the example's 4096 points as they are.
  `lab6_corrections`: every second point (2048, from index 0); `ties_multiphase`
  and `scale_path`: every fourth point (1024, from index 0), to keep the fixtures
  and the MAUD runs of the tests small.
  The weights are the example's.
- **Structure.** LaB6 from the example: `P m -3 m`, a = 4.15682 Å, La at
  (0, 0, 0) with Uiso 0.00858 Å², B at (½, ½, 0.2021) with Uiso 0.009 Å². In
  `lab6_corrections` La's Uaniso is U11 = U22 = U33 = 0.00858 Å² (the same
  displacement; cubic, so one tie group) and the cell is refined.
- **Instrument.** λ = 0.1665 Å, weight 1. Polarization: the example states
  GSAS-II's P = 0.99; MAUD's degree of linear polarization is p = 2P − 1 =
  0.98 (MAUD's factor is twice GSAS-II's). No monochromator (0°), polarization
  plane angle 0°.
- **Profile starts.** Caglioti W = 0.0002 deg² and U = 0.002 deg², V = 0,
  η = 0.3: round starting values for MAUD to refine, not converted from
  another engine's parameters. `lab6_corrections` adds η₁ = 0 (fixed), an
  asymmetry of 500 without tan θ dependence (truncation 0.4°; with tan θ
  dependence at these low angles the tail is very long and the refinement
  runs away), a 2θ offset starting at 0, a displacement z = 0.01 mm (MAUD's
  convention, four times the usual s) with a 1000 mm goniometer radius, and
  a layer of 5 × 10⁶ Å.
- **Background.** `lab6_rietveld`: a power series 10 + 0·2θ + 0·2θ²
  (counts), refined. `lab6_corrections`: a 4-term Chebyshev series starting
  at 10, 0, 0, 0 and a broad background peak at 4° (area 5, HWHM 1.5°,
  η 0.5, fixed) inside the window.
- **Sample broadening.** Crystallite size 1000 Å (MAUD's convention) and an
  r.m.s. microstrain of 1e-4, both refined; `lab6_corrections` states the
  size only (no strain broadening). Texture: March-Dollase along (0 0 1),
  r = 0.95, b = w = 0.5 (MAUD's defaults), fixed.
- **`ties_multiphase`.** MgZn₂: a = 5.221 Å, c = 8.567 Å; Mg at (⅓, ⅔, 0.0629),
  Zn1 at the origin with U11 = 0.01, U33 = 0.015, U12 = 0.005 Å², Zn2 at
  (0.8305, 0.661, ¼). The `P -3 m 1` and `C 1 2 1` phases are invented to
  carry their sites (Si and O; a = 4.9 Å, c = 5.4 Å; a = 7.1, b = 4.3,
  c = 5.2 Å, β = 104°). Volume fractions 0.5, 0.3, 0.2 and I₀ 1, fixed;
  a second line at 0.1670 Å with weight 0.3; degree of polarization 0.5 at
  10°; W, U and η as above with η₁ = 0.001.
- **`scale_path`.** `lab6_rietveld.json` with I₀ fixed at 1, LaB6's
  `volume_fraction` 0.9 and `scale` 1, refined, and the `P -3 m 1` phase
  of `ties_multiphase.json` added unchanged except for `volume_fraction` 0.1
  and `scale` 1, refined; 5 iterations, every other setting left out as in
  `lab6_rietveld`.

## Goldens (`golden/`)

What the writer produces for each fixture: `<fixture>.par` with the
intensity data rows replaced by `<data rows>` (the test checks the rows
apart), and `<fixture>.settings.tsv`. This form was checked against MAUD 3.09:
MAUD reads back every item unchanged (numbers at its single precision; its
own space-group labels and the iteration count of the run excepted), adds
only results and what it derives from the structure, computes exactly core's
fit window, and its "off" forms equal their explicit equivalents.
`tests/test_maud_writer.py` checks that the writer still emits them;
regenerate with `python tests/test_maud_writer.py --regenerate` only as a
deliberate change, and check the new form against MAUD again.

## No MAUD output here

Nothing MAUD produced is committed: no output `.par`, `fit.cif` or console
text. The tests that read MAUD's output (`tests/test_maud_output.py`,
marker `maud`) run MAUD from the `maud` environment on `lab6_corrections`
and `scale_path` (5 iterations each) and `ties_multiphase` (compute only)
each time, about 5 s together; the reader's engine-free tests use text they write themselves.
