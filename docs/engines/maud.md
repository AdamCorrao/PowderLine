# MAUD

The `maud.rietveld` schema validates recipes for MAUD 3.09, through the API
and `pixi run powderline <recipe.json> --validate-only`. Running MAUD is not
available yet. Installation, license, citation and the remaining engine notes
come with the gateway's release.

## Phase scale

| Symbol | Quantity | Recipe field | MAUD key |
|---|---|---|---|
| I₀ | Incident intensity | `instrument.incident_intensity` | `_pd_proc_intensity_incident` |
| v | Volume fraction of a phase | `phases.<phase>.volume_fraction` | `_pd_phase_atom_%` |
| S | Scale factor of a phase | `phases.<phase>.scale` | `_riet_par_phase_scale_factor` |

MAUD computes each phase's diffracted intensity in proportion to I₀ · v · S.
S is MAUD's optional phase scale factor. Leave `scale` out for 1, fixed; a
stated `scale` is ≥ 0.

### What MAUD does with the fractions

- **MAUD rescales refined volume fractions before every computation.** It
  scales the refined fractions so that all fractions sum to 1 (the refined
  ones to 1 minus the fixed ones), and multiplies I₀ by the fractions' sum
  before the rescaling, even a fixed I₀.
- **Fixed fractions that sum to more than 1 are rescaled too.** With every
  fraction fixed, MAUD divides each by their sum and multiplies I₀ by it. The
  computed pattern is unchanged; only the reported I₀ and fractions differ.
  Fixed fractions that sum to 1 or less are used as written.
- **MAUD reads a number longer than 12 characters in single precision.**
  1/3 written as `0.3333333333333333` is read as 0.33333334, so three such
  fractions sum to 1.00000002 and are rescaled. The fractions MAUD prints
  after a refinement are single precision and often sum just above 1.
- **MAUD's weight % ignores S.** MAUD computes it from v and the phases'
  densities only.
- **A refined S, I₀ or v never turns negative.** MAUD replaces a value pushed
  below 0 by its absolute value.

Details: {ref}`EB-100 <eb-100>`.

### One phase

`volume_fraction` is 1, fixed, or left out. Carry the scale with
`incident_intensity` or with the phase's `scale`, as you prefer. Refining
either gives the identical fit; the refined value is reported in the field
you refined. Refining both is a validation error.

### Several phases: two paths

Every phase states its `volume_fraction`. The scale is then refined in one of
two ways.

| | Fraction path | Scale path |
|---|---|---|
| Refined | Two or more `volume_fraction` | `scale`, per phase |
| Fixed | `incident_intensity`; `scale` left out or 1 | Every `volume_fraction` |
| Stays as written | The fixed fractions | The fractions and a fixed `incident_intensity` |
| Composition | MAUD's own weight % | v · S · ρ, normalized (ρ the phase's density) |

The fraction path is MAUD's own quantitative phase analysis. MAUD's action
for refining all scale parameters frees every nonzero volume fraction and
leaves I₀ and every S fixed. The scale path keeps every fixed value as you
wrote it, for example when one run's output recipe starts the next run.

### The fraction path

```json
"instrument": {"incident_intensity": [1000.0, false]},
"phases": {
  "Si": {"volume_fraction": [0.25, false]},
  "Al2O3": {"volume_fraction": [0.4, true]},
  "ZnO": {"volume_fraction": [0.35, true]}
}
```

Only the scale fields are shown. Refine at least two volume fractions. A
fixed fraction may stand beside them at any value ≥ 0: a phase whose amount
you know, or a phase that has disappeared. A fraction fixed at 0 gives
exactly the fit without that phase.

Keep `incident_intensity` fixed. MAUD still moves it when it rescales the
fractions; the output recipe will report MAUD's value. MAUD's weight % gives
the composition.

Validation refuses:

| Recipe | Why |
|---|---|
| Exactly one fraction refined | MAUD resets it to 1 minus the fixed ones before every computation, so it cannot move. The fit moves I₀ instead, and the fraction's uncertainty means nothing. |
| Fixed fractions that sum to 1 or more beside free ones | MAUD zeroes the free fractions, or rewrites the fixed ones. |
| Every fraction 0 | MAUD sets I₀ to 0: there is no pattern. |
| `incident_intensity` refined with the fractions | Both carry the same scale, so the solution is not unique. |
| A refined `scale` | It mixes the two paths. |
| A fixed `scale` other than 1 | MAUD's weight % ignores S, so it would misreport the composition. |

### The scale path

```json
"instrument": {"incident_intensity": [1000.0, false]},
"phases": {
  "Al2O3": {"volume_fraction": [0.4, false], "scale": [1.0, true]},
  "ZnO": {"volume_fraction": [0.6, false], "scale": [1.0, true]}
}
```

Fix every volume fraction and refine `scale` per phase. The fractions and a
fixed `incident_intensity` stay exactly as written, as long as the fractions
sum to at most 1 as MAUD reads them. The composition is v · S · ρ, normalized
over the phases. PowderLine reports it once runs are available: MAUD's own
weight % ignores S.

Only the products I₀ · v · S change the pattern. So:

- Among `incident_intensity` and the `scale` of every phase that contributes
  (`volume_fraction` > 0 and `scale` > 0), keep at least one fixed.
  Otherwise the overall scale is undetermined, and validation refuses the
  recipe.
- A refined `scale` on a phase whose `volume_fraction` is 0 is a validation
  error: it has no effect on the pattern.
- You may refine `incident_intensity` alone, with every `scale` fixed: a
  known composition rescaled by one factor.

Without an absorbing layer, the scale path and the fraction path describe
the same physical model, with the same fit and the same composition
(PowderLine writes no microabsorption correction; see Absorption below).

#### `maud_volume_fractions_rescaled`

The fixed fractions sum to more than 1 as MAUD reads them, so MAUD will
divide them by their sum and multiply `incident_intensity` by it. The
computed pattern is the same, but the output recipe reports MAUD's values.
The warning suggests fractions MAUD keeps as written: each fraction divided
by the sum and truncated to 9 decimals.

Fractions copied from MAUD's own output often meet this, because MAUD prints
them in single precision.

### A known amount of one phase

The fractions are volume fractions, and MAUD assumes the crystalline phases
make up the whole sample: the fractions sum to 1. Convert a weighed-in
amount with the phases' densities: v₁ = (w₁/ρ₁) / Σⱼ (wⱼ/ρⱼ), with w the
weight fractions.

With three or more phases, use the fraction path: fix the known phase's
fraction beside the free ones, as in the fraction-path example.

With two phases, only one fraction could be refined, which validation
refuses. Use the scale path instead: state both fractions, fix the known
phase's `scale` and refine the other's.

```json
"instrument": {"incident_intensity": [1000.0, true]},
"phases": {
  "Si": {"volume_fraction": [0.3, false], "scale": [1.0, false]},
  "ZnO": {"volume_fraction": [0.7, false], "scale": [1.0, true]}
}
```

Si's fixed `scale` anchors the overall scale, which `incident_intensity`
then carries. The two phases' weight ratio is the ratio of their v · S · ρ,
so ZnO's amount follows from Si's known one.

### Absorption

:::{note}
With an absorbing sample layer (`corrections.absorption`), MAUD weights the
layer's absorption by the stated volume fractions. On the scale path the
absorption then follows the stated fractions, not v · S, so the two paths
are not the same model.
:::

## Behaviors

Each entry says what MAUD does on its own and what PowderLine does about it.
Messages and the changelog cite these IDs.

```{include} ../_generated/eb_maud.md
```
