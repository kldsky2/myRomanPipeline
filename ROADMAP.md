# Development roadmap

[Filter the requirements register](BACKLOG.csv) · [Current CLI workflow](WORKFLOW.md)

The goal is one reproducible project recipe per science question. Prefer official products and supported APIs. Add a separate method only where it answers a documented need. A completed run is not a detection or a statement of photometric accuracy.

A05: L1 now prefers MastMissions; compare --resolver astroquery and legacy on an independent network with explicit frozen IDs. Require a validated object path and anonymous size/version and range HEAD checks before enabling direct S3. Resolver resets do not establish permission denial. No product transfer during preflight.

F42: Compact CLI in roman.py only. Keep named options and full help. Compare local inventories and selection with long forms; no automatic transfer or implicit pair selection.

A11: [UTC daily WFI reports](DAILY.md). Check WFI and CAOM separately on Nexus. Validate pagination, exposure IDs, footprint gaps, schedule parsing and live cadence before enabling any scheduled updates.

## Branches and scope

| Branch | Former name | Scope |
| --- | --- | --- |
| `main` | unchanged | Default stable line. No automatic promotion from a development branch. |
| `v0.1-nexus` | `integration/nexus-phase1` | Nexus baseline at `9536724`. |
| `v0.2-science-loop` | `integration/science-loop` | Workflow integration; code baseline `39f6497`. Single-frame control verified, not a general calibration certification. |
| `v0.4-rapid` | new | [RAPID](RAPID.md) and [local differences](DIA.md); field validation pending. |
| `v0.5-pid` | new | A09: PID metadata, descriptions and public product inventory on the stable baseline. |
| `v0.6-unified` | new | PID and local DIA integration on the earlier stable baseline. |
| `v0.7-local` | new | Local summaries, resumable PID inventories and SFFT search / atlas on the unified photometry baseline. |
| `v0.8-target` | new | A10 filters, RAP04 full-frame search and F41 fixed-position follow-up with optional per-exposure L4 overlays. |
| `v0.9-daily` | new | A11: [UTC daily WFI reports](DAILY.md), coverage history and schedule import. Live Nexus validation pending. |

These are development lines, not release tags. New lines use `vMAJOR.MINOR-short-description` in ancestry order. Create a branch when implementation starts, not for an empty placeholder. Reference a full commit for scientific reproduction. To update an existing clean clone on the old science-loop branch (only if the new local name does not exist):

```sh
git fetch origin &&
git branch -m integration/science-loop v0.2-science-loop &&
git branch --set-upstream-to=origin/v0.2-science-loop v0.2-science-loop
git status -sb
```

F41: local target follow-up on native frames, linked to RAP04 and F15. Cached grids with optional L4 overlays and WFI labels and separate LC/SED checked; field photometry validation, deblending and calibrated multi-band fluxes pending.

A10 local summary: verify verbose absolute paths and combined product/filter selection against the exported inventory.

Local candidate RAP04: [coordinate-free SFFT search](DIA.md) on two same-band exposures. Validate signed recovery across tile seams and check masked or failed coverage before field use. Not a deployment claim.

## Proposed milestones, not installed features

### v0.3 — official-first workflow

- [ ] W05: persist official measurements, uncertainties and flags before an optional CrowdScope comparison. Reuse suitable catalogs first. Require an explicit RomanCal rerun. Verify a failed secondary leaves the primary intact and reports partial completion. The local prototype is not included in this documentation update.
- [ ] W04: propagate parent exposure, input digest and declared provenance through every table. Reading a local file does not prove it is an archive product.
- [ ] W02: consolidate environment checks and one sanitized ZIP, including failure logs, with the CLI. Distinguish version discovery from import and reference validation.
- [ ] W01: verify one project recipe from plan through matching, quality flags and a compact report. Test missing catalogs, cache reuse, a multi-exposure server run and isolated branch failure. Update agent instructions and deployment notes before promotion.
- [ ] W03: check official notices, known issues, CRDS mappings, software releases and notebook changes. Record affected versions, impact and regression results. Do not silently upgrade, download or recalibrate.

### v0.4 — official processing integration

- [ ] Connect local archive manifests and official associations to the standard MosaicPipeline. Keep outlier detection and catalog creation in the reference path. Compare custom settings with that baseline, including coverage, units, WCS and quality masks.
- [ ] Expose multi-band catalogs, shared segmentation and forced measurements where supported. Verify filter membership, missing bands and provenance on a reproducible fixture.

### v0.5 — science deliverables

- [ ] Deliver per-exposure and per-band measurements, light curves, SEDs, positions and uncertainty budgets. Distinguish missing coverage, non-detection and a validated upper limit.
- [ ] Add difference imaging, transient checks, cross-instrument association, reusable figures and reports as science cases require. Validate with controls and recovery tests.

### Parallel research, not a prerequisite for routine work

Keep C03 saturated cores rejected pending wing and residual checks. For C04 test template normalization, aperture conventions and neighbor sensitivity on held-out stars; do not impose a universal correction. Prioritize empirical PSF validation, crowded-field competition and injection recovery when needed. Keep phase 3B closed; move follow-ups into the register.

## Updating the register

Initial import: 123 baseline records, 39 phase-two records and 21 phase-three records. Nine IDs recur. The **174 unique IDs** include implemented, partially verified and deferred work, not 174 open defects. They comprise 65 features, 61 science improvements, 39 validation items and 9 bugs. Milestone themes are not extra numbered tickets.

1. Search by ID and change description. Preserve stable IDs and all source phases. Update overlapping rows instead of counting them twice. For a distinct gap, allocate the next unused number in its family: A archive, C crowded fields, D detector/astrometry, E exposure planning, F forced photometry, P PSF, R simulation, W workflow.
2. Recorded state is the latest imported note per ID, not a fresh audit of every feature. P0 takes precedence over P1 and P2; Unranked means no priority was recorded. Planning tracks are proposed review windows, not delivery promises. Review means unallocated; Research runs alongside milestones.
3. For each change record an acceptance criterion, tested scope, commit or PR, remaining limitations and next test. Distinguish local checks, Nexus execution and scientific validation. Retain failed cases. Use synthetic or public examples only; never commit private logs, data, absolute paths or credentials.
4. Before merging, check unique IDs, reconcile counts, run relevant regressions and verify the intended branch and deployment commit. Update this page and the register together.

RAP05: Offline review of RAP04 candidates. Local tests cover reversal and masked residuals. Require injections and independent detector checks before assigning reliability.
