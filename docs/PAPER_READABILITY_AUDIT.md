# Paper readability and release-status audit

Audit date: 2026-12-29.

## Findings and changes

| Requirement | Finding before revision | Revision |
|---|---|---|
| Natural, readable prose | Accurate prose sometimes reads as a procedural audit and assumes research vocabulary | Rewrote the experiment explanation around the task, learning choices, and observable outcome; shortened or explained technical phrases |
| Variables explained through the experiment | Core outcome metrics are interpreted, but seeds, training steps, checkpoint selection, and learning settings need clearer introductions | Added plain-language definitions, worked reward/error examples, and a project-specific reader guide |
| No active draft status | LFP uses a draft header, filename, and README language; DQN already uses manuscript status | Both use RESEARCH REPORT in the branded header and manuscript.pdf as the primary PDF; active draft wording removed |
| Scientific accuracy | Results, scope restrictions, and AI-assistance disclosures are relevant | Kept all measured values, uncertainty definitions, assistance disclosures, and study limitations; changed no experiments |

The main argument can be followed without prior machine-learning experience. Exact architecture details and equations remain for technical readers. This is an editorial judgment, not a claim about authorship detection. Natural prose does not change the disclosed use of AI assistance.

## Publication meaning

These are completed independent research reports. Removing draft status does not imply peer review, conference acceptance, or IEEE endorsement. The LFP report remains a validation study with reserved-test performance unevaluated; the DQN report includes its completed reserved assessment.

The branded and unbranded PDFs retain IEEEtran conference geometry, two-column 10-point body text, and white pages. The company header is an additional brand layer; venue-specific submission rules still apply.

## Preserved evidence

Historical class artifacts, raw saved results, training source, frozen study protocols, and existing Git tags are unchanged. Historical log entries and old tagged versions may still refer to draft status because they describe earlier states. The LFP legacy paper-draft.pdf path is retained as a symbolic link to manuscript.pdf for existing local references. The primary paper path and all current paper links use manuscript.pdf.

## Public-release screening

Run `python scripts/public_readiness_check.py` from the repository root after fetching all remote refs. It checks all reachable Git objects for selected credential formats, private-key headers, raw MATLAB files, private chat exports, and local-only directories. It prints paths/categories without revealing matching values. A clean result is limited to these checks and does not grant redistribution rights.

The instructor-provided LFP raw recording remains excluded. Saved LFP validation artifacts include recorded target coordinates and derived figures; course notebooks and HTML/PDF exports remain preserved. Public visibility exposes all reachable history, not only the newest paper. No repository-wide distribution license is introduced by this update.

## Validation

Both branded and unbranded papers were rebuilt and inspected after revision. Publication changes do not train models or repeat assessment. Existing numerical reports provide the evidence for the paper; no new experimental result is introduced.
