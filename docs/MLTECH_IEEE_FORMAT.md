# MotherLand Technologies - IEEE Research Paper Format - v1.0

## Governing layout

The author selected **IEEE conference, two columns, 10-point body text**.
The base is `IEEEtran` in conference mode with Letter paper. Preserve the class's
default dimensions and typography; do not use `geometry`, `fancyhdr`, `titlesec`,
or a replacement cover page to impose the general corporate-document layout.
IEEEtran controls the title, authors, abstract, index terms, Roman-numbered sections,
equations, numbered references, table captions, and figure captions.

This is a research-paper specialization of the MotherLand Document Engineering
Standard v1.0. The user's explicit white-page/IEEE instructions override that
standard's dark cover, general-report margins, 11-point body, and cover hierarchy.

## Always-white rule

- Use `\pagecolor{white}` and black body text.
- Figures and plotting areas also use white backgrounds.
- No black/purple cover, tinted page, gradient field, or colored text panel.
- Colored logo pixels and thin accent rules do not change the white page background.

## Palette

| Role | Standard color | Hex |
|---|---|---|
| Header identity and major section accents | Midnight purple | `190B2D` |
| LSTM trace / brand purple | Royal purple | `4A206A` |
| Additional seed trace | Purple glow | `7C4AA5` |
| Header hairline / metallic-gold accent | Gold | `D4AF37` |
| Readable subsection and Transformer trace | Dark gold | `8C6B18` |
| Silver accent | Silver | `B9BEC8` |
| Secondary header / reference lines | Steel | `747B87` |
| Logo/figure black accent | Black | `050507` |

These values come from the existing MotherLand brand standard. Diagram/chart colors
are drawn from that palette; dark gold is used where a lighter gold would have weak
contrast against white.

## Header logo

Use `assets/motherland-mltech-logo.png`, the existing transparent asset, without
resampling or redrawing it. A LaTeX viewport trims the portrait canvas around the
mark. Its displayed optical height is 0.30 inches. It is aligned to the left edge
of the IEEE text block and placed within the upper margin, on every branded page.
The adjacent company identity and status label are also in that margin. A 0.45-point
gold line sits above the text block. No running footer is introduced.

This overlay does not change the IEEE body geometry. It is suppressed entirely
when `\MLSubmissionMode` is defined, as in `submission.tex`.

## Typography and graphics

Keep the IEEEtran default 10-point Times-family body font. The class's smaller
abstract, table, caption, and reference typography remains unchanged. Brand colors
are applied to the existing section-title typography, not replacement sizes or
spacing. Long file identifiers may be placed in a normal class-sized footnote.

Use vector PDF charts with embedded TrueType fonts; retain SVG/PNG companions for
editing and web viewing. Tables use standard IEEE placement with captions above;
figures use captions below. Wide tables and figures span both columns through
the class's standard starred environments.

## Submission mode and scope

`submission.tex` supplies the same research content in the unbranded generic
IEEE conference layout. Colored scientific plots remain permissible-format
assets, subject to the venue's requirements. A specific conference can additionally
require different paper size, anonymization, page limits, notices, or validation.
This template does not claim universal venue acceptance or IEEE endorsement.

The formatting update changes presentation only. No datasets, checkpoints,
predictions, selected epochs, training settings, or measured results are changed.

