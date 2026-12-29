# MotherLand Technologies IEEE conference paper

Format version: **ML Tech IEEE v1.0**. Research content: the recorded validation study.

## Compile

- **`main.tex`**: MotherLand-branded company edition.
- **`submission.tex`**: removes the logo, header rule, colored headings, and colored links while retaining the same IEEEtran conference manuscript.

Upload this folder's contents as an Overleaf project and select the desired main
file. Use pdfLaTeX. Both variants use the unmodified IEEEtran conference class,
US Letter paper, two columns, and 10-point Times-family body text.

The branded PDF is `manuscript.pdf` in the repository. The unbranded reference
is `ieee-submission-layout.pdf`. The research remains a validation report;
neither filename implies acceptance, submission, or peer review.

## Brand controls

Every page stays **white**. The existing ML Tech mark appears at the upper left
of the branded copy. Midnight purple, dark gold, metallic gold, silver, and
black provide accents; body text remains black. No dark cover or page tint is used.

`mltech-brand.tex` provides the reusable brand layer. It does not change IEEEtran's
margins, column dimensions, line spacing, text size, or table/figure caption styles.
The logo PNG is copied unchanged; an inclusion viewport removes its large canvas
padding for header placement. See `FORMAT.md` for the exact controls.

Charts are supplied as embedded-font vector PDF files, plus PNG and SVG copies.
Regenerate them from the recorded study with
`PYTHONPATH=src python scripts/build_mltech_ieee_figures.py` at the repository root.

Custom branding is a company-edition extension. Actual IEEE submission requirements
depend on the venue and its selected template, anonymity, page limits, and PDF checks.
Use `submission.tex` as the generic unbranded starting point and follow the venue's
instructions. No IEEE logo, publisher copyright notice, or endorsement is fabricated.

Official template guidance:
https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/

