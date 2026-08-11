# Internet bibliography verification

Verified on **2026-08-11**. This is a live-source audit, not the repository's
one-to-one CSV consistency check. For every BibTeX entry, the title, ordered
author list, publication year, venue, persistent identifier, and any supplied
volume/page metadata were compared with an official proceedings page,
publisher/DOI-registration record, or author-submitted preprint/report record.

## Outcome

**53/53 entries resolved; 0 unresolved.** Two concrete record errors were found
and corrected during the audit:

1. `keller2025fernn`: the official NeurIPS BibTeX gives pages
   **156934--156979**, not 174278--174323. The incorrect range comes from a
   conflicting Crossref deposit created on 2026-08-06; the official proceedings
   record takes precedence. The paper PDF's byline is “T. Anderson Keller,”
   whereas proceedings metadata uses “Andy Keller.”
2. `blelloch1990prefix`: the citation is the November 1990 technical report
   CMU-CS-90-190, but its URL pointed to `Ble93.pdf`, the later book-chapter
   version. It now points to CMU's report metadata page, which supplies the
   exact report number, date, and BibTeX.

No title, author, year, venue, or identifier remains unresolved after these
corrections.

## Primary records checked

The following non-overlapping groups cover all 53 entries.

- **Official NeurIPS proceedings and workshop pages (7):**
  `keller2025fernn`, `kim2025paps`, `cohen2019homogeneous`, `weiler2019e2`,
  `fuchs2020se3transformer`, `gu2020hippo`, `jaderberg2015stn`.
- **Official ICML 2026 records and camera-ready PDFs (2):**
  `lee2026liekoopman`, `park2026eulerpoincare`. The PDFs identify the 43rd
  ICML, PMLR 306, 2026; the official ICML poster pages independently confirm
  titles and complete author lists.
- **Official PMLR article pages and embedded citation metadata (11):**
  `azari2022equivariant`, `nguyen2023equivariant`, `cohen2016gcnn`,
  `kondor2018generalization`, `cohen2019gauge`, `finzi2020lieconv`,
  `hutchinson2021lietransformer`, `satorras2021egnn`, `orvieto2023lru`,
  `lake2018systematicity`, `chughtai2023groupoperations`.
- **Official ICLR/COLM conference pages, with author-submitted arXiv records
  used to preserve accents and full initials (11):** `wang2021symmetrydynamics`,
  `cohen2017steerable`, `bekkers2020bspline`, `cesa2022escnn`,
  `romero2021attention`, `gu2022s4`, `smith2023s5`, `gu2024mamba`,
  `keysers2020cfq`, `gordon2020permutation`, `martin2018parallelizing`.
- **arXiv-native records and version histories (3):** `rambaud2025mapformer`,
  `sola2018micro`, `thomas2018tensorfield`. In particular, MapFormer was
  checked against arXiv v4 (revised 2026-05-10), while its 2025 initial
  submission year was retained.
- **Publisher, DOI-registration, institutional-repository, or author-hosted
  records (19):** `mahony2022observer`, `hall2015lie`, `barfoot2017state`,
  `scaramuzza2011vo`, `dellaert2017factorgraphs`, `saputra2019clvo`,
  `blanes2009magnus`, `iserles2000liegroup`, `crouch1993numerical`,
  `munthekaas1998rungekutta`, `yarotsky2022universal`, `ladner1980prefix`,
  `blelloch1990prefix`, `hillis1986data`, `hochreiter1997lstm`, `cho2014gru`,
  `hupkes2020compositionality`, `lecun1998mnist`, `schuldt2004kth`.

## HTTP fallbacks and conflict policy

Some official front ends blocked automated HTTP access on the verification
date. A blocked page was never counted as evidence by itself.

- OpenReview served a browser-challenge page for its forum/API endpoints.
  Title--identifier bindings were therefore checked through indexed official
  OpenReview records/PDFs, while venue and author metadata were cross-checked
  on the corresponding official ICML, ICLR, or COLM conference page. For older
  records whose conference page omits full initials, the author-submitted arXiv
  record was used for the byline.
- Annual Reviews, ACM Digital Library, and MIT Press returned HTTP 403, and
  IEEE Xplore returned an empty HTTP 202 response. Their DOI, title, authors,
  year, journal/proceedings, volume/issue, and pages were checked through the
  Crossref DOI registration API; author or institutional records were used as
  a second source where available.
- The ETH Research Collection web application returned HTTP 500, but its
  official DSpace REST record remained available and separately exposed the
  title “Visual Odometry,” subtitle “Part I: The First 30 Years and
  Fundamentals,” authors, journal, date, and DOI.
- When two metadata providers conflicted, the publishing venue's own
  proceedings record was preferred. The FERNN page-range correction above is
  the only such material conflict found.

The row-level authoritative URLs, identifiers, and concise notes remain in
[`reference_audit.csv`](reference_audit.csv).
