# Whose Constraint Is It?

**Distinguishing Constraint Locus from Actor Incidence in Entrepreneurship**

SCEN v18 replication materials for the Canadian Innovation Fuel interview study.

## Run the analysis

Download [scen.py](scen.py) by itself or clone this repository. With Python 3.12 in a fresh virtual environment, run

```sh
python -m pip install numpy reportlab pypdfium2 Pillow python-docx
python scen.py
```

After package installation, the script runs offline. It needs no local Python modules, external data files, notebook, network service or API key. The default run creates a new `SCEN_results` directory in the working directory. If that directory already contains files, the script chooses a fresh directory and prints its path. To specify a new directory, use `python scen.py --out my_results`.

## What the run produces

| Output | Contents |
| --- | --- |
| Data | Coded assignments, 118-episode matrix, codebook, review flow and audit changes |
| Tables | Statistical results, resamples, held-out predictions, sensitivity tests and coverage checks |
| Article | Seven main and 19 supplementary tables in CSV format |
| Figures | Five main and four supplementary figures in PDF and 600 dpi PNG |
| Preview | Smaller images of the five main figures |
| SCEN_Main_Exhibits.docx | Editable main tables and embedded figures |
| SCEN_Supplement_Exhibits.docx | Editable supplementary tables and embedded figures |
| Checks.txt | Run mode and validation checks |

The Word files collect exhibits. The article narrative, references and private validation forms are outside this release.

## Study design

The 118 interviews include 35 without a qualifying restriction. A category counts once per episode. The 83 interviews with qualifying restrictions yield 163 episode–category pairs and 232 distinct episode–pattern assignments. Among those assignments, 228 identify a single affected role and four identify shared restrictions.

- **RQ1** counts category prevalence, resamples whole interviews and guest-linked blocks, evaluates Cochran’s Q and 21 exact McNemar comparisons with Holm adjustment, and enumerates 65,536 one-per-returning-guest samples.
- **RQ2** measures overlap among micro, meso and macro levels.
- **RQ3** counts distinct roles across recurring patterns, fits four majority rules with each interview held out, and reports recall, balanced accuracy, information gain and sensitivity to grouping, coding and retrieval decisions.

The final inventory retains 207 initial assignments plus 17 supplementary assignments, removes six in the conceptual audit, and adds 14 coverage decisions. The 14 final additions were adjudicated by the lead researcher alone. The primary analysis excludes COV012. The boundary check reports what changes if it is included.

## Replication boundary

The program starts from archived coded observations and review decisions. It recalculates statistical tables and graphics. Definitions, descriptive examples, adjudications and qualitative table text come from the study records. Reviewers assessed visible proposals. The bootstrap measures agreement on those proposals. The program does not replace human judgment or reconstruct the original MiniLM candidate ranking.

The default coverage analysis uses stored lexical counts. Researchers with authorized copies of the original DOCX and UTF-8 TXT files can independently recompute the screen by running

```sh
python scen.py --transcripts "/path/to/transcripts" --out checked_results
```

The program reads the immediate folder, matches normalized text by SHA-256 and checks the 118 texts against the archived window counts. It stops if a required text is missing or the counts differ. No source text is copied to the results. For the initial review, P counts nonempty paragraphs. Supplementary and coverage locators count original paragraphs including blanks, or text lines marked L.

## Input guide

The embedded constants at the end of the script are readable Python data structures. They include coded records and study identifiers. Someone familiar with a public episode might recognize a case from its description.

- PROPOSALS contains review ID, episode, original pattern, evidence grade and decision.
- RETAINED, SUPPLEMENT and COVERAGE contain ID, episode, pattern, actor code and evidence grade. ACTORS supplies the role key. D and I indicate direct and indirect parent evidence.
- ROLE_EDITS and AUDIT_EDITS record the adjudications. Empty audit entries mark exclusions.
- EPISODES stores episode ID, coded roster group, token count, character count, normalized text digest and lexical hit counts. REPEATS links recurring guests for sensitivity analysis. The Guest field in the exported data is a coded roster group.
- FIRST_CLUSTERS and SECOND_CLUSTERS store joint counts by unnamed interview cluster. A and D indicate approval and disapproval. The two extra characters in second-round keys identify the two recommended roles.
- DESCRIPTIVE contains the qualitative tables and CUES supplies the interpretive columns of Table S12. GENDER and INDUSTRY are aggregate counts.

No guest names, transcript files, verbatim interview excerpts or individual review forms are bundled. The MIT license covers the software. It grants no rights to third-party podcast recordings or transcripts.

## Verification

The reference run used Python 3.12, NumPy 2.3.5, ReportLab 4.4.9, pypdfium2 5.13.0, Pillow 13.0.0 and python-docx 1.2.0. The two runs with and without transcript access produced matching publication tables. All 26 grids were compared with the v18 manuscript and all nine PNGs with the archived figures. File metadata and rendering may vary across package versions.

Expected results include 21 of 29 recurring patterns spanning roles, 134 of 228 category matches and 128 of 228 pattern matches. The program prints checks after it completes.
