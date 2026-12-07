# Replication package: The Widening Mathematics Gap — Boys, Girls and Who Is Missing from PISA (38 OECD countries, 2015–2025)

Author: Jesús Víctor Fernández-Cid Román (Universidad Internacional de La Rioja), ORCID 0009-0008-3604-6170.

Cite as: Fernández-Cid Román, J. V. (2026). Replication package: The Widening Mathematics Gap — Boys, Girls and Who Is Missing from PISA (version 5). Zenodo. https://doi.org/10.5281/zenodo.24142091 (all versions: https://doi.org/10.5281/zenodo.23537591).

This package contains the code that produces every table and figure quoted in the paper, the small public inputs it needs (population and coverage tables), and the country-level results behind every OECD average. PISA microdata are not redistributed; they are public and must be downloaded from the OECD (see below). Code comments and docstrings are in Spanish; this README documents the pipeline in English.

## Contents

```
code/                 Python scripts 01–38 and 53–55, run in numerical order (see the map below)
code/fuentes/         Public inputs:
  OCDE_PISA2025_TablaI_A2_1_cobertura.xlsx   PISA 2025 Results Vol. I, Table I.A2.1 (population of 15-year-olds by cycle)
  wpp2024/            UN World Population Prospects 2024 extracts, population by sex at ages 14–16
  eurostat/           Eurostat demo_pjan and educ_uoe_enra02 extracts, ages 15–16 by sex (JSON)
  nacionales/         Official population by sex at ages 15–16 from the national statistical offices of the 11 non-European members and the UK (one CSV per country, with source URL and table for every row)
code/salidas/         Created on first run: cached data extracts (.pkl) and result files (.csv)
supplementary/        Table S1 (coverage inputs), data files S2–S11 (country estimates), S12–S13 (estimates for each of the 10 plausible values and for the 80 replicates on plausible value 1), S14 (UN and official male shares of the cohort) and the supplement PDF (EER-supplementary-v26.pdf)
requirements.txt      Python package versions used (Python 3.11.9)
LICENSE               MIT (code). Input extracts keep the terms of their sources (UN, Eurostat, OECD).
```

## Microdata to download

Place the OECD files in the parent folder of `code/` with these names (the scripts read SPSS `.sav` files):

| Cycle | File | Path expected |
|---|---|---|
| 2015 | Student questionnaire (combined) | `PISA_SERIE/bruto/CY6_MS_CMB_STU_QQQ.sav` |
| 2015 | Cognitive items | any path, passed to `27_formas_cog.py` |
| 2018 | Student questionnaire | `PISA2018/STU/CY07_MSU_STU_QQQ.sav` |
| 2018 | Cognitive items | any path, passed to `27_formas_cog.py` |
| 2022 | Student questionnaire | `PISA2022/CY08MSP_STU_QQQ.SAV` |
| 2022 | Cognitive items | any path, passed to `27_formas_cog.py` |
| 2025 | Student file | `PISA2025/CY09_MS_STU_PUF.sav` |
| 2025 | Cognitive items | `PISA2025/CY09_MS_COG_20260806.sav` (validation of the form map, `32_cog_2025.py`) |

Download addresses are listed in the paper's references (OECD 2016, 2019, 2023b, 2026b).

## Running

```
pip install -r requirements.txt
cd code
python 27_formas_cog.py 2015 <path to the 2015 cognitive .sav>   # likewise 2018 and 2022
python 01_brecha_sexo.py              # then every script in numerical order
```

Each script creates in `code/salidas/` the data extracts (.pkl) it needs if they are not already there, so later scripts reuse them. Scripts from 21 onwards accept optional letters selecting their parts (for example `python 34_revision_v7.py ab`); without arguments they run all parts.

Every estimate uses the 10 plausible values (Rubin's rules with the 1 + 1/M factor) and the 80 Fay BRR replicates (k = 0.5). Full runs of the bounds and Table F1 scripts take from minutes to about an hour each on a laptop.

## Where each result comes from

| Paper element | Scripts (parts) | Main outputs in `code/salidas/` |
|---|---|---|
| Table 1, Section 4 (2025 gaps, domain takers) | 20, 21, 31 (K) | eer_brecha_general_olas_*.csv, eer_brecha_evaluados_*.csv |
| Section 3: form-to-domain map, one-hour forms | 27, 31 (A, H), 32 | cog_*.pkl, eer_v5_uh_descomp_paises.csv, eer_v5_cog2025_validacion.csv |
| Table 2, Section 5 (trends, domain takers, coverage scenarios by cycle) | 20, 21, 24, 29, 31 (A, C), 33 (C), 36 (A) | eer_cobertura_olas_*.csv, eer_v4_tendencia_evaluados_*.csv, eer_v9_contrastes_paises.csv |
| Section 6: coverage by sex, b, robustness | 19, 21, 28, 31 (D, E), 33 (A), 36 (B, D), 54 | eer_v4_eurostat_s.csv, eer_v6_incert_s.csv |
| Table 3 | 21, 24, 25 | eer_cobertura_olas_*.csv, eer_cobertura_evaluados_*.csv |
| Table 4 | 23, 34 (C) | eer_cotas_peor_caso_*.csv, eer_v7_mediana_sexo.csv |
| Table 5 | 23, 26 (G), 31 (F), 33 (B), 34 (A), 35 (D, E) | eer_v6_lee_tendencia_ic_exacto.csv, eer_v7_lee_binarios.csv, eer_v8_anchura_lee.csv |
| Table 5, country-specific bias-corrected rows; Section 6 and Supplementary Appendix C (Clark bias, parametric bootstrap, coverage simulation, Stoye intervals) | 53; 55 (standard errors that re-estimate the correction, coverage for mean, P10 and P90, eer_v22_corregido_*.csv) | eer_v18_inferencia_comun.csv, eer_v18_inferencia_propia.csv |
| Table 6 | 11, 26 (E), 35 (A) | eer_paises.csv, eer_v4_tabla5_*.csv, eer_v8_fe_sexo_paises.csv |
| Section 7 (2015–2022 shifts, time-consistent index) | 13, 34 (D) | eer_olas_*.csv, eer_v7_sin_libros.csv |
| Supplementary Table F1 (Appendix F; Table 7 in earlier versions) and missing-index scenarios | 33 (D, E), 31 (D), 35 (B, C) | eer_v6_tabla7_sexo_*.csv, eer_v8_*.csv |
| Grade repetition | 09 | (printed) |
| Supplementary Table S1 and files S2–S11 | 36 (B), 37 | supplementary/ |
| Files S12–S13 (draws for covariance-based contrasts and Table 5) | 38 (A, B) | supplementary/ |
| Supplementary Table D1 (sensitivity of a~m~ to the male share by quartile) | 38 (C) | eer_v11_am_sensibilidad_s.csv |
| Supplementary Table E1 and file S14 (official population figures for all members) | 28, 54 (run `54_registros_no_europeos.py`, then `54_registros_no_europeos.py b`; part `c` gives standard errors, eer_v22_oficial_brecha_ee.csv) | eer_v21_nacionales_s.csv, eer_v21_todos_registros_s.csv, eer_v21_nacionales_brecha.csv |

Script 54 reads the national CSVs in `code/fuentes/nacionales/`; the raw files they were parsed from are not redistributed and can be downloaded from the URL in each row (INEC Costa Rica blocks non-browser downloads). Scripts 53 and 55 read only S7 and S13 from `supplementary/` and need no microdata (55 imports 53 and runs in about a minute); with the coverage simulation it runs in about an hour on a laptop. Scripts 01–10 and 30 produce earlier descriptive outputs and figures for related work (Spain, poster); they are kept for completeness. Scripts numbered after a review round (24–36) add checks requested by reviewers; the file names in `salidas/` keep the version tag of the round in which each result was introduced.

## Notes

- Sex: ST004D01T in 2015–2022; MALE in 2025 (12 systems record a third category grouped with girls). Students with missing sex are dropped.
- Spain's 2018 reading results are excluded from the 2018 reading average (released by the OECD in 2020 with a warning).
- Joint contrasts need covariances that marginal standard errors in S2–S11 do not carry. S12 and S13 give the estimates for each plausible value and replicate, from which any contrast can be recomputed without the microdata (the supplement explains the formula); the scripts compute them directly (`36_revision_v9.py`, part A).
- The 2025 form-to-domain map is in `code/21_cobertura_olas_y_revision.py` (`FORMAS`).

## Versions

- v5 (11 November 2026): replaces the supplement PDF with version v26 (Appendix C: the lower bound under a drift of 0.05 in the common position is 3.4, not 3.3; Appendices B and E: the final PISA 2025 Technical Report is due in 2027 and only first draft chapters have been released). Code and data files are unchanged.
- v4 (11 November 2026): adds `code/55_revision_v22.py` (standard errors of the bias-corrected bounds of Table 5 that re-estimate the correction in every bootstrap draw, and coverage simulations for the mean, P10 and P90 with both base years), part `c` of script 54 (standard errors with official population shares), and the supplement PDF version v25, whose Appendix C tabulates the 18 simulated configurations (Table C1) and whose inference note states that the 80 replicates are evaluated on the first plausible value. Other scripts and data files are unchanged.
- v3 (1 November 2026): adds `code/54_registros_no_europeos.py` and `code/fuentes/nacionales/` (official population figures by sex for the members without Eurostat data, so that the UN male shares are checked in all 38 members), data file S14, and the supplement PDF version v22 (Appendix E, Table E1). Scripts 01–38 and 53 and files S1–S13 are unchanged.
- v2 (31 October 2026): adds `code/53_revision_v18.py` (inference for the trend bounds of Table 5: bias correction of country-specific extrema, coverage simulation, Stoye intervals) and replaces the supplement PDF with version v19, where the former Table 7 is Table F1 of Appendix F. Code 01–38 and data files S1–S13 are unchanged.
- v1 (21 October 2026): first release.
