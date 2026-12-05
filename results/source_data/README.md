# Main-figure Source Data

Download [Fig. 1](Fig1_Source_Data.xlsx), [Fig. 3](Fig3_Source_Data.xlsx), [Fig. 4](Fig4_Source_Data.xlsx) or [Fig. 5](Fig5_Source_Data.xlsx) as an Excel workbook. Each workbook has a Readme and named panel sheets. The same tables are available as individual CSV files in `fig1/`, `fig3/`, `fig4/` and `fig5/`. [panel_index.csv](panel_index.csv) maps all 34 panels to their 39 tables, workbook sheets, row counts and scientific descriptions. Panels with different observation types have separate tables, such as `d_programmes` and `d_expression`.

Tables contain measurements, predictions, scores, experimental identifiers and the summaries or intervals used in the figures. They contain no drawing paths, tile bounds, jitter coordinates, marker commands, pre-rendered density images or formatted numerical annotations. Blank cells mean missing or inapplicable, never zero. Values retain their scientific scale, including those beyond a plot axis or colour limit. Row order provides a convenient display order; experimental identities are given by the named identifier columns.

## Fig. 1

- **b:** treated-minus-matched-control PC1/PC2 responses at 6 and 24 h, paired by perturbation identifier; control displacements from 6 to 24 h, by project and equal-project mean.
- **c/e/f:** project observations, estimates, equal-project means and null 95th-percentile limits. `H` is drift, `G` is transfer; common/specific denote project-shared/drug-specific change energy. Null limits are not confidence intervals. Original null density curves are not included.
- **d:** programme effect and adjusted q-value by cell line. Programme family identifies the gene-set family; marker direction and area are calculated from effect values in the renderer.
- **g/h:** split-well correlations and per-gene energies, plus supplied split medians. `draw_index` numbers the 20 exported draws within a group; it is not a biological replicate identifier.
- **i:** uncapped 6–32 h change cosine similarities with drug names and target classes on both axes. Export-local entry identifiers distinguish repeated drug entries. Only the displayed colour scale is capped at ±0.6.
- **j:** DMSO programme means and SDs at 6 and 48 h. Displayed changes are calculated as the difference of the two means.

## Fig. 3

- **a:** task times and visibility/readout roles for the manuscript schematic.
- **b/c:** benchmark macro means and cell/time strata. ΔPCC is response correlation; MSE is mean squared error; DEG metrics use the same measures restricted to the evaluated differentially expressed genes. Macro means retain their registered aggregation and must not be replaced by an unweighted mean of the plotted stratum points. `ci_low` and `ci_high` give each method's own 95% bootstrap interval for its macro mean (2,000 parent-bootstrap resamples, percentile; empty for strata).
- **d:** programme responses and two paired expression scatters at held-out 48 h, including parent, fold and gene identifiers. The scatter correlation label is calculated from the paired expression vectors.
- **e:** per-slot AUROCs. Slot means, best counts and sole-best counts are calculated by the renderer; ties use absolute tolerance 1e-9. These slots are scored mechanism/programme × cell × held-time combinations.
- **f:** seed-median programme responses at 24 h and model-derived half-change times in hours. `responsive` is the amplitude eligibility gate. Measured-sign support and expected-sign agreement are fractions across seeds. Circles use measured support ≥2/3; literature frames use expected-sign agreement ≥1/2. Missing half-times remain missing. Half-times describe the model trajectory.
- **g–i:** individual module, parent or cell/time scores and supplied means/SDs. SD represents variability across the scored units, not a confidence interval.

## Fig. 4

- **a–c:** task design, benchmark macro means, fold/time strata or simulated-system scores. Macro and stratum rows are explicitly distinguished; macro rows of b and c carry each method's own 95% parent-bootstrap interval (`ci_low`, `ci_high`).
- **d:** 23,135 cell coordinates in the within-lineage visualization PCA space for TC-H-106 at held 32 h, fold 1, seed 0, forward-looking readout A. PCA and lineage assignment were fitted using visible training data. `method` distinguishes measured drug, measured control and each predictor. `cell_index` is a cloud-local row number, not an original cell barcode. The two visualization coordinates are distinct from the 50-PC scoring space. Density fields and contours are reconstructed from these coordinates, using a common grid and bandwidth per lineage; settings are in `figures/_density.py`.
- **e:** within-lineage MMD² and 95% bootstrap intervals. `n_parents` preserves method-specific availability. Off-scale point estimates and interval endpoints are retained.
- **f:** 32 h BET programme responses and eligible half-change times. `measured_sign_supported` gives the measured-support gate. `expected_sign` and `predicted_sign_agrees` encode the predeclared literature comparison. Missing values remain missing; schematic timing placeholders have been removed.
- **g:** programme-level direction Precision@10 and equal-programme summaries, with 95% intervals from 2,000 paired parent-bootstrap resamples that rerank and reselect in every resample (85 parents, 12 programmes).
- **h:** paired per-series trajectory MMD² and supplied means; `unit_id` identifies the paired parent or simulated system.
- **i:** individual-system dense-time MMD² values. The renderer computes the mean and minimum–maximum range across three systems per topology. The shaded range is not a confidence interval.

## Fig. 5

- **a:** precision/random at top-k edges, AUPRC/random and balanced signed accuracy, with supplied bootstrap intervals by topology and overall. These are ratios to chance where specified, not percentages.
- **b:** mean method ranks across six simulated topologies or seven experimental datasets. `n_units` gives that count. Missing method/metric combinations are inapplicable.
- **c:** signed source and edge flows for the doxorubicin/A549 G2/M and nutlin-3/MCF7 p53 examples. Instantaneous flows are at 32 h; integrated flows span 6–24 h in log time. CollecTRI support is retained where supplied; a blank support value means unavailable.
- **d/e:** relative velocity or programme-velocity changes after deleting top-k edges, with 95% bootstrap intervals and scored-unit counts. Independent units are simulated systems or parent compounds. Panel d uses 2,000 paired bootstrap resamples. Displayed ratios are calculated from the estimates.
- **f:** two-step KO path enrichment odds ratios against matched random/static-weight references; source-flow share and uniform reference are given separately in percent. Displayed ratios and rounded labels are calculated from these values.
- **g:** STRING physical-interaction enrichment against degree/expression-matched nulls, with 95% intervals over 269 parent compounds.

The numerical tables support 32 plotting panels and two task schematics. Fig. 5h is outside the public plotting inventory. Use `figures.data.load_table` for a single rectangular table or `load_panel` for all components of a panel. Plot formatting and routine aggregation run in the plotting code; rebuilding figures requires no model fitting or benchmark rescoring.
