# Prior-knowledge construction

These scripts (originally part of the FLOREN main branch, now kept only here) built the FLOREN prior-knowledge table that FLOREN-grn
ships as `floren_grn/data/prior_knowledge_edges.csv.gz`. You do not need to run them to use FLOREN-grn.

1. `0.PRECISEADS_feature_selection.py`: quality control of the PRECISESADS whole-blood RNA-seq raw counts,
   then ReliefF feature selection against the diagnosis labels. Writes `relief_variables.csv`, the gene
   universe (Ensembl ids). Needs the PRECISESADS data, which is not included.
2. `1.INNATE_and_STRING_Prior_Knowledge.py`: for every gene of that universe, queries InnateDB (PSICQUIC
   REST, +1 per curated interaction) and STRING (`stringdb`, + the mean combined score). Symbols are mapped
   to Ensembl ids through the Ensembl REST API and mygene. The result is a genes × genes table
   (`Prior_Knowledge_PRECISEADS.csv`).

FLOREN-grn stores that table as an undirected edge list: pairs with max(PK_ab, PK_ba) > 0, plus HGNC
symbols. This gives the same matrix FLOREN builds.
