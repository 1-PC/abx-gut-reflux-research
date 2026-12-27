# Phase 3 Results Draft: Unsupervised Phenotyping & Cluster Enrichment

## Algorithm Selection (Addressing Zhu et al. Gap 5)
Across 20 MICE-imputed datasets ($N = 14,784$), K-Means ($k=4$) exhibited moderate cross-imputation stability (mean ARI = 0.5577, SD = 0.2744) and weak cluster separation (Silhouette = 0.0718), with higher $k$ values splintering off a 3.79% single-comorbidity cluster. Comparing four clustering paradigms across $k = 2\text{–}7$, **Agglomerative Hierarchical Clustering (Ward linkage, $k = 4$)** achieved the strongest balance of separation and clinical group sizes at $k = 4$ (Silhouette = 0.1244, a 73% relative improvement over K-Means; Calinski-Harabasz = 921.52; smallest phenogroup = 6.88% [n = 1,017]).

## Phenogroup Profiles & Held-Out Outcome Enrichment
All gastrointestinal disease outcomes were withheld from the clustering input space to prevent circularity. Ordering phenogroups from lowest to highest acid-reflux prevalence revealed highly significant enrichment across recent antibiotic exposure ($p_{\text{Bonf}} = 2.73e-10$), acid reflux ($p_{\text{Bonf}} = 8.21e-15$), and composite gut-symptom burden ($p_{\text{Bonf}} = 0.00e+00$):

- **Phenogroup 1 (n = 1,559, 10.5%):** Mean age 48.3 yrs, BMI 23.2, female 64.0%, recent antibiotics (<=6 mo) 15.7%, acid reflux 19.1% (medically diagnosed 14.9%), gut-symptom burden >=1 in 28.3%, IBS 19.2%.
- **Phenogroup 2 (n = 10,776, 72.9%):** Mean age 48.2 yrs, BMI 25.1, female 57.2%, recent antibiotics (<=6 mo) 19.2%, acid reflux 21.7% (medically diagnosed 17.4%), gut-symptom burden >=1 in 31.1%, IBS 20.6%.
- **Phenogroup 3 (n = 1,432, 9.7%):** Mean age 47.6 yrs, BMI 24.1, female 82.5%, recent antibiotics (<=6 mo) 24.5%, acid reflux 28.3% (medically diagnosed 23.4%), gut-symptom burden >=1 in 100.0%, IBS 35.4%.
- **Phenogroup 4 (n = 1,017, 6.9%):** Mean age 50.8 yrs, BMI 28.4, female 52.8%, recent antibiotics (<=6 mo) 24.7%, acid reflux 30.2% (medically diagnosed 26.0%), gut-symptom burden >=1 in 44.6%, IBS 18.3%.

## Cross-Algorithm Sensitivity Check
Across all four clustering algorithms at $k = 4$ (Hierarchical Ward, GMM, K-Means, and k-Prototypes), phenogroup stratification consistently separated participants on recent antibiotic exposure, acid reflux prevalence, and lower-GI symptom burden (see `results/tables/08_clustering_sensitivity_k4.csv`), confirming that risk heterogeneity is not an artifact of a single clustering algorithm.
