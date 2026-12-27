# A second temporal graph for a fixed release experiment

This internal design was set after the other datasets were analyzed and before fitting or inspecting performance on Elliptic. It is not an external preregistration. It fixes the input menus. The audit protocols specify how these menus are used.

## Data and eligibility

Use the [PyG Elliptic mirror](https://pytorch-geometric.readthedocs.io/en/latest/_modules/torch_geometric/datasets/elliptic.html). Under `elliptic/` place the unzipped CSVs `elliptic_txs_features.csv`, `elliptic_txs_edgelist.csv` and `elliptic_txs_classes.csv` from `https://data.pyg.org/datasets/elliptic/<filename>.zip`. Match all rows by transaction ID, and preserve the feature file's row order within each step. Verify 203,769 unique nodes, 234,355 directed edges, 49 steps and zero edges across steps. Class 2 becomes 0 (licit), class 1 becomes 1 (illicit). Unknown nodes provide graph context only. Evaluate known nodes separately in **every** step 35 through 49, following PyG's test split. Within the pre-test period use steps 1–29 for fitting and 30–34 for validation. Include validation step 34 as the initial historical reference only. A previous-step winner uses complete prior-step answers, ties by row order. The benchmark is retrospective on known-label cohorts. Accuracy is the audit target. Minority recall is important and is not covered by this guarantee.

Following [Weber et al., §2.1.2](https://arxiv.org/pdf/1908.02591#page=2), use the first 94 features excluding the step itself (93 columns, zero-based CSV indices 2–94). Exclude the 72 supplied aggregate features. The upstream construction and any upstream scaling of the released columns cannot be reconstructed at each historical cutoff. Center and scale each local column using only labeled fitting nodes and population standard deviation, leaving unit scale where standard deviation is below 1e-8. For a graph model, concatenate each local vector with the mean vector of its undirected neighbors. Collapse duplicate edges, omit self-edges, and assign zero neighbor vector to isolates. This is a one-hop mean GraphSAGE-style input. Inference assumes a complete within-step graph.

## Models

For each seed 11, 17, 23, 31, 47 fit four full-batch models, resetting the seed before each fit. Use the same 64-unit hidden width, ReLU, dropout 0.3 before the two-logit output, Adam with learning rate 0.005 and weight decay 0.0005. Use cross-entropy with either equal weights or inverse fitting-class frequencies. Select the earliest minimum validation loss using the same weights after each epoch. Stop after 10 consecutive epochs without strict improvement or at 100 epochs. No tuning on steps 35–49.

Freeze six rows in order, resolving probability ties by class index.

0. Unweighted graph model (incumbent)
1. Unweighted local MLP
2. Class-weighted graph model
3. Class-weighted local MLP
4. Arithmetic mean of probabilities from rows 0 and 1
5. Most frequent fitting class

Run `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python elliptic_fit.py` from the experiment root on CPU. Under `review/elliptic/`, write one `{step}_{seed}.npz` for steps 34–49 with integer `pred` of shape (6,n) and one-hot `y` of shape (n,2). Store input and output digests, split counts, software versions and optimization logs alongside the arrays. This script does not evaluate audit policies.
