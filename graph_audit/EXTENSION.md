# Stronger incumbents and rolling release design

This is a follow-up motivated by observed weak sources, the constant-action check and the near-zero temporal result. No independent preregistration. No claims of unseen graphs. Freeze predictions and verify inventories before evaluating release decisions. No deletion of unfavorable seeds, years or destinations. Use original seeds 11, 17, 23, 31 and 47. Keep the old menus and new ones separate.

## Endpoints fixed before scoring

Primary fixed cap 64, Holm level .05, one menu at a time. The two main contrasts are mean gain over the incumbent and gain over the same tests with a uniform sample of all release nodes. Show nonpositive replacements, material losses strictly above one pp, cost, coverage, hindsight and constant references. Use 512 draws per menu. Report 16, 32, 64, 128, 256, 512 and 1024 separately to see if label cost explains limited power. No repeated looks. Group means give each year or destination equal weight. Within-menu Monte Carlo errors describe simulation noise. Report individual years, sensitivity to leaving out one identity and both positive and negative comparisons. Compare empirical accuracy selectors and fixed actions. No pooling with the original findings.

## Pooled transfer

Use all other graphs in the collection with original features, never using destination labels in fitting. The reference averages a feature-only model and a graph model. See POOLED.md. Changing the incumbent, amount of training data and representation together is a robustness check, not a single-factor comparison.

## Annual ogbn-arxiv releases

Use the original OGB node order for each of the calendar cohorts 2016 through 2020. The 2020 cohort is only the observed portion in this dataset. For each cutoff 2014 through 2020, exclude nodes with later years and every edge touching them. Use undirected deduplicated edges without diagonal, and row-normalized adjacency P. A snapshot provides [X, PX, P^2 X], using the original 128-dimensional features. The original OGB features may reflect a broader corpus. This is a retrospective year-filtered study of labels and graph structure. It does not reconstruct historical text embeddings or exact availability of individual edges.

Train a separate classifier for each cutoff 2014 through 2019 and seed using only labels and the graph through that cutoff. Use random 90/10 source training and validation, standardize features on the training subset only, one 128-unit hidden layer, ReLU, dropout 0.4, Adam at .003, weight decay .0005, cross entropy, batches of 4096, at most 40 epochs and patience 6 on validation loss. Reuse each fit at its applicable releases. No current-release or future labels may influence updates. A later release can use older release labels. Training history and predictions are shared between years, so years are dependent.

For year t the existing system has supervised weights through t-2, the new one through t-1. Both run on the t snapshot. Incumbent I is the existing model. Candidate order is (1) refreshed model R, (2) equal mixture of I and R probabilities, (3) R with a local vote from historical neighbors, (4) that local vote alone, (5) I with this vote. For a release node with h distinct incident neighbors from earlier years and count vector c of their labels, mix model probabilities p as (4p+c)/(4+h). The vote itself uses the largest count with lowest-index tie break, falling back to R when h=0. These are choices fixed ahead of evaluation, not optimized on the cohort. Historical labels are assumed available by the next release, including historical validation labels for votes. Historical supervision and current audit cost are different resources.

As a stronger temporal reference exchange the positions of I and R in each frozen menu, including the tie order. Evaluate all budgets on the same random orders as the original annual family. Keep all alternatives even if two actions happen to coincide. This asks what is left once an annual refresh is routine. Report the original historical stress test separately because its training periods, menu, and information differ.
