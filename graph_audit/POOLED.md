# Multi-source stress test with full features

This extension follows inspection of the single-source results, including the constant-action comparison. It is an internal design note. Use the same nine graphs and all five seeds (11, 17, 23, 31, 47), yielding 45 menus from 90 new fits. Each menu has a different supervision budget from the earlier single-source study. Do not pool these estimates or attribute differences solely to feature compression. Prior use of these graphs means the extension cannot establish performance on unseen collections.

For each destination, pool every other graph in that collection. The destination contributes no rows to fitting or validation. The program loads only public Twitch features and edges or the citation matrix fields attrb and network when constructing graph inputs. It checks the graph against the prepared adjacency and reads the prepared label matrices only for sources in that fit. The same graph can serve as a source in another fit. Use the input integrity checks and preparation from the original study first.

Use the original 3,170 or 6,775 columns. Divide each row by its Euclidean norm floored at 1e-8. Let P average neighbors within each symmetrized graph after loop removal, with a zero row for an isolated node. Pooling uses block diagonal P. The MLP computes X W and the graph model computes X W0 + P (X W1), equivalent to a linear transform of concatenated X and P X. Project to 32 units without bias. Both models use batch normalization, ReLU, training dropout 0.4 and a linear classifier with bias. Sparse operators and their transposes are cached. The graph model has no trainable propagation beyond one hop.

Within each fit, use the ordered domains in train.GROUPS excluding the destination. Sequentially draw one permutation per source graph using NumPy default_rng(10000 + seed). Train on the first floor(0.8 n) nodes and validate on the rest of each graph. Both models share these splits. Reset the PyTorch seed to the fit seed for each model. Training uses one full batch and mean cross-entropy over training nodes, assigning equal probability to all valid classes on a node. Source validation uses the same loss without dropout. All source features participate in normalization and propagation. Adam uses learning rate 0.01 and weight decay 0.0005. Keep the first checkpoint with minimum validation loss over at most 60 epochs, stopping after ten epochs without improvement.

Each post-step source forward pass recomputes the normalization moments on all source nodes with momentum one. It supplies both validation embeddings and the next training embeddings before dropout. Frozen inference uses the stored PyTorch running moments from the selected checkpoint. Adaptive inference uses moments from the entire destination batch. Dropout is off in both. Average class probabilities, then take the first maximizing class. The six rows, in order, are

0. Equal-weight ensemble of the two frozen classifiers (incumbent).
1. Frozen MLP.
2. Frozen graph classifier.
3. Equal-weight ensemble after both classifiers refresh normalization.
4. Average of the frozen ensemble scores and their within-graph neighbor mean.
5. Graph classifier with refreshed normalization.

Run in an isolated directory containing the original scripts, source manifest, inputs and prepared arrays. For four independent workers use `python pooled.py --part i --workers 4` with i from 0 to 3, one CPU thread per process. Capture stdout and stderr in separate job logs. Each group enumerates destination then seed and strides the list by worker. Each job exclusively creates its own prediction files under `extension/pred/pooled_{twitch,citation}/`. Each file contains only the integer prediction matrix, six rows by number of nodes, in input row order. Log entries include source losses, selected and final epochs, split sizes, prediction digest and elapsed time. Verify the complete inventory before scoring.
