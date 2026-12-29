# From the 2022 notes to this version

## Corrected

| 2022 notes | Now |
|---|---|
| 2.1.1: encodings written as a "sum of U(x_i)\|i>" | Definitions of amplitude, angle, dense-angle and IQP-type encoding, with cost |
| 2.1.1: dense encoding with R_y and R_x of an unclear order | R_Z(x_2j) R_Y(x_2j-1), so that the two features are the two angles of the Bloch sphere |
| 2.1: "circuits use entanglement layers instead of activation functions" | Wrong: gates are linear. Nonlinearity in x comes only from the encoding (Section 4.1) |
| 2.1: "each feature encodes into one qubit" as a general rule | True only for angle encoding |
| 2.1.3: parameter-shift prefactor c = 1/sin(s) | 1/(2 sin(s)), with proof; valid for generators with P^2 = 1. (The algorithm box already had the factor 2) |
| 2.1.3: "the shift can be chosen arbitrarily large" | Any s that is not a multiple of pi; s = pi/2 minimizes shot noise |
| 3.1: classification is "transformed into regression" by a decision boundary | Decision boundary explained through feature maps |
| 3.2: a kernel gives the "distance"; K(phi(x_i), phi(x_j)) | A kernel is a similarity (inner product) of x_i and x_j |
| 3.2: Gaussian kernel with x_i - x_i | x - x' |
| 3.2, Eq. (3.2): adjoints in the wrong order | S(x) first, then the adjoint of S(x') |
| 3.3: kernels "show better performance because the number of measurements is much less" | Depends on data size (Section 7.3); fewer measurements do not imply better predictions |
| 3.3: "with appropriate encoding the parameter space becomes convex" | Convex for every encoding, by the representer theorem; this concerns training only |
| Listing 3.1: scaler fitted on all data, including the test set | Scaler inside the cross-validation; nested tuning |
| Listing 3.1: setosa against versicolor, linearly separable | The hard pair, with classical baselines |
| Listing 3.1: a product kernel presented as quantum | Closed form given: it is classically trivial |
| Listing 2.1: needs a Strawberry Fields plugin and an old interface | Replaced by a re-uploading model with current PennyLane |

## New

Fourier theorem; effect of shot noise; barren plateaus with exact variances; dynamical Lie algebras; classical simulability; representer theorem;
kernel concentration; IQP Born machines trained classically; benchmark with ablation; table of evidence for quantum advantage (December 2026);
exercises; 74 references, whose metadata were retrieved from arXiv and Crossref; six scripts, notebooks and tests. All figures are new, so no third-party images remain.

## Not checked

The LaTeX was validated structurally but not compiled on the author's machine, which has no TeX installation.
