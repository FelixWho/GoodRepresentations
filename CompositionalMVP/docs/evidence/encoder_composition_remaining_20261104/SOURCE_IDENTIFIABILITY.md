# What perfect source prediction would force in this finite world

For this exact architecture and source corpus, zero classification error on
the canonical source images forces the correct seven-value representation and
both arithmetic composition tables. The ordinary component of the objective
already penalizes every departure from that solution. This is a statement
about attainable solutions under strong supplied structure, not a convergence
guarantee or a result for unrestricted encoders and natural images.

The assumptions are the existing local deterministic glyph reader, exactly
seven discrete states, two shared deterministic binary tables, the fixed
value-blind parser, and root code IDs named by the observed outcome labels.
Interpret all arithmetic below in the field modulo seven. The source corpus
contains all triples for both \(ab+c\) and \((a+b)c\), plus sampled examples of
\(ab+cd\) and \((a+b)(c+d)\). The latter include nonzero outcomes.

Let \(\rho(v)\) be the code of primitive value \(v\), and let \(A,B\) be the
learned tables at the two observed operation glyphs. Correctly predicting
\(ab+c\) while holding \(a,b\) fixed and varying \(c\) forces seven distinct
primitive codes. Thus \(\rho\) is a permutation.

Correctly predicting \((a+b)c\) at \(c=1\) requires the seven sums to have
distinct internal codes. There are only seven available states, so every pair
with the same sum must have the same code. Likewise, correctness of \(ab+c\)
at \(c=0\) requires one distinct internal code per product. Consequently there
are permutations \(\alpha,\beta\) such that

\[
A(\rho(a),\rho(b))=\alpha(a+b),\qquad
B(\rho(a),\rho(b))=\beta(ab).
\]

The first complete three-leaf source family gives

\[
\alpha\bigl(\rho^{-1}(\beta(u))+c\bigr)=u+c.
\]

Writing \(t=\rho^{-1}(\beta(0))\), the case \(u=0\) forces
\(\alpha(x)=x-t\). Substitution then forces \(\beta(u)=\rho(u+t)\).
The second family therefore requires

\[
\rho\bigl(\rho^{-1}(u-t)c+t\bigr)=uc
\quad\text{for every }u,c.
\]

All remaining possibilities can now be checked by enumerating the \(7!\)
permutations \(\rho\) and seven values of \(t\). Exactly 12 survive both
complete three-leaf families. This reduction is essential: the enumeration
does not blindly search all pairs of arbitrary binary tables.

For any surviving candidate, a sum-of-products source example produces
\(ab+cd+t\), so even one such correctly predicted example forces \(t=0\).
Then the second-family equation becomes
\(\rho(\rho^{-1}(u)c)=uc\). Taking \(u=\rho(1)\) gives
\(\rho(c)=kc\), where \(k=\rho(1)\ne0\). These are the six remaining
possibilities. Their tables are

\[
A(x,y)=\frac{x+y}{k},\qquad B(x,y)=\frac{xy}{k}.
\]

A product-of-sums example now produces \((a+b)(c+d)/k\). Any observed nonzero
outcome of this form forces \(k=1\). Hence \(\rho\) is the identity and
\(A(x,y)=x+y\), \(B(x,y)=xy\) on all 49 input pairs. Correct composition on
every unseen tree follows by induction over the tree.

The [finite check](../../../results/encoder_composition_remaining_20261104/identifiability.json) verifies all 35,280 reduced candidates,
the survivor counts 12 → 6 → 1, complete triple coverage in each actual source
world, and elimination by each world's actual sampled four-leaf examples.
It uses private semantics solely to verify this diagnosis, never for training.

Since ordinary and reuse losses are nonnegative, the reuse term cannot cancel
the ordinary term's penalty for a source error. The previously constructed
correct weights can make both losses arbitrarily small. Thus an incorrect
primitive partition or incorrect composition algebra cannot be a zero-loss
global solution under these assumptions. Changing the loss might still make
optimization easier, but the current failures do not establish that its
preferred solution is wrong.

This statement applies to canonical image predictions. Generalization across
augmentation noise still requires successful visual invariance learning. It
does not establish arbitrary variable discovery, unknown state cardinality,
or identifiability from generic observational images. The architecture and
the deliberately informative finite source corpus do substantial work here.
