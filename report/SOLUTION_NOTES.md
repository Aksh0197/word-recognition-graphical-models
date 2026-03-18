# Lab 1 Solution Notes

Code used for the exact CRF parts:

- [`solve_lab1.py`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/code/solve_lab1.py)

Generated outputs:

- [`decode_output.txt`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/result/decode_output.txt)
- [`gradient.txt`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/result/gradient.txt)
- [`solution.txt`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/result/solution.txt)
- [`prediction.txt`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/result/prediction.txt)
- [`summary.json`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/result/summary.json)

## Exact Numeric Answers

Q1(c), decoding objective on `decode_input.txt`:

\[
\max_y \left(
\sum_{s=1}^{m}\langle w_{y_s},x_s\rangle
+ \sum_{s=1}^{m-1}T_{y_s,y_{s+1}}
\right)
= 200.18515048829295
\]

Q2(a), average training log probability on `model.txt`:

\[
\frac{1}{n}\sum_{t=1}^{n}\log p(y^t \mid X^t) = -31.288437439649137
\]

Q2(b), final CRF objective with `C=1000` from the `fmin_tnc` run:

\[
J(w,T)=
-\frac{C}{n}\sum_{t=1}^{n}\log p(y^t\mid X^t)
+ \frac{1}{2}\sum_c \|w_c\|_2^2
+ \frac{1}{2}\sum_{i,j}T_{ij}^2
= 3704.851749109951
\]

Test metrics of the learned CRF:

- letter-wise accuracy: `0.8365905794335445`
- word-wise accuracy: `0.4710671706891538`
- letter-wise error: `0.16340942056645547`
- word-wise error: `0.5289328293108462`

Solver metadata:

- TNC function evaluations: `100`
- TNC return code: `3`

## Derivations

### 1(a)

\[
\log p(y \mid X)=
\sum_{s=1}^{m}\langle w_{y_s},x_s\rangle
+ \sum_{s=1}^{m-1}T_{y_s,y_{s+1}}
- \log Z_X
\]

For a fixed class \(c\),

\[
\nabla_{w_c}\log p(y^t\mid X^t)
=
\sum_{s=1}^{m} [[y_s^t=c]]x_s^t - \nabla_{w_c}\log Z_{X^t}
\]

\[
\nabla_{w_c}\log Z_{X^t}
=
\sum_{s=1}^{m} p(y_s=c\mid X^t)x_s^t
\]

so

\[
\nabla_{w_c}\log p(y^t\mid X^t)
=
\sum_{s=1}^{m}
\Big([[y_s^t=c]]-p(y_s=c\mid X^t)\Big)x_s^t
\]

For the transition parameter \(T_{ij}\),

\[
\nabla_{T_{ij}}\log p(y^t\mid X^t)
=
\sum_{s=1}^{m-1}
\Big(
[[(y_s^t,y_{s+1}^t)=(i,j)]]
- p(y_s=i,y_{s+1}=j\mid X^t)
\Big)
\]

### 1(b)

Define node features

\[
f_c(X,y)=\sum_{s=1}^{m} [[y_s=c]]x_s
\]

and edge features

\[
g_{ij}(X,y)=\sum_{s=1}^{m-1} [[(y_s,y_{s+1})=(i,j)]]
\]

Then

\[
\nabla_{w_c}\log Z_X = \mathbb E_{p(y\mid X)}[f_c(X,y)]
\]

\[
\nabla_{T_{ij}}\log Z_X = \mathbb E_{p(y\mid X)}[g_{ij}(X,y)]
\]

### 1(c)

Use max-sum / Viterbi recursion:

\[
\ell_1(c)=\langle w_c,x_1\rangle
\]

\[
\ell_s(c)=\langle w_c,x_s\rangle+\max_{c'}\{\ell_{s-1}(c')+T_{c',c}\}
\]

with backpointers

\[
b_s(c)=\arg\max_{c'}\{\ell_{s-1}(c')+T_{c',c}\}
\]

Then backtrack from

\[
y_m^*=\arg\max_c \ell_m(c)
\]

Time complexity is \(O(m|\mathcal Y|^2)\).

### 2(a)

Forward recursion:

\[
\alpha_1(c)=\langle w_c,x_1\rangle
\]

\[
\alpha_s(c)=\langle w_c,x_s\rangle+\log\sum_{c'}\exp(\alpha_{s-1}(c')+T_{c',c})
\]

Backward recursion:

\[
\beta_m(c)=0
\]

\[
\beta_s(c)=\log\sum_{c'}\exp(T_{c,c'}+\langle w_{c'},x_{s+1}\rangle+\beta_{s+1}(c'))
\]

Partition function:

\[
\log Z_X=\log\sum_c \exp(\alpha_m(c))
\]

Node marginals:

\[
p(y_s=c\mid X)=\exp(\alpha_s(c)+\beta_s(c)-\log Z_X)
\]

Edge marginals:

\[
p(y_s=i,y_{s+1}=j\mid X)
=
\exp(\alpha_s(i)+T_{ij}+\langle w_j,x_{s+1}\rangle+\beta_{s+1}(j)-\log Z_X)
\]

### 2(b)

Objective:

\[
\min_{w,T}
-\frac{C}{n}\sum_{t=1}^{n}\log p(y^t\mid X^t)
+\frac{1}{2}\sum_c \|w_c\|_2^2
+\frac{1}{2}\sum_{i,j}T_{ij}^2
\]

Gradients:

\[
\nabla_{w_c}J = -C\cdot\frac{1}{n}\sum_t \nabla_{w_c}\log p(y^t\mid X^t)+w_c
\]

\[
\nabla_T J = -C\cdot\frac{1}{n}\sum_t \nabla_T\log p(y^t\mid X^t)+T
\]

## Remaining Lab Sections

Sections 3, 4, and 5 require additional tooling or experiments that are not fully available in this environment:

- `LibLinear` is not installed
- `svm_hmm` is not installed
- OpenCV command-line tooling is not installed

So the CRF-side exact outputs are completed, but the SVM benchmarking and image-distortion experiments are not runnable here without extra dependencies.
