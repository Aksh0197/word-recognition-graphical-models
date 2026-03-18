# CS512 Lab 1 Report-Ready Answers

Project directory:

- [`ML-Project-512`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512)

Main result directory:

- [`result/`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/result)

Plots directory:

- [`result/plots/`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/result/plots)

Main code files:

- [`code/solve_lab1.py`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/code/solve_lab1.py)
- [`code/run_remaining_sections.py`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/code/run_remaining_sections.py)

## 1(a)

The CRF log-likelihood is

\[
\log p(y^t \mid X^t)
=
\sum_{s=1}^{m} \langle w_{y_s^t}, x_s^t \rangle
+ \sum_{s=1}^{m-1} T_{y_s^t,y_{s+1}^t}
- \log Z_{X^t}.
\]

For any class \(c\),

\[
\nabla_{w_c}\log p(y^t \mid X^t)
=
\sum_{s=1}^{m} [[y_s^t=c]]x_s^t
- \nabla_{w_c}\log Z_{X^t}.
\]

Now

\[
\nabla_{w_c}\log Z_{X^t}
=
\sum_{s=1}^{m} p(y_s=c \mid X^t)x_s^t.
\]

Therefore

\[
\nabla_{w_c}\log p(y^t \mid X^t)
=
\sum_{s=1}^{m}
\Big([[y_s^t=c]]-p(y_s=c \mid X^t)\Big)x_s^t.
\]

Similarly,

\[
\nabla_{T_{ij}}\log p(y^t \mid X^t)
=
\sum_{s=1}^{m-1}
\Big(
[[(y_s^t,y_{s+1}^t)=(i,j)]]
- p(y_s=i,y_{s+1}=j \mid X^t)
\Big).
\]

## 1(b)

Define the node feature

\[
f_c(X,y)=\sum_{s=1}^{m} [[y_s=c]]x_s
\]

and the edge feature

\[
g_{ij}(X,y)=\sum_{s=1}^{m-1} [[(y_s,y_{s+1})=(i,j)]].
\]

Then

\[
\nabla_{w_c}\log Z_X=\mathbb E_{p(y\mid X)}[f_c(X,y)]
\]

and

\[
\nabla_{T_{ij}}\log Z_X=\mathbb E_{p(y\mid X)}[g_{ij}(X,y)].
\]

So the gradient of \(\log Z_X\) is exactly the expectation of feature counts under the model distribution.

## 1(c)

For MAP decoding we maximize

\[
\sum_{s=1}^{m}\langle w_{y_s},x_s\rangle + \sum_{s=1}^{m-1}T_{y_s,y_{s+1}}.
\]

Using Viterbi / max-sum:

\[
\ell_1(c)=\langle w_c,x_1\rangle
\]

\[
\ell_s(c)=\langle w_c,x_s\rangle + \max_{c'}(\ell_{s-1}(c')+T_{c',c}).
\]

Backtracking gives the optimal sequence. The complexity is \(O(m|Y|^2)\).

Exact output file:

- [`result/decode_output.txt`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/result/decode_output.txt)

Exact objective value:

- `200.18515048829295`

## 2(a)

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
\beta_s(c)=\log\sum_{c'}\exp(T_{c,c'}+\langle w_{c'},x_{s+1}\rangle+\beta_{s+1}(c')).
\]

Partition function:

\[
\log Z_X=\log\sum_c \exp(\alpha_m(c)).
\]

Node marginal:

\[
p(y_s=c\mid X)=\exp(\alpha_s(c)+\beta_s(c)-\log Z_X).
\]

Edge marginal:

\[
p(y_s=i,y_{s+1}=j\mid X)
=
\exp(\alpha_s(i)+T_{ij}+\langle w_j,x_{s+1}\rangle+\beta_{s+1}(j)-\log Z_X).
\]

Exact output file:

- [`result/gradient.txt`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/result/gradient.txt)

Exact average train log-probability:

- `-31.288437439649137`

## 2(b)

The optimization problem is

\[
\min_{W,T}
-\frac{C}{n}\sum_{t=1}^{n}\log p(y^t \mid X^t)
+ \frac12 \sum_c \|w_c\|_2^2
+ \frac12 \sum_{ij} T_{ij}^2
\]

with \(C=1000\), initialized at zero, optimized using `fmin_tnc`.

Exact output files:

- [`result/solution.txt`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/result/solution.txt)
- [`result/prediction.txt`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/result/prediction.txt)

Exact results:

- final objective: `3704.851749109951`
- test letter-wise accuracy: `0.8365905794335445`
- test word-wise accuracy: `0.4710671706891538`
- test letter-wise error: `0.16340942056645547`
- test word-wise error: `0.5289328293108462`

## 3(a)

Letter-wise accuracy results:

CRF:

- `c=1`: `0.4483930070997786`
- `c=10`: `0.691541339033514`
- `c=100`: `0.805634017863959`
- `c=1000`: `0.8290327505916483`

SVM-MC:

- `c=1`: `0.7825788228109016`
- `c=10`: `0.7821207725780593`
- `c=100`: `0.7818154057561646`
- `c=1000`: `0.7195969157950989`

SVM-Struct:

- `c=1`: `0.6696694404152989`
- `c=10`: `0.7510115275975265`
- `c=100`: `0.8223528513626994`
- `c=1000`: `0.8448354836247042`

Observation:

- SVM-Struct gives the best letter-wise accuracy.
- CRF improves strongly as `c` increases.
- SVM-MC is competitive at low `c`, but deteriorates at very large `c`.

Plot:

- [`q3_letter_accuracy.png`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/result/plots/q3_letter_accuracy.png)

## 3(b)

Word-wise accuracy results:

CRF:

- `c=1`: `0.0119220703692934`
- `c=10`: `0.16196568769991276`
- `c=100`: `0.3815062518173888`
- `c=1000`: `0.45216632742076185`

SVM-MC:

- `c=1`: `0.2840942134341378`
- `c=10`: `0.27682465833091013`
- `c=100`: `0.2753707473102646`
- `c=1000`: `0.1785402733352719`

SVM-Struct:

- `c=1`: `0.14858970630997384`
- `c=10`: `0.2631578947368421`
- `c=100`: `0.41610933410875256`
- `c=1000`: `0.4731026461180576`

Observation:

- Structured models outperform SVM-MC on word-wise prediction.
- SVM-Struct is best overall.
- CRF becomes strong at large `c`.

Plot:

- [`q3_word_accuracy.png`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/result/plots/q3_word_accuracy.png)

## 4(a)

This compares SGD, momentum, and LBFGS on exact CRF gradients.

Final values from this run:

LBFGS:

- final pass: `20.0`
- final objective: `6348.428300254662`
- final word error: `0.7327711544053503`

SGD:

- final pass: `0.18615474112856312`
- final objective: `157747.09482662205`
- final word error: `0.9752835126490259`

Momentum:

- final pass: `0.18615474112856312`
- final objective: `449147.6810419538`
- final word error: `0.9185809828438499`

Observation:

- LBFGS is much more effective in this setup.
- SGD and momentum need much more tuning or longer runs.

Plots:

- [`q4_exact_objective.png`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/result/plots/q4_exact_objective.png)
- [`q4_exact_word_error.png`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/result/plots/q4_exact_word_error.png)

## 4(b)

For block Gibbs sampling,

\[
p(y_s=c \mid y_{-s},X)
\propto
\exp(\langle w_c,x_s\rangle + T_{y_{s-1},c}+T_{c,y_{s+1}})
\]

Complexity:

- one full Gibbs sweep: \(O(m|Y|)\)
- exact dynamic programming: \(O(m|Y|^2)\)

For a chain, exact dynamic programming is preferable, but MCMC is useful as an approximation study.

## 4(c)

Rao-Blackwellization replaces hard sample counts with conditional probabilities, reducing variance in the marginal estimates.

Observation from the runs:

- exact-gradient LBFGS is still much stronger
- MCMC-based SGD and momentum remain noisy
- Rao-Blackwellization is conceptually better, but exact inference is still superior here

Plots:

- [`q4_mcmc_objective.png`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/result/plots/q4_mcmc_objective.png)
- [`q4_mcmc_word_error.png`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/result/plots/q4_mcmc_word_error.png)

## 5(a)

Letter-wise accuracy under increasing training distortion:

CRF:

- `x=0`: `0.8109015955416444`
- `x=500`: `0.7855943201771127`
- `x=1000`: `0.75242384914879`
- `x=1500`: `0.7275746240171005`
- `x=2000`: `0.6929536605847775`

SVM-MC:

- `x=0`: `0.7825788228109016`
- `x=500`: `0.7472707840293152`
- `x=1000`: `0.7216963126956256`
- `x=1500`: `0.691541339033514`
- `x=2000`: `0.6569967173066646`

Observation:

- accuracy decreases as distortion increases
- CRF remains consistently better than SVM-MC

Plot:

- [`q5_letter_accuracy.png`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/result/plots/q5_letter_accuracy.png)

## 5(b)

Word-wise accuracy under increasing training distortion:

CRF:

- `x=0`: `0.3943006687990695`
- `x=500`: `0.35911602209944754`
- `x=1000`: `0.319860424542018`
- `x=1500`: `0.2814771735969759`
- `x=2000`: `0.23815062518173888`

SVM-MC:

- `x=0`: `0.2840942134341378`
- `x=500`: `0.24251235824367548`
- `x=1000`: `0.19773189880779296`
- `x=1500`: `0.16254725210817098`
- `x=2000`: `0.12561791218377436`

Observation:

- word-wise performance degrades faster than letter-wise performance
- CRF is substantially more robust than SVM-MC

Plot:

- [`q5_word_accuracy.png`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/result/plots/q5_word_accuracy.png)

## Exact Directory Locations

Everything is inside:

- [`/Users/akshunagnihotri/Documents/Playground/ML-Project-512`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512)

Important subdirectories:

- report-ready answers: [`REPORT_READY_ANSWERS.md`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/REPORT_READY_ANSWERS.md)
- CRF result files: [`result/`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/result)
- plots: [`result/plots/`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/result/plots)
- code: [`code/`](/Users/akshunagnihotri/Documents/Playground/ML-Project-512/code)
