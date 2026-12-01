# The greedy HSS approximation algorithm has worst-case ratio exactly linear in the depth

**摘要（中文）.** 本文完全确定 Amsel 等（SIMAX 2026）显式贪心算法 1 的最坏逼近比对深度 $L$ 的依赖，从而严格改进
`AMSEL26-T12`（原下界 $2-\varepsilon$，与 $L$ 无关）。对一切 $k\ge1$、$L\ge1$：
(a) 若第 1 层的左右奇异子空间选取"相容"（例如第 1 层两块的第 $k$、$k+1$ 奇异值不相等时自动成立），则
$\|A-B\|_F^2\le(2L-1)E_{L,k}(A)$（把 `AMSEL26-T6` 的 $2L$ 精确化）；不加条件时为 $2L$（即 T6）。
(b) 对任意 $L\ge2$、$\delta\in(0,1)$，构造显式矩阵 $A$（秩 $\le 3k$），使算法 1 的**每一种**合法执行都满足
$\|A-B\|_F^2\ge(2L-1)(1-\delta)\,E_{L,k}(A)>0$。
(c) 允许奇异值并列时存在合法执行使 $\|A-B\|_F^2=2L\cdot E_{L,k}(A)>0$。
因此算法 1 的最坏逼近比在所有执行上恰为 $2L$（可达），在相容执行上的上确界恰为 $2L-1$；T6 的线性依赖与首项常数 2 都不可改进。

---

## 0. Statement of results

Throughout, $k\ge 1$, $L\ge 1$, $N=2^{L+1}k$, $\mathcal S_{L,k}=\operatorname{HSS}(L,k)$ and
$E_{L,k}(A)=\min_{C\in\mathcal S_{L,k}}\|A-C\|_F^2$ (the minimum exists, [AMSEL26, App. D]).
"Algorithm 1" is the explicit-access greedy algorithm of [AMSEL26, §3, "Explicit matrices"], restated in §1.2;
an *admissible execution* is any run in which every $U_i^{(\ell)}$ (resp. $V_i^{(\ell)}$) spans *some* top-$k$
left (resp. right) singular subspace of the current block row (resp. block column) — when singular values tie,
every choice is allowed. Model: explicit access to $A$, exact real arithmetic, exact SVD (the model of
`AMSEL26-T6` and `AMSEL26-T12`; no matvec queries are involved).

**Theorem 1 (exact worst-case ratio of Algorithm 1).** Let $k\ge 1$, $L\ge1$.

1. *(upper bound; T6 sharpened)* For every $A\in\mathbb R^{N\times N}$ and every admissible execution with output $B$,
   $\|A-B\|_F^2\le 2L\,E_{L,k}(A)$ ([AMSEL26, Thm 6]). If moreover the execution is *level-1 consistent*
   (Definition 1.3; automatic when, for both off-diagonal blocks of $A^{(2)}$, $\sigma_k>\sigma_{k+1}$ or $\sigma_{k+1}=0$), then
   $$\|A-B\|_F^2\le (2L-1)\,E_{L,k}(A).$$
2. *(robust lower bound)* Let $L\ge2$, $\delta\in(0,1)$, $\varepsilon>0$ and $s=(1-\delta)\varepsilon$. The explicit matrix
   $A=A_1\otimes I_k$ of §3 (rank $\le 3k$) satisfies $k\min(Ls,\varepsilon)\le E_{L,k}(A)\le k\varepsilon$ (so
   $E_{L,k}(A)>0$, and $E_{L,k}(A)=k\varepsilon$ when $\delta\le 1-1/L$), and **every** admissible execution of
   Algorithm 1 on $A$ outputs a $B$ with
   $$(2L-1)(1-\delta)\,E_{L,k}(A)\;\le\;(2L-1)\,k s\;\le\;\|A-B\|_F^2\;\le\;(2L-1)\,E_{L,k}(A).$$
3. *(ties)* For every $L\ge 1$ there are an explicit $A$ with $E_{L,k}(A)>0$ and an admissible execution with
   $\|A-B\|_F^2=2L\cdot E_{L,k}(A)$.

**Corollary 2.** $\sup_{A,\ \text{admissible runs}}\|A-B\|_F^2/E_{L,k}(A)=2L$ (attained), and
$\sup_{A,\ \text{level-1-consistent runs}}\|A-B\|_F^2/E_{L,k}(A)=2L-1$, for every $(k,L)$ with $L\ge 1$
(for $L=1$ the second supremum is $1$ and is attained by every $A$ with $E_{1,k}(A)>0$). In particular the
greedy ratio is $\Theta(L)$ with leading constant exactly $2$; `AMSEL26-T12` ($\ge 2-\varepsilon$) is improved
to $\ge 2L-1-o(1)$ for all executions of generic-type instances and to $=2L$ with ties, and `AMSEL26-T6` is tight.

This answers, for Algorithm 1, the question raised at the end of [AMSEL26, §3.4]: *"our lower bound in theorem 12
does not depend on $L$, while the error in our upper bound scales as $O(L)$. Addressing this gap and finding the
correct dependence on $L$ (if there is any at all) is another interesting open problem."*

## 1. Definitions and the facts we use

### 1.1 Tree, blocks, class
Index set $[N]=\{0,\dots,N-1\}$. For $0\le\ell\le L$ and $0\le i<2^\ell$ the level-$\ell$ node is
$I_{\ell,i}=[\,iN/2^\ell,(i+1)N/2^\ell)$; leaves are the level-$L$ nodes (size $2k$); siblings are
$I_{\ell,2j},I_{\ell,2j+1}$. $\mathcal S_{L,k}$ is the set of $B$ for which $B[I,I^c]$ and $B[I^c,I]$ have rank $\le k$
for every non-root node $I$; equivalently (problem statement, [AMSEL26, Def. 3]) $B$ has a telescoping factorization
$B^{(1)}=D^{(0)}$, $B^{(\ell+1)}=U^{(\ell)}B^{(\ell)}V^{(\ell)\mathsf T}+D^{(\ell)}$ with $2k\times k$ orthonormal blocks.
For a matrix $X\in\mathbb R^{2^{\ell+1}k\times2^{\ell+1}k}$ partitioned into $2k\times 2k$ blocks $X_{ij}$,
$r_i(X)$ (resp. $c_i(X)$) is the HSS block row (column): all blocks $X_{ij}$, $j\ne i$ (resp. $X_{ji}$, $j\neq i$).
$\operatorname{tail}_k(M)=\sum_{t>k}\sigma_t(M)^2=\|M-[\![M]\!]_k\|_F^2$.

### 1.2 Algorithm 1 (explicit greedy, [AMSEL26, Alg. 1 with the truncated-SVD implementation])
$A^{(L+1)}=A$. For $\ell=L,\dots,1$: partition $A^{(\ell+1)}$ into $2^\ell\times2^\ell$ blocks of size $2k$; for each $i$
let $U_i^{(\ell)}$ be an orthonormal basis of a top-$k$ left singular subspace of $r_i(A^{(\ell+1)})$,
$V_i^{(\ell)}$ one of a top-$k$ right singular subspace of $c_i(A^{(\ell+1)})$, $D_i^{(\ell)}=A^{(\ell+1)}_{ii}$;
set $A^{(\ell)}=U^{(\ell)\mathsf T}(A^{(\ell+1)}-D^{(\ell)})V^{(\ell)}$. Finally $D^{(0)}=A^{(1)}$ and $B$ is the
telescoping product. Write $P_i=U_iU_i^{\mathsf T}$, $Q_i=V_iV_i^{\mathsf T}$ (level understood).
The *row loss* of block $i$ at level $\ell$ is $\lambda_i^{(\ell)}=\|r_i-P_ir_i\|_F^2=\operatorname{tail}_k(r_i(A^{(\ell+1)}))$,
the *column loss* $\mu_i^{(\ell)}=\|c_i-c_iQ_i\|_F^2=\operatorname{tail}_k(c_i(A^{(\ell+1)}))$.

**Definition 1.3.** An execution is *level-1 consistent* if $P_1A^{(2)}_{12}Q_2=[\![A^{(2)}_{12}]\!]_k$ and
$P_2A^{(2)}_{21}Q_1=[\![A^{(2)}_{21}]\!]_k$ (some best rank-$k$ approximations). If
$\sigma_k(A^{(2)}_{12})>\sigma_{k+1}(A^{(2)}_{12})$ the top-$k$ singular subspaces are unique and
$P_1A^{(2)}_{12}Q_2$ is the truncated SVD (since at level 1, $r_1(A^{(2)})=A^{(2)}_{12}=c_2(A^{(2)})$); the same for
$A^{(2)}_{21}$ (note $r_2(A^{(2)})=A^{(2)}_{21}=c_1(A^{(2)})$). If $\sigma_{k+1}=0$ the chosen subspaces contain the range and
co-range of the block, so $P_1A^{(2)}_{12}Q_2=A^{(2)}_{12}$ is again a best rank-$k$ approximation.

### 1.4 Facts quoted from [AMSEL26] (N. Amsel, T. Chen, F. Duman Keles, D. Halikias, C. Musco, C. Musco, D. Persson, *Quasi-optimal hierarchically semi-separable matrix approximation*, SIMAX 47(2) (2026) 586–621; arXiv:2505.16937v2)
* **(F1) [Thm 8, with $\Gamma_r=\Gamma_c=1,\Gamma_d=0$].** If at a level the $U_i,V_i$ are exact top-$k$ singular
  subspaces of $r_i(X),c_i(X)$ and $D_i=X_{ii}$, then $\|X-D-U\,U^{\mathsf T}(X-D)V\,V^{\mathsf T}\|_F^2\le 2\min_{C\in\mathrm{SSS}(\ell,k)}\|X-C\|_F^2\le 2E_{\ell,k}(X)$ (the last step because $\operatorname{HSS}(\ell,k)\subseteq\operatorname{SSS}(\ell,k)$). The hypotheses of Thm 8 hold deterministically here.
* **(F2) [Lemma 9].** For orthonormal block-diagonal $U,V$ (blocks $2k\times k$) and block-diagonal $D$,
  $E_{\ell-1,k}(U^{\mathsf T}(X-D)V)\le E_{\ell,k}(X)$. Hence $E_{\ell,k}(A^{(\ell+1)})\le E_{L,k}(A)$ for every $\ell$.
* **(F3) [eq. (11), Pythagoras].** With $X=A^{(L)}$: $\|A-B\|_F^2=\|A-D^{(L)}-U^{(L)}XV^{(L)\mathsf T}\|_F^2+\|X-B^{(L)}\|_F^2$,
  and $B^{(L)}$ is the output of Algorithm 1 on $X$ (for $\operatorname{HSS}(L-1,k)$).
  (Proof: $U^{(L)\mathsf T}(A-D^{(L)}-U^{(L)}XV^{(L)\mathsf T})V^{(L)}=0$, so the two summands of
  $A-B=(A-D^{(L)}-U^{(L)}XV^{(L)\mathsf T})+U^{(L)}(X-B^{(L)})V^{(L)\mathsf T}$ are Frobenius-orthogonal.)

Everything else below is proved here.

### 1.5 Elementary lemmas (proved here)

**Lemma 1.5 (level decomposition).** For every admissible execution,
$$\|A-B\|_F^2=\sum_{\ell=1}^{L}\ \sum_{i\neq j}\big\|A^{(\ell+1)}_{ij}-P_iA^{(\ell+1)}_{ij}Q_j\big\|_F^2,$$
the inner sum over ordered pairs of distinct level-$\ell$ blocks of size $2k$.

*Proof.* By (F3) and induction on $L$ it suffices that $\|A-D-UXV^{\mathsf T}\|_F^2$ equals the $\ell=L$ term. Blockwise,
$(A-D-UXV^{\mathsf T})_{ij}=(A-D)_{ij}-P_i(A-D)_{ij}Q_j$ because $X=U^{\mathsf T}(A-D)V$; the diagonal blocks vanish
since $D_i=A_{ii}$. At the last step ($L=1$ in the induction) $D^{(0)}=A^{(1)}$ contributes $0$. $\square$

For each block, $\|M-PMQ\|_F^2=\|(I-P)M\|_F^2+\|PM(I-Q)\|_F^2\ge\max(\|(I-P)M\|_F^2,\|M(I-Q)\|_F^2)$ (Pythagoras).
Hence, for any two **disjoint** sets $\mathcal R,\mathcal C$ of ordered block pairs at level $\ell$,
$$\textstyle\sum_{i\ne j}\|A^{(\ell+1)}_{ij}-P_iA^{(\ell+1)}_{ij}Q_j\|_F^2\ \ge\ \sum_{(i,j)\in\mathcal R}\|(I-P_i)A^{(\ell+1)}_{ij}\|_F^2+\sum_{(i,j)\in\mathcal C}\|A^{(\ell+1)}_{ij}(I-Q_j)\|_F^2.\tag{1.1}$$

**Lemma 1.6 (nested bases).** For a level-$\ell$ node $I$ ($1\le\ell\le L$) define the nested basis
$\widehat U_I\in\mathbb R^{|I|\times k}$ by $\widehat U_I=U_I^{(L)}$ for leaves and
$\widehat U_I=\operatorname{blockdiag}(\widehat U_{I'},\widehat U_{I''})\,U^{(\ell)}_I$ for $I=I'\cup I''$; same for $\widehat V_I$.
Let also $\widehat U_I=\widehat V_I=I_k$ for the "level-$(L+1)$ nodes" (the $k$-index halves of leaves). Then for all
$\ell\le L$, $A^{(\ell)}$ has one $k$-block per level-$\ell$ node and
$$A^{(\ell)}[I,J]=\widehat U_I^{\mathsf T}A[I,J]\widehat V_J\ (I\ne J),\qquad A^{(\ell)}[I,I]=0 .$$
Consequently the block row of a level-$\ell$ node $I$ with children $I',I''$ is
$r_I(A^{(\ell+1)})=\operatorname{blockdiag}(\widehat U_{I'},\widehat U_{I''})^{\mathsf T}A[I,I^c]\,\operatorname{blockdiag}_{J}(\widehat V_J)$,
$J$ ranging over the level-$(\ell+1)$ nodes contained in $I^c$ (and symmetrically for block columns).
All $\widehat U_I,\widehat V_I$ have orthonormal columns.

*Proof.* Induction downward in $\ell$. For $\ell=L+1$ ($A^{(L+1)}=A$) the off-diagonal formula is the definition (the diagonal claim
is only asserted for $\ell\le L$). If the off-diagonal formula holds for $\ell+1$, then for
level-$\ell$ nodes $I\neq J$: $A^{(\ell)}[I,J]=U_I^{\mathsf T}A^{(\ell+1)}[I,J]V_J$ (the block-diagonal $D^{(\ell)}$ does not touch
$I\times J$), and $A^{(\ell+1)}[I,J]$ consists of the four $k$-blocks $\widehat U_{I^\ast}^{\mathsf T}A[I^\ast,J^\ast]\widehat V_{J^\ast}$
over children $I^\ast\subset I,J^\ast\subset J$; multiply out. Diagonal: $U_I^{\mathsf T}(A^{(\ell+1)}_{II}-D_I)V_I=0$.
Orthonormality is preserved by products of orthonormal-column matrices. $\square$

**Lemma 1.7 (zero rows stay zero).** If every row of $A$ indexed by a node $I$ vanishes ($A[I,:]=0$), then for every
execution and every level-$\ell'$ node $I'\subseteq I$, all compressed rows of $I'$ vanish: $A^{(\ell')}[I',J]=\widehat U_{I'}^{\mathsf T}A[I',J]\widehat V_J=0$,
whatever bases were chosen at $I'$ (Lemma 1.6). The same holds for columns ($A[:,J]=0$). In particular the arbitrary
choices made at such nodes never affect any other block of any $A^{(\ell)}$.

**Lemma 1.8 (two-block spectra).** Let $X\in\mathbb R^{2k\times m}$ be written as two $k$-row blocks $X=\begin{bmatrix}X_1\\X_2\end{bmatrix}$.
 (a) If $X_1X_1^{\mathsf T}=aI_k$, $X_2X_2^{\mathsf T}=bI_k$, $X_1X_2^{\mathsf T}=0$ and $a>b\ge0$, then $\mathbb R^k\oplus 0$ is the unique
 top-$k$ left singular subspace of $X$ and $\operatorname{tail}_k(X)=kb$. If $a=b$, *every* $k$-dimensional subspace is a top-$k$
 subspace and $\operatorname{tail}_k(X)=kb$.
 (b) If $XX^{\mathsf T}$ has rank $k$, its range is the unique top-$k$ left singular subspace and $\operatorname{tail}_k(X)=0$.

*Proof.* (a) $XX^{\mathsf T}=\operatorname{diag}(aI_k,bI_k)$; the top-$k$ eigenspace is unique iff $a>b$; the tail is the sum of the
bottom $k$ eigenvalues $=kb$. (b) $XX^{\mathsf T}$ has exactly $k$ positive eigenvalues. $\square$

**Lemma 1.9 (embedded form of Algorithm 1; used by the Lean statement).** Embed the nested bases of Lemma 1.6 in
$\mathbb R^N$ ($N\times k$ matrices $\widehat U_{\ell,i}$ supported on $I_{\ell,i}$). Let $\Pi^U_{\ell,i}$ be the projector
$\widehat U_{I'}\widehat U_{I'}^{\mathsf T}+\widehat U_{I''}\widehat U_{I''}^{\mathsf T}$ onto the children's span (for a leaf: the coordinate
projector of the leaf), $Q_{\ell+1}=\sum_j\widehat V_{\ell+1,j}\widehat V_{\ell+1,j}^{\mathsf T}$ ($Q_{L+1}=I$), and
$R_{\ell,i}=\Pi^U_{\ell,i}\,\mathrm{rowMask}_{\ell,i}(A)\,Q_{\ell+1}$, where $\mathrm{rowMask}_{\ell,i}(A)$ keeps the entries of
$I_{\ell,i}\times I_{\ell,i}^c$. Then (a) $\widehat U_{\ell,i}^{\mathsf T}\widehat U_{\ell,i}=I_k$ and $\Pi^U_{\ell,i}\widehat U_{\ell,i}=\widehat U_{\ell,i}$;
(b) for every orthonormal $U\in\mathbb R^{2k\times k}$, with $W=\operatorname{blockdiag}(\widehat U_{I'},\widehat U_{I''})U$,
$\|r_i(A^{(\ell+1)})-UU^{\mathsf T}r_i(A^{(\ell+1)})\|_F=\|R_{\ell,i}-WW^{\mathsf T}R_{\ell,i}\|_F$, and $W$ ranges exactly over the
orthonormal $N\times k$ matrices with $\Pi^U_{\ell,i}W=W$; hence $U^{(\ell)}_i$ spans a top-$k$ subspace iff $\widehat U_{\ell,i}$
minimizes $\|R_{\ell,i}-WW^{\mathsf T}R_{\ell,i}\|_F$ over such $W$ (likewise for columns with
$R'_{\ell,i}=P_{\ell+1}\,\mathrm{colMask}_{\ell,i}(A)\,\Pi^V_{\ell,i}$, $P_{\ell+1}=\sum_j\widehat U_{\ell+1,j}\widehat U_{\ell+1,j}^{\mathsf T}$);
(c) the output is $B=\sum_{\text{leaves }\tau}A_{\tau\tau}+\sum_{\ell=1}^{L}\sum_{\text{siblings }(I,J)}\widehat U_I\widehat U_I^{\mathsf T}A_{IJ}\widehat V_J\widehat V_J^{\mathsf T}$
(blocks placed at their positions). Conversely every family satisfying (a)–(b) comes from an admissible execution
($U^{(\ell)}_i:=\operatorname{blockdiag}(\widehat U_{I'},\widehat U_{I''})^{\mathsf T}\widehat U_{\ell,i}$). This is exactly the structure
`GreedyRun` / `GreedyRun.output` of `Theory/Statements.lean`.

*Proof.* (a) Lemma 1.6. (b) By Lemma 1.6, $r_i(A^{(\ell+1)})=\widehat W^{\mathsf T}A[I,I^c]\widehat Z$ with $\widehat W=\operatorname{blockdiag}(\widehat U_{I'},\widehat U_{I''})$
and $\widehat Z=\operatorname{blockdiag}_{J\subseteq I^c}\widehat V_J$, both with orthonormal columns; so $\widehat W r_i\widehat Z^{\mathsf T}=R_{\ell,i}$
(embedded; $\widehat Z\widehat Z^{\mathsf T}$ is $Q_{\ell+1}$ restricted to the columns $I^c$, the only nonzero columns of the mask) and
$\|r_i-UU^{\mathsf T}r_i\|_F=\|\widehat W(r_i-UU^{\mathsf T}r_i)\widehat Z^{\mathsf T}\|_F=\|R-WW^{\mathsf T}R\|_F$. The orthonormal $W$ with
range in $\operatorname{range}\widehat W$ are exactly $\widehat WU$. (c) For siblings $I,J$ with parent $p$ at level $\ell-1$, unrolling the
telescoping product gives $B_{IJ}=\widehat U_I\,D^{(\ell-1)}_p[I,J]\,\widehat V_J^{\mathsf T}=\widehat U_IA^{(\ell)}[I,J]\widehat V_J^{\mathsf T}
=\widehat U_I\widehat U_I^{\mathsf T}A_{IJ}\widehat V_J\widehat V_J^{\mathsf T}$ (Lemma 1.6). All diagonal $k$-blocks of every $B^{(\ell)}$, $\ell\le L$, vanish
(induction from $B^{(1)}=A^{(1)}$, whose diagonal $k$-blocks are $0$, using $(D^{(\ell)}_p)_{cc}=A^{(\ell+1)}[c,c]=0$), so $B_{\tau\tau}=D^{(L)}_\tau=A_{\tau\tau}$.
Every entry of $B$ lies in exactly one leaf diagonal block or one sibling block. $\square$

## 2. Proof of Theorem 1(1): the upper bound $2L-1$

By (F3) applied $L-1$ times, $\|A-B\|_F^2=\sum_{\ell=2}^{L}e_\ell+e_1$ with
$e_\ell=\|A^{(\ell+1)}-D^{(\ell)}-U^{(\ell)}A^{(\ell)}V^{(\ell)\mathsf T}\|_F^2$ for $\ell\ge 2$ and $e_1=\|A^{(2)}-B^{(2)}\|_F^2$.
For $\ell\ge2$, (F1) and (F2) give $e_\ell\le 2E_{\ell,k}(A^{(\ell+1)})\le 2E_{L,k}(A)$ (this is the argument of T6).
At level 1, by Lemma 1.5 for $L=1$, $e_1=\|A^{(2)}_{12}-P_1A^{(2)}_{12}Q_2\|_F^2+\|A^{(2)}_{21}-P_2A^{(2)}_{21}Q_1\|_F^2$.
Under level-1 consistency both projected blocks are best rank-$k$ approximations, so
$e_1=\operatorname{tail}_k(A^{(2)}_{12})+\operatorname{tail}_k(A^{(2)}_{21})$. But $\mathcal S_{1,k}$ is exactly the set of $4k\times4k$
matrices whose two off-diagonal $2k\times2k$ blocks have rank $\le k$ (the diagonal blocks are free), so by Eckart–Young
$E_{1,k}(A^{(2)})=\operatorname{tail}_k(A^{(2)}_{12})+\operatorname{tail}_k(A^{(2)}_{21})=e_1$, and $e_1\le E_{L,k}(A)$ by (F2).
Summing: $\|A-B\|_F^2\le 2(L-1)E_{L,k}(A)+E_{L,k}(A)=(2L-1)E_{L,k}(A)$. Without consistency, (F1) at level 1 gives the
factor $2$ and hence $2L$ (Theorem 6). $\square$

## 3. The hard instance and the proof of Theorem 1(2)

### 3.1 Construction ($k=1$ first)
Let $n=2^{L+1}$, $H=n/2$, $p=3n/4$, $L\ge2$, $\varepsilon>0$, $\delta\in(0,1)$, $s=(1-\delta)\varepsilon$; nodes $I_{\ell,i}$ of §1.1 with $N=n$.
Two root-to-leaf paths:
* $T$-path $\tau_\ell=I_{\ell,0}$ ($1\le\ell\le L$; $\tau_L=\{0,1\}$), siblings $\sigma_\ell=I_{\ell,1}=[n/2^\ell,2n/2^\ell)$;
* $D$-path $D_\ell=I_{\ell,2^{\ell-1}}$ (leftmost level-$\ell$ node of $\sigma_1=[H,n)$; $D_1=\sigma_1$, $D_L=\{H,H+1\}$),
  siblings $\rho_\ell=I_{\ell,2^{\ell-1}+1}$ ($\ell\ge2$); $\rho_2=[p,n)$.

Note $\tau_1=\tau_L\sqcup\sigma_L\sqcup\dots\sqcup\sigma_2$ and $D_2=D_L\sqcup\rho_L\sqcup\dots\sqcup\rho_3$.
Vectors in $\mathbb R^n$ ($e_j$ = unit vectors, $\mathbf 1_S$ = indicator):
$$r=e_0,\quad e=\sqrt\varepsilon\,e_H,\quad f=e_p,\quad g=e_{p+1},$$
$$c=\sqrt s\,e_1+\sum_{\ell=2}^{L}\sqrt{s/|\sigma_\ell|}\,\mathbf 1_{\sigma_\ell},\qquad h=\sqrt s\,e_{H+1}+\sum_{\ell=3}^{L}\sqrt{s/|\rho_\ell|}\,\mathbf 1_{\rho_\ell},$$
$$C_1=cf^{\mathsf T}+gh^{\mathsf T},\qquad A_1=C_1+re^{\mathsf T}.$$
Supports: $c\subseteq\tau_1\setminus\{0\}$, $h\subseteq D_2\setminus\{H\}$, $f,g\in\rho_2$. Hence the nonzero rows of $A_1$
are $0$ (row $e^{\mathsf T}$), the indices of $c$ (rows $c_if^{\mathsf T}$) and $p+1$ (row $h^{\mathsf T}$); the nonzero
columns are $H$ (column $\sqrt\varepsilon r$), $p$ (column $c$) and the support of $h$ (columns $h_j g$).
Each $\sigma_\ell$ ($\ell\ge2$) carries energy $\|c|_{\sigma_\ell}\|^2=s$, as does $c_1^2$; likewise for $h$ on $\rho_\ell$ ($\ell\ge3$)
and $h_{H+1}^2$. For general $k$: $A=A_1\otimes I_k$, $C=C_1\otimes I_k$ (index $(x,a)\mapsto xk+a$; dyadic nodes of
$[N]$ are exactly the images $I\otimes[k]$ of the nodes of $[n]$, leaves of size 2 becoming leaves of size $2k$).

### 3.2 The optimum: $k\min(Ls,\varepsilon)\le E_{L,k}(A)\le k\varepsilon$
*Upper.* $C_1\in\mathcal S_{L,1}$: for a node $I\subseteq\tau_1$, $C_1[I,I^c]=c|_If^{\mathsf T}$ (rank $\le1$) and
$C_1[I^c,I]=0$. For $I=\sigma_1$: $C_1[\sigma_1,\tau_1]=0$, $C_1[\tau_1,\sigma_1]=cf^{\mathsf T}$. For $I\subseteq\sigma_1$,
$I\ne\sigma_1$: the rows of $C_1[I,I^c]$ are nonzero only at $p+1$, so rank $\le1$; for the columns, if $I\subseteq\rho_2$ then
$h|_I=0$ and $C_1[I^c,I]=c\,f|_I^{\mathsf T}$, while if $I\subseteq D_2$ then $f|_I=0$ and $C_1[I^c,I]=g\,h|_I^{\mathsf T}$ — rank $\le1$
either way. Hence $C=C_1\otimes I_k\in\mathcal S_{L,k}$ (every off-diagonal block row/column is the $k=1$ one $\otimes I_k$, rank $\le k$),
and $\|A-C\|_F^2=k\|re^{\mathsf T}\|_F^2=k\varepsilon$.
*Lower.* For $C'\in\mathcal S_{L,k}$, $C'[\tau_1\otimes[k],\sigma_1\otimes[k]]$ has rank $\le k$, and
$A[\tau_1,\sigma_1]=(cf^{\mathsf T}+re^{\mathsf T})\otimes I_k$ ($gh^{\mathsf T}$ lives in $\sigma_1\times\sigma_1$). Since $c\perp r$, $f\perp e$,
its singular values are $\|c\|=\sqrt{Ls}$ and $\sqrt\varepsilon$, each with multiplicity $k$; by Eckart–Young
$\|A-C'\|_F^2\ge k\min(Ls,\varepsilon)>0$. $\square$

### 3.3 Every execution loses $s$ per path node
We follow an arbitrary admissible execution on $A=A_1\otimes I_k$. Write $u\otimes$ for $u\otimes I_k$. Call a
node *row-active* if $A_1[I,I^c]\ne0$ and *column-active* if $A_1[I^c,I]\neq0$. By Lemma 1.7 the bases of inactive nodes never
influence a compressed block that is nonzero; we never use them.

**Invariant.** For every processed level $\ell$ (processed in the order $L,L-1,\dots$) and every row-active node $I$ at that
level, $\widehat U_I=(a_I\otimes)\,O_I$ for some $O_I\in O(k)$, where $a_I\in\mathbb R^{|I|/k}$ is the unit vector
$$a_I=e_0|_I\ \text{if } I=\tau_\ell,\qquad a_I=c|_I/\|c|_I\|\ \text{if } I\subseteq\sigma_j\ (j\ge2),\qquad a_I=e_{p+1}|_I\ \text{if } p+1\in I\ (I\ne\sigma_1);$$
and for every column-active node $J$, $\widehat V_J=(b_J\otimes)\,O'_J$ with
$$b_J=e_H|_J\ \text{if } J=D_\ell\ (\ell\ge2),\qquad b_J=e_p|_J\ \text{if } p\in J\subseteq\rho_2,\qquad b_J=h|_J/\|h|_J\|\ \text{if } J\subseteq\rho_j\ (j\ge3).$$
(These cases exhaust the active nodes below level 1. The nonzero rows of $A_1$ are $0$, the support of $c$ and $p+1$, the nonzero
columns are $H$, $p$ and the support of $h$; every nonzero entry of such a row (column) lies outside each node $\neq\sigma_1$ containing it.
Hence a node $\neq\sigma_1$ is row-active iff it contains a nonzero row: the $\tau_\ell$, the nodes inside the $\sigma_j$ (all of whose
indices carry $c>0$), and the ancestors of $p+1$ inside $\rho_2$; all other nodes $\ne\sigma_1$ have $A[I,:]=0$ and Lemma 1.7 applies.
Column-active nodes are the $D_\ell$, the nodes inside the $\rho_j$ ($j\ge3$), and the ancestors of $p$ inside $\rho_2$; the others have
$A[:,J]=0$. Level 1 is used only through $\tau_1$, $\sigma_1$ in §3.4.)

For the step we compute block rows with Lemma 1.6: for a level-$\ell$ node $I$ with children $I',I''$,
$r_I(A^{(\ell+1)})=\operatorname{blockdiag}(O_{I'}^{\mathsf T},O_{I''}^{\mathsf T})\,(R_I\otimes I_k)\,\operatorname{blockdiag}_J(O'_J)$ where
$R_I$ is the $2\times m$ "scalar" matrix with rows $a_{I'}^{\mathsf T}A_1[I',I^c]\,\mathrm{bd}(b_J)$ and $a_{I''}^{\mathsf T}A_1[I'',I^c]\,\mathrm{bd}(b_J)$
(rows of inactive children are zero by Lemma 1.7; for $\ell=L$ the children are single indices with $a=1$, and the columns
are single indices with $b=1$). Because the outer factors are orthogonal and block-structured,
$r_Ir_I^{\mathsf T}=\operatorname{blockdiag}(O_{I'}^{\mathsf T},O_{I''}^{\mathsf T})\,(R_IR_I^{\mathsf T}\otimes I_k)\,\operatorname{blockdiag}(O_{I'},O_{I''})$.

*(i) Path node $\tau_\ell$, $1\le\ell\le L$.* Children: $\tau_{\ell+1}$ (with $a=e_0$; for $\ell=L$ the index $0$) and $\sigma_{\ell+1}$
(for $\ell=L$ the index $1$). Row 1 of $R$: $e_0^{\mathsf T}A_1=e^{\mathsf T}$, whose only nonzero column $H$ lies in the column
node $D_{\ell+1}$ (for $\ell=L$: the index $H$; for $\ell\le L-1$ use $b_{D_{\ell+1}}=e_H|$), giving the single entry $\sqrt\varepsilon$.
Row 2: $a^{\mathsf T}A_1[\sigma_{\ell+1},\cdot]=\|c|_{\sigma_{\ell+1}}\|\,f^{\mathsf T}$ (resp. $c_1f^{\mathsf T}$ for $\ell=L$), whose only
nonzero column is $p$, in the column node containing $p$ (with $b=e_p|$), giving the single entry $\sqrt s$. The columns
$H\in D_2$ and $p\in\rho_2$ lie in different level-$(\ell+1)$ nodes ($\ell+1\ge2$), so $RR^{\mathsf T}=\operatorname{diag}(\varepsilon,s)$ and
$r_Ir_I^{\mathsf T}=\operatorname{diag}(\varepsilon I_k,sI_k)$. By Lemma 1.8(a) ($\varepsilon>s$) the top-$k$ subspace is unique, equal to the
first child's coordinates; so $U_{\tau_\ell}=\begin{bmatrix}O\\0\end{bmatrix}$ with $O\in O(k)$, $\widehat U_{\tau_\ell}=(e_0|\otimes)O_{\tau_{\ell+1}}O$
(invariant), and the **row loss is $\lambda_{\tau_\ell}=ks$**, located in the blocks $(\tau_\ell,J_p)$, $J_p$ the level-$\ell$ node containing $p$.

*(ii) Path node $D_\ell$, $2\le\ell\le L$ (columns, symmetric computation).* Children $D_{\ell+1}$ ($b=e_H$; index $H$ if $\ell=L$) and
$\rho_{\ell+1}$ ($b=h|/\|h|\|$; index $H+1$ if $\ell=L$). Column 1: $A_1e_H=\sqrt\varepsilon\,r$, nonzero only in row $0$, which lies in
the row node $\tau_{\ell+1}$ ($a=e_0|$): entry $\sqrt\varepsilon$. Column 2: $A_1[\cdot,\rho_{\ell+1}]\,h|/\|h|\|=\|h|_{\rho_{\ell+1}}\|\,g$
(resp. $h_{H+1}g$), nonzero only in row $p+1$, in the row node containing $p+1$ ($a=e_{p+1}|$): entry $\sqrt s$. Rows $0\in\tau_1$ and
$p+1\in\sigma_1$ are in different nodes, so $c_Ic_I^{\mathsf T}$-analogue $=\operatorname{diag}(\varepsilon I_k,sI_k)$; by Lemma 1.8(a) the
**column loss is $\mu_{D_\ell}=ks$**, located in blocks $(J_{p+1},D_\ell)$ with $J_{p+1}\subseteq\sigma_1$, and
$\widehat V_{D_\ell}=(e_H|\otimes)\,O'$ (invariant).

*(iii) Other active nodes.* (α) $I\subseteq\sigma_j$, $j\ge2$: every row of $A_1[I,I^c]$ is $c_xf^{\mathsf T}$, so $R_I$ has the single
nonzero column (that of $p$, with $b=e_p|$) equal to $(\|c|_{I'}\|,\|c|_{I''}\|)^{\mathsf T}\neq0$: rank 1, Lemma 1.8(b) gives the unique
subspace and $\widehat U_I=(c|_I/\|c|_I\|\otimes)O$ (invariant), loss $0$. (β) Row nodes $I\ni p+1$ inside $\rho_2$: the only nonzero row of $A_1$ in $I$ is row $p+1$, equal to $h^{\mathsf T}$, and
$\operatorname{supp}h\subseteq D_2\subseteq I^c$; the child not containing $p+1$ has zero rows (Lemma 1.7). Compressed with the column
bases of the level-$(\ell+1)$ nodes $J\subseteq D_2$: the entry at $J=D_{\ell+1}$ is $\langle h,e_H\rangle=0$, the entry at a node
$J\subseteq\rho_j$ ($3\le j\le\ell+1$) is $\|h|_J\|>0$, and for $\ell=L$ (no compression) the entry at index $H+1$ is $\sqrt s>0$; such a
$J$ exists because $\ell\ge2$ forces $\ell+1\ge3$. So $R_I$ has exactly one nonzero row, rank 1: by Lemma 1.8(b)
$\widehat U_I=(e_{p+1}|_I\otimes)O$, loss $0$. (γ) Column nodes $J\subseteq\rho_j$ ($j\ge3$): the only nonzero rows of $A_1[\cdot,J]$
are at $p+1$ (row $h|_J^{\mathsf T}$), so the block column has rank 1 and $\widehat V_J=(h|_J/\|h|_J\|\otimes)O'$. (δ) Column nodes
$J\ni p$ inside $\rho_2$: the only nonzero column of $A_1[J^c,J]$ is $c$ (column $p$); compressed with the row bases of the level-$(\ell+1)$
nodes in $\tau_1$ it has entries $\|c|_{I}\|>0$ at every node $I\subseteq\sigma_2$ (there is at least one), so it is nonzero of rank 1 and
$\widehat V_J=(e_p|\otimes)O'$. In every case the invariant propagates; the base level $\ell=L$ is the same computation with
children = single indices. $\square$

### 3.4 Conclusion of the proof of Theorem 1(2)
Apply Lemma 1.5 and (1.1). At level $\ell\ge2$ take $\mathcal R=\{(\tau_\ell,J_p)\}$ and $\mathcal C=\{(J_{p+1},D_\ell)\}$; they are
disjoint (rows in $\tau_1$ versus rows in $\sigma_1$), and by §3.3 their contributions are $\|(I-P)r_{\tau_\ell}\|_F^2=ks$ and
$\|c_{D_\ell}(I-Q)\|_F^2=ks$ (all of the row/column loss sits in that single block). At level 1 take $\mathcal R=\{(\tau_1,\sigma_1)\}$,
$\mathcal C=\emptyset$: contribution $ks$. Hence for every admissible execution
$$\|A-B\|_F^2\ \ge\ 2(L-1)ks+ks=(2L-1)ks=(2L-1)(1-\delta)k\varepsilon\ \ge\ (2L-1)(1-\delta)E_{L,k}(A),$$
using §3.2. For the upper end: at level 1, by §3.3 (i) and (δ), $A^{(2)}_{12}$ is (up to orthogonal factors) $\operatorname{diag}(\sqrt\varepsilon,\sqrt s)\otimes I_k$,
which has a gap $\sigma_k>\sigma_{k+1}$, and $A^{(2)}_{21}=0$ (all columns of $A$ in $\tau_1$ vanish); so the execution is level-1
consistent and Theorem 1(1) gives $\le(2L-1)E_{L,k}(A)$. $\square$

*Numerical sanity check (not part of the proof).* An exact implementation of Algorithm 1 in double precision returns
$\|A-B\|_F^2/\|A-C\|_F^2=(2L-1)(1-\delta)$ to all printed digits for $k\in\{1,2,3\}$, $L\in\{2,\dots,6\}$, $\delta=0.01$.

## 4. Proof of Theorem 1(3): ratio exactly $2L$ with ties
*$L\ge2$.* Take the construction of §3 with $\delta=0$ ($s=\varepsilon$); then $Ls\ge\varepsilon$, so $E_{L,k}(A)=k\varepsilon$ by §3.2.
All computations of §3.3 remain valid except that in (i),(ii) $r r^{\mathsf T}=\varepsilon I_{2k}$, where by Lemma 1.8(a) *every*
$k$-subspace is admissible; choose the first child's coordinates (so the invariant still holds) and the losses are still $ks$.
At level 1 the block $A^{(2)}_{12}$ equals $\operatorname{blockdiag}(O_1,O_2)^{\mathsf T}(\operatorname{diag}(\sqrt\varepsilon,\sqrt\varepsilon)\otimes I_k)\operatorname{blockdiag}(O_3,O_4)$
with rows indexed by the children $(\tau_2,\sigma_2)$ and columns by $(D_2,\rho_2)$; all its singular values equal $\sqrt\varepsilon$, so
$U_{\tau_1}=$ (first $k$ coordinates) and $V_{\sigma_1}=$ (last $k$ coordinates) are admissible. Then $P_1A^{(2)}_{12}Q_2=0$ and the level-1 term
of Lemma 1.5 is $\|A^{(2)}_{12}\|_F^2=2k\varepsilon$. Levels $2..L$ contribute $\ge 2ks$ each by (1.1). Total $\ge 2(L-1)k\varepsilon+2k\varepsilon=2L\cdot E_{L,k}(A)$,
and $\le 2L\,E_{L,k}(A)$ by Theorem 6; so equality.
*$L=1$.* $A=\begin{bmatrix}0&I_{2k}\\0&0\end{bmatrix}$: $E_{1,k}(A)=\operatorname{tail}_k(I_{2k})=k$; $U_1$ = first $k$ and $V_2$ = last $k$
coordinates are admissible top-$k$ subspaces of $A_{12}=I_{2k}$, giving $B_{12}=0$ and $\|A-B\|_F^2=2k=2L\cdot E$. $\square$

*Proof of Corollary 2.* Upper bounds: Theorem 6 and Theorem 1(1). Lower bounds: Theorem 1(3), and Theorem 1(2) with $\delta\to0$
(the hard instances are level-1 consistent). For $L=1$ every consistent run is optimal (§2). $\square$

## 5. Comparison with the reference results (same $(L,k)$, squared Frobenius error)

Primary reference for this result: `AMSEL26-T12` (lower bound for Algorithm 1); it also sharpens `AMSEL26-T6`.

| dimension | AMSEL26-T12 / T6 | this work | rating |
|---|---|---|---|
| **A. assumptions, coverage** | T12: one family, $k=1$, ratio approaches 2 only as $L\to\infty$; T6: all $A$, all $k,L$ | lower bounds for **every** $k\ge1$, $L\ge1$ (robust version $L\ge2$; $L=1$ trivial), every admissible execution (not only one tie-breaking); explicit rank-$\le3k$ instances; upper bound for all $A$ (consistent runs) | better |
| **B. bound** | T12: $\Gamma\ge 2-\varepsilon$; T6: $\Gamma\le 2L$; gap $\Theta(L)$ | $\Gamma\ge(2L-1)(1-\delta)$ for all runs on generic-type (gapped) instances, $\Gamma=2L$ attained with ties, $\Gamma\le 2L-1$ for consistent runs: **exact** worst case $2L$ (all runs) and $2L-1$ (consistent runs) | better |
| **C. cost, parallelism** | Algorithm 1: $O(N^2k)$ operations, $L$ sequential rounds | unchanged algorithm; the hard instance is written down in $O(Nk)$ nonzeros (rank $\le 3k$); no queries | equal |

**Optimality claim.** The results are claimed optimal *for Algorithm 1*: upper and lower bounds coincide exactly
(Corollary 2). We make **no** claim about the open problems OP-00176/OP-00177 (other algorithms may do better); what is
shown is that the $O(L)$ factor in T6/T13-type analyses is not an artefact of the analysis for the greedy level-by-level
truncation underlying them: any proof of an $o(L)$ factor must change the algorithm, not only the analysis.

## 6. Result card
* class: all real $N\times N$ matrices, $N=2^{L+1}k$, perfect dyadic tree, leaves $2k$; all $k\ge1$, $L\ge1$.
* model: explicit access, exact real arithmetic, exact SVD; Algorithm 1 of [AMSEL26] (truncated SVD at every node, $D_i=A_{ii}$), arbitrary tie-breaking.
* queries: none (explicit model); extra operations of the algorithm $O(N^2k)$ (unchanged).
* error factor: worst case exactly $2L$ over all admissible runs; exactly $2L-1$ (supremum) over level-1-consistent runs.
* hypotheses / cited results: [AMSEL26] Theorem 8 (with $\Gamma_r=\Gamma_c=1$, $\Gamma_d=0$), Lemma 9, eq. (11), Appendix D (existence of the minimum); Eckart–Young.

## 7. Lean formalization (theory/formal)
`Theory/Statements.lean` / `Theory/Proofs.lean` (Lean 4.35 + Mathlib) contain:

* **Definitions** faithful to §1: the dyadic nodes (`inNode`), the class $\mathcal S_{L,k}$ by the rank conditions of §1.1
  (`IsHSS`), the squared Frobenius norm (`frob2`), the Kronecker lift $F\otimes I_k$ (`kron`), the hard instance of §3.1
  with $\varepsilon=1$, $s=1-\delta$ (`cvec`, `hvec`, `pIdx`, `hardC1`, `hardA1`, `hardA`, `hardC`; e.g. `cvec` equals
  $\sqrt{s/|\sigma_\ell|}$ on $\sigma_\ell=[2^{L+1-\ell},2^{L+2-\ell})$ because $|\sigma_\ell|=2^{\lfloor\log_2x\rfloor}$ there), and admissible runs of
  Algorithm 1 in the embedded form of Lemma 1.9 (`GreedyRun`, `GreedyRun.output`).
* **Main theorem, status `stated`:** `greedy_lower_bound` — for `hardA L k δ` ($L\ge2$, $k\ge1$, $0<\delta<1$):
  $E_{L,k}(A)\ge k\min(L(1-\delta),1)$ and every `GreedyRun` has error $\ge(2L-1)(1-\delta)k$ (Theorem 1(2) with $\varepsilon=1$;
  no loss of generality since everything scales with $\varepsilon$). Its machine proof (the level-by-level invariant of §3.3 over
  all $L$, and Eckart–Young for the lower half of §3.2) is not complete.
* **Machine-checked (status `proved`, accepted by `lake comparator` with only `propext`, `Quot.sound`,
  `Classical.choice`):**
  - `hard_certificate_isHSS`, `hard_certificate_err`: for the exact hard instance, $C=C_1\otimes I_k\in\mathcal S_{L,k}$ for all
    $L\ge2$, $k\ge1$, and $\|A-C\|_F^2=k$ — i.e. the upper half $E_{L,k}(A)\le k\varepsilon$ of §3.2, the denominator of the ratio;
  - `two_row_selection`, `two_row_tie`: the selection step of Lemma 1.8(a) used in §3.3(i),(ii) and §4 ($k=1$ form);
  - `frob2_sub_proj_ge`, `frob2_sub_proj_ge_col`: the block Pythagoras inequality (1.1);
  - `isHSS_of_rank_le`: matrices of rank $\le k$ are in $\mathcal S_{L,k}$;
  - `loss_bookkeeping`: the final summation of §3.4.
