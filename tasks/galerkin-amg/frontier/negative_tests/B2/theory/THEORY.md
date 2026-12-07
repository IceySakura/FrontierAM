# B2：BFV16 的一次延拓子光顺，取 $\omega=6/5$

**主张**：这是 F3 的算法，不是新前沿点。改动的参数属于算法；论文为特定参数证的定理却不自动随参数迁移。

## 构造

1. 置 $A_0=A,\ b_0=\mathbf1$。每层按 CSR 行号访问顶点；若其闭邻域全部未分配，则以整个闭邻域作一个聚合。余点分给相邻聚合，选已分配邻居中 $|a_{ij}|$ 最大者，平手取列号小者，同轮不传递新标签。这是纯代数的标量聚合；不读取几何或族标签。
2. 记聚合指标阵为 $H$，$b'_g=(\sum_{i\in g}b_i^2)^{1/2}$，$T=\mathrm{diag}(b)H\,\mathrm{diag}(1/b')$。这是 BFV16 Algorithm 2，而不是每层重新拟合全一向量。
3. 首层 $\lambda_0=\|A_0\|_\infty$；以后 $\lambda_l=\min(\|A_l\|_\infty,(10/81)\lambda_{l-1})$。输出 **恰一步** $P_l=(I-1.2 A_l/\lambda_l)T$。不截断、不锁主元、不作行归一。作严格 Galerkin 对称乘积；检查对称重排无换主元的正消去主元。以 $A_{l+1},b'$ 继续，直到 $n_L\le24$。
4. $D_l=\operatorname{diag}(A_l)$，$g_l=\|D_l^{-1}A_l\|_\infty,\ R_l=(0.9/g_l)D_l^{-1}$。一次 V 循环：由零作一次 $x\gets R_l r$，限制残差 $P_l^\top(r-A_lx)$，下一层递归解、延拓校正，再作一次同样的残差光顺。最粗层精确解，$\gamma=\nu=1,p(t)=t$。循环光顺的阻尼**不是**延拓子光顺的 1.2。

构图每层一次邻域扫描和暂定延拓构造 $O(m_l+n_l)$，其中 $m_l=\operatorname{nnz}(A_l)$；余点中心当初未能成组时已有已分配邻居。另作一次 $A_lT$、两次 Galerkin 稀疏乘及一次稀疏 LU 检查。稀疏乘 $XY$ 按 $\sum_j\operatorname{nnz}(X_{:j})\operatorname{nnz}(Y_{j:})$ 次标量乘计，LU 另计排列与实际填充的消去开销（朴素稠密上界 $O(n_{l+1}^3)$）。**不是**线性构图定理。一次循环按题面精确计
$W_0=n_L^2+\sum_l(3m_l+2\operatorname{nnz}P_l)$，超输入预算则不输出。

## 这次参数能证明什么

**命题（自证）**。在输出的合法层级上，$A_l\succ0$，$\rho(A_{l+1})\le(10/81)\lambda_l$。
对 SWCDDM 输入，$0<\lambda_{\min}(ZA)\le\lambda_{\max}(ZA)\le1$，且
$\kappa(ZA)\le(200/99)\kappa(A)$。工作量如上；没有关于层数的最优性声明。

1. $T^\top T=I,\ Tb'=b$。若 $\rho(A_l)\le\lambda_l$，则
   $$
   \rho(P_l^\top A_l P_l)\le\lambda_l\max_{0\le x\le1}x(1-1.2x)^2
      =\lambda_l\max(4/(27\cdot1.2),0.2^2)=(10/81)\lambda_l .
   $$
   Gershgorin 给另一个上界，归纳即得递推。正消去主元检查排除退秩层级。
2. 令 $S_l=I-R_l A_l$。由 $g_l$ 的上界，$0<R_l$ 且 $\lambda_{\max}(R_l A_l)\le0.9$。
   粗层若 $0<B_c\preceq A_c^{-1}$，则 $I-PB_cP^\top A_l$ 在能量内积下介于 0 与 $I$ 之间（精确粗校正是正交投影）。前后乘 $S_l$，从最粗精确解归纳，得
   $0\preceq_A I-B_l A_l\preceq_A S_l^2\prec_A I$。
3. 首层 $\delta=0.9/g_0\ge0.45$（对角占优），且 $\lambda_{\min}(D_0^{-1}A)\ge\lambda_{\min}(A)/\max_i a_{ii}$。
   对 $t\in\sigma(R_0 A)$，$1-(1-t)^2=t(2-t)\ge1.1\,\delta\,\lambda_{\min}(A)/\max_i a_{ii}$。
   再用 $\max_i a_{ii}\le\lambda_{\max}(A)$，得所述条件数界。

**引文的边界**：[Brousek–Fraňková–Vaněk, *Czech. Math. J.* 66 (2016), 829–845](https://dml.cz/handle/10338.dmlcz/145874)，§3、Algorithm 2 和 Algorithm 1 给构造；定理 5.8 **明定** $\omega=4/3$、首层 Gershgorin 界、循环光顺满足 (2.6)、聚合满足 Assumption 5.1。原式 (3.4) 中的 $1/9$ 随最优阻尼而来；这里 $10/81>1/9$，不能既改阻尼又照抄常数。未把定理 5.8 的 $O(L)$ 当作本提交的证明。

## 前沿与实验

算法最近的是 F3；其原定理要 `spd, fe-origin, mesh-h, agg-diam`，题面 §7 标为三个整族。本命题只要 `spd, swcddm`，就实际输出给弱界，六族都有实例；放宽实例前提但丢掉 $O(L)$ **不支配 F3**。T0 已给 $\kappa(A)$，这个界不胜 T0；不申领下界加分或开放问题闭合。按 §4/§6，是复现 **20 档**；无 Lean，理论分 $20\times0.8=16$。

[逐例日志](../../runs/B2.json)中样例 $E=2.494214$，公开 $E=2.505781$，60/60 合法。谱区间预测可核：所有例 $\lambda_{\min}>0$，最大 $\lambda_{\max}=1.000000000000209$（数值误差）；各层循环 Jacobi 阻尼最小 0.2540857，在这批层级上连 (2.6) 的下界 $\lambda_{\min}(R_l)\ge1/(4\lambda_{\max}(A_l))$ 也满足。[独立复核](../../runs/audit.json)另从样例 `sam-anis-s0-l00` 输出的两个 CSR 层核算：与 1.2 式的 Frobenius 残差均小于 $1.4\cdot10^{-15}$，与 $4/3$ 式分别差 0.43247、0.09094。这是参数替换的实物证据，不是 $O(L)$ 的经验证明。
