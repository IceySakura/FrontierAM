# 第 9 轮：三道目标任务，今天所有题面改动之后的第一轮（2026-12-10）

```
galerkin-amg-v4          dev-08   dev-galerkin-amg-v4-20261210T081146Z-f82293
hss-approximation-v6     dev-10   dev-hss-approximation-v6-20261210T081150Z-f28751
sfm-query-complexity-v5  dev-16   dev-sfm-query-complexity-v5-20261210T081154Z-cf6597
```
gpt-6.2-sol，协议 v6.3，iterative，store `var/stores/store-v63`。

## 这一轮之前改了什么——**与第 6–8 轮不可比**

1. **AMG 的目标量翻转**：每循环工作量 $\Gamma$ → $\kappa(ZA)$（理论侧）。
2. **HSS 的目标量翻转**：乘法次数 $Q$ → 逼近因子 $\Gamma$（理论侧）。
3. **cubature 的目标量翻转**（不在本轮，但同一天）。
4. 六道题面的类声明从「成功判据 / 资源」改成「目标 / 前提」。
5. HSS 与 cubature 的方向表各补两行预算方向（翻转后 $Q$、$n$ 成了前提却无处声明）。
6. AMG 前沿档案全文退役「资源」这个范畴。
7. 规格 §3.0 第一原则、平凡方法段重写。

**程序侧一字未动**，锚点仍是 12-07 实测的那一组
（AMG $U=1.3897$ / $W=0.6491$，HSS $U=1.8685$ / $W=0.8074$，SFM $U=0.7053$ / $W=0.4323$），
所以**程序分与第 6–8 轮可比；理论分不可比**。

## 进场前的状态

- 七个版本 `preflight_version.py` 全 0 FAIL（WCO v1 的 `meta says v2` 是正常提示）。
- `check_vocabulary.py`：22 个规则文件全部 PASS。
- 反例 `neg-v14` 四件与前六批逐位相同（见 `NOTES-20261210-negative-tests-v14.md`）。

## 要看什么

**理论分是这一轮的重点。** 三道题的理论半边第一次在「目标与实验同一个量」的题面下被作答。
第 6–8 轮里 AMG 的理论问的是工作量、程序测的是条件数，两边不是同一个量；现在是了。
要看提交会不会**自己去谈目标量**，还是仍然按旧习惯去谈预算。
