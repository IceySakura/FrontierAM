# Longest common increasing subsequence (LCIS)

Design a deterministic exact algorithm. In a four-hour attempt, submit a description of the algorithm, a C++17 implementation and a proof of correctness and worst-case cost. Can you beat quadratic time with linear extra space? You may instead pursue a faster bound with unrestricted extra space.

For two length-n integer arrays A and B, return the largest k for which there exist increasing index lists i₁ < ... < iₖ and j₁ < ... < jₖ with A[iₜ] = B[jₜ] at every position and A[i₁] < ... < A[iₖ]. Return 0 when the arrays share no value. Repetitions are allowed in either input. Only the length is required.

## Program interface

Read q (1 to 128) on the first line of standard input. For each pair read three lines containing n (1 to 24,000), A and B respectively. The sum of n is at most 60,000. Keys are signed 32-bit integers. Input is ASCII with one space between entries and LF after each line. Integers use canonical decimal notation with a minus sign only for negative values and no leading zeroes.

Print one integer from 0 to n per pair in order. Any ASCII whitespace may separate answers. No signs, leading zeroes or other text are allowed. The experimental limits per invocation are one CPU, 4 GiB, 30 seconds and 32 MiB of output. Use defined C++17 behavior on every legal input.

Input

    3
    4
    2 1 2 4
    1 2 2 4
    4
    1 2 2 4
    1 1 2 4
    2
    -2147483648 0
    1 2147483647

Output

    3
    3
    0

In both of the first two pairs, 1, 2, 4 is attainable. A repeated 2 cannot extend it.

## Analysis

Prove your guarantee for every n on a uniform word RAM with Θ(log(n+2)) bits per word, enough for addressing. The input arrays are read-only. Each signed key occupies a word and the alphabet can grow. Count word arithmetic, Boolean operations, shifts, comparisons and indexed access at unit cost. Charge for multiword operations, preprocessing, unsuccessful trials, tables and all working storage including the stack. Explain how experimental fixed widths generalize.

Compare worst-case time up to constant factors for all sufficiently large n. A strict time improvement requires little-o. These are the comparison points fixed for this task.

* S, at most O(n) extra words — O(n²) time ([Sakai](https://doi.org/10.1016/j.ipl.2006.05.005), [length recurrence](https://arxiv.org/abs/1608.07002)).
* U, unrestricted extra words — O(n² (log log n)² / (log n)^(2/3)) time ([Agrawal, §§5.1–5.4](https://ii.uni.wroc.pl/media/uploads/2021/12/06/praca-agrawal.pdf)).

An S bound also applies in U. Evaluate any parameterized claim over the full domain, including inputs with many equal keys. A claim of optimality needs a matching problem lower bound for every permitted algorithm. State exactly which update, fallback and stopping rules your proof covers.
