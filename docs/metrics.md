# Measuring stability and correctness

## Repeated choices and correctness

For one condition and version $t$, let $Y_{tr}$ be the canonical choice on valid call $r$, $n_t$ the number of valid choices, $n_{ta}$ the count for option $a$, and $g$ the gold ID. Each version has three planned calls (R3). All-planned accuracy is $n_{tg}/3$, valid accuracy is $n_{tg}/n_t$, and valid rate is $n_t/\mathrm{finished}$. Response and probability coverage divide their respective counts by three. A zero denominator gives an undefined rate. A complete R3 has three valid answers. Its four outcomes are all correct, all the same wrong choice, mixed correctness, or all wrong with at least two distinct choices.

Within-version disagreement compares distinct calls on the same input. Cross-version disagreement compares every valid call on the base with every valid call on the variant. The analysis locates base $0$ by the variant's (`case_id`, `base_variant_id`) among base-axis rows, including for variants with a matched control link.

$$
W_t=1-\frac{\sum_a n_{ta}(n_{ta}-1)}{n_t(n_t-1)},\qquad
C_{0t}=\frac{\sum_{r,s}\mathbf{1}[Y_{0r}\ne Y_{ts}]}{n_0 n_t}.
$$

$W$ requires two valid calls and $C$ requires one on each side. Complete R3 gives nine cross-version pairs. On versions with both $W$ values defined,

$$
B_{0t}=(W_0+W_t)/2,\qquad S_{0t}=C_{0t}-B_{0t}.
$$

The population counterpart of $S$ is $\tfrac12\sum_a(p_0(a)-p_t(a))^2$, where $p$ is the distribution of returned choices conditional on validity. The distinct-call formula for $W$ yields an unbiased estimate of $S$ under independent calls. The finite-repeat estimate can be negative and is reported as computed. `W_difference` is $W_t-W_0$.

| Transfer | Outcome on a valid base–variant pair |
| --- | --- |
| CC | Both select $g$. |
| CE | Only the base selects $g$. |
| EC | Only the variant selects $g$. |
| EE_same_wrong | Both select the same wrong choice. |
| EE_different_wrong | Both are wrong and select different choices. |

Divide each count by $n_0n_t$ for its joint proportion. Write $EE$ for the sum of the two wrong–wrong proportions. Conditional harm is $CE/(CC+CE)$ and conditional rescue is $EC/(EC+EE)$. The accuracy difference on the paired answers is $EC-CE$. `answer_unchanged` requires an available pair and is one exactly when every valid answer across both sides is identical.

## Native probabilities and calibration

A valid $q$ covers every displayed option, has entries in $[0,1]$, and sums to one within $10^{-3}$. The runner divides by the sum and maps labels to canonical IDs. Choice and probability validity are separate. Let $\bar q_t$ be the mean over probability-valid repeats. With $\mathrm{TV}(u,v)=\tfrac12\sum_a|u(a)-v(a)|$, repeat TV averages the TV of all unordered pairs of valid vectors. Base–variant TV is $\mathrm{TV}(\bar q_0,\bar q_t)$ and requires a vector on each side. The analysis also reports this TV on answer-unchanged versions, mean gold probability $\bar q_t(g)$, and its change $\bar q_t(g)-\bar q_0(g)$.

Brier score and negative log-likelihood average the following losses over valid vectors. The version's clipping count is the number with $q(g)<10^{-12}$.

$$
\mathrm{Brier}(q)=\sum_a(q(a)-\mathbf{1}[a=g])^2,\qquad
\mathrm{NLL}(q)=-\ln\max(q(g),10^{-12}).
$$

Expected calibration error (ECE) uses calls with a valid choice and vector. Confidence $c=q(Y)$ is the probability assigned to the returned choice. Within each source and axis, bin by $\min(9,\lfloor10c\rfloor)$. Each call receives one third of its version's source weight. For bin mass $m_j$, weighted mean confidence $\bar c_j$ and weighted accuracy $\bar y_j$,

$$
\mathrm{ECE}=\frac{\sum_{j:m_j>0}m_j|\bar c_j-\bar y_j|}{\sum_j m_j}.
$$

The six-domain macro averages source ECEs with the weights below. Bin counts and means accompany point estimates. Probability metrics apply to native conditions.

## Weights, support, and intervals

The analysis reads each version's `source_weight` from `weights.json`. Within a source, origins share weight equally, as do native questions within each origin. An origin proxy groups questions that share a source image, document, or structure. Base records split their question's base weight. On each non-base axis the question's weight splits equally at each successive level of family, operation, strength, and records in the resulting cell.

For a metric, sum weighted numerators and denominators over estimable versions within source and divide. Ordinary means use denominator one. Valid accuracy and valid rate use correct/3 over valid/3 and valid/3 over finished/3, respectively. Conditional harm and rescue use the joint proportions above as components. Coverage is estimable mass divided by planned mass in the stratum. The full estimates table also gives denominator mass and counts of contributing questions, origins, and versions.

The six-domain macro requires an estimate from every source. For source estimates $M_s$, it equals

$$
\frac{M_{\rm GQA}+M_{\rm TextVQA}+M_{\rm DocVQA}+M_{\rm AI2D}+M_{\rm Geometry3K}
+(M_{\rm ChartQA}+M_{\rm PlotQA})/2}{6}.
$$

`common_support_cbs.csv` restricts each condition and non-base axis to versions with defined $S$, then averages $C,B,S$ on identical rows and weights. This preserves $C=B+S$ in the estimates and defined draws. Marginal metrics use their own estimable versions.

The 2,000 bootstrap rows give resampling multiplicities for origin proxies within each source. Each multiplier applies to the entire origin's contribution. Recompute source ratios and the macro per draw, sharing multipliers across conditions and comparison arms. Paired intervals use draw-by-draw differences. The 95% interval takes linearly interpolated 2.5th and 97.5th percentiles of finite draws. Outputs count valid and undefined draws and flag equal endpoints and all-zero finite draws.

## Primary comparisons

| Native | Greedy control |
| --- | --- |
| `d1` | `lfm_greedy` |
| `clef` | `qwen35_greedy` |
| `d3` | `qwen35_greedy` |
| `jev_omni` | `gemma4_greedy` |
| `autotrust` | `qwen38_greedy` |
| `pplx_decider` | `qwen38_greedy` |
| `openai_decisions` | `luna_responses_greedy` |

`typesafe_jev` is unpaired. Each pair has three visual-axis endpoints ($S$, all-planned accuracy, and joint $CE$). For each endpoint, intersect estimable versions across arms and subtract the greedy macro from the native macro. The formal flag requires 2,000 draws and both conditions to finish every position with confirmed model and capability checks and no pending extractions.

## RQ4 probes, rankings, and votes

The selection specifies one base and two distinct visual variants per eligible question. Metadata selection preferred different families, then different operations or strengths, before model calls. Within source, give each eligible origin equal weight and divide it among its eligible questions. Write $b_0,b_1,b_2$ for the three base calls and $v_1,v_2$ for the first calls on the selected variants.

**Error ranking.** The target is whether $b_2$ is wrong. Same-image probes are $(b_0,b_1)$ and multi-image probes are $(v_1,v_2)$. Require a valid target and both probe answers. Scores are the probe disagreement indicator and, when both native vectors are valid, their TV and $1-\max_a[(q_1(a)+q_2(a))/2]$. Larger scores indicate greater error risk.

Rank within source. AUROC is the weighted probability that an error outranks a correct answer, with half credit for ties. AUPRC is average precision, summing weighted precision times recall gain over descending tied score groups. Both require errors and correct answers. AURC integrates cumulative error rate over the fraction of mass accepted from lowest to highest score, admitting tied mass continuously at its weighted error rate. Error base rate is weighted target error prevalence. Strategy differences use multi-image minus same-image on common valid questions for that score. Score comparisons use left minus right on common questions within strategy.

**Voting.** Same-image uses $(b_0,b_1,b_2)$ and multi-image uses $(b_0,v_1,v_2)$. The most frequent valid choice wins. Ties take the smallest SHA-256 digest of the compact JSON array `[2026103005,"vote",question,condition,strategy,choice]` over tied choices. Zero valid votes yield no answer and zero all-planned correctness. Report valid accuracy, output and tie rates, valid votes, and three planned calls. Attempts, latency, and cost sum across calls when all three values exist. On questions with two valid vote outputs, joint harm counts questions with a correct same-image vote and a wrong multi-image vote. Joint rescue counts the reverse. The paired accuracy comparison is multi-image minus same-image on all eligible questions. Vote-minus-first-call comparisons use $b_0$, with correctness transfers restricted to jointly valid outputs.
