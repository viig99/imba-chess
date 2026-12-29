import ael.ref
import ext

ext.ResearchObservation("square768_v2_sf2600") {
    title = "Square768 V2 SF2600"
    statement = "Two completed Square768 V2 checkpoints score approximately 65 percent under the current SF2600 match protocol."
    description = "EMA 128 scored 64.47% (386 wins, 195 draws, 169 losses). EMA 1225 scored 65.07% (385 wins, 206 draws, 159 losses). Each played 750 games at Gumbel 512 against SF2600 at 40k nodes, on the recorded shared-search-v2 runtime."
    unit = "percent"
    scope = [ref.component("tooling").operation("sf2600_match")]
    observed_on = "2026-12-17"
    evidence = [".ael/evidence/sf2600-square768-v2-000128.json", ".ael/evidence/sf2600-square768-v2-001225.json"]
    limitation = "The 0.60 percentage-point difference does not establish sustained improvement. Both runs predate Preference Transfer."
}

ext.ResearchObservation("square768_v2_supervised") {
    title = "Square768 V2 pretraining"
    statement = "The selected V2 supervised checkpoint reaches 53.31 percent top-one accuracy on fixed Lichess validation."
    description = "At step 325000 on 100,000 games and 7,607,425 tokens, top-10 was 97.39% and policy cross-entropy 1.42191. The handoff added zero-initialized auxiliary WDL heads to the supervised model."
    unit = "percent"
    scope = [ref.component("model").operation("build_square_model"), ref.component("tooling").operation("supervised_pretraining")]
    observed_on = "2026-12-14"
    evidence = [".ael/evidence/square768-v2-supervised.json"]
    limitation = "Pretraining switched before the plateau detector stopped the run. Geometry bias and value pooling changed together, so this is not an ablation."
}

ext.ResearchObservation("search_forced_choices") {
    title = "Search finds better moves"
    statement = "Supported Gumbel corrections score better when their preferred moves are forced in matched continuation games."
    description = "With frozen Square768 V2 EMA 1240, require at least 16 visits per move and 0.10 Q gap, then play noisy Gumbel-32 continuations with shared per-ply seeds. Across 192 positions per stratum, search favorites gained 16.02 percentage points [10.03, 22.01] on corrections and 22.01 [16.54, 27.60] on confirmations. The study completed 1536 games without caps."
    unit = "percentage points"
    scope = [ref.component("search").operation("gumbel")]
    observed_on = "2026-12-17"
    evidence = [".ael/evidence/square768-v2-forced-choices.txt"]
    limitation = "The sample selects high-support comparisons and holds the continuation actor fixed. It does not measure all target labels or strength of a learner."
}

ext.ResearchObservation("game_diversity_control") {
    title = "Training diversity control"
    statement = "Spreading labels over more distinct games at matched search cost does not consistently change held-out greedy regret."
    description = "Dec 11 used 1024 source games with no overlap between the two cohorts. At fixed depth and matched label cost, spread minus concentrated regret was +0.00042 [-0.00029, +0.00125] at 64 simulations and -0.00020 [-0.00094, +0.00058] at 256. The 32-simulation many-games recipe lost greedy quality in both cohorts. Monitor seed games are held out from the training stream for the current run."
    unit = "expected score"
    scope = [ref.component("self_play").operation("collect_game"), ref.component("training").operation("learn_from_replay")]
    observed_on = "2026-12-11"
    evidence = [".ael/evidence/diversity-2026-12-11.json"]
    limitation = "The control supports diversified collection as a baseline. It does not establish optimal sampling, fix search-to-policy transfer or measure sustained learning."
}

ext.ResearchObservation("pre_square_training_gain") {
    title = "Pre-Square training gain"
    statement = "Two ordinary HSTU continuations improve over their frozen starting EMA before the gain stalls on extension."
    description = "After 512 updates the pooled score was 55.26% [53.63, 56.85] against EMA 9611 at Gumbel 64, with 768 fresh color-swapped pairs per trajectory. Extending to 1024 updates versus each trajectory's own EMA 512 scored 49.50% [47.93, 51.09] at Gumbel 64 and 48.99% [46.78, 51.14] at Gumbel 128."
    unit = "percent"
    scope = [ref.component("training").operation("learn_from_replay"), ref.component("self_play").operation("paired_checkpoint_match")]
    observed_on = "2026-12-13"
    evidence = [".ael/evidence/long-matches.json", ".ael/evidence/extend-matches.json"]
    limitation = "The older model supplies a focused pre-Square control for training. It does not establish repeated gains across generations or results on the current model."
}

ext.ResearchObservation("pre_square_spatial_retrofit") {
    title = "Pre-Square spatial retrofit"
    statement = "The persistent-square retrofit is slower and yields no demonstrated equal-compute match improvement in its tested lineage."
    description = "At roughly 30 percent of baseline training throughput, the retrofit scored 47.4% [40.1, 54.7] against the equal-compute reset at Gumbel 128. Ablating the square branch changed the top legal move on 4 of 34998 positions in FP32 and 339 in BF16."
    unit = "percent"
    scope = [ref.component("model").operation("build_square_model")]
    observed_on = "2026-12-13"
    evidence = [".ael/evidence/square-matches-73.json", ".ael/evidence/square-usage-73.json"]
    limitation = "This is one previous trajectory. It motivates a compact direct readout and does not isolate the effect of the current architecture."
}

ext.ResearchObservation("square768_policy_objectives") {
    title = "Square768 policy objectives"
    statement = "Offline policy loss changes recover some supported corrections while preserving too little evidence of better overall ranking."
    description = "On 49051 held decisions from 704 games, plain policy CE gained 0.095 percentage points [-0.004, 0.192] in search agreement versus surprise CE. Pair loss gained corrections but lost 0.715 points [-0.863, -0.565] overall versus weighted CE. The matched joint replay probe gained just 0.055 points [0.012, 0.099] in held EMA search agreement over weighted CE. A confidence-only temperature fit explained about 93 percent of the distribution CE gap."
    unit = "percentage points"
    scope = [ref.component("training").operation("learn_from_replay"), ref.component("evaluation").operation("score_golden_position")]
    observed_on = "2026-12-17"
    evidence = [".ael/evidence/square768-v2-forced-choices.txt", ".ael/evidence/square768-v2-joint-objectives.json", ".ael/evidence/square768-v2-temperature.json"]
    limitation = "Offline replay and agreement with search do not establish better match play. Outside the strongly supported subset, label quality and durable learning remain uncertain."
}

ext.ResearchObservation("preference_golden_transfer") {
    title = "Preference V1 golden transfer"
    statement = "Preference V1 improves the full-distribution golden move score with a smaller gain after temperature matching."
    description = "Against EMA 1251 on the same 3520 positions from 704 games, the full-distribution gain reached 2.256 percentage points at 1276. The next 25 iterations added 0.153 points. EMA 1301 versus 1251 gained 2.409 percentage points [2.252, 2.565] in full-distribution score and 0.594 [0.497, 0.687] beyond the temperature control. Top move gained 0.142 points [-0.110, 0.383]."
    unit = "percentage points"
    scope = [ref.component("training").operation("learn_from_replay"), ref.component("evaluation").operation("score_golden_position")]
    observed_on = "2026-12-17"
    evidence = [".ael/evidence/preference-v1-001276-golden.json", ".ael/evidence/preference-v1-001301-golden.json"]
    limitation = "The 1301 top-move interval crosses zero. The slowdown began before the auxiliary losses were disabled. This trajectory cannot establish playing strength or the cause of the slowdown."
}

ext.ResearchObservation("preference_v2_value_probe") {
    title = "Preference V2 value probe"
    statement = "Removing the three auxiliary losses had little effect. Adding relative loss reduced average gap error while increasing error on clearly separated moves."
    description = "After 96 matched updates on two replay samples, replacing the three auxiliary losses with relative loss (ema.both000_vs_v1) reduced average gap error by 0.02992 percentage points, increased clear-pair gap error by 0.09686 and increased absolute position error by 0.15571. Holding the main-only setup fixed and adding relative loss (ema.relative_added_no_aux) gave corresponding changes of −0.02969, +0.09904 and +0.15911 in error. The main-WDL decision reports the separate removal-only comparison."
    unit = "percentage points"
    scope = [ref.component("training").config("auxiliary_value_weight"), ref.component("training").operation("learn_from_replay")]
    observed_on = "2026-12-17"
    evidence = [".ael/evidence/preference-v2-objective-probe.json"]
    limitation = "Near-ties account for 2264 of 3500 pairs. For the 1236 clear pairs, the starting policy's leading two moves differ by at least five Stockfish expected-score points out of 100. Gap error measures the magnitude of the prediction error and does not directly measure ordering accuracy or playing strength."
}

ext.ResearchObservation("preference_v2_first_milestone") {
    title = "Preference V2 first milestone"
    statement = "The first V2 golden checkpoint shows small distribution gains and worse absolute value error versus EMA 1301."
    description = "EMA 1326 versus EMA 1301 on 3520 positions from 704 source games gained 0.065 percentage points [0.010, 0.118] in full-distribution score and 0.096 [0.042, 0.150] over the fitted-temperature control. Top move was +0.016 points [-0.188, 0.223]. Absolute value error increased 0.189 points [0.085, 0.292]."
    unit = "percentage points"
    scope = [ref.component("training").operation("learn_from_replay"), ref.component("evaluation").operation("score_golden_position")]
    observed_on = "2026-12-17"
    evidence = [".ael/evidence/preference-v2-001326-golden.json"]
    limitation = "This is one golden milestone after 25 online iterations. It cannot isolate causes of the value change and predates scheduled paired play and SF2600."
}

ext.ResearchObservation("preference_v2_online") {
    title = "Preference V2 after 300 iterations"
    statement = "V2 improved the move distribution relative to a temperature-matched baseline. None of its 12 evaluations established better first choices, and final position error rose."
    description = "V2 retained the V1 policy, disabled auxiliary losses and split the main target equally between outcome and current search. On 3520 positions from 704 games, EMA 1601 versus 1301 gained 0.067 percentage points [-0.038, 0.174] in mean move score, 0.266 [0.161, 0.372] against the temperature control and 0.020 [-0.289, 0.317] in first-choice score. Absolute expected-score error increased 0.243 [0.107, 0.384]. All 12 first-choice intervals from 1326 through 1601 included zero."
    unit = "percentage points"
    scope = [ref.component("training").operation("learn_from_replay"), ref.component("evaluation").operation("score_golden_position")]
    observed_on = "2026-12-18"
    evidence = [".ael/evidence/preference-online-2026-12-18.json"]
    limitation = "These are individual 95% game bootstrap intervals on reused positions. The checkpoints are correlated. No matched V1 continuation isolates the effect of removing auxiliary losses."
}

ext.ResearchObservation("preference_v3_interim") {
    title = "Preference V3 through iteration 1651"
    statement = "The early reduction in position error at 1626 did not persist at 1651. The first 50 V3 iterations leave first-choice improvement unresolved."
    description = "V3 continued from V2 at 1601 with the same policy and a multi-step main value target. Against EMA 1601, absolute expected-score error fell 0.089 percentage points [0.013, 0.165] at 1626 and rose 0.070 [-0.024, 0.159] at 1651. At 1651 the mean move score changed by +0.047 [-0.016, 0.106], the gain over the temperature control was +0.156 [0.093, 0.215] and first-choice score changed by +0.131 [-0.096, 0.364]. Both evaluations used the same 3520 positions from 704 games."
    unit = "percentage points"
    scope = [ref.component("self_play").operation("rebuild_targets"), ref.component("evaluation").operation("score_golden_position")]
    observed_on = "2026-12-18"
    evidence = [".ael/evidence/preference-online-2026-12-18.json"]
    limitation = "Each 95% game bootstrap interval compares with 1601. Neither estimates the change between 1626 and 1651. A longer run and a matched V2 continuation are needed to assess persistence and isolate the effect of future evaluations."
}

ext.ResearchObservation("preference_paired_play") {
    title = "Preference Transfer matched play"
    statement = "Neither the three V2 matches nor the first V3 match established a playing-strength gain over the respective starting checkpoint."
    description = "Each EMA played 400 games on 200 monitor openings with colors reversed, 256 Gumbel simulations per move and zero root noise. No games required adjudication. Against 1301, V2 scored 51.50% [48.625, 54.25] at 1351 (166 wins, 80 draws, 154 losses), 50.25% [47.00, 53.50] at 1451 (162, 78, 160) and 51.75% [48.375, 55.00] at 1551 (178, 58, 164). The change from 1351 to 1551 against that common opponent was +0.25 percentage points [-4.00, 4.50]. V3 at 1651 scored 48.50% [45.25, 51.75] against 1601 (157 wins, 74 draws, 169 losses)."
    unit = "percent"
    scope = [ref.component("self_play").operation("paired_checkpoint_match")]
    observed_on = "2026-12-18"
    evidence = [".ael/evidence/preference-online-2026-12-18.json"]
    limitation = "The 95% intervals resample whole openings. The V2 trend pairs scores by opening against 1301. V3 faces a different opponent. Subtracting the V2 and V3 match scores would confound model and opponent changes. The results allow small gains or losses."
}

ext.ResearchObservation("preference_v2_sf2600") {
    title = "External benchmark at the V2 handoff"
    statement = "The paused V2 checkpoint scored below the earlier Square768 checkpoint against SF2600. The comparison remains inconclusive."
    description = "EMA 1601 scored 60.93% (350 wins, 214 draws, 186 losses) versus 65.07% for EMA 1225 (385 wins, 206 draws, 159 losses). Each played 750 complete games at Gumbel 512 against SF2600 at 40000 nodes. The difference was −4.13 percentage points, with an exploratory 95% interval of [-8.80, +0.40] resampling 15 matched seed batches of 50 games."
    unit = "percent"
    scope = [ref.component("tooling").operation("sf2600_match")]
    observed_on = "2026-12-18"
    evidence = [".ael/evidence/preference-online-2026-12-18.json", ".ael/evidence/sf2600-square768-v2-001225.json"]
    limitation = "EMA 1225 predates Preference Transfer. The comparison spans several changes and cannot attribute the lower score to V2. EMA 1601 was evaluated before V3 training."
}

ext.ResearchObservation("preference_v3_transfer") {
    title = "V3 position estimates and first-choice retention through 1926"
    statement = "V3 recovered much of the position accuracy lost in V2. All 13 first-choice score intervals through 1926 include zero, and some early gains reversed."
    description = "Relative to EMA 1601, absolute expected-score error fell 0.247 percentage points [0.128, 0.367] at 1751 and 0.234 [0.104, 0.367] at 1926. At 1926 the mean move score changed by +0.067 [-0.033, 0.166], the gain over the temperature control was +0.307 [0.205, 0.409] and the first-choice score changed by +0.135 [-0.169, 0.444]. Across 3520 held-out positions from 704 games, first choices at 1751 scored higher on 156 boards and lower on 165. Of those 156 improvements, 1926 kept the same move on 92, chose another improvement on 15, reverted on 48 and chose a worse alternative on one. Across all boards, 1926 improved 194 choices and worsened 190 relative to 1601."
    unit = "percentage points and position counts"
    scope = [ref.component("self_play").operation("rebuild_targets"), ref.component("evaluation").operation("score_golden_position")]
    observed_on = "2026-12-19"
    evidence = ["docs/preference-v3-1926.json"]
    limitation = "Individual 95% game bootstrap intervals reuse the same boards. The CPU retention check counts any strict Stockfish score difference, including near-ties. It tracks averaged predictions and cannot attribute a switch to a particular search correction. No matched V2 continuation isolates the value target."
}

ext.ResearchObservation("preference_v3_strength") {
    title = "V3 paired play through 1851 and external strength at 1751"
    statement = "Neither the recent-opponent match nor the comparison with the V2 handoff establishes a strength gain."
    description = "With 256 simulations, zero root noise and reversed colors on 200 openings, EMA 1751 scored 51.625% [48.25, 55.00] against 1601 (175 wins, 63 draws, 162 losses). EMA 1851 scored 51.00% [47.75, 54.125] against 1601 (162, 84, 154) and 51.625% [48.50, 54.75] against 1751 (172, 69, 159). No games required adjudication. At 512 simulations against SF2600 at 40000 nodes, 1751 scored 63.47% (380, 192, 178), up 2.53 percentage points [-3.67, 8.73] from 1601 and down 1.60 [-5.00, 2.07] from 1225."
    unit = "percent and percentage points"
    scope = [ref.component("self_play").operation("paired_checkpoint_match"), ref.component("tooling").operation("sf2600_match")]
    observed_on = "2026-12-19"
    evidence = ["docs/preference-v3-1926.json"]
    limitation = "Paired 95% intervals resample openings. External intervals resample 15 matched seed batches of 50 games and are exploratory. Different checkpoints have different amounts of training. The 1951 evaluations are scheduled and excluded from this snapshot."
}

ext.ResearchObservation("preference_beta_selection") {
    title = "Why the continuation uses fixed beta 15"
    statement = "Fixed beta 15 was a promising replay setting. The sweep did not establish a unique optimum."
    description = "From iteration 1751 after 96 updates on two replay samples, first-choice score with averaged weights changed by -0.0109 points for plain cross-entropy (V4-A), +0.0547 for V4-B and -0.0103 for confidence-weighted cross-entropy (V5) versus V3. All three intervals include zero. Changing only beta from 10 to 15 gave +0.0364 [0.0064, 0.0757] for averaged weights and +0.0242 [-0.0238, 0.0769] for raw weights. The adaptive V4-C rule gave -0.0012 [-0.0106, 0.0057] versus fixed 15 for averaged weights."
    unit = "percentage points"
    scope = [ref.component("tooling").operation("probe_transfer"), ref.component("training").operation("learn_from_replay")]
    observed_on = "2026-12-20"
    evidence = ["docs/preference-v4-study.json", "docs/preference-beta.json", "docs/preference-v4c.json"]
    limitation = "The same two seeds and 704 evaluation games informed several comparisons. Selection on this panel can overstate the gain. The later run lacks a parallel beta 10 continuation."
}

ext.ResearchObservation("preference_beta15_online") {
    title = "Fixed beta 15 through iteration 2451"
    statement = "Mean move score improved, but all 14 first-choice intervals against 2126 include zero. The last match against the previous checkpoint favored the older model."
    description = "At 2451 versus EMA 2126 on 3520 positions, mean move score rose 0.360 points [0.260, 0.457], the gain over the temperature control was 0.422 [0.322, 0.519] and first-choice score changed by +0.158 [-0.125, 0.436]. With 256 simulations and both colors on 200 openings, EMA 2451 scored 47.75% [44.625, 50.875] against 2126 (158 wins, 66 draws, 176 losses) and 46.375% [43.25, 49.375] against 2301 (149, 73, 178). At 512 simulations against SF2600 at 40000 nodes, 2151, 2301 and 2451 scored 63.13%, 62.33% and 62.60% over 750 games each. The 2451 minus 2151 difference was -0.53 points [-3.93, 2.80]."
    unit = "percent and percentage points"
    scope = [ref.component("evaluation").operation("score_golden_position"), ref.component("self_play").operation("paired_checkpoint_match"), ref.component("tooling").operation("sf2600_match")]
    observed_on = "2026-12-21"
    evidence = [".ael/evidence/preference-beta15-2026-12-23.json"]
    limitation = "The individual 95% intervals resample games, opening pairs or 15 matched Stockfish seed batches. Repeated comparisons share data. A single recent loss warrants caution. The series leaves long-run strength and the causal effect of beta unresolved."
}

ext.ResearchObservation("preference_pair_ranking") {
    title = "Pair ranking and preservation on saved replay"
    statement = "Relaxing the visit requirement exposed many more corrections and yielded little extra adoption."
    description = "On replay from 2126 and 2301, adding ranking, preservation or both to beta 15 changed averaged first-choice score by -0.0105, -0.0076 and -0.0083 points at update 384. All intervals include zero. Keeping at least 16 visits for the proposed move and a five-point estimated gain while reducing the old move minimum from 16 visits to one admitted 29855 additional pairs. Of 139 newly eligible evaluation cases supported by Stockfish, relaxed ranking adopted five, original ranking five and beta 15 four. Relaxed ranking versus beta 15 changed first-choice score by -0.0077 [-0.0355, 0.0195]."
    unit = "percentage points and counts"
    scope = [ref.component("tooling").operation("probe_transfer")]
    observed_on = "2026-12-21"
    evidence = [".ael/evidence/preference-beta15-2026-12-23.json"]
    limitation = "The two starts reuse the same evaluation boards. Relaxing eligibility also increased total ranking weight. The comparison measures offline predictions only."
}

ext.ResearchObservation("preference_retention") {
    title = "Initial adoption and retention of individual corrections"
    statement = "Few corrections reached first place. Later adoptions hid some of the reversions."
    description = "At 2451 the raw learner favored the original move on 1850 positions where Stockfish favored the search suggestion by at least five points. After two passes the practiced copies adopted 176 versus 54 in copies that skipped the games. After 400 common updates the counts were 136 versus 38. Of the original 176, 89 remained, 83 reverted and four switched elsewhere. Another 47 were new. In 846 cases with initial odds at least 10 to 1 against the suggestion, practice improved relative odds on 774 and put the suggestion first on one. In the historical EMA series, 93 of 179 suggestions chosen at 2326 remained at 2451, with 94 new adoptions."
    unit = "positions"
    scope = [ref.component("tooling").operation("probe_transfer"), ref.component("training").operation("learn_from_replay")]
    observed_on = "2026-12-23"
    evidence = [".ael/evidence/preference-beta15-2026-12-23.json"]
    limitation = "These are exact moves. A different choice can also improve the position. The historical EMA series lacks a skipped-game control. The separate four-pass intervention below masks selected policy rows and has a different comparison."
}

ext.ResearchObservation("preference_local_transfer") {
    title = "How far a practiced move transfers to related positions"
    statement = "The policy usually pushes the supported move in the right direction, but much of that push persists even when a board change reverses the advice."
    description = "At 2451 the initial policy gradient on move logits favored the correction on 1847 of 1850 supported positions. After four passes and 400 common updates, beta 15 adopted 248 versus 54 with policy gradients masked at the 7287 probe rows. It adopted 168 of 291 starting below 2 to 1 against and seven of 846 at 10 to 1 or higher. Relative to masking, first-choice score rose 6.51 points on 2507 supported originals and 2.74 [1.99, 3.57] on 987 variants where an earlier move changed, the last reply stayed fixed and the advice remained good. In 210 of 218 pairs requiring opposite choices, the suggestion gained relative odds on both boards. Stockfish confirmed 175 pairs using ten times the node budget. The pattern persisted on 168."
    unit = "percentage points and counts"
    scope = [ref.component("tooling").operation("probe_transfer"), ref.component("training").operation("learn_from_replay")]
    observed_on = "2026-12-23"
    evidence = [".ael/evidence/preference-beta15-2026-12-23.json"]
    limitation = "The intervention changes many labels together. The variants share game history with practice. Higher relative odds need not change the first move. Among the 218 pairs, the comparison added eight correct first choices and zero newly adopted bad suggestions. The direct logit derivative cannot predict the full optimizer step."
}

ext.ResearchObservation("preference_fresh_weighting") {
    title = "Extra weight on hard moves in later games"
    statement = "Repeating extra policy weight helped on the practiced positions. The primary result on separate games was a small decrease in first-choice quality."
    description = "Four copies of 2301 each practiced 640 different games from iterations 2442 to 2450. On 2475 hard suggestions the raw learner adopted 38 immediately and 12 after 400 more updates under beta 15. Plain cross-entropy gave 23 then three. Weights of 6 on each of four passes gave 365 then 194, including 184 retained and ten new. Weights of 1, 1, 1 and 21 gave 120 then 55. At follow-up, uniform extra weight versus beta 15 gained 5.975 points [5.202, 6.772] on practice. On 80014 separate positions the difference was -0.010 [-0.019, -0.001] for raw weights and -0.001 [-0.010, 0.009] for the moving average. None of the four raw conditions adopted a suggestion on the 2921 held-out hard cases at follow-up."
    unit = "percentage points and counts"
    scope = [ref.component("tooling").operation("probe_transfer")]
    observed_on = "2026-12-23"
    evidence = [".ael/evidence/preference-beta15-2026-12-23.json"]
    limitation = "Hard cases use starting odds of at least 10 to 1 against the suggestion, at least 16 visits for it, one for the original and a search gain of at least 20 points. They are selected before Stockfish scoring. Of the 2475 practiced labels, 1554 were better and 73 worse by five points or more. The 2921 held-out cases overlap the general panel on 1519 boards. The incomplete deeper scoring pass is excluded."
}

ext.ResearchObservation("preference_rate_exposure") {
    title = "Learning rate versus repeated exposure"
    statement = "One pass at four times the learning rate recovered part of the local benefit of repetition. No schedule established a gain on separate games at equal update count."
    description = "On the same 640 games per copy, one pass at 5e-5 or 2e-4 took 24 updates and produced one or 12 immediate adoptions across the 2475 hard cases. Four passes at 5e-5 took 96 updates and produced 38. After 400 further updates the counts were zero, three and 12. At 96 updates per copy, one pass through all 2560 games versus four passes through 640 changed raw first-choice score on the separate panel by +0.007 [-0.004, 0.017] at 5e-5 and +0.013 [-0.007, 0.033] at 2e-4."
    unit = "percentage points and counts"
    scope = [ref.component("tooling").operation("probe_transfer"), ref.component("training").operation("learn_from_replay")]
    observed_on = "2026-12-23"
    evidence = [".ael/evidence/preference-beta15-2026-12-23.json"]
    limitation = "Exploratory comparison after the weighting study. One versus four passes on identical games changes update count. Matching update count changes the amount of distinct data. Learning rate affects the whole optimizer step, including value learning."
}

ext.ResearchObservation("preference_decision_balance") {
    title = "What offsets gains on unseen games"
    statement = "Most switches both toward and away from the recorded search choice started with close alternatives. Their score contributions largely offset each other."
    description = "On 80014 positions from 3061 held-out games, the raw beta 15 copies after practice and 400 follow-up updates gained 0.121 points from switches to the search choice, lost 0.103 from switches away and gained 0.006 from other switches. The net versus the starting learner was +0.024 [-0.009, 0.057]. The corresponding EMA change was -0.009 [-0.039, 0.018]. Initial odds were below 2 to 1 for 94.1% of switches toward search and 97.0% of switches away."
    unit = "percentage points and percent of switches"
    scope = [ref.component("tooling").operation("probe_transfer")]
    observed_on = "2026-12-23"
    evidence = [".ael/evidence/preference-beta15-2026-12-23.json"]
    limitation = "Stockfish scores the actual choices. Search supplies a reference move. When that move starts first, measure its lead over the runner-up. Otherwise compare it with the starting favorite. The decomposition is descriptive and covers all intervening updates. It cannot isolate a particular policy term or predict match strength."
}

ext.ResearchObservation("preference_dri_v2") {
    title = "DRI-V2 against beta 15 on matched replay"
    statement = "The DRI-V2 players scored higher in paired play with search. Their unaided first choices scored slightly lower on held-out positions."
    description = "Averaged copies from starts 2301 and 2451 used three data orders per start. Both reply checks supported 158190 of 422992 proposed changes. The checks added 107703477 neural evaluations, 30.23% of gameplay evaluations. With 256 simulations DRI-V2 scored 52.21% [50.75, 53.67] against beta 15 over 2400 games on 200 openings with colors reversed. Its primary unaided score changed by -0.0212 percentage points [-0.0287, -0.0136] on 667034 positions from 12170 disjoint games, negative for all six copies. The first training order played SF2600 at 512 simulations. DRI-V2 scored 65.90% and beta 15 scored 63.67% over 1500 games each, a change of +2.23 percentage points [-1.00, +5.77]."
    unit = "percent of available game points and percentage point differences with conditional 95% bootstrap intervals"
    scope = [ref.component("training").operation("learn_from_replay"), ref.component("tooling").operation("probe_transfer")]
    observed_on = "2026-12-29"
    evidence = [".ael/evidence/dri-v2-2026-12-29.json"]
    limitation = "Two windows share a lineage. The replay study used fixed data generated with averaged models. Live training uses raw actors and refreshes them during collection. The SF2600 change was +4.33 points from 2301 and +0.13 from 2451. The results cannot establish sustained improvement, absolute Elo or a live throughput gain. Stockfish supplied evaluation only."
}
