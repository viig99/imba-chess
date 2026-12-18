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
