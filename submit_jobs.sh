#!/usr/bin/env bash

# 12/31/26
# sbatch --partition=gpu --array=43 --gres=gpu:nvidia_rtx_a6000:1 --constraint=a6000 --exclude=bhattacharjee-compute-02,nikola-compute-16,portal-compute-02 --time=04:00:00 --export=ALL,HOURS=1 --output=runs/pitpo_lsrsynth_12-28_1seed_1h/slurm_%A_%a.out scripts/lsrsynth_baselines/pitpo.sbatch runs/pitpo_lsrsynth_12-28_1seed_1h @runs/pitpo_lsrsynth_12-28_1seed_1h/problems.txt || exit 1
# sbatch --partition=gpu --array=57 --gres=gpu:nvidia_rtx_a6000:1 --constraint=a6000 --exclude=bhattacharjee-compute-02,nikola-compute-16,portal-compute-02 --time=04:00:00 --export=ALL,HOURS=1 --output=runs/pitpo_lsrsynth_12-28_1seed_1h/slurm_%A_%a.out scripts/lsrsynth_baselines/pitpo.sbatch runs/pitpo_lsrsynth_12-28_1seed_1h @runs/pitpo_lsrsynth_12-28_1seed_1h/problems.txt || exit 1
exit 0

# 12/30/26
# sbatch --partition=ellis,gpu --array=89 --gres=gpu:nvidia_rtx_a6000:1 --constraint=a6000 --time=01:45:00 --export=ALL,HOURS=1 --output=runs/pitpo_lsrsynth_12-28_1seed_1h/slurm_%A_%a.out scripts/lsrsynth_baselines/pitpo.sbatch runs/pitpo_lsrsynth_12-28_1seed_1h @runs/pitpo_lsrsynth_12-28_1seed_1h/problems.txt || exit 1
# sbatch --partition=ellis,gpu --array=89 --gres=gpu:nvidia_rtx_a6000:1 --constraint=a6000 --time=01:45:00 --export=ALL,HOURS=1 --output=runs/pitpo_lsrsynth_12-28_1seed_1h/slurm_%A_%a.out scripts/lsrsynth_baselines/pitpo.sbatch runs/pitpo_lsrsynth_12-28_1seed_1h @runs/pitpo_lsrsynth_12-28_1seed_1h/problems.txt || exit 1
# sbatch --partition=ellis --array=14 --cpus-per-task=8 --mem=30G --time=24:00:00 --output=runs/restart_lsrsynth_12-28_1seed/slurm_%A_%a.out scripts/lsrsynth_baselines/restart.sbatch runs/restart_lsrsynth_12-28_1seed @runs/restart_lsrsynth_12-28_1seed/shards.txt || exit 1
exit 0

# 12/29/26
# sbatch --partition=ellis --array=1,66-128%3 --gres=gpu:nvidia_rtx_a6000:1 --constraint=a6000 --time=04:00:00 --export=ALL,HOURS=1 --output=runs/pitpo_lsrsynth_12-28_1seed_1h/slurm_%A_%a.out scripts/lsrsynth_baselines/pitpo.sbatch runs/pitpo_lsrsynth_12-28_1seed_1h @runs/pitpo_lsrsynth_12-28_1seed_1h/problems.txt || exit 1
exit 0

# 12/28/26
# sbatch --partition=ellis,default_partition --output=runs/restart_lsrsynth_pilot_12-28_1seed/slurm_%j.out scripts/lsrsynth_baselines/restart.sbatch runs/restart_lsrsynth_pilot_12-28_1seed chem_react:CRK6,CRK24 bio_pop_growth:BPG10,BPG18 phys_osc:PO27,PO38 matsci:MATSCI9,MATSCI14 || exit 1
# sbatch --partition=ellis,default_partition --array=0-3 --output=runs/pitpo_lsrsynth_pilot_12-28_1seed/slurm_%A_%a.out scripts/lsrsynth_baselines/pitpo.sbatch runs/pitpo_lsrsynth_pilot_12-28_1seed chem_react:CRK6 bio_pop_growth:BPG10 phys_osc:PO27 matsci:MATSCI9 || exit 1
# sbatch --partition=ellis,default_partition --array=0 --output=runs/pitpo_lsrsynth_pilot_12-28_1seed/slurm_%A_%a.out scripts/lsrsynth_baselines/pitpo.sbatch runs/pitpo_lsrsynth_pilot_12-28_1seed chem_react:CRK6 || exit 1
# sbatch --partition=ellis,gpu --array=0-14%8 --cpus-per-task=8 --mem=48G --time=24:00:00 --output=runs/restart_lsrsynth_12-28_1seed/slurm_%A_%a.out scripts/lsrsynth_baselines/restart.sbatch runs/restart_lsrsynth_12-28_1seed @runs/restart_lsrsynth_12-28_1seed/shards.txt || exit 1
# sbatch --partition=gpu --array=0-128%12 --gres=gpu:nvidia_rtx_a6000:1 --constraint=a6000 --time=04:00:00 --export=ALL,HOURS=1 --output=runs/pitpo_lsrsynth_12-28_1seed_1h/slurm_%A_%a.out scripts/lsrsynth_baselines/pitpo.sbatch runs/pitpo_lsrsynth_12-28_1seed_1h @runs/pitpo_lsrsynth_12-28_1seed_1h/problems.txt || exit 1
exit 0

# 11/17/26
# sbatch --partition=default_partition --time=48:00:00 --mem=20G -J srb90-pysr-gt-709715-gen12 run.sh srbench_full_eval.py --evolve-results runs/709715-gen12-snapshot --select-by val --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --no-early-stop --no-maxsize-warmup --frontier-snapshot-seconds 10 --results-dir runs/709715-gen12-srbench_full_11-17_10seed-90s
# python scripts/empbench_slurm_submit.py --jobs runs/lsrsynth_fullops_8core_11-17_3seed_1h/jobs.json --jobname lsr-8core-1h --worker scripts/lsrsynth_run.py --cpus 8 --julia-threads 8 --mem 16G --time 02:00:00 --throttle 150 || exit 1
sbatch --partition=default_partition --time=48:00:00 --mem=20G -J srb2700-bb55-709715 run.sh srbench_full_eval.py --evolve-results runs/709715 --select-by val --black-box --datasets "$(paste -sd, data/srbench_blackbox_e2e55.txt)" --max-evals 1000000000 --black-box-timeout 2700 --black-box-wall-limit 3300 --seed 10000 --n-runs 3 --black-box-max-samples 10000 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 165 --time-limit 01:15:00 --mem-per-cpu 8G --max-retries 5 --no-early-stop --no-maxsize-warmup --affine-scale-frontier --results-dir runs/pysr-gt-709715-srbench_bb_e2e55_11-17_3seed-2700s || exit 1
exit 0

# 11/16/26
# python scripts/empbench_slurm_submit.py --jobs runs/lsrsynth_fullops_noearlystop_11-16_3seed_30m/jobs.json --jobname lsr-noes-30m --worker scripts/lsrsynth_run.py --mem 10G --time 01:15:00 --throttle 60 || exit 1
exit 0
# srb_flags=(
#     --select-by val --ground-truth --max-evals 1000000000 --timeout 90 --seed 10000 --n-runs 10
#     --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 300 --cpus-per-task 1
#     --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00
#     --mem-per-cpu 8G --max-retries 5 --no-early-stop
# )
# dep=""
# for spec in trainval:190931 trainval2:190932 default:190930; do
#     name=${spec%%:*}; job=${spec##*:}
#     id=$(sbatch --parsable ${dep:+--dependency=afterany:$dep} --partition=default_partition --time=48:00:00 --mem=20G -J srb90-$name run.sh srbench_full_eval.py --evolve-results runs/$job "${srb_flags[@]}" --results-dir runs/$job-$name-srbench_gt_11-16_10seed-90s) || exit 1
#     echo "$name=$id"; dep=$id
# done
exit 0
# Submitted: trainval=711701, trainval2=711702, default=711703.

# 11/15/26
# python scripts/empbench_slurm_submit.py --jobs runs/lsrsynth-evolve-11-13-heldout89_3seed_30m/jobs.json --jobname lsr-heldout89-30m --worker scripts/lsrsynth_run.py --mem 10G --time 01:15:00 --throttle 60 || exit 1
# sbatch --partition=default_partition --constraint=cl --time=48:00:00 --mem=20G --export=ALL,JULIA_DEPOT_PATH=/home/sca63/meta_sr/outputs/julia_depots/srbench-nov11b-opus5: -J srb90-ar-nov11b-opus5 run.sh srbench_full_eval.py --autoresearch 96317502b62f1173584564d7d45eab96c3adc628 --autoresearch-results /home/sca63/meta_sr_agent_loop/autoresearch_sr/live/nov11b-opus5/results.tsv --autoresearch-sandboxes outputs/autoresearch_pysr_sandboxes/srbench-nov11b-opus5 --autoresearch-submodule /home/sca63/meta_sr_agent_loop/SymbolicRegression.jl --constraint 'cl|il|sr' --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 200 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --no-early-stop --results-dir runs/autoresearch-nov11b-opus5-96317502-srbench_full_11-15_10seed-90s
# sbatch --partition=default_partition --constraint=cl --time=48:00:00 --mem=20G --export=ALL,JULIA_DEPOT_PATH=/home/sca63/meta_sr/outputs/julia_depots/srbench-nov11b-sonnet5: -J srb90-ar-nov11b-sonnet5 run.sh srbench_full_eval.py --autoresearch 07b05bee7c271af34c8c924c7e323454af8909d2 --autoresearch-results /home/sca63/meta_sr_agent_loop/autoresearch_sr/live/nov11b-sonnet5/results.tsv --autoresearch-sandboxes outputs/autoresearch_pysr_sandboxes/srbench-nov11b-sonnet5 --autoresearch-submodule /home/sca63/meta_sr_agent_loop/SymbolicRegression.jl --constraint 'cl|il|sr' --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 200 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --no-early-stop --results-dir runs/autoresearch-nov11b-sonnet5-07b05bee-srbench_full_11-15_10seed-90s
exit 0

# 11/13/26
# srb_ablation_flags=(
#     --select-by val --ground-truth --max-evals 1000000000 --timeout 90 --seed 10000 --n-runs 10
#     --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 300 --cpus-per-task 1
#     --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00
#     --mem-per-cpu 8G --max-retries 5 --no-early-stop
# )
# dep=""
# for spec in n3-s1:671964 n3-s2:980597 n3-s3:353972 n10-s1:64604 n10-s2:64605 n10-s3:192865 \
#             n3-reeval-s1:750239 n3-reeval-s2:980598 n3-reeval-s3:203388 \
#             n3-ttts-s1:750242 n3-ttts-s2:980599 n3-ttts-s3:203389; do
#     name=${spec%%:*}; job=${spec##*:}
#     id=$(sbatch --parsable ${dep:+--dependency=afterany:$dep} --partition=default_partition --time=48:00:00 --mem=20G -J srb90-$name run.sh srbench_full_eval.py --evolve-results runs/$job "${srb_ablation_flags[@]}" --results-dir runs/$job-$name-srbench_gt_11-13_10seed-90s) || exit 1
#     echo "$name=$id"; dep=$id
# done
# exit 0

# python scripts/empbench_slurm_submit.py --jobs runs/lsrsynth_fullops_11-13_3seed_30m/jobs.json --jobname lsr-fullops-30m --worker scripts/lsrsynth_run.py --mem 10G --time 01:15:00 --throttle 60 || exit 1
# python scripts/empbench_slurm_submit.py --jobs runs/lsrsynth_fullops_11-13_3seed_90s/jobs.json --jobname lsr-fullops-90s --worker scripts/lsrsynth_run.py --worker-args "--group-size 12" --n-tasks 65 --mem 10G --time 02:30:00 --throttle 65 || exit 1
# sbatch --partition=default_partition --time=03:00:00 --mem=20G -J lsr-evolve-smoke run.sh evolve_pysr.py --domain lsr_synth --baseline runs/709715 --split splits/lsr_synth_smoke_train.txt --val-split splits/lsr_synth_smoke_val.txt --operator-type all --population-type topk --population 2 --offspring 2 --generations 1 --n-runs 1 --reeval TTTS --reeval-budget 2 --max-time-in-seconds 30 --pysr-wall-limit 150 --val-pysr-timeout 30 --val-pysr-wall-limit 150 --val-n-runs 1 --final-eval-runs 1 --identify-topk 0 --population-reeval-runs 0 --max-samples 2000 --models best2 --output-dir runs/lsrsynth-evolve-smoke-11-13 || exit 1
# sbatch --partition=default_partition --time=72:00:00 --mem=20G -J lsr-evolve run.sh evolve_pysr.py --domain lsr_synth --baseline runs/709715 --split splits/lsr_synth_train.txt --val-split splits/lsr_synth_val.txt --operator-type all --population-type topk --population 10 --offspring 10 --generations 30 --n-runs 3 --reeval TTTS --reeval-budget 40 --max-time-in-seconds 90 --pysr-wall-limit 270 --val-pysr-timeout 90 --val-pysr-wall-limit 270 --max-samples 2000 --models best2 --output-dir runs/lsrsynth-evolve-11-13 || exit 1
exit 0

sbatch --partition=default_partition --time=48:00:00 --mem=20G -J srb90-llamea-par10 run.sh srbench_full_eval.py --evolve-results runs/454657_2 --select-by val --ground-truth --max-evals 1000000000 --timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 300 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --no-early-stop --results-dir runs/454657-llamea-par10-srbench_gt_11-13_10seed-90s || exit 1

# 11/12/26
(cd ~/meta_sr_agent_loop && sbatch -J ar-nov11b-opus5 --export=ALL,TAG=nov11b-opus5 autoresearch_sr/launch.sbatch)
(cd ~/meta_sr_agent_loop && sbatch -J ar-nov11b-sonnet5 --export=ALL,TAG=nov11b-sonnet5 autoresearch_sr/launch.sbatch)

# # rerun of 317821/317822 (disk full); same seed -> replays LLM + eval caches
# llamea_flags=(
#     --operator-type all --seed 1 --n-runs 3 --models best2 --max-time-in-seconds 90 --pysr-wall-limit 270
#     --val-pysr-timeout 90 --val-pysr-wall-limit 270 --strategy plus
# )
# sbatch --partition=default_partition --time=72:00:00 -J llamea-seq run.sh llamea_pysr.py "${llamea_flags[@]}" --iterations 150 --lambda 1 || exit 1
# sbatch --partition=default_partition --time=48:00:00 -J llamea-par10 run.sh llamea_pysr.py "${llamea_flags[@]}" --iterations 15 --lambda 10 || exit 1

# 11/10/26
# python scripts/empbench_slurm_submit.py --jobs runs/lsrsynth_11-10_3seed_30m/jobs.json --jobname lsrsynth-30m --worker scripts/lsrsynth_run.py --mem 10G --time 01:15:00 --throttle 60 --dependency afterany:318422 || exit 1
# exit 0

# python evaluate_modsr_srbench.py submit --output-dir runs/modsr_srbench_gt_11-10_1seed --n-shards 4 --time-limit 06:00:00 || exit 1

# llamea_flags=(
#     --operator-type all --seed 1 --n-runs 3 --models best2 --max-time-in-seconds 90 --pysr-wall-limit 270
#     --val-pysr-timeout 90 --val-pysr-wall-limit 270 --strategy plus
# )
# sbatch --dependency=afterany:190930:190931:190932 --partition=default_partition --time=72:00:00 -J llamea-seq run.sh llamea_pysr.py "${llamea_flags[@]}" --iterations 150 --lambda 1 || exit 1
# sbatch --dependency=afterany:190930:190931:190932 --partition=default_partition --time=48:00:00 -J llamea-par10 run.sh llamea_pysr.py "${llamea_flags[@]}" --iterations 15 --lambda 10 || exit 1
# exit 0

# sbatch --dependency=afterany:309983:309984:309985:309986 --partition=default_partition --time=48:00:00 --mem=20G -J srb90-keijzer-dup run.sh srbench_full_eval.py --evolve-results bundles/keijzer_affine_subtree_dup/bundle.json --select-by train --ground-truth --max-evals 1000000000 --timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 300 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --no-early-stop --affine-scale-frontier --results-dir runs/keijzer-affine-subtree-dup-affscaled-srbench_gt_11-10_10seed-90s
# exit 0

# 11/9/26
# srb_ablation_flags=(
#     --select-by val --ground-truth --max-evals 1000000000 --timeout 90 --seed 10000 --n-runs 3
#     --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 300 --cpus-per-task 1
#     --partition default_partition --max-concurrent-jobs 25 --time-limit 02:00:00
#     --mem-per-cpu 8G --max-retries 5 --no-early-stop
# )
# for spec in n3-s1:671964 n3-s2:980597 n3-s3:353972 n10-s1:64604 n10-s2:64605 n10-s3:192865 \
#             n3-reeval-s1:750239 n3-reeval-s2:980598 n3-reeval-s3:203388 \
#             n3-ttts-s1:750242 n3-ttts-s2:980599 n3-ttts-s3:203389; do
#     name=${spec%%:*}; job=${spec##*:}
#     sbatch --partition=default_partition --time=48:00:00 --mem=20G -J srb90-$name run.sh srbench_full_eval.py --evolve-results runs/$job "${srb_ablation_flags[@]}" --results-dir runs/$job-$name-srbench_gt_11-9_3seed-90s || exit 1
# done
# exit 0

# 11/6/26
# m1=$(sbatch --parsable --partition=ellis --time=2-00:00:00 --cpus-per-task=1 --mem=8G --export=ALL,MIPS_TRANSITION_ROOT="$(pwd)/outputs/mips_evolution_51_artifacts" -J mips-s12 run.sh evolve_pysr.py --domain mips --operator-type all --generations 20 --population 10 --offspring 10 --n-runs 3 --seed 42 --fitness-metric gt --population-type task --reeval none --identify-topk 0 --exec-feedback-n 3 --exec-feedback-prob 0.5 --models best2 --val-split "" --test-split splits/mips_sr_targets_plus_refined.txt --final-eval-runs 10 --max-samples 1000 --max-evals 1000000 --timeout 500 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 300 --time-limit 00:15:00 --mem-per-cpu 8G --job-timeout 1800 --no-random-target-noise --split splits/mips_solved12.txt --output-dir runs/mips-11-6-solved12) || exit 1
# m3=$(sbatch --parsable --partition=ellis --time=2-00:00:00 --cpus-per-task=1 --mem=8G --export=ALL,MIPS_TRANSITION_ROOT="$(pwd)/outputs/mips_evolution_51_artifacts" -J mips-s12-u20 run.sh evolve_pysr.py --domain mips --operator-type all --generations 20 --population 10 --offspring 10 --n-runs 3 --seed 42 --fitness-metric gt --population-type task --reeval none --identify-topk 0 --exec-feedback-n 3 --exec-feedback-prob 0.5 --models best2 --val-split "" --test-split splits/mips_sr_targets_plus_refined.txt --final-eval-runs 10 --max-samples 1000 --max-evals 1000000 --timeout 500 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 300 --time-limit 00:15:00 --mem-per-cpu 8G --job-timeout 1800 --no-random-target-noise --split splits/mips_solved12_unsolved20.txt --output-dir runs/mips-11-6-solved12-unsolved20) || exit 1
# scancel 31559
# sbatch --dependency=afterany:31557:$m1:$m3 --partition=ellis --time=00:15:00 --mem=4G -J mips-11-6-report run.sh scripts/mips_11_6_report.py
# exit 0

# baseline=$(sbatch --parsable --job-name=baseline run.sh evolve_pysr.py --generations 45 --simplify-cooldown 15 --n-runs 3 --population-type task --reeval population --n-reeval 10 --offspring 10 --random-target-noise --models best2)
# random1=$(sbatch --parsable --job-name=random1 run.sh evolve_pysr.py --generations 45 --simplify-cooldown 15 --n-runs 3 --population-type task --reeval population --n-reeval 10 --split splits/train.txt --val-split splits/val.txt --offspring 10 --random-target-noise --models best2)
# random2=$(sbatch --parsable --job-name=random2 run.sh evolve_pysr.py --generations 45 --simplify-cooldown 15 --n-runs 3 --population-type task --reeval population --n-reeval 10 --split splits/train2.txt --val-split splits/val2.txt --offspring 10 --random-target-noise --models best2)

# 9/25/26
# if [[ "${1:-}" == "neuron-708907-generations" ]]; then
#     sbatch --partition=default_partition --time=24:00:00 --mem=8G -J neuron-708907-gens run.sh scripts/eval_neuron_generations.py --output-dir runs/708907-generation-eval-9-25
#     exit $?
# fi

# sbatch --partition=default_partition --time=48:00:00 --mem=20G -J srb90-autoresearch run.sh srbench_full_eval.py --autoresearch 82ea4c88e8273bcf3a0895ec38d4dc1729096a4a --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 200 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --no-early-stop --results-dir runs/autoresearch-apr9-82ea4c88-srbench_full_9-25_10seed-90s-retry
# sbatch --partition=default_partition --time=48:00:00 --mem=20G -J srb90-autoresearch run.sh srbench_full_eval.py --autoresearch 82ea4c88e8273bcf3a0895ec38d4dc1729096a4a --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 200 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --no-early-stop --results-dir runs/autoresearch-apr9-82ea4c88-srbench_full_9-25_10seed-90s
# sbatch --dependency=afterany:462696 --partition=default_partition --time=48:00:00 --mem=20G -J srb90-autoresearch run.sh srbench_full_eval.py --autoresearch 82ea4c88e8273bcf3a0895ec38d4dc1729096a4a --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 200 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --no-early-stop --results-dir runs/autoresearch-apr9-82ea4c88-srbench_full_9-25_10seed-90s

# Submitted: n3=353972, n1=353973, n1-reeval=353974, n1-TTTS=353975.
# Applied: cleared dependencies on 353973 and 353974; 353975 waits for the first of 353972/353973/353974 to finish.
# ablation_flags=(
#     --operator-type all --population-type topk --population 10 --offspring 10 --seed 3
#     --models best2 --max-time-in-seconds 90 --pysr-wall-limit 270 --val-pysr-timeout 90 --val-pysr-wall-limit 270 --population-reeval-runs 3
# )

# n3_resume=$(sbatch --parsable --partition=default_partition --job-name=n3-s3-resume run.sh evolve_pysr.py "${ablation_flags[@]}" --generations 14 --n-runs 3 --reeval none --continue-from runs/192862 --continue-eval-idx 60) || exit 1
# n1_resume=$(sbatch --parsable --partition=default_partition --job-name=n1-s3-resume run.sh evolve_pysr.py "${ablation_flags[@]}" --generations 2 --n-runs 1 --reeval none --continue-from runs/64606 --continue-eval-idx 138) || exit 1
# n1_reeval_resume=$(sbatch --parsable --partition=default_partition --job-name=n1-reeval-s3-resume run.sh evolve_pysr.py "${ablation_flags[@]}" --generations 12 --n-runs 1 --reeval population --n-reevals 3 --continue-from runs/64607 --continue-eval-idx 76) || exit 1
# n1_ttts=$(sbatch --parsable --partition=default_partition --dependency="afterany:$n3_resume?afterany:$n1_resume?afterany:$n1_reeval_resume" --job-name=n1-ttts-s3 run.sh evolve_pysr.py "${ablation_flags[@]}" --generations 15 --n-runs 1 --reeval TTTS --reeval-budget 10) || exit 1
# printf '%s\n' "n3-s3-resume=$n3_resume" "n1-s3-resume=$n1_resume" "n1-reeval-s3-resume=$n1_reeval_resume" "n1-ttts-s3=$n1_ttts"

# 9/24/26
# srb709715_flags=(
#     --evolve-results runs/709715 --select-by val --ground-truth
#     --max-evals 1000000000 --timeout 90 --seed 10000 --n-runs 10
#     --noise-levels 0 0.001 0.01 0.1 --max-samples 1000
#     --pysr-wall-limit 300 --cpus-per-task 1
#     --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00
#     --mem-per-cpu 8G --max-retries 5 --no-early-stop

# srb709715=$(sbatch --parsable --partition=default_partition --time=48:00:00 --mem=20G -J srb90-709715-mutation run.sh srbench_full_eval.py "${srb709715_flags[@]}" --only-operator mutation --results-dir runs/709715-only-mutation-srbench_full_9-24_10seed-90s) || exit 1
# printf '%s\n' "709715-only-mutation=$srb709715"
# srb709715=$(sbatch --parsable --dependency="afterany:$srb709715" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-709715-loss run.sh srbench_full_eval.py "${srb709715_flags[@]}" --only-operator loss --results-dir runs/709715-only-loss-srbench_full_9-24_10seed-90s) || exit 1
# printf '%s\n' "709715-only-loss=$srb709715"
# srb709715=$(sbatch --parsable --dependency="afterany:$srb709715" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-709715-selection run.sh srbench_full_eval.py "${srb709715_flags[@]}" --only-operator selection --results-dir runs/709715-only-selection-srbench_full_9-24_10seed-90s) || exit 1
# printf '%s\n' "709715-only-selection=$srb709715"
# srb709715=$(sbatch --parsable --dependency="afterany:$srb709715" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-709715-survival run.sh srbench_full_eval.py "${srb709715_flags[@]}" --only-operator survival --results-dir runs/709715-only-survival-srbench_full_9-24_10seed-90s) || exit 1
# printf '%s\n' "709715-only-survival=$srb709715"

# Submitted: n3-reeval=203388, n3-TTTS=203389, n3=203390, n1=203391, n1-reeval=203392; existing n1-TTTS=192859.
# recovery_flags=(
#     --operator-type all --population-type topk --population 10 --offspring 10 --seed 3
#     --models best2 --max-time-in-seconds 90 --pysr-wall-limit 270 --val-pysr-timeout 90 --val-pysr-wall-limit 270 --population-reeval-runs 3
# )

# n3_reeval_resume=$(sbatch --parsable --job-name=n3-reeval-s3-resume run.sh evolve_pysr.py "${recovery_flags[@]}" --generations 14 --n-runs 3 --reeval population --n-reevals 10 --continue-from runs/192863 --continue-eval-idx 130) || exit 1
# n3_ttts_resume=$(sbatch --parsable --job-name=n3-ttts-s3-resume run.sh evolve_pysr.py "${recovery_flags[@]}" --generations 14 --n-runs 3 --reeval TTTS --reeval-budget 30 --continue-from runs/192864 --continue-eval-idx 90) || exit 1
# n3_resume=$(sbatch --parsable --dependency=afterany:192865 --job-name=n3-s3-resume run.sh evolve_pysr.py "${recovery_flags[@]}" --generations 14 --n-runs 3 --reeval none --continue-from runs/192862 --continue-eval-idx 60) || exit 1
# n1_dependency="afterany:$n3_reeval_resume:$n3_ttts_resume:$n3_resume"
# n1_resume=$(sbatch --parsable --dependency="$n1_dependency" --job-name=n1-s3-resume run.sh evolve_pysr.py "${recovery_flags[@]}" --generations 2 --n-runs 1 --reeval none --continue-from runs/64606 --continue-eval-idx 138) || exit 1
# n1_reeval_resume=$(sbatch --parsable --dependency="$n1_dependency" --job-name=n1-reeval-s3-resume run.sh evolve_pysr.py "${recovery_flags[@]}" --generations 12 --n-runs 1 --reeval population --n-reevals 3 --continue-from runs/64607 --continue-eval-idx 76) || exit 1
# scontrol update JobId=192859 Dependency="$n1_dependency" || exit 1
# scontrol release 192859 || exit 1
# printf '%s\n' "n3-reeval-s3-resume=$n3_reeval_resume" "n3-ttts-s3-resume=$n3_ttts_resume" "n3-s3-resume=$n3_resume" "n1-s3-resume=$n1_resume" "n1-reeval-s3-resume=$n1_reeval_resume" "n1-ttts-s3=192859 ($n1_dependency)"

ablation_flags=(
    --operator-type all --population-type topk --generations 15 --population 10 --offspring 10
    --models best2 --max-time-in-seconds 90 --pysr-wall-limit 270 --val-pysr-timeout 90 --val-pysr-wall-limit 270 --population-reeval-runs 3
)

# a=$(sbatch --parsable --dependency=afterany:64606 --job-name=n3-ttts-s3 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 3 --reeval TTTS --reeval-budget 30 --seed 3) || exit 1
# b=$(sbatch --parsable --dependency=afterany:64607 --job-name=n3-s3 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 3 --reeval none --seed 3) || exit 1
# c=$(sbatch --parsable --job-name=n3-reeval-s3 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 3 --reeval population --n-reevals 10 --seed 3) || exit 1
# a=$(sbatch --parsable --dependency="afterany:$a" --job-name=n1-ttts-s3 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 1 --reeval TTTS --reeval-budget 10 --seed 3) || exit 1
# b=$(sbatch --parsable --dependency="afterany:$b" --job-name=n10-s3 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 10 --reeval none --seed 3) || exit 1
# Applied to existing jobs: 64606 -> 192864 (n3-ttts-s3) -> 192859 (n1-ttts-s3).
# scontrol update JobId=192864 Dependency=afterany:64606
# scontrol update JobId=192859 Dependency=afterany:192864
# c=$(sbatch --parsable --dependency="afterany:$c" --job-name=n1-s4 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 1 --reeval none --seed 4) || exit 1
# a=$(sbatch --parsable --dependency="afterany:$a" --job-name=n1-reeval-s4 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 1 --reeval population --n-reevals 3 --seed 4) || exit 1
# b=$(sbatch --parsable --dependency="afterany:$b" --job-name=n1-ttts-s4 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 1 --reeval TTTS --reeval-budget 10 --seed 4) || exit 1
# c=$(sbatch --parsable --dependency="afterany:$c" --job-name=n3-s4 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 3 --reeval none --seed 4) || exit 1
# a=$(sbatch --parsable --dependency="afterany:$a" --job-name=n3-reeval-s4 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 3 --reeval population --n-reevals 10 --seed 4) || exit 1
# b=$(sbatch --parsable --dependency="afterany:$b" --job-name=n3-ttts-s4 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 3 --reeval TTTS --reeval-budget 30 --seed 4) || exit 1
# c=$(sbatch --parsable --dependency="afterany:$c" --job-name=n10-s4 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 10 --reeval none --seed 4) || exit 1
# a=$(sbatch --parsable --dependency="afterany:$a" --job-name=n1-s5 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 1 --reeval none --seed 5) || exit 1
# b=$(sbatch --parsable --dependency="afterany:$b" --job-name=n1-reeval-s5 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 1 --reeval population --n-reevals 3 --seed 5) || exit 1
# c=$(sbatch --parsable --dependency="afterany:$c" --job-name=n1-ttts-s5 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 1 --reeval TTTS --reeval-budget 10 --seed 5) || exit 1
# a=$(sbatch --parsable --dependency="afterany:$a" --job-name=n3-s5 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 3 --reeval none --seed 5) || exit 1
# b=$(sbatch --parsable --dependency="afterany:$b" --job-name=n3-reeval-s5 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 3 --reeval population --n-reevals 10 --seed 5) || exit 1
# c=$(sbatch --parsable --dependency="afterany:$c" --job-name=n3-ttts-s5 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 3 --reeval TTTS --reeval-budget 30 --seed 5) || exit 1
# a=$(sbatch --parsable --dependency="afterany:$a" --job-name=n10-s5 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 10 --reeval none --seed 5) || exit 1

# 9/23/26
# ablation_flags=(
#     --operator-type all --population-type topk --generations 15 --population 10 --offspring 10
#     --models best2 --max-time-in-seconds 90 --pysr-wall-limit 270 --val-pysr-timeout 90 --val-pysr-wall-limit 270 --population-reeval-runs 3
# )

# a=$(sbatch --parsable --dependency=afterany:980599 --job-name=n10-s1 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 10 --reeval none --seed 1) || exit 1
# b=$(sbatch --parsable --dependency=afterany:980600 --job-name=n10-s2 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 10 --reeval none --seed 2) || exit 1
# a=$(sbatch --parsable --dependency="afterany:$a" --job-name=n1-s3 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 1 --reeval none --seed 3) || exit 1
# b=$(sbatch --parsable --dependency="afterany:$b" --job-name=n1-reeval-s3 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 1 --reeval population --n-reevals 3 --seed 3) || exit 1
# a=$(sbatch --parsable --dependency="afterany:$a" --job-name=n1-ttts-s3 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 1 --reeval TTTS --reeval-budget 10 --seed 3) || exit 1
# b=$(sbatch --parsable --dependency="afterany:$b" --job-name=n3-s3 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 3 --reeval none --seed 3) || exit 1
# a=$(sbatch --parsable --dependency="afterany:$a" --job-name=n3-reeval-s3 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 3 --reeval population --n-reevals 10 --seed 3) || exit 1
# b=$(sbatch --parsable --dependency="afterany:$b" --job-name=n3-ttts-s3 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 3 --reeval TTTS --reeval-budget 30 --seed 3) || exit 1
# a=$(sbatch --parsable --dependency="afterany:$a" --job-name=n10-s3 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 10 --reeval none --seed 3) || exit 1

# ablation_flags=(
#     --operator-type all --population-type topk --population 10 --offspring 10
#     --models best2 --max-time-in-seconds 90 --pysr-wall-limit 270 --val-pysr-timeout 90 --val-pysr-wall-limit 270 --population-reeval-runs 3 --seed 2
# )

# a=$(sbatch --parsable --job-name=n3-s2-resume run.sh evolve_pysr.py "${ablation_flags[@]}" --generations 3 --n-runs 3 --reeval none --continue-from runs/750247 --continue-eval-idx 390) || exit 1
# b=$(sbatch --parsable --job-name=n3-reeval-s2 run.sh evolve_pysr.py "${ablation_flags[@]}" --generations 15 --n-runs 3 --reeval population --n-reevals 10) || exit 1
# a=$(sbatch --parsable --dependency="afterany:$a" --job-name=n3-ttts-s2 run.sh evolve_pysr.py "${ablation_flags[@]}" --generations 15 --n-runs 3 --reeval TTTS --reeval-budget 30) || exit 1
# b=$(sbatch --parsable --dependency="afterany:$b" --job-name=n1-ttts-s2 run.sh evolve_pysr.py "${ablation_flags[@]}" --generations 15 --n-runs 1 --reeval TTTS --reeval-budget 10) || exit 1

# 9/22/26
# srb_90s=$(sbatch --parsable --partition=default_partition --time=48:00:00 --mem=20G -J srb90-pysr-base run.sh srbench_full_eval.py --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --no-early-stop --no-maxsize-warmup --frontier-snapshot-seconds 10 --results-dir runs/pysr-base-srbench_full_9-22_10seed-90s) || exit 1
# srb_90s=$(sbatch --parsable --dependency=afterany:"$srb_90s" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-fullsr-base run.sh srbench_full_eval.py --fullsr-baseline --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --results-dir runs/fullsr-base-srbench_full_9-22_10seed-90s) || exit 1
# srb_90s=$(sbatch --parsable --dependency=afterany:"$srb_90s" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-hpo-r2-555205 run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260824_183759_524347 --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --results-dir runs/hpo-r2-555205-srbench_full_9-22_10seed-90s) || exit 1
# srb_90s=$(sbatch --parsable --dependency=afterany:"$srb_90s" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-hpo-gtr2-555206 run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260824_190637_506162 --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --results-dir runs/hpo-gtr2-555206-srbench_full_9-22_10seed-90s) || exit 1
# srb_90s=$(sbatch --parsable --dependency=afterany:"$srb_90s" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-hpo-gt-555204 run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260824_180547_120309 --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --results-dir runs/hpo-gt-555204-srbench_full_9-22_10seed-90s) || exit 1
# srb_90s=$(sbatch --parsable --dependency=afterany:"$srb_90s" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-pysr-r2-120458 run.sh srbench_full_eval.py --evolve-results runs/120458 --select-by val --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --results-dir runs/pysr-r2-120458-srbench_full_9-22_10seed-90s) || exit 1
# srb_90s=$(sbatch --parsable --dependency=afterany:"$srb_90s" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-pysr-gtr2-941339 run.sh srbench_full_eval.py --evolve-results runs/941339 --select-by val --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --results-dir runs/pysr-gtr2-941339-srbench_full_9-22_10seed-90s) || exit 1
# srb_90s=$(sbatch --parsable --dependency=afterany:"$srb_90s" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-pysr-gt-709715 run.sh srbench_full_eval.py --evolve-results runs/709715 --select-by val --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --no-early-stop --no-maxsize-warmup --frontier-snapshot-seconds 10 --results-dir runs/pysr-gt-709715-srbench_full_9-22_10seed-90s) || exit 1
# srb_90s=$(sbatch --parsable --dependency=afterany:"$srb_90s" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-fullsr-r2-150812 run.sh srbench_full_eval.py --evolve-results runs/150812 --select-by val --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --results-dir runs/fullsr-r2-150812-srbench_full_9-22_10seed-90s) || exit 1
# srb_90s=$(sbatch --parsable --dependency=afterany:"$srb_90s" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-fullsr-gtr2-229869 run.sh srbench_full_eval.py --evolve-results runs/229869 --select-by train --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --results-dir runs/fullsr-gtr2-229869-srbench_full_9-22_10seed-90s) || exit 1
# srb_90s=$(sbatch --parsable --dependency=afterany:"$srb_90s" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-fullsr-gt-225437 run.sh srbench_full_eval.py --evolve-results runs/225437 --select-by val --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --results-dir runs/fullsr-gt-225437-srbench_full_9-22_10seed-90s) || exit 1

# srb_90s=$(sbatch --parsable --dependency=afterany:"$srb_90s" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-pysr-base run.sh srbench_full_eval.py --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --no-early-stop --no-maxsize-warmup --frontier-snapshot-seconds 10 --results-dir runs/pysr-base-srbench_full_9-22_10seed-90s) || exit 1
# srb_90s=$(sbatch --parsable --dependency=afterany:"$srb_90s" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-fullsr-base run.sh srbench_full_eval.py --fullsr-baseline --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --results-dir runs/fullsr-base-srbench_full_9-22_10seed-90s) || exit 1
# srb_90s=$(sbatch --parsable --dependency=afterany:"$srb_90s" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-hpo-r2-555205 run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260824_183759_524347 --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --results-dir runs/hpo-r2-555205-srbench_full_9-22_10seed-90s) || exit 1
# srb_90s=$(sbatch --parsable --dependency=afterany:"$srb_90s" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-hpo-gtr2-555206 run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260824_190637_506162 --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --results-dir runs/hpo-gtr2-555206-srbench_full_9-22_10seed-90s) || exit 1
# srb_90s=$(sbatch --parsable --dependency=afterany:"$srb_90s" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-hpo-gt-555204 run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260824_180547_120309 --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --results-dir runs/hpo-gt-555204-srbench_full_9-22_10seed-90s) || exit 1
# srb_90s=$(sbatch --parsable --dependency=afterany:"$srb_90s" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-pysr-r2-120458 run.sh srbench_full_eval.py --evolve-results runs/120458 --select-by val --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --results-dir runs/pysr-r2-120458-srbench_full_9-22_10seed-90s) || exit 1
# srb_90s=$(sbatch --parsable --dependency=afterany:"$srb_90s" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-pysr-gtr2-941339 run.sh srbench_full_eval.py --evolve-results runs/941339 --select-by val --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --results-dir runs/pysr-gtr2-941339-srbench_full_9-22_10seed-90s) || exit 1
# srb_90s=$(sbatch --parsable --dependency=afterany:"$srb_90s" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-pysr-gt-709715 run.sh srbench_full_eval.py --evolve-results runs/709715 --select-by val --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --no-early-stop --no-maxsize-warmup --frontier-snapshot-seconds 10 --results-dir runs/pysr-gt-709715-srbench_full_9-22_10seed-90s) || exit 1
# srb_90s=$(sbatch --parsable --dependency=afterany:"$srb_90s" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-fullsr-r2-150812 run.sh srbench_full_eval.py --evolve-results runs/150812 --select-by val --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --results-dir runs/fullsr-r2-150812-srbench_full_9-22_10seed-90s) || exit 1
# srb_90s=$(sbatch --parsable --dependency=afterany:"$srb_90s" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-fullsr-gtr2-229869 run.sh srbench_full_eval.py --evolve-results runs/229869 --select-by train --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --results-dir runs/fullsr-gtr2-229869-srbench_full_9-22_10seed-90s) || exit 1
# srb_90s=$(sbatch --parsable --dependency=afterany:"$srb_90s" --partition=default_partition --time=48:00:00 --mem=20G -J srb90-fullsr-gt-225437 run.sh srbench_full_eval.py --evolve-results runs/225437 --select-by val --ground-truth --black-box --max-evals 1000000000 --timeout 90 --black-box-timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --black-box-max-samples 10000 --pysr-wall-limit 300 --fullsr-wall-limit 600 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5 --results-dir runs/fullsr-gt-225437-srbench_full_9-22_10seed-90s) || exit 1

# 9/21/26
# sbatch --partition=default_partition -J srb-full-229869 run.sh srbench_full_eval.py --evolve-results runs/229869 --select-by train --ground-truth --black-box --results-dir runs/229869-srbench_full_9-21_10seed-90s --max-evals 1000000000 --timeout 90 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --fullsr-wall-limit 600 --black-box-timeout 90 --black-box-wall-limit 1800 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5

# ablation_flags=(
#     --operator-type all --population-type topk --generations 15 --population 10 --offspring 10
#     --models best2 --max-time-in-seconds 90 --pysr-wall-limit 270 --val-pysr-timeout 90 --val-pysr-wall-limit 270 --population-reeval-runs 3
# )

# a=$(sbatch --parsable --job-name=n1-s1 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 1 --reeval none --seed 1) || exit 1
# b=$(sbatch --parsable --job-name=n1-reeval-s1 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 1 --reeval population --n-reevals 3 --seed 1) || exit 1
# c=$(sbatch --parsable --job-name=n3-s1 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 3 --reeval none --seed 1) || exit 1
# a=$(sbatch --parsable --dependency=afterany:737914 --job-name=n3-reeval-s1 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 3 --reeval population --n-reevals 10 --seed 1) || exit 1
# b=$(sbatch --parsable --job-name=n1-ttts-s1 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 1 --reeval TTTS --reeval-budget 10 --seed 1) || exit 1
# c=$(sbatch --parsable --job-name=n3-ttts-s1 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 3 --reeval TTTS --reeval-budget 30 --seed 1) || exit 1
# a=$(sbatch --parsable --dependency="afterany:$a" --job-name=n1-s2 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 1 --reeval none --seed 2) || exit 1
# b=$(sbatch --parsable --dependency="afterany:$b" --job-name=n1-reeval-s2 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 1 --reeval population --n-reevals 3 --seed 2) || exit 1
# c=$(sbatch --parsable --dependency="afterany:$c" --job-name=n3-s2 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 3 --reeval none --seed 2) || exit 1
# a=$(sbatch --parsable --dependency="afterany:$a" --job-name=n3-reeval-s2 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 3 --reeval population --n-reevals 10 --seed 2) || exit 1
# b=$(sbatch --parsable --dependency="afterany:$b" --job-name=n1-ttts-s2 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 1 --reeval TTTS --reeval-budget 10 --seed 2) || exit 1
# c=$(sbatch --parsable --dependency="afterany:$c" --job-name=n3-ttts-s2 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 3 --reeval TTTS --reeval-budget 30 --seed 2) || exit 1
# a=$(sbatch --parsable --dependency="afterany:$a" --job-name=n1-s3 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 1 --reeval none --seed 3) || exit 1
# b=$(sbatch --parsable --dependency="afterany:$b" --job-name=n1-reeval-s3 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 1 --reeval population --n-reevals 3 --seed 3) || exit 1
# c=$(sbatch --parsable --dependency="afterany:$c" --job-name=n3-s3 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 3 --reeval none --seed 3) || exit 1
# a=$(sbatch --parsable --dependency="afterany:$a" --job-name=n3-reeval-s3 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 3 --reeval population --n-reevals 10 --seed 3) || exit 1
# b=$(sbatch --parsable --dependency="afterany:$b" --job-name=n1-ttts-s3 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 1 --reeval TTTS --reeval-budget 10 --seed 3) || exit 1
# c=$(sbatch --parsable --dependency="afterany:$c" --job-name=n3-ttts-s3 run.sh evolve_pysr.py "${ablation_flags[@]}" --n-runs 3 --reeval TTTS --reeval-budget 30 --seed 3) || exit 1

# 9/17/26
# sbatch --partition=default_partition --time=3-00:00:00 --cpus-per-task=1 --mem=32G --job-name=mips-ft-709714-acc-size70 --export=ALL,MIPS_TRANSITION_ROOT="$(pwd)/outputs/mips_evolution_51_artifacts" run.sh evolve_pysr.py --domain mips --operator-type all --baseline runs/709714 --generations 30 --population 10 --offspring 10 --n-runs 2 --seed 42 --fitness-metric acc --population-type task --reeval none --identify-topk 0 --exec-feedback-n 0 --models best2 --split splits/mips_unsolved_sr_targets_plus_refined.txt --val-split "" --maxsize 70 --maxdepth 32 --max-samples 1000 --max-time-in-seconds 300 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 300 --time-limit 00:15:00 --mem-per-cpu 8G --job-timeout 14400 --no-random-target-noise --output-dir runs/709714-mips-ft-acc-size70-9-17
# chain_a=$(sbatch --parsable run.sh evolve_pysr.py --operator-type all --population-type task --generations 20 --population 10 --offspring 10 --n-runs 1 --reeval none --models best2)
# chain_b=$(sbatch --parsable run.sh evolve_pysr.py --operator-type all --population-type task --generations 20 --population 10 --offspring 10 --n-runs 3 --reeval none --models best2)
# chain_a=$(sbatch --parsable --dependency=afterany:$chain_a run.sh evolve_pysr.py --operator-type all --population-type task --generations 20 --population 10 --offspring 10 --n-runs 10 --reeval none --models best2)
# chain_b=$(sbatch --parsable --dependency=afterany:$chain_b run.sh evolve_pysr.py --operator-type all --population-type task --generations 20 --population 10 --offspring 10 --n-runs 1 --reeval population --n-reevals 3 --models best2)
# sbatch run.sh evolve_pysr.py --operator-type all --population-type topk --generations 20 --population 10 --offspring 10 --n-runs 3 --reeval TTTS --reeval-budget 20 --models best2

# sbatch --partition=default_partition --time=3-00:00:00 --cpus-per-task=1 --mem=32G --job-name=mips-ft-709715-size70 --export=ALL,MIPS_TRANSITION_ROOT="$(pwd)/outputs/mips_evolution_51_artifacts" run.sh evolve_pysr.py --domain mips --operator-type all --baseline runs/709715 --generations 30 --population 10 --offspring 10 --n-runs 2 --seed 42 --fitness-metric gt --population-type task --reeval none --identify-topk 0 --exec-feedback-n 0 --models best2 --split splits/mips_unsolved_sr_targets_plus_refined.txt --val-split "" --maxsize 70 --maxdepth 32 --max-samples 1000 --max-time-in-seconds 300 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 300 --time-limit 00:15:00 --mem-per-cpu 8G --job-timeout 14400 --no-random-target-noise --output-dir runs/709715-mips-ft-size70-9-17
# splice_review_retry=$(sbatch --parsable --export=ALL --partition=default_partition --time=12:00:00 --mem=12G -J srb2-splice1m-terra-retry run.sh scripts/review_srbench2_spliced_portfolio.py --baseline runs/srbench2_baseline_9-17_60m_1m_spliced_snap5 --evolved runs/709715-srbench2_9-17_60m_1m_spliced_snap5 --output-dir runs/srbench2_9-17_1m_spliced_terra_recovery --max-cost 20 --run) || exit
# sbatch --dependency=afterok:"$splice_review_retry" --partition=default_partition --time=00:10:00 --mem=4G -J srb2-splice1m-plot run.sh figures/plot_srbench2_spliced_portfolio.py runs/srbench2_9-17_1m_spliced_terra_recovery --output-dir figures/srbench2_1m_spliced_snap5 || exit
# scancel 344306

# snapshot_retry=$(sbatch --parsable --partition=default_partition --array=0-29%30 --requeue --cpus-per-task=1 --mem=4G --time=04:00:00 --export=ALL,OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=1 --output=out/%A_%a.out -J srb-snapshot-retry --wrap='bash run.sh scripts/compare_srbench_snapshots.py --dataset-indices 92 97 118 --record-shards 10 --binary-search --work-index "$SLURM_ARRAY_TASK_ID"') || exit
# sbatch --dependency=afterok:"$snapshot_retry" --partition=default_partition --cpus-per-task=1 --mem=4G --time=00:10:00 -J srb-snapshot-tables run.sh scripts/compare_srbench_snapshots.py --aggregate-only --merge-shards --record-shards 10 --binary-search

# first1m_base=$(sbatch --parsable --partition=default_partition --time=04:00:00 --mem=20G -J srb2-base-first1m-snap5 run.sh srbench2_full_eval.py --results-dir runs/srbench2_baseline_9-17_first1m_snap5 --baseline-l1-loss --ground-truth --datasets first_principles_bode,first_principles_hubble,first_principles_ideal_gas,first_principles_kepler,first_principles_leavitt,first_principles_newton,first_principles_planck,first_principles_rydberg,first_principles_schechter --n-runs 10 --seed 10000 --noise-levels 0 --max-samples 1000 --portfolio-time-limit 3600 --portfolio-restart-max-evals 1000000 --portfolio-restart-count 1 --frontier-snapshot-seconds 5 --pysr-wall-limit 3900 --no-maxsize-warmup --cpus-per-task 1 --partition default_partition --time-limit 01:15:00 --job-timeout 10800 --mem-per-cpu 10G --max-concurrent-jobs 60 --no-cache --no-wandb) || exit
# first1m_evolved=$(sbatch --parsable --dependency=afterok:"$first1m_base" --partition=default_partition --time=04:00:00 --mem=20G -J srb2-709715-first1m-snap5 run.sh srbench2_full_eval.py --evolve-results runs/709715 --results-dir runs/709715-srbench2_9-17_first1m_snap5 --ground-truth --datasets first_principles_bode,first_principles_hubble,first_principles_ideal_gas,first_principles_kepler,first_principles_leavitt,first_principles_newton,first_principles_planck,first_principles_rydberg,first_principles_schechter --n-runs 10 --seed 10000 --noise-levels 0 --max-samples 1000 --portfolio-time-limit 3600 --portfolio-restart-max-evals 1000000 --portfolio-restart-count 1 --frontier-snapshot-seconds 5 --pysr-wall-limit 3900 --no-maxsize-warmup --cpus-per-task 1 --partition default_partition --time-limit 01:15:00 --job-timeout 10800 --mem-per-cpu 10G --max-concurrent-jobs 60 --no-cache --no-wandb) || exit
# splice_base=$(sbatch --parsable --dependency=afterok:"$first1m_base" --partition=default_partition --time=00:30:00 --mem=12G -J srb2-base-splice1m run.sh scripts/splice_srbench2_first_restart.py runs/srbench2_9-8_gt_baseline_1core_l1_portfolio_1m_no_warmup runs/srbench2_baseline_9-17_first1m_snap5 runs/srbench2_baseline_9-17_60m_1m_spliced_snap5) || exit
# splice_evolved=$(sbatch --parsable --dependency=afterok:"$first1m_evolved" --partition=default_partition --time=00:30:00 --mem=12G -J srb2-709715-splice1m run.sh scripts/splice_srbench2_first_restart.py runs/709715/srbench2_9-8_ground_truth_1core_portfolio_1m_no_warmup runs/709715-srbench2_9-17_first1m_snap5 runs/709715-srbench2_9-17_60m_1m_spliced_snap5) || exit
# splice_review=$(sbatch --parsable --dependency=afterok:"$splice_base":"$splice_evolved" --export=ALL --partition=default_partition --time=12:00:00 --mem=12G -J srb2-splice1m-terra run.sh scripts/review_srbench2_spliced_portfolio.py --baseline runs/srbench2_baseline_9-17_60m_1m_spliced_snap5 --evolved runs/709715-srbench2_9-17_60m_1m_spliced_snap5 --output-dir runs/srbench2_9-17_1m_spliced_terra_recovery --max-cost 20 --run) || exit
# sbatch --dependency=afterok:"$splice_review" --partition=default_partition --time=00:10:00 --mem=4G -J srb2-splice1m-plot run.sh figures/plot_srbench2_spliced_portfolio.py runs/srbench2_9-17_1m_spliced_terra_recovery --output-dir figures/srbench2_1m_spliced_snap5
# exit

# 9/16/26
# snapshot_scores=$(sbatch --parsable --partition=default_partition --array=0-129%60 --cpus-per-task=1 --mem=4G --time=08:00:00 --export=ALL,OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=1 --output=out/%A_%a.out -J srb-snapshot-score --wrap='bash run.sh scripts/compare_srbench_snapshots.py --dataset-index "$SLURM_ARRAY_TASK_ID"') || exit
# sbatch --dependency=afterok:"$snapshot_scores" --partition=default_partition --cpus-per-task=1 --mem=4G --time=00:10:00 -J srb-snapshot-tables run.sh scripts/compare_srbench_snapshots.py --aggregate-only

# chain_a=$(sbatch --parsable --partition=default_partition --time=08:00:00 --mem=20G -J srb-base-10seed-allnoise-snap10 run.sh srbench_full_eval.py --ground-truth --results-dir runs/srbench_gt_baseline_9-16_10seed_allnoise_90s_snap10 --n-runs 10 --seed 10000 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --max-evals 1000000000 --timeout 90 --frontier-snapshot-seconds 10 --pysr-wall-limit 300 --no-early-stop --no-maxsize-warmup --cpus-per-task 1 --partition default_partition --time-limit 00:15:00 --job-timeout 21600 --mem-per-cpu 8G --max-concurrent-jobs 60 --no-cache) || exit
# sbatch --dependency=afterany:$chain_a --partition=default_partition --time=08:00:00 --mem=20G -J srb-709715-10seed-allnoise-snap10 run.sh srbench_full_eval.py --ground-truth --evolve-results runs/709715 --results-dir runs/709715-srbench_gt_9-16_10seed_allnoise_90s_snap10 --n-runs 10 --seed 10000 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --max-evals 1000000000 --timeout 90 --frontier-snapshot-seconds 10 --pysr-wall-limit 300 --no-early-stop --no-maxsize-warmup --cpus-per-task 1 --partition default_partition --time-limit 00:15:00 --job-timeout 21600 --mem-per-cpu 8G --max-concurrent-jobs 60 --no-cache

# emp_base=$(sbatch --parsable --partition=default_partition --time=04:00:00 --mem=20G -J emp-base-60m-port90-snap5 run.sh empbench_full_eval.py --output-dir runs/empiricalbench_baseline_9-16_10seed_60m_portfolio90s_snap5 --n-runs 10 --seed 10000 --timeout 3600 --portfolio-time-limit 3600 --portfolio-restart-timeout 90 --frontier-snapshot-seconds 5 --pysr-wall-limit 3900 --no-maxsize-warmup --cpus-per-task 1 --partition default_partition --time-limit 01:15:00 --job-timeout 10800 --mem-per-cpu 10G --max-concurrent-jobs 60 --no-cache) || exit
# emp_evolved=$(sbatch --parsable --partition=default_partition --time=04:00:00 --mem=20G -J emp-709715-60m-port90-snap5 run.sh empbench_full_eval.py --evolve-results runs/709715 --output-dir runs/709715-empiricalbench_9-16_10seed_60m_portfolio90s_snap5 --n-runs 10 --seed 10000 --timeout 3600 --portfolio-time-limit 3600 --portfolio-restart-timeout 90 --frontier-snapshot-seconds 5 --pysr-wall-limit 3900 --no-maxsize-warmup --cpus-per-task 1 --partition default_partition --time-limit 01:15:00 --job-timeout 10800 --mem-per-cpu 10G --max-concurrent-jobs 60 --no-cache) || exit
# sbatch --dependency=afterok:$emp_evolved --partition=default_partition --time=08:00:00 --mem=8G -J emp-60m-terra-binary-review run.sh scripts/empbench_portfolio_recovery.py --baseline runs/empiricalbench_baseline_9-16_10seed_60m_portfolio90s_snap5 --evolved runs/709715-empiricalbench_9-16_10seed_60m_portfolio90s_snap5 --output-dir runs/empiricalbench_9-16_portfolio90s_terra_recovery --max-cost 15 --run

# 9/15/26
# snapshot_emp_base=$(sbatch --parsable --dependency=afterany:229869 --partition=default_partition --time=02:00:00 --mem=20G -J emp-base-10seed-90s-snap5 run.sh empbench_full_eval.py --output-dir runs/empiricalbench_baseline_9-15_10seed_90s_snap5 --n-runs 10 --seed 10000 --timeout 90 --frontier-snapshot-seconds 5 --pysr-wall-limit 300 --no-maxsize-warmup --cpus-per-task 1 --time-limit 00:15:00 --job-timeout 3600 --mem-per-cpu 8G --max-concurrent-jobs 45 --no-cache) || exit
# snapshot_emp_evolved=$(sbatch --parsable --dependency=afterany:229869 --partition=default_partition --time=02:00:00 --mem=20G -J emp-709715-10seed-90s-snap5 run.sh empbench_full_eval.py --evolve-results runs/709715 --output-dir runs/709715-empiricalbench_9-15_10seed_90s_snap5 --n-runs 10 --seed 10000 --timeout 90 --frontier-snapshot-seconds 5 --pysr-wall-limit 300 --no-maxsize-warmup --cpus-per-task 1 --time-limit 00:15:00 --job-timeout 3600 --mem-per-cpu 8G --max-concurrent-jobs 45 --no-cache) || exit
# sbatch --dependency=afterany:229869,afterok:"$snapshot_emp_base":"$snapshot_emp_evolved" --partition=default_partition --cpus-per-task=4 --mem=8G --time=08:00:00 -J emp-10seed-snapshot-solve-times run.sh scripts/summarize_frontier_snapshot_times.py runs/empiricalbench_baseline_9-15_10seed_90s_snap5 runs/709715-empiricalbench_9-15_10seed_90s_snap5 --workers 4

# snapshot_emp=$(sbatch --parsable --partition=default_partition --time=02:00:00 --mem=20G -J emp-base-90s-snap10 run.sh empbench_full_eval.py --output-dir runs/empiricalbench_baseline_9-15_1seed_90s_snap10 --n-runs 1 --seed 10000 --timeout 90 --frontier-snapshot-seconds 10 --pysr-wall-limit 300 --no-maxsize-warmup --cpus-per-task 1 --time-limit 00:15:00 --job-timeout 3600 --mem-per-cpu 8G --max-concurrent-jobs 9 --no-cache) || exit
# snapshot_srb=$(sbatch --parsable --partition=default_partition --time=02:00:00 --mem=20G -J srb-base-90s-snap10 run.sh srbench_full_eval.py --ground-truth --results-dir runs/srbench_gt_baseline_9-15_1seed_90s_snap10 --n-runs 1 --seed 10000 --noise-levels 0 --max-samples 1000 --max-evals 1000000000 --timeout 90 --frontier-snapshot-seconds 10 --pysr-wall-limit 300 --no-early-stop --no-maxsize-warmup --cpus-per-task 1 --partition default_partition --time-limit 00:15:00 --job-timeout 3600 --mem-per-cpu 8G --max-concurrent-jobs 60 --no-cache --no-wandb) || exit
# sbatch --dependency=afterok:"$snapshot_emp":"$snapshot_srb" --partition=default_partition --cpus-per-task=4 --mem=8G --time=04:00:00 -J base-snapshot-solve-times run.sh scripts/summarize_frontier_snapshot_times.py runs/empiricalbench_baseline_9-15_1seed_90s_snap10 runs/srbench_gt_baseline_9-15_1seed_90s_snap10 --workers 4

# chain_a=$(sbatch --parsable -J fullsr-gt-r2-v2-90s run.sh evolve_fullsr.py --generations 30 --models best2 --fitness-metric gt-r2-v2 --operator-type all --population-type topk --population 10 --offspring 10 --n-runs 3 --val-n-runs 10 --split splits/barely_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt --max-time-in-seconds 90 --partition default_partition --time-limit 00:20:00 --job-timeout 7200 --mem-per-cpu 8G --max-concurrent-jobs 100 --fullsr-wall-limit 270 --val-fullsr-timeout 90 --val-fullsr-wall-limit 270)
# sbatch --dependency=afterany:"$chain_a" -J pysr-gt-r2-v2-90s run.sh evolve_pysr.py --generations 30 --models best2 --fitness-metric gt-r2-v2 --operator-type all --population-type topk --population 10 --offspring 10 --n-runs 3 --val-n-runs 10 --split splits/barely_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt --max-time-in-seconds 90 --partition default_partition --time-limit 00:20:00 --job-timeout 7200 --mem-per-cpu 8G --max-concurrent-jobs 100 --pysr-wall-limit 270 --val-pysr-timeout 90 --val-pysr-wall-limit 270
# sbatch -J eval-709715-train-90s run.sh srbench_full_eval.py --ground-truth --evolve-results runs/709715 --select-by val --split-file splits/barely_unsolvable.txt --n-runs 10 --seed 10000 --noise-levels 0 --max-samples 1000 --max-evals 1000000000 --timeout 90 --no-early-stop --pysr-wall-limit 270 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 00:20:00 --job-timeout 7200 --mem-per-cpu 8G --no-cache --no-wandb --results-dir runs/709715-train_90s_10seed_seed10000
# sbatch -J eval-709715-val-90s run.sh srbench_full_eval.py --ground-truth --evolve-results runs/709715 --select-by val --split-file splits/barely_unsolvable_val2.txt --n-runs 10 --seed 10000 --noise-levels 0 --max-samples 1000 --max-evals 1000000000 --timeout 90 --no-early-stop --pysr-wall-limit 270 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 00:20:00 --job-timeout 7200 --mem-per-cpu 8G --no-cache --no-wandb --results-dir runs/709715-val_90s_10seed_seed10000
# sbatch -J eval-150815-simplify-30-best2-train-90s run.sh srbench_full_eval.py --ground-truth --evolve-results runs/150815-simplify-30-best2 --select-by val --split-file splits/barely_unsolvable.txt --n-runs 10 --seed 10000 --noise-levels 0 --max-samples 1000 --max-evals 1000000000 --timeout 90 --fullsr-wall-limit 270 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 00:20:00 --job-timeout 7200 --mem-per-cpu 8G --no-cache --no-wandb --results-dir runs/150815-simplify-30-best2-train_90s_10seed_seed10000
# sbatch -J eval-150815-simplify-30-best2-val-90s run.sh srbench_full_eval.py --ground-truth --evolve-results runs/150815-simplify-30-best2 --select-by val --split-file splits/barely_unsolvable_val2.txt --n-runs 10 --seed 10000 --noise-levels 0 --max-samples 1000 --max-evals 1000000000 --timeout 90 --fullsr-wall-limit 270 --cpus-per-task 1 --partition default_partition --max-concurrent-jobs 100 --time-limit 00:20:00 --job-timeout 7200 --mem-per-cpu 8G --no-cache --no-wandb --results-dir runs/150815-simplify-30-best2-val_90s_10seed_seed10000
# sbatch -J eval-140185-trainval-90s-seed202 run.sh evaluate_new_pysr.py --evolve-results runs/140185 --splits splits/barely_unsolvable.txt splits/barely_unsolvable_val2.txt --n-runs 10 --seed 202 --wall-clock-only --timeout 90 --pysr-wall-limit 270 --partition default_partition --max-concurrent-jobs 300 --time-limit 00:20:00 --job-timeout 7200 --mem-per-cpu 8G --no-cache --output-dir runs/140185-train_val_90s_10seed_seed202
# sbatch -J eval-709715-trainval-90s-seed202 run.sh evaluate_new_pysr.py --evolve-results runs/709715 --splits splits/barely_unsolvable.txt splits/barely_unsolvable_val2.txt --n-runs 10 --seed 202 --wall-clock-only --timeout 90 --pysr-wall-limit 270 --partition default_partition --max-concurrent-jobs 300 --time-limit 00:20:00 --job-timeout 7200 --mem-per-cpu 8G --no-cache --output-dir runs/709715-train_val_90s_10seed_seed202
# sbatch -J 150815-simplify-more run.sh evolve_fullsr.py --continue-from runs/150815-simplify-30-best2 --generations 30 --mutation-mode simplify --population-type complexity --population 10 --offspring 10 --n-runs 3 --val-n-runs 10 --models best2 --fitness-metric gt-r2 --split splits/barely_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt --max-evals 1000000 --timeout 500 --fullsr-wall-limit 600 --val-fullsr-timeout 1500 --val-fullsr-wall-limit 1800

# 9/14/26
# sbatch -J fullsr-150815-simplify run.sh evolve_fullsr.py --continue-from runs/150815 --output-dir runs/150815-simplify-30-best2 --generations 30 --mutation-mode simplify --population-type complexity --population 10 --offspring 10 --n-runs 3 --val-n-runs 10 --models best2 --fitness-metric gt-r2 --split splits/barely_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt --max-evals 1000000 --timeout 500 --fullsr-wall-limit 600 --val-fullsr-timeout 1500 --val-fullsr-wall-limit 1800
# snapshot_emp=$(sbatch --parsable --partition=default_partition --time=02:00:00 --mem=20G -J emp-709715-90s-snap10 run.sh empbench_full_eval.py --evolve-results runs/709715 --output-dir runs/709715-empiricalbench_9-14_1seed_90s_snap10 --n-runs 1 --seed 10000 --timeout 90 --frontier-snapshot-seconds 10 --pysr-wall-limit 300 --no-maxsize-warmup --cpus-per-task 1 --time-limit 00:15:00 --job-timeout 3600 --mem-per-cpu 8G --max-concurrent-jobs 9 --no-cache) || exit
# snapshot_srb=$(sbatch --parsable --partition=default_partition --time=02:00:00 --mem=20G -J srb-709715-90s-snap10 run.sh srbench_full_eval.py --ground-truth --evolve-results runs/709715 --results-dir runs/709715-srbench_gt_9-14_1seed_90s_snap10 --n-runs 1 --seed 10000 --noise-levels 0 --max-samples 1000 --max-evals 1000000000 --timeout 90 --frontier-snapshot-seconds 10 --pysr-wall-limit 300 --no-early-stop --no-maxsize-warmup --cpus-per-task 1 --partition default_partition --time-limit 00:15:00 --job-timeout 3600 --mem-per-cpu 8G --max-concurrent-jobs 60 --no-cache --no-wandb) || exit
# sbatch --dependency=afterok:"$snapshot_emp":"$snapshot_srb" --partition=default_partition --cpus-per-task=4 --mem=8G --time=04:00:00 -J snapshot-solve-times run.sh scripts/summarize_frontier_snapshot_times.py runs/709715-empiricalbench_9-14_1seed_90s_snap10 runs/709715-srbench_gt_9-14_1seed_90s_snap10 --workers 4

# snapshot_emp=$(sbatch --parsable --partition=default_partition --time=02:00:00 --mem=4G -J emp-709715-90s-snap10 run.sh empbench_full_eval.py --evolve-results runs/709715 --output-dir runs/709715-empiricalbench_9-14_1seed_90s_snap10 --n-runs 1 --seed 10000 --timeout 90 --frontier-snapshot-seconds 10 --pysr-wall-limit 300 --no-maxsize-warmup --cpus-per-task 1 --time-limit 00:15:00 --job-timeout 3600 --mem-per-cpu 8G --max-concurrent-jobs 9 --no-cache) || exit
# snapshot_srb=$(sbatch --parsable --partition=default_partition --time=02:00:00 --mem=4G -J srb-709715-90s-snap10 run.sh srbench_full_eval.py --ground-truth --evolve-results runs/709715 --results-dir runs/709715-srbench_gt_9-14_1seed_90s_snap10 --n-runs 1 --seed 10000 --noise-levels 0 --max-samples 1000 --max-evals 1000000000 --timeout 90 --frontier-snapshot-seconds 10 --pysr-wall-limit 300 --no-early-stop --no-maxsize-warmup --cpus-per-task 1 --partition default_partition --time-limit 00:15:00 --job-timeout 3600 --mem-per-cpu 8G --max-concurrent-jobs 60 --no-cache --no-wandb) || exit
# sbatch --dependency=afterok:"$snapshot_emp":"$snapshot_srb" --partition=default_partition --cpus-per-task=4 --mem=8G --time=04:00:00 -J snapshot-solve-times run.sh scripts/summarize_frontier_snapshot_times.py runs/709715-empiricalbench_9-14_1seed_90s_snap10 runs/709715-srbench_gt_9-14_1seed_90s_snap10 --workers 4

# sbatch --export=ALL --time=1-02:00:00 --mem=2G -J srb2-first90s-review-base run.sh scripts/review_srbench2_frontiers.py runs/srbench2_9-11_baseline_1core_l1_first90s --model openai/gpt-5.6-terra --reasoning-effort medium --max-output-tokens 10000 --max-cost 10
# sbatch --export=ALL --time=1-02:00:00 --mem=2G -J srb2-first90s-review-709715 run.sh scripts/review_srbench2_frontiers.py runs/709715/srbench2_9-11_1core_first90s --model openai/gpt-5.6-terra --reasoning-effort medium --max-output-tokens 10000 --max-cost 10
# sbatch --export=ALL --time=1-02:00:00 --mem=2G -J srb2-60m-review-base run.sh scripts/review_srbench2_frontiers.py runs/srbench2_9-11_baseline_1core_l1_60m_portfolio_90s --model openai/gpt-5.6-terra --reasoning-effort medium --max-output-tokens 10000 --max-cost 10
# sbatch --export=ALL --time=1-02:00:00 --mem=2G -J srb2-60m-review-709715 run.sh scripts/review_srbench2_frontiers.py runs/709715/srbench2_9-11_1core_60m_portfolio_90s --model openai/gpt-5.6-terra --reasoning-effort medium --max-output-tokens 10000 --max-cost 10

# 9/13/26
# sbatch -J srb-941339 run.sh srbench_full_eval.py --ground-truth --black-box --evolve-results runs/941339 --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --max-samples 1000 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5
# sbatch -J ft-gt3 run.sh evolve_pysr.py --operator-type all --population-type task --generations 20 --simplify-cooldown 5 --population 10 --offspring 10 --n-runs 1 --fitness-metric gt --reeval population --n-reevals 2 --models best3 --split splits/barely_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt --val-n-runs 3 --identify-topk 10 --final-eval-runs 10 --max-time-in-seconds 90 --pysr-wall-limit 270 --val-pysr-timeout 90 --val-pysr-wall-limit 270 --baseline runs/709715 --eval-all-noise-levels --no-cache

# 9/11/26

# chain_a=$(sbatch --parsable --dependency=afterany:937941 -J gt-r2-again run.sh evolve_pysr.py --operator-type all --population-type task --generations 45 --simplify-cooldown 15 --population 10 --offspring 10 --n-runs 3 --fitness-metric gt-r2 --reeval population --n-reevals 10 --models best2 --split splits/barely_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt --val-n-runs 10 --identify-topk 10 --final-eval-runs 10 --max-time-in-seconds 90 --pysr-wall-limit 270 --val-pysr-timeout 90 --val-pysr-wall-limit 270)
# sbatch --dependency=afterany:"$chain_a" -J ft-gt run.sh evolve_pysr.py --operator-type all --population-type task --generations 30 --simplify-cooldown 15 --population 10 --offspring 10 --n-runs 1 --fitness-metric gt --reeval population --n-reevals 2 --models best2 --split splits/barely_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt --val-n-runs 10 --identify-topk 10 --final-eval-runs 10 --max-time-in-seconds 90 --pysr-wall-limit 270 --val-pysr-timeout 90 --val-pysr-wall-limit 270 --baseline runs/709715 --eval-all-noise-levels

# srb2_portfolio_base=$(sbatch --parsable -J srb2-60m-base-portfolio90s run.sh srbench2_full_eval.py --ground-truth --results-dir runs/srbench2_9-11_baseline_1core_l1_60m_portfolio_90s --n-runs 10 --seed 10000 --noise-levels 0 --max-samples 1000 --portfolio-time-limit 3600 --portfolio-restart-timeout 90 --pysr-wall-limit 3900 --no-early-stop --no-maxsize-warmup --time-limit 01:15:00 --job-timeout 7200 --cpus-per-task 1 --baseline-l1-loss --mem-per-cpu 10G --max-concurrent-jobs 60 --no-cache --no-wandb)
# sbatch --dependency=afterany:"$srb2_portfolio_base" -J srb2-60m-709715-portfolio90s run.sh srbench2_full_eval.py --ground-truth --evolve-results runs/709715 --results-dir runs/709715/srbench2_9-11_1core_60m_portfolio_90s --n-runs 10 --seed 10000 --noise-levels 0 --max-samples 1000 --portfolio-time-limit 3600 --portfolio-restart-timeout 90 --pysr-wall-limit 3900 --no-early-stop --no-maxsize-warmup --time-limit 01:15:00 --job-timeout 7200 --cpus-per-task 1 --mem-per-cpu 10G --max-concurrent-jobs 60 --no-cache --no-wandb

# sbatch  -J srb-15m-709715-single run.sh srbench_full_eval.py --ground-truth --evolve-results runs/709715 --results-dir runs/709715/srbench_gt_15m_single --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --max-evals 1000000000 --timeout 900 --pysr-wall-limit 1200 --partition default_partition --max-concurrent-jobs 100 --time-limit 00:30:00 --job-timeout 7200 --cpus-per-task 1 --mem-per-cpu 8G --max-retries 5

# 9/10/26
# srb_noearly_base=$(sbatch --parsable --dependency=afterany:750000 -J srb-1m-base-noearly run.sh srbench_full_eval.py --ground-truth --results-dir runs/srbench_gt_baseline_1m_noearly_1seed --seed 10000 --n-runs 1 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --max-evals 1000000 --no-early-stop --timeout 0 --pysr-wall-limit 1800 --partition default_partition --max-concurrent-jobs 100 --time-limit 00:40:00 --job-timeout 7200 --cpus-per-task 1 --mem-per-cpu 8G --max-retries 5 --no-cache) || exit
# srb_noearly_evolved=$(sbatch --parsable --dependency=afterany:750000 -J srb-1m-709715-noearly run.sh srbench_full_eval.py --ground-truth --evolve-results runs/709715 --results-dir runs/709715/srbench_gt_1m_noearly_1seed --seed 10000 --n-runs 1 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --max-evals 1000000 --no-early-stop --timeout 0 --pysr-wall-limit 1800 --partition default_partition --max-concurrent-jobs 100 --time-limit 00:40:00 --job-timeout 7200 --cpus-per-task 1 --mem-per-cpu 8G --max-retries 5 --no-cache) || exit
# sbatch --dependency=afterok:"$srb_noearly_base":"$srb_noearly_evolved" --partition=default_partition --cpus-per-task=1 --mem=2G --time=00:10:00 -J srb-1m-noearly-times run.sh scripts/summarize_srbench_search_time.py

# sbatch -J srb-bb-autoresearch run.sh srbench_full_eval.py --autoresearch e425e7ed5894b0ebd7718fed0d77a252df2fa443 --black-box --results-dir runs/srbench_bb_autoresearch_10seed --max-evals 1000000 --seed 10000 --n-runs 10 --black-box-max-samples 10000 --black-box-timeout 1500 --black-box-wall-limit 1800 --partition default_partition --max-concurrent-jobs 100 --time-limit 01:00:00 --job-timeout 7200 --mem-per-cpu 8G --max-retries 5
# sbatch --dependency=afterany:749071 -J srb-15m-709715-single run.sh srbench_full_eval.py --ground-truth --evolve-results runs/709715 --results-dir runs/709715/srbench_gt_15m_single --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --max-evals 1000000000 --timeout 900 --pysr-wall-limit 1200 --partition default_partition --max-concurrent-jobs 100 --time-limit 00:30:00 --job-timeout 7200 --cpus-per-task 1 --mem-per-cpu 8G --max-retries 5
# sbatch -J neuron-eval-709715 run.sh neuron_full_eval.py --evolve-results runs/709715 --output-dir runs/709715/neuron_full_eval_5seed --n-runs 5 --seed 10000 --max-evals 1000000 --max-samples 1024 --partition default_partition --max-concurrent-jobs 30 --time-limit 00:15:00 --mem-per-cpu 8G --timeout 500 --pysr-wall-limit 600 --job-timeout 1800

# 9/9/26
# sbatch -J srb-15m-base-single run.sh srbench_full_eval.py --ground-truth --results-dir runs/srbench_gt_baseline_15m_single --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --max-evals 1000000000 --timeout 900 --pysr-wall-limit 1200 --partition default_partition --max-concurrent-jobs 100 --time-limit 00:30:00 --job-timeout 7200 --cpus-per-task 1 --mem-per-cpu 8G --max-retries 5 --no-cache

# 9/8/26
# sbatch --dependency=afterany:582543 -J srb-merge-709715-taskpop run.sh srbench_full_eval.py --evolve-results runs/709715 --ground-truth --results-dir runs/709715/srbench_gt_taskpop_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --task-population-bundles 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5

# srb_15m_base=$(sbatch --parsable -J srb-15m-base-portfolio run.sh srbench_full_eval.py --ground-truth --results-dir runs/srbench_gt_baseline_15m_portfolio_1e6 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --portfolio-time-limit 900 --portfolio-restart-max-evals 1000000 --pysr-wall-limit 1200 --partition default_partition --max-concurrent-jobs 100 --time-limit 00:30:00 --job-timeout 7200 --cpus-per-task 1 --mem-per-cpu 8G --max-retries 5 --no-cache)
# sbatch --dependency=afterany:"$srb_15m_base" -J srb-15m-709715-portfolio run.sh srbench_full_eval.py --evolve-results runs/709715 --ground-truth --results-dir runs/709715/srbench_gt_15m_portfolio_1e6 --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --portfolio-time-limit 900 --portfolio-restart-max-evals 1000000 --pysr-wall-limit 1200 --partition default_partition --max-concurrent-jobs 100 --time-limit 00:30:00 --job-timeout 7200 --cpus-per-task 1 --mem-per-cpu 8G --max-retries 5 --no-cache

# sbatch -J eval-273201-trainval-90s-noearly run.sh evaluate_new_pysr.py --evolve-results runs/273201 --splits splits/barely_unsolvable.txt splits/barely_unsolvable_val2.txt --n-runs 10 --seed 192 --portfolio-time-limit 90 --portfolio-restart-timeout 90 --portfolio-restart-count 1 --pysr-wall-limit 270 --partition default_partition --max-concurrent-jobs 300 --time-limit 00:20:00 --job-timeout 7200 --mem-per-cpu 8G --no-cache --no-early-stop --output-dir runs/273201/train_val_90s_10seed_no_early_stop

# no_warmup_9_8=$(sbatch --parsable -J emp-9-8-base-8c-l1-nowarm run.sh empbench_full_eval.py --output-dir runs/empiricalbench_9-8_baseline_8core_l1_60m_no_warmup --n-runs 5 --seed 10000 --timeout 3600 --pysr-wall-limit 3900 --no-maxsize-warmup --time-limit 01:15:00 --job-timeout 7200 --cpus-per-task 8 --mem-per-cpu 2G --max-concurrent-jobs 45 --no-cache)
# no_warmup_9_8=$(sbatch --parsable --dependency=afterany:"$no_warmup_9_8" -J srb2-9-8-base-8c-l1-nowarm run.sh srbench2_full_eval.py --ground-truth --results-dir runs/srbench2_9-8_gt_baseline_8core_l1_60m_no_warmup --n-runs 10 --seed 10000 --noise-levels 0 --max-evals 1000000000 --timeout 3600 --pysr-wall-limit 3900 --no-maxsize-warmup --time-limit 01:15:00 --job-timeout 7200 --cpus-per-task 8 --baseline-l1-loss --mem-per-cpu 10G --max-concurrent-jobs 45 --no-cache --no-wandb)
# no_warmup_9_8=$(sbatch --parsable --dependency=afterany:"$no_warmup_9_8" -J srb2-9-8-base-1c-l1-nowarm run.sh srbench2_full_eval.py --ground-truth --results-dir runs/srbench2_9-8_gt_baseline_1core_l1_60m_no_warmup --n-runs 10 --seed 10000 --noise-levels 0 --max-evals 1000000000 --timeout 3600 --pysr-wall-limit 3900 --no-maxsize-warmup --time-limit 01:15:00 --job-timeout 7200 --cpus-per-task 1 --baseline-l1-loss --mem-per-cpu 10G --max-concurrent-jobs 60 --no-cache --no-wandb)
# no_warmup_9_8=$(sbatch --parsable --dependency=afterany:"$no_warmup_9_8" -J srb2-9-8-base-portfolio-nowarm run.sh srbench2_full_eval.py --ground-truth --results-dir runs/srbench2_9-8_gt_baseline_1core_l1_portfolio_1m_no_warmup --n-runs 10 --seed 10000 --noise-levels 0 --portfolio-time-limit 3600 --portfolio-restart-max-evals 1000000 --pysr-wall-limit 3900 --no-maxsize-warmup --time-limit 01:15:00 --job-timeout 7200 --cpus-per-task 1 --baseline-l1-loss --mem-per-cpu 10G --max-concurrent-jobs 60 --no-cache --no-wandb)
# no_warmup_9_8=$(sbatch --parsable --dependency=afterany:"$no_warmup_9_8" -J srb2-9-8-709715-1c-nowarm run.sh srbench2_full_eval.py --ground-truth --evolve-results runs/709715 --results-dir runs/709715/srbench2_9-8_ground_truth_1core_60m_no_warmup --n-runs 10 --seed 10000 --noise-levels 0 --max-evals 1000000000 --timeout 3600 --pysr-wall-limit 3900 --no-maxsize-warmup --time-limit 01:15:00 --job-timeout 7200 --cpus-per-task 1 --mem-per-cpu 10G --max-concurrent-jobs 60 --no-cache --no-wandb)
# no_warmup_9_8=$(sbatch --parsable --dependency=afterany:"$no_warmup_9_8" -J srb2-9-8-709715-portfolio-nowarm run.sh srbench2_full_eval.py --ground-truth --evolve-results runs/709715 --results-dir runs/709715/srbench2_9-8_ground_truth_1core_portfolio_1m_no_warmup --n-runs 10 --seed 10000 --noise-levels 0 --portfolio-time-limit 3600 --portfolio-restart-max-evals 1000000 --pysr-wall-limit 3900 --no-maxsize-warmup --time-limit 01:15:00 --job-timeout 7200 --cpus-per-task 1 --mem-per-cpu 10G --max-concurrent-jobs 60 --no-cache --no-wandb)

# no_warmup_review_9_8=$(sbatch --parsable --dependency=afterany:"$no_warmup_9_8" --export=ALL --time=1-02:00:00 --mem=2G -J emp-9-8-review-base-8c-l1-nowarm run.sh scripts/review_srbench2_frontiers.py runs/empiricalbench_9-8_baseline_8core_l1_60m_no_warmup --model openai/gpt-5.6-terra --reasoning-effort medium --max-output-tokens 10000 --max-cost 5)
# no_warmup_review_9_8=$(sbatch --parsable --dependency=afterany:"$no_warmup_review_9_8" --export=ALL --time=1-02:00:00 --mem=2G -J srb2-9-8-review-base-8c-l1-nowarm run.sh scripts/review_srbench2_frontiers.py runs/srbench2_9-8_gt_baseline_8core_l1_60m_no_warmup --model openai/gpt-5.6-terra --reasoning-effort medium --max-output-tokens 10000 --max-cost 10)
# no_warmup_review_9_8=$(sbatch --parsable --dependency=afterany:"$no_warmup_review_9_8" --export=ALL --time=1-02:00:00 --mem=2G -J srb2-9-8-review-base-1c-l1-nowarm run.sh scripts/review_srbench2_frontiers.py runs/srbench2_9-8_gt_baseline_1core_l1_60m_no_warmup --model openai/gpt-5.6-terra --reasoning-effort medium --max-output-tokens 10000 --max-cost 10)
# no_warmup_review_9_8=$(sbatch --parsable --dependency=afterany:"$no_warmup_review_9_8" --export=ALL --time=1-02:00:00 --mem=2G -J srb2-9-8-review-base-portfolio-nowarm run.sh scripts/review_srbench2_frontiers.py runs/srbench2_9-8_gt_baseline_1core_l1_portfolio_1m_no_warmup --model openai/gpt-5.6-terra --reasoning-effort medium --max-output-tokens 10000 --max-cost 10)
# no_warmup_review_9_8=$(sbatch --parsable --dependency=afterany:"$no_warmup_review_9_8" --export=ALL --time=1-02:00:00 --mem=2G -J srb2-9-8-review-709715-1c-nowarm run.sh scripts/review_srbench2_frontiers.py runs/709715/srbench2_9-8_ground_truth_1core_60m_no_warmup --model openai/gpt-5.6-terra --reasoning-effort medium --max-output-tokens 10000 --max-cost 10)
# sbatch --dependency=afterany:"$no_warmup_review_9_8" --export=ALL --time=1-02:00:00 --mem=2G -J srb2-9-8-review-709715-portfolio-nowarm run.sh scripts/review_srbench2_frontiers.py runs/709715/srbench2_9-8_ground_truth_1core_portfolio_1m_no_warmup --model openai/gpt-5.6-terra --reasoning-effort medium --max-output-tokens 10000 --max-cost 10

# trainval_90s=$(sbatch --parsable -J eval-709715-trainval-90s run.sh evaluate_new_pysr.py --evolve-results runs/709715 --splits splits/barely_unsolvable.txt splits/barely_unsolvable_val2.txt --n-runs 10 --seed 192 --portfolio-time-limit 90 --portfolio-restart-timeout 90 --portfolio-restart-count 1 --pysr-wall-limit 270 --partition default_partition --max-concurrent-jobs 300 --time-limit 00:20:00 --job-timeout 7200 --mem-per-cpu 8G --no-cache --output-dir runs/709715/train_val_90s_10seed)
# sbatch -J eval-273201-trainval-90s run.sh evaluate_new_pysr.py --evolve-results runs/273201 --splits splits/barely_unsolvable.txt splits/barely_unsolvable_val2.txt --n-runs 10 --seed 192 --portfolio-time-limit 90 --portfolio-restart-timeout 90 --portfolio-restart-count 1 --pysr-wall-limit 270 --partition default_partition --max-concurrent-jobs 300 --time-limit 00:20:00 --job-timeout 7200 --mem-per-cpu 8G --no-cache --output-dir runs/273201/train_val_90s_10seed

# New frontier recomputation. submitted 9/8 actually
# srb_merge=$(sbatch --parsable -J srb-merge-autores run.sh srbench_full_eval.py --autoresearch best --ground-truth --results-dir runs/srbench_gt_autoresearch_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5)
# srb_merge=$(sbatch --parsable --dependency=afterany:"$srb_merge" -J srb-merge-basic-base run.sh srbench_full_eval.py --fullsr-baseline --ground-truth --results-dir runs/srbench_gt_basicsr_baseline_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --fullsr-wall-limit 600 --partition default_partition --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5)
# srb_merge=$(sbatch --parsable --dependency=afterany:"$srb_merge" -J srb-merge-hpo-gt run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260824_180547_120309 --ground-truth --results-dir runs/srbench_gt_hpo_gt_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5)
# srb_merge=$(sbatch --parsable --dependency=afterany:"$srb_merge" -J srb-merge-basicpp-gt run.sh srbench_full_eval.py --evolve-results runs/225437 --ground-truth --results-dir runs/225437/srbench_gt_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --fullsr-wall-limit 600 --partition default_partition --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5)
# srb_merge=$(sbatch --parsable --dependency=afterany:"$srb_merge" -J srb-merge-hpo-gtr2 run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260824_190637_506162 --ground-truth --results-dir runs/srbench_gt_hpo_gtr2_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5)
# srb_merge=$(sbatch --parsable --dependency=afterany:"$srb_merge" -J srb-merge-pysrpp-gtr2 run.sh srbench_full_eval.py --evolve-results runs/120459 --ground-truth --results-dir runs/120459/srbench_gt_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5)
# srb_merge=$(sbatch --parsable --dependency=afterany:"$srb_merge" -J srb-merge-basicpp-gtr2 run.sh srbench_full_eval.py --evolve-results runs/150815 --ground-truth --results-dir runs/150815/srbench_gt_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --fullsr-wall-limit 600 --partition default_partition --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5)
# srb_merge=$(sbatch --parsable --dependency=afterany:"$srb_merge" -J srb-merge-hpo-r2 run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260824_183759_524347 --ground-truth --results-dir runs/srbench_gt_hpo_r2_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5)
# srb_merge=$(sbatch --parsable --dependency=afterany:"$srb_merge" -J srb-merge-pysrpp-r2 run.sh srbench_full_eval.py --evolve-results runs/120458 --ground-truth --results-dir runs/120458/srbench_gt_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5)
# sbatch --dependency=afterany:"$srb_merge" -J srb-merge-basicpp-r2 run.sh srbench_full_eval.py --evolve-results runs/150812 --ground-truth --results-dir runs/150812/srbench_gt_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --fullsr-wall-limit 600 --partition default_partition --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5

# 9/4/26

# srb2_protocol=$(sbatch --parsable --dependency=afterany:273201 -J srb2-9-4-base-8c-l1 run.sh srbench2_full_eval.py --ground-truth --results-dir runs/srbench2_9-4_gt_baseline_8core_l1 --n-runs 10 --seed 10000 --noise-levels 0 --max-evals 1000000000 --timeout 3600 --pysr-wall-limit 3900 --time-limit 01:15:00 --job-timeout 7200 --cpus-per-task 8 --baseline-l1-loss --mem-per-cpu 10G --max-concurrent-jobs 60 --no-cache --no-wandb)
# srb2_protocol=$(sbatch --parsable --dependency=afterany:"$srb2_protocol" -J srb2-9-4-base-1c-l1 run.sh srbench2_full_eval.py --ground-truth --results-dir runs/srbench2_9-4_gt_baseline_1core_l1 --n-runs 10 --seed 10000 --noise-levels 0 --max-evals 1000000000 --timeout 3600 --pysr-wall-limit 3900 --time-limit 01:15:00 --job-timeout 7200 --cpus-per-task 1 --baseline-l1-loss --mem-per-cpu 10G --max-concurrent-jobs 60 --no-cache --no-wandb)
# srb2_protocol=$(sbatch --parsable --dependency=afterany:"$srb2_protocol" -J srb2-9-4-709715-8c run.sh srbench2_full_eval.py --ground-truth --evolve-results runs/709715 --results-dir runs/709715/srbench2_9-4_ground_truth_8core --n-runs 10 --seed 10000 --noise-levels 0 --max-evals 1000000000 --timeout 3600 --pysr-wall-limit 3900 --time-limit 01:15:00 --job-timeout 7200 --cpus-per-task 8 --mem-per-cpu 10G --max-concurrent-jobs 60 --no-cache --no-wandb)

# srb2_protocol=$(sbatch --parsable --dependency=afterany:"$srb2_protocol" -J srb2-9-4-base-portfolio run.sh srbench2_full_eval.py --ground-truth --results-dir runs/srbench2_9-4_gt_baseline_1core_portfolio_1m --n-runs 10 --seed 10000 --noise-levels 0 --portfolio-time-limit 3600 --portfolio-restart-max-evals 1000000 --pysr-wall-limit 3900 --time-limit 01:15:00 --job-timeout 7200 --cpus-per-task 1 --mem-per-cpu 10G --max-concurrent-jobs 60 --no-cache --no-wandb)
# srb2_protocol=$(sbatch --parsable --dependency=afterany:"$srb2_protocol" -J emp-9-4-base-portfolio run.sh empbench_full_eval.py --output-dir runs/empiricalbench_9-4_baseline_1core_portfolio_1m --n-runs 5 --seed 10000 --timeout 3600 --pysr-wall-limit 3900 --portfolio-time-limit 3600 --portfolio-restart-max-evals 1000000 --time-limit 01:15:00 --job-timeout 7200 --cpus-per-task 1 --mem-per-cpu 10G --max-concurrent-jobs 45 --no-cache)

# srb2_review=$(sbatch --parsable --dependency=afterany:"$srb2_protocol" --export=ALL --time=1-02:00:00 --mem=2G -J srb2-9-4-review-base-8c-l1 run.sh scripts/review_srbench2_frontiers.py runs/srbench2_9-4_gt_baseline_8core_l1 --model openai/gpt-5.6-terra --reasoning-effort medium --max-output-tokens 10000 --max-cost 10)
# srb2_review=$(sbatch --parsable --dependency=afterany:"$srb2_review" --export=ALL --time=1-02:00:00 --mem=2G -J srb2-9-4-review-base-1c-l1 run.sh scripts/review_srbench2_frontiers.py runs/srbench2_9-4_gt_baseline_1core_l1 --model openai/gpt-5.6-terra --reasoning-effort medium --max-output-tokens 10000 --max-cost 10)
# srb2_review=$(sbatch --parsable --dependency=afterany:"$srb2_review" --export=ALL --time=1-02:00:00 --mem=2G -J srb2-9-4-review-709715-8c run.sh scripts/review_srbench2_frontiers.py runs/709715/srbench2_9-4_ground_truth_8core --model openai/gpt-5.6-terra --reasoning-effort medium --max-output-tokens 10000 --max-cost 10)
# srb2_review=$(sbatch --parsable --dependency=afterany:"$srb2_review" --export=ALL --time=1-02:00:00 --mem=2G -J srb2-9-4-review-portfolio run.sh scripts/review_srbench2_frontiers.py runs/srbench2_9-4_gt_baseline_1core_portfolio_1m --model openai/gpt-5.6-terra --reasoning-effort medium --max-output-tokens 10000 --max-cost 10)
# sbatch --dependency=afterany:"$srb2_review" --export=ALL --time=1-02:00:00 --mem=2G -J emp-9-4-review-portfolio run.sh scripts/review_srbench2_frontiers.py runs/empiricalbench_9-4_baseline_1core_portfolio_1m --model openai/gpt-5.6-terra --reasoning-effort medium --max-output-tokens 10000 --max-cost 5

# sbatch --export=ALL --time=1-02:00:00 --mem=2G -J srb2-9-4-review-base run.sh scripts/review_srbench2_frontiers.py runs/srbench2_9-4_gt_baseline --model openai/gpt-5.6-terra --reasoning-effort medium --max-output-tokens 10000 --max-cost 10
# sbatch --export=ALL --time=1-02:00:00 --mem=2G -J srb2-9-4-review-709715 run.sh scripts/review_srbench2_frontiers.py runs/709715/srbench2_9-4_ground_truth --model openai/gpt-5.6-terra --reasoning-effort medium --max-output-tokens 10000 --max-cost 10

# srb_90s_base=$(sbatch --parsable --dependency=afterany:273895:273896 -J srb-90s-base run.sh srbench_full_eval.py --ground-truth --results-dir runs/srbench_gt_baseline_90s --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --portfolio-time-limit 90 --portfolio-restart-timeout 90 --portfolio-restart-count 1 --pysr-wall-limit 270 --partition default_partition --max-concurrent-jobs 100 --time-limit 00:20:00 --mem-per-cpu 8G --max-retries 5)
# sbatch --dependency=afterany:"$srb_90s_base" -J srb-90s-709715 run.sh srbench_full_eval.py --evolve-results runs/709715 --ground-truth --results-dir runs/709715/srbench_gt_90s --seed 10000 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --portfolio-time-limit 90 --portfolio-restart-timeout 90 --portfolio-restart-count 1 --pysr-wall-limit 270 --partition default_partition --max-concurrent-jobs 100 --time-limit 00:20:00 --mem-per-cpu 8G --max-retries 5

# sbatch -J evolve-srbench-90s run.sh evolve_pysr.py --operator-type all --population-type task --generations 45 --simplify-cooldown 15 --population 10 --offspring 10 --n-runs 3 --fitness-metric gt --reeval population --n-reevals 10 --models best2 --split splits/barely_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt --val-n-runs 10 --identify-topk 10 --final-eval-runs 10 --max-time-in-seconds 90 --pysr-wall-limit 270 --val-pysr-timeout 90 --val-pysr-wall-limit 270

# srb_aggregate=$(sbatch --parsable -J srb-aggregate-base run.sh srbench_full_eval.py --ground-truth --results-dir runs/srbench_gt_baseline_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5)
# sbatch --dependency=afterany:"$srb_aggregate" -J srb-aggregate-709715 run.sh srbench_full_eval.py --evolve-results runs/709715 --ground-truth --results-dir runs/709715/srbench_gt_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5

# sbatch -J srb2-9-4-base run.sh srbench2_full_eval.py --ground-truth --results-dir runs/srbench2_9-4_gt_baseline --n-runs 10 --seed 10000 --noise-levels 0 --max-evals 1000000000 --timeout 3600 --pysr-wall-limit 3900 --time-limit 01:15:00 --job-timeout 7200 --mem-per-cpu 10G --max-concurrent-jobs 60 --no-cache --no-wandb
# sbatch -J srb2-9-4-709715 run.sh srbench2_full_eval.py --ground-truth --evolve-results runs/709715 --results-dir runs/709715/srbench2_9-4_ground_truth --n-runs 10 --seed 10000 --noise-levels 0 --max-evals 1000000000 --timeout 3600 --pysr-wall-limit 3900 --time-limit 01:15:00 --job-timeout 7200 --mem-per-cpu 10G --max-concurrent-jobs 60 --no-cache --no-wandb

# New frontier recomputation. submitted 9/8 actually
# srb_merge=$(sbatch --parsable -J srb-merge-autores run.sh srbench_full_eval.py --autoresearch best --ground-truth --results-dir runs/srbench_gt_autoresearch_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5)
# srb_merge=$(sbatch --parsable --dependency=afterany:"$srb_merge" -J srb-merge-basic-base run.sh srbench_full_eval.py --fullsr-baseline --ground-truth --results-dir runs/srbench_gt_basicsr_baseline_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --fullsr-wall-limit 600 --partition default_partition --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5)
# srb_merge=$(sbatch --parsable --dependency=afterany:"$srb_merge" -J srb-merge-hpo-gt run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260824_180547_120309 --ground-truth --results-dir runs/srbench_gt_hpo_gt_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5)
# srb_merge=$(sbatch --parsable --dependency=afterany:"$srb_merge" -J srb-merge-basicpp-gt run.sh srbench_full_eval.py --evolve-results runs/225437 --ground-truth --results-dir runs/225437/srbench_gt_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --fullsr-wall-limit 600 --partition default_partition --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5)
# srb_merge=$(sbatch --parsable --dependency=afterany:"$srb_merge" -J srb-merge-hpo-gtr2 run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260824_190637_506162 --ground-truth --results-dir runs/srbench_gt_hpo_gtr2_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5)
# srb_merge=$(sbatch --parsable --dependency=afterany:"$srb_merge" -J srb-merge-pysrpp-gtr2 run.sh srbench_full_eval.py --evolve-results runs/120459 --ground-truth --results-dir runs/120459/srbench_gt_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5)
# srb_merge=$(sbatch --parsable --dependency=afterany:"$srb_merge" -J srb-merge-basicpp-gtr2 run.sh srbench_full_eval.py --evolve-results runs/150815 --ground-truth --results-dir runs/150815/srbench_gt_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --fullsr-wall-limit 600 --partition default_partition --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5)
# srb_merge=$(sbatch --parsable --dependency=afterany:"$srb_merge" -J srb-merge-hpo-r2 run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260824_183759_524347 --ground-truth --results-dir runs/srbench_gt_hpo_r2_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5)
# srb_merge=$(sbatch --parsable --dependency=afterany:"$srb_merge" -J srb-merge-pysrpp-r2 run.sh srbench_full_eval.py --evolve-results runs/120458 --ground-truth --results-dir runs/120458/srbench_gt_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5)
# sbatch --dependency=afterany:"$srb_merge" -J srb-merge-basicpp-r2 run.sh srbench_full_eval.py --evolve-results runs/150812 --ground-truth --results-dir runs/150812/srbench_gt_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --fullsr-wall-limit 600 --partition default_partition --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5

# 9/3/26

# merged_base=$(sbatch --parsable --dependency=afterany:249072:249073:249074:249075 -J srb-merge-base run.sh srbench_full_eval.py --ground-truth --results-dir runs/srbench_gt_baseline_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5)
# sbatch --dependency=afterany:"$merged_base" -J srb-merge-709715 run.sh srbench_full_eval.py --evolve-results runs/709715 --ground-truth --results-dir runs/709715/srbench_gt_10seed_merged --max-evals 1000000 --timeout 500 --seed 10000 --n-runs 10 --merge-run-frontiers --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5

# sbatch -J srb-retry-basicpp-gt run.sh srbench_full_eval.py --evolve-results runs/225437 --ground-truth --max-evals 1000000 --timeout 500 --seed 42 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --fullsr-wall-limit 600 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5
# sbatch -J srb-retry-base-10m run.sh srbench_full_eval.py --ground-truth --max-evals 10000000 --timeout 500 --seed 42 --n-runs 10 --noise-levels 0 0.001 0.01 0.1 --max-samples 1000 --pysr-wall-limit 600 --pysr-progress --partition default_partition --max-concurrent-jobs 100 --time-limit 02:00:00 --mem-per-cpu 8G --max-retries 5

# SRBench 2.0 phenomenological/first-principles track: 12 datasets x 5 seeds,
# intrinsic noise only, one-hour search, and one CPU as in the 2025 benchmark.
# sbatch -J srb2-gt-base run.sh srbench2_full_eval.py --ground-truth --results-dir runs/srbench2_gt_baseline --n-runs 10 --seed 10000 --noise-levels 0 --max-evals 1000000000 --timeout 3600 --pysr-wall-limit 3900 --time-limit 01:15:00 --job-timeout 7200 --mem-per-cpu 10G --max-concurrent-jobs 60 --no-cache --no-wandb
# sbatch -J srb2-gt-709715 run.sh srbench2_full_eval.py --ground-truth --evolve-results runs/709715 --results-dir runs/709715/srbench2_ground_truth --n-runs 10 --seed 10000 --noise-levels 0 --max-evals 1000000000 --timeout 3600 --pysr-wall-limit 3900 --time-limit 01:15:00 --job-timeout 7200 --mem-per-cpu 10G --max-concurrent-jobs 60 --no-cache --no-wandb

# 9/2/26

# sbatch -J emp-paper-ft run.sh empbench_full_eval.py --evolve-results runs/147300 --output-dir runs/147300/empiricalbench_paper/evolved --n-runs 5 --seed 10000 --timeout 3600 --pysr-wall-limit 3900 --time-limit 01:15:00 --job-timeout 7200 --cpus-per-task 8 --mem-per-cpu 2G --max-concurrent-jobs 45 --no-cache

# LaSR ground-truth SRBench subset: 20 equations x noise 0.001 x 1 seed.
# Estimated API cost: $8-$33; estimated raw LLM logs: 1-2 GB.
# python evaluate_lasr_srbench.py plan --split-file splits/lasr_20.txt --noise-levels 0.001
# python evaluate_lasr_srbench.py submit --split-file splits/lasr_20.txt --noise-levels 0.001 --output-dir runs/lasr_srbench_nemo_noise0p001_20tasks --max-concurrent 20

# LaSR ground-truth SRBench remainder: 113 equations x noise 0.001 x 1 seed.
# Estimated API cost: $46-$185; estimated raw LLM logs: 3-11 GB.
# python evaluate_lasr_srbench.py plan --split-file splits/lasr_remaining_113.txt --noise-levels 0.001
# python evaluate_lasr_srbench.py submit --split-file splits/lasr_remaining_113.txt --noise-levels 0.001 --output-dir runs/lasr_srbench_nemo_noise0p001_remaining113 --max-concurrent 32

# sbatch -J hpo-709715-barely run.sh hpo_pysr.py --baseline runs/709715 --n-trials 300 --n-runs 3 --n-parallel 20 --fitness-metric gt --split splits/barely_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt

# sbatch -J 20m-ft-709715 run.sh evolve_pysr.py --operator-type all --baseline runs/709715 --generations 4 --population 10 --offspring 10 --n-runs 3 --fitness-metric gt --population-type task --reeval topk --reeval-topk 2 --n-reevals 10 --models best2 --domain mips --split splits/srbench_top_half_20min.txt --val-split splits/barely_unsolvable_val2.txt --val-n-runs 2 --identify-topk 1 --max-time-in-seconds 1200 --pysr-wall-limit 1800 --val-pysr-timeout 1200 --val-pysr-wall-limit 1800 --time-limit 00:35:00 --job-timeout 3600 --random-target-noise
# MIPS evolution on ten hard relations plus five seed-42 sampled easy relations.
# MIPS_ARTIFACT_SPLIT="splits/mips_sr_targets_plus_refined.txt"
# MIPS_EVOLVE_SPLIT="splits/mips_hard10_easy5.txt"
# MIPS_EVOLVE_ROOT="$(pwd)/outputs/mips_evolution_51_artifacts"
# python scripts/prepare_mips_evolution_overlay.py --split "$MIPS_ARTIFACT_SPLIT" --output-root "$MIPS_EVOLVE_ROOT"
# sbatch --partition=default_partition --time=3-00:00:00 --cpus-per-task=1 --mem=8G --job-name=mips-evolve-hard15 --export=ALL,MIPS_TRANSITION_ROOT="$MIPS_EVOLVE_ROOT" run.sh evolve_pysr.py --domain mips --operator-type all --baseline runs/709715 --generations 5 --population 5 --offspring 5 --n-runs 2 --seed 42 --fitness-metric gt --population-type task --reeval topk --n-reevals 3 --reeval-topk 1 --identify-topk 0 --exec-feedback-n 3 --exec-feedback-prob 0.5 --models best2 --split "$MIPS_EVOLVE_SPLIT" --val-split "" --val-n-runs 2 --final-eval-runs 10 --max-samples 1000 --max-time-in-seconds 1200 --pysr-wall-limit 1800 --partition default_partition --max-concurrent-jobs 300 --time-limit 00:35:00 --mem-per-cpu 8G --job-timeout 7200 --no-random-target-noise

# Paper-protocol EmpiricalBench rerun: all rows, paper search space, float64,
# eight processes, five seeds, and 60 minutes of search per fit. Baseline uses
# L1; evolved 709715 keeps its custom loss. Prepared only, not submitted.
# sbatch -J emp-paper-base run.sh empbench_full_eval.py --output-dir runs/709715/empiricalbench_paper/baseline --n-runs 5 --seed 10000 --timeout 3600 --pysr-wall-limit 3900 --time-limit 01:15:00 --job-timeout 7200 --cpus-per-task 8 --mem-per-cpu 2G --max-concurrent-jobs 45 --no-cache
# sbatch -J emp-paper-709715 run.sh empbench_full_eval.py --evolve-results runs/709715 --output-dir runs/709715/empiricalbench_paper/evolved --n-runs 5 --seed 10000 --timeout 3600 --pysr-wall-limit 3900 --time-limit 01:15:00 --job-timeout 7200 --cpus-per-task 8 --mem-per-cpu 2G --max-concurrent-jobs 45 --no-cache

# 9/1/26

# sbatch --dependency=afterany:107098 -J 20m-ft-709715-medium run.sh evolve_pysr.py --operator-type all --baseline runs/709715 --generations 10 --population 10 --offspring 10 --n-runs 1 --fitness-metric gt --population-type task --reeval topk --reeval-topk 2 --n-reevals 3 --models best2 --split splits/medium_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt --val-n-runs 1 --identify-topk 2 --max-time-in-seconds 1200 --pysr-wall-limit 1800 --val-pysr-timeout 1200 --val-pysr-wall-limit 1800 --time-limit 00:35:00 --job-timeout 3600

# sbatch -J ablate-709715 --dependency=afterany:103977 run.sh scripts/evaluate_operator_ablation.py --bundle-jl runs/709715/best_bundles/best_gen43.jl --splits splits/barely_unsolvable.txt splits/barely_unsolvable_val2.txt --n-runs 10 --seed 192 --max-samples 1000 --max-evals 1000000 --timeout 500 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 300 --time-limit 00:15:00 --mem-per-cpu 8G --job-timeout 14400 --no-cache --output-dir runs/709715/operator_ablation_gen43

# All nine EmpiricalBench tasks, five paired seeds. Each driver creates and
# collects its own 45-task array; each fit searches for one hour with no eval cap.
# sbatch -J emp-base run.sh empbench_full_eval.py --output-dir runs/709715/empiricalbench_comparison/baseline --n-runs 5 --seed 10000 --timeout 3600 --pysr-wall-limit 3900 --time-limit 01:15:00 --job-timeout 7200 --mem-per-cpu 8G --max-concurrent-jobs 45 --no-cache
# sbatch -J emp-709715 run.sh empbench_full_eval.py --evolve-results runs/709715 --output-dir runs/709715/empiricalbench_comparison/evolved --n-runs 5 --seed 10000 --timeout 3600 --pysr-wall-limit 3900 --time-limit 01:15:00 --job-timeout 7200 --mem-per-cpu 8G --max-concurrent-jobs 45 --no-cache

# sbatch -J r2-bb-train run.sh evolve_pysr.py --operator-type all --generations 30 --simplify-cooldown 5 --population 10 --offspring 10 --n-runs 3 --fitness-metric r2 --population-type task --reeval population --n-reevals 10 --models best2 --split splits/bb_train.txt --val-split splits/bb_val.txt --test-split splits/bb_test.txt

# evolve_after_hpo=$(sbatch --parsable -J evolve-after-hpo run.sh evolve_pysr.py --operator-type all --baseline outputs/hpo_pysr_20260727_172105_644009 --generations 30 --population 10 --offspring 10 --n-runs 3 --reeval population --n-reevals 10 --models best2)
# hpo_evolved_base=$(sbatch --parsable -J hpo-709715 run.sh hpo_pysr.py --baseline runs/709715 --n-trials 300 --n-runs 3 --n-parallel 20 --fitness-metric gt)


# 8/31
# Paired comparison on the exact run-709716 synthetic manifests and data seeds:
# official noisy Boolformer (10 sampled formulas), base PySR, and evolved PySR.
# The evolved results already exist; the final dependent job only aggregates.
# Submitted as base=983618, official=984175, report=984176. The first official
# attempt (983619) failed during dependency bootstrap; report 983620 was canceled.
# BOOLFORMER_COMPARE="runs/709716/method_comparison"
# mkdir -p "$BOOLFORMER_COMPARE"
# boolformer_base=983618
# boolformer_base=$(sbatch --parsable --partition=default_partition --time=08:00:00 --cpus-per-task=1 --mem=8G --job-name=bf-base-pysr run.sh evaluate_new_pysr.py --domain boolformer --fitness-metric gt-acc --splits splits/boolformer_noisy_stratified_train.txt splits/boolformer_noisy_stratified_val.txt splits/boolformer_noisy_test.txt --n-runs 10 --seed 192 --max-samples 1000 --partition default_partition --max-concurrent-jobs 300 --time-limit 01:00:00 --mem-per-cpu 8G --pysr-wall-limit 2400 --job-timeout 14400 --no-cache --output-dir "$BOOLFORMER_COMPARE/base_pysr")
# boolformer_official=$(sbatch --parsable --partition=default_partition --time=08:00:00 --cpus-per-task=4 --mem=32G --gres=gpu:1 --job-name=bf-official run.sh scripts/evaluate_official_boolformer.py --splits splits/boolformer_noisy_stratified_train.txt splits/boolformer_noisy_stratified_val.txt splits/boolformer_noisy_test.txt --n-runs 10 --seed 192 --beam-size 10 --output-dir "$BOOLFORMER_COMPARE/official_boolformer")
# boolformer_report=$(sbatch --parsable --dependency=afterok:"$boolformer_base":"$boolformer_official" --partition=default_partition --time=00:15:00 --cpus-per-task=1 --mem=4G --job-name=bf-compare-report run.sh scripts/report_boolformer_comparison.py --official "$BOOLFORMER_COMPARE/official_boolformer/results.json" --base "$BOOLFORMER_COMPARE/base_pysr/eval_summary.json" --evolved runs/709716/final_eval_summary.json --output-json "$BOOLFORMER_COMPARE/comparison.json" --output-md "$BOOLFORMER_COMPARE/README.md")
# echo "Submitted Boolformer comparison: base=$boolformer_base official=$boolformer_official report=$boolformer_report"

# Retry after pinning the old PMLB API imported by Boolformer 0.1.9.
# Submitted as official=16323 and report=16326; base=983618 was already complete.
# boolformer_base=983618
# boolformer_official=$(sbatch --parsable --partition=default_partition --time=08:00:00 --cpus-per-task=4 --mem=32G --gres=gpu:1 --job-name=bf-official run.sh scripts/evaluate_official_boolformer.py --splits splits/boolformer_noisy_stratified_train.txt splits/boolformer_noisy_stratified_val.txt splits/boolformer_noisy_test.txt --n-runs 10 --seed 192 --beam-size 10 --output-dir "$BOOLFORMER_COMPARE/official_boolformer")
# boolformer_official=16323
# boolformer_report=$(sbatch --parsable --dependency=afterok:"$boolformer_official" --partition=default_partition --time=00:15:00 --cpus-per-task=1 --mem=4G --job-name=bf-compare-report run.sh scripts/report_boolformer_comparison.py --official "$BOOLFORMER_COMPARE/official_boolformer/results.json" --base "$BOOLFORMER_COMPARE/base_pysr/eval_summary.json" --evolved runs/709716/final_eval_summary.json --output-json "$BOOLFORMER_COMPARE/comparison.json" --output-md "$BOOLFORMER_COMPARE/README.md")
# echo "Retried Boolformer comparison: base=$boolformer_base official=$boolformer_official report=$boolformer_report"

# Retry with explicit paths after the prior shell variable was commented out.
# Submitted as official=17562 and report=17563.
# boolformer_official=$(sbatch --parsable --partition=default_partition --time=08:00:00 --cpus-per-task=4 --mem=32G --gres=gpu:1 --job-name=bf-official run.sh scripts/evaluate_official_boolformer.py --splits splits/boolformer_noisy_stratified_train.txt splits/boolformer_noisy_stratified_val.txt splits/boolformer_noisy_test.txt --n-runs 10 --seed 192 --beam-size 10 --output-dir /home/sca63/meta_sr/runs/709716/method_comparison/official_boolformer)
# boolformer_report=$(sbatch --parsable --dependency=afterok:"$boolformer_official" --partition=default_partition --time=00:15:00 --cpus-per-task=1 --mem=4G --job-name=bf-compare-report run.sh scripts/report_boolformer_comparison.py --official /home/sca63/meta_sr/runs/709716/method_comparison/official_boolformer/results.json --base /home/sca63/meta_sr/runs/709716/method_comparison/base_pysr/eval_summary.json --evolved /home/sca63/meta_sr/runs/709716/final_eval_summary.json --output-json /home/sca63/meta_sr/runs/709716/method_comparison/comparison.json --output-md /home/sca63/meta_sr/runs/709716/method_comparison/README.md)
# echo "Retried Boolformer comparison: official=$boolformer_official report=$boolformer_report"

# sbatch -J gt-task-srb run.sh srbench_full_eval.py --evolve-results runs/709715 --ground-truth --black-box --max-evals 1000000 --timeout 0 --pysr-wall-limit 900
# sbatch --export=ALL,MIPS_TRANSITION_ROOT="$(pwd)/outputs/mips_evolution_51_artifacts" -J mips-base-10 run.sh evaluate_new_pysr.py --domain mips --fitness-metric gt --splits splits/mips_sr_targets_plus_refined.txt --n-runs 10 --seed 192 --max-samples 1000 --max-evals 1000000 --timeout 500 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 300 --time-limit 00:15:00 --mem-per-cpu 8G --job-timeout 1800 --no-cache --output-dir runs/709714/final_eval_baseline_10seed
# sbatch --export=ALL,MIPS_TRANSITION_ROOT="$(pwd)/outputs/mips_evolution_51_artifacts" -J mips-709715-10 run.sh evaluate_new_pysr.py --evolve-results runs/709715 --domain mips --fitness-metric gt --splits splits/mips_sr_targets_plus_refined.txt --n-runs 10 --seed 192 --max-samples 1000 --max-evals 1000000 --timeout 500 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 300 --time-limit 00:15:00 --mem-per-cpu 8G --job-timeout 1800 --no-cache --output-dir runs/709715/final_eval_mips_10seed
# sbatch --export=ALL,MIPS_TRANSITION_ROOT="$(pwd)/outputs/mips_evolution_51_artifacts" -J mips-709715-native run.sh evaluate_new_pysr.py --evolve-results runs/709715 --domain mips --use-domain-defaults --fitness-metric gt --splits splits/mips_sr_targets_plus_refined.txt --n-runs 10 --seed 192 --max-samples 1000 --max-evals 1000000 --timeout 500 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 300 --time-limit 00:15:00 --mem-per-cpu 8G --job-timeout 1800 --no-cache --output-dir runs/709715/final_eval_mips_native_10seed

# new mips run
# MIPS_EVOLVE_SPLIT="splits/mips_sr_targets_plus_refined.txt"
# MIPS_EVOLVE_ROOT="$(pwd)/outputs/mips_evolution_51_artifacts"
# python scripts/prepare_mips_evolution_overlay.py --split "$MIPS_EVOLVE_SPLIT" --output-root "$MIPS_EVOLVE_ROOT"
# chain_b=$(sbatch --parsable --dependency=afterany:950928 --partition=default_partition --time=3-00:00:00 --cpus-per-task=1 --mem=8G --job-name=mips-evolve-51 --export=ALL,MIPS_TRANSITION_ROOT="$MIPS_EVOLVE_ROOT" run.sh evolve_pysr.py --domain mips --operator-type all --baseline runs/709715 --generations 25 --simplify-cooldown 5 --population 10 --offspring 10 --n-runs 3 --seed 42 --fitness-metric gt --population-type task --reeval population --n-reevals 10 --identify-topk 0 --exec-feedback-n 3 --exec-feedback-prob 0.5 --models best2 --split "$MIPS_EVOLVE_SPLIT" --val-split "" --final-eval-runs 10 --max-samples 1000 --max-evals 1000000 --timeout 500 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 300 --time-limit 00:15:00 --mem-per-cpu 8G --job-timeout 14400 --no-random-target-noise)

# Three-seed, one-hour-per-fit MIPS comparison: baseline -> MIPS-evolved -> SRBench-evolved.
# mips_hourly=$(sbatch --parsable --partition=default_partition --time=05:00:00 --cpus-per-task=1 --mem=8G --job-name=mips-1h-base --export=ALL,MIPS_TRANSITION_ROOT="$(pwd)/outputs/mips_evolution_51_artifacts" run.sh evaluate_new_pysr.py --domain mips --fitness-metric gt --splits splits/mips_sr_targets_plus_refined.txt --n-runs 3 --seed 192 --max-samples 1000 --wall-clock-only --timeout 3600 --pysr-wall-limit 3900 --partition default_partition --max-concurrent-jobs 153 --time-limit 01:20:00 --mem-per-cpu 8G --job-timeout 14400 --no-cache --output-dir runs/709714/final_eval_baseline_3seed_1h)
# mips_hourly=$(sbatch --parsable --dependency=afterany:"$mips_hourly" --partition=default_partition --time=05:00:00 --cpus-per-task=1 --mem=8G --job-name=mips-1h-709714 --export=ALL,MIPS_TRANSITION_ROOT="$(pwd)/outputs/mips_evolution_51_artifacts" run.sh evaluate_new_pysr.py --evolve-results runs/709714 --domain mips --fitness-metric gt --splits splits/mips_sr_targets_plus_refined.txt --n-runs 3 --seed 192 --max-samples 1000 --wall-clock-only --timeout 3600 --pysr-wall-limit 3900 --partition default_partition --max-concurrent-jobs 153 --time-limit 01:20:00 --mem-per-cpu 8G --job-timeout 14400 --no-cache --output-dir runs/709714/final_eval_mips_3seed_1h)
# mips_hourly=$(sbatch --parsable --dependency=afterany:"$mips_hourly" --partition=default_partition --time=05:00:00 --cpus-per-task=1 --mem=8G --job-name=mips-1h-709715 --export=ALL,MIPS_TRANSITION_ROOT="$(pwd)/outputs/mips_evolution_51_artifacts" run.sh evaluate_new_pysr.py --evolve-results runs/709715 --domain mips --use-domain-defaults --fitness-metric gt --splits splits/mips_sr_targets_plus_refined.txt --n-runs 3 --seed 192 --max-samples 1000 --wall-clock-only --timeout 3600 --pysr-wall-limit 3900 --partition default_partition --max-concurrent-jobs 153 --time-limit 01:20:00 --mem-per-cpu 8G --job-timeout 14400 --no-cache --output-dir runs/709715/final_eval_mips_native_3seed_1h)
#

# 8/28 — Finish the three incomplete 1M SRBench black-box columns shown by
# inspect_srbench_results.py --official. Successful trials are cache hits, so
# these black-box-only reruns should execute just the missing/failed trials.
# Give every fit up to 9h soft / 10h hard, each array task 12h, and each driver
# two days so ten retry rounds have ample time. These are intentionally not
# submitted automatically; uncomment the three sbatch lines when ready.
# sbatch --time=2-00:00:00 -J bb-retry-hpo300-gt run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260824_180547_120309 --black-box --black-box-timeout 32400 --black-box-wall-limit 36000 --time-limit 12:00:00 --job-timeout 43200 --max-retries 2
# sbatch --time=2-00:00:00 -J bb-retry-hpo300-gtr2 run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260824_190637_506162 --black-box --black-box-timeout 32400 --black-box-wall-limit 36000 --time-limit 12:00:00 --job-timeout 43200 --max-retries 2
# sbatch --time=2-00:00:00 -J bb-retry-pysrpp-r2 run.sh srbench_full_eval.py --evolve-results runs/120458 --black-box --black-box-timeout 32400 --black-box-wall-limit 36000 --time-limit 12:00:00 --job-timeout 43200 --max-retries 2

# 8/28
# sbatch -J hpo300-gt-1e7-srb run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260824_180547_120309 --ground-truth --max-evals 10000000 --timeout 0 --pysr-wall-limit 900

# 8/27
# chain_a=$(sbatch --parsable -J neuron-top1-uninformative run.sh evolve_pysr.py --domain neuron --uninformative-prompts --operator-type all --generations 15 --simplify-cooldown 5 --population 10 --offspring 10 --n-runs 3 --fitness-metric gt --reeval population --n-reevals 10 --models medium2 --max-evals 1000000 --max-samples 1024 --population-type topk --identify-topk 0 --exec-feedback-n 0 --neuron-full-eval --neuron-eval-runs 5 --neuron-eval-seed 10000 --neuron-eval-max-evals 1000000 --split splits/neuron_first1.txt --val-split "" --seed 0)
# chain_a=$(sbatch --dependency=afterany:$chain_a --parsable -J neuron-top2-uninformative run.sh evolve_pysr.py --domain neuron --uninformative-prompts --operator-type all --generations 15 --simplify-cooldown 5 --population 10 --offspring 10 --n-runs 3 --fitness-metric gt --reeval population --n-reevals 10 --models medium2 --max-evals 1000000 --max-samples 1024 --population-type topk --identify-topk 0 --exec-feedback-n 0 --neuron-full-eval --neuron-eval-runs 5 --neuron-eval-seed 10000 --neuron-eval-max-evals 1000000 --split splits/neuron_first2.txt --val-split "" --seed 0)
# chain_a=$(sbatch --dependency=afterany:$chain_a --parsable -J neuron-top3-uninformative run.sh evolve_pysr.py --domain neuron --uninformative-prompts --operator-type all --generations 15 --simplify-cooldown 5 --population 10 --offspring 10 --n-runs 3 --fitness-metric gt --reeval population --n-reevals 10 --models medium2 --max-evals 1000000 --max-samples 1024 --population-type topk --identify-topk 0 --exec-feedback-n 0 --neuron-full-eval --neuron-eval-runs 5 --neuron-eval-seed 10000 --neuron-eval-max-evals 1000000 --split splits/neuron_first3.txt --val-split "" --seed 0)

# 8/27
# relations plus the 17 LR-unsolved, deterministic refined-state relations.
# This is a 51-relation train-only run; no validation split or reevaluation.
# MIPS_EVOLVE_SPLIT="splits/mips_sr_targets_plus_refined.txt"
# MIPS_EVOLVE_ROOT="$(pwd)/outputs/mips_evolution_51_artifacts"
# python scripts/prepare_mips_evolution_overlay.py --split "$MIPS_EVOLVE_SPLIT" --output-root "$MIPS_EVOLVE_ROOT"
# chain_b=$(sbatch --parsable --partition=default_partition --time=2-00:00:00 --cpus-per-task=1 --mem=8G --job-name=mips-evolve-51 --export=ALL,MIPS_TRANSITION_ROOT="$MIPS_EVOLVE_ROOT" run.sh evolve_pysr.py --domain mips --operator-type all --generations 20 --population 10 --offspring 10 --n-runs 3 --seed 42 --fitness-metric gt --population-type task --reeval none --identify-topk 0 --exec-feedback-n 3 --exec-feedback-prob 0.5 --models best2 --split "$MIPS_EVOLVE_SPLIT" --val-split "" --final-eval-runs 10 --max-samples 1000 --max-evals 1000000 --timeout 500 --pysr-wall-limit 600 --partition default_partition --max-concurrent-jobs 300 --time-limit 00:15:00 --mem-per-cpu 8G --job-timeout 1800 --no-random-target-noise)

# chain_b=$(sbatch --parsable --dependency=afterany:$chain_b -J gt-task run.sh evolve_pysr.py --operator-type all --population-type task --generations 45 --simplify-cooldown 15 --population 10 --offspring 10 --n-runs 3 --reeval population --n-reevals 10 --models best2)
# chain_b=$(sbatch --parsable --dependency=afterany:$chain_b -J boolformer-stratified run.sh evolve_pysr.py --domain boolformer --operator-type all --generations 10 --population 10 --offspring 10 --n-runs 3 --fitness-metric gt-acc --reeval population --n-reevals 10 --models best2 --population-type topk --identify-topk 0 --exec-feedback-n 0 --partition default_partition --max-concurrent-jobs 300 --time-limit 01:00:00 --mem-per-cpu 8G --pysr-wall-limit 2400 --job-timeout 14400 --split splits/boolformer_noisy_stratified_train.txt --val-split splits/boolformer_noisy_stratified_val.txt --val-n-runs 3 --test-split splits/boolformer_noisy_test.txt --extra-test-split splits/pmlb_classification.txt --final-eval-runs 10 --seed 0)




# 8/26 10m max evals for HPO GT 300 trial job
# Disable the inherited 300s soft timeout and use 5x the standard hard walls
# (ground truth: 600s -> 3000s; black box: 1800s -> 9000s).
# sbatch --dependency=afterany:680849 -J hpo300-gt-1e7-srb run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260824_180547_120309 --ground-truth --black-box --max-evals 10000000 --timeout 0 --pysr-wall-limit 900 --black-box-wall-limit 9000

# 8/25 — Boolformer smoke test (job 610439 completed successfully).
# sbatch -J boolformer-smoke run.sh evolve_pysr.py --domain boolformer --operator-type all --generations 2 --population 3 --offspring 2 --n-runs 1 --fitness-metric gt-acc --reeval none --models cheap --llm-max-workers 2 --population-type topk --identify-topk 0 --exec-feedback-n 0 --partition default_partition --max-concurrent-jobs 10 --time-limit 00:10:00 --mem-per-cpu 8G --pysr-wall-limit 300 --job-timeout 1200 --val-pysr-wall-limit 300 --val-pysr-timeout 240 --split splits/boolformer_noisy_smoke_train.txt --val-split splits/boolformer_noisy_smoke_val.txt --val-n-runs 1 --test-split splits/boolformer_noisy_smoke_test.txt --extra-test-split splits/pmlb_classification_smoke.txt --final-eval-runs 1 --seed 0

# Full noisy Boolformer evolution (REVIEW BEFORE SUBMITTING). Validation is
# monitoring-only; the 100 synthetic targets and PMLB are final-eval-only.
# sbatch -J boolformer-noisy run.sh evolve_pysr.py --domain boolformer --operator-type all --generations 30 --simplify-cooldown 5 --population 10 --offspring 10 --n-runs 3 --fitness-metric gt-acc --reeval population --n-reevals 10 --models medium2 --population-type topk --identify-topk 0 --exec-feedback-n 0 --partition default_partition --max-concurrent-jobs 300 --time-limit 01:00:00 --mem-per-cpu 8G --pysr-wall-limit 2400 --job-timeout 14400 --split splits/boolformer_noisy_train.txt --val-split splits/boolformer_noisy_val.txt --val-n-runs 3 --test-split splits/boolformer_noisy_test.txt --extra-test-split splits/pmlb_classification.txt --final-eval-runs 10 --seed 0


# 8/25 — Full 62-task MIPS raw-checkpoint reproduction.
# MIPS_OUTPUT="outputs/mips_reproduction_all"
# /home/sca63/.conda/envs/meta_sr/bin/python scripts/reproduce_mips_all.py prepare --output-dir "$MIPS_OUTPUT"
# mips_array=$(sbatch --parsable --array=0-61%12 --cpus-per-task=1 --mem=8G --time=01:10:00 --partition=default_partition --job-name=mips-all --output="$MIPS_OUTPUT/slurm/%A_%a.out" --error="$MIPS_OUTPUT/slurm/%A_%a.err" run.sh scripts/reproduce_mips_all.py worker --task-index-env --timeout-seconds 3600 --output-dir "$MIPS_OUTPUT")
# mips_aggregate=$(sbatch --parsable --dependency=afterany:"$mips_array" --cpus-per-task=1 --mem=4G --time=00:15:00 --partition=default_partition --job-name=mips-aggregate --output="$MIPS_OUTPUT/slurm/aggregate_%j.out" --error="$MIPS_OUTPUT/slurm/aggregate_%j.err" run.sh scripts/reproduce_mips_all.py aggregate --output-dir "$MIPS_OUTPUT")
# echo "Submitted MIPS array $mips_array and aggregate $mips_aggregate"

# 8/26 — Repaired base PySR on 34 scalar relations: the three reproduced SR
# successes plus the ten deterministic unsolved candidates. All selected rows
# (up to 1,000) are used for search/scoring, then exact hits are checked on the
# uncapped relation. Ten seeds and up to one hour of search per scalar fit.
# Results: outputs/mips_pysr_baseline_1h_full13_seed42/eval_summary.json
# sbatch -J mips-pysr-full13 run.sh evaluate_new_pysr.py --domain mips --fitness-metric gt-acc --splits splits/mips_sr_targets.txt --n-runs 10 --seed 42 --max-samples 1000 --wall-clock-only --timeout 3600 --pysr-wall-limit 3900 --partition default_partition --max-concurrent-jobs 34 --time-limit 01:20:00 --mem-per-cpu 8G --job-timeout 14400 --no-cache --output-dir outputs/mips_pysr_baseline_1h_full13_seed42

# 8/27 — Corrected 13-task rerun with 1e6 evaluations per scalar/seed fit.
# MIPS_13_1M="outputs/mips_pysr_baseline_1e6_full13_seed42"
# mkdir -p "$MIPS_13_1M/slurm"
# mips_13_1m=$(sbatch --parsable --cpus-per-task=1 --mem=8G --time=04:30:00 --partition=default_partition --job-name=mips-13-1m --output="$MIPS_13_1M/slurm/driver_%j.out" --error="$MIPS_13_1M/slurm/driver_%j.err" run.sh evaluate_new_pysr.py --domain mips --fitness-metric gt-acc --splits splits/mips_sr_targets.txt --n-runs 10 --seed 42 --max-samples 1000 --max-evals 1000000 --timeout 3600 --pysr-wall-limit 3900 --partition default_partition --max-concurrent-jobs 34 --time-limit 01:20:00 --mem-per-cpu 8G --job-timeout 14400 --no-cache --output-dir "$MIPS_13_1M")
# mips_13_1m_analysis=$(sbatch --parsable --dependency=afterany:"$mips_13_1m" --cpus-per-task=1 --mem=4G --time=00:10:00 --partition=default_partition --job-name=mips-13-1m-final --output="$MIPS_13_1M/slurm/final_%j.out" --error="$MIPS_13_1M/slurm/final_%j.err" run.sh scripts/analyze_mips_pysr_baseline.py --eval-dir "$MIPS_13_1M/slurm_pysr/eval_0000" --json-output "$MIPS_13_1M/corrected_summary.json" --markdown-output "$MIPS_13_1M/README.md")
# echo "Submitted 13-task 1e6-eval driver $mips_13_1m and analysis $mips_13_1m_analysis"

# 8/26 — Diagnose whether finer MIPS integer lattices remove the observed
# representation conflicts in all 17 affected tasks. The local 800k-row pilot
# took 52s total (29s upstream data/encoding + 22s for eight scaled lattices).
# The full sweep tests both scaled and coarse+residual states from unit through
# float32-mantissa resolution. Each array element has a one-hour hard limit.
# REFINE_OUTPUT="outputs/mips_lattice_refinement"
# mkdir -p "$REFINE_OUTPUT/slurm"
# refine_array=$(sbatch --parsable --array=0-16%17 --cpus-per-task=1 --mem=16G --time=01:00:00 --partition=default_partition --job-name=mips-refine --output="$REFINE_OUTPUT/slurm/%A_%a.out" --error="$REFINE_OUTPUT/slurm/%A_%a.err" run.sh scripts/mips_lattice_refinement.py task --task-index-env --timeout 2700 --output-dir "$REFINE_OUTPUT")
# refine_aggregate=$(sbatch --parsable --dependency=afterany:"$refine_array" --cpus-per-task=1 --mem=4G --time=00:10:00 --partition=default_partition --job-name=mips-ref-sum --output="$REFINE_OUTPUT/slurm/aggregate_%j.out" --error="$REFINE_OUTPUT/slurm/aggregate_%j.err" run.sh scripts/mips_lattice_refinement.py summarize --output-dir "$REFINE_OUTPUT")
# echo "Submitted MIPS refinement array $refine_array and aggregate $refine_aggregate"

# 8/27 — LR-first PySR evaluation on the six compact refined-state candidates.
# Phase 1 builds train/held-out artifacts with one consistent encoder, applies
# the authors' first-1,000-row rounded LR, and creates the LR-failure split.
# Phase 2 runs ten one-hour base-PySR seeds on every LR-unsolved component.
# REFINED_ARTIFACTS="outputs/mips_refined_six_artifacts"
# REFINED_PYSR="outputs/mips_refined_six_pysr_seed42"
# mkdir -p "$REFINED_ARTIFACTS/slurm" "$REFINED_PYSR/slurm"
# refined_build=$(sbatch --parsable --array=0-5%6 --cpus-per-task=1 --mem=12G --time=00:20:00 --partition=default_partition --job-name=mips-ref-build --output="$REFINED_ARTIFACTS/slurm/%A_%a.out" --error="$REFINED_ARTIFACTS/slurm/%A_%a.err" run.sh scripts/mips_refined_sr_artifacts.py build-task --task-index-env --timeout 900 --output-dir "$REFINED_ARTIFACTS")
# refined_summary=$(sbatch --parsable --dependency=afterany:"$refined_build" --cpus-per-task=1 --mem=4G --time=00:10:00 --partition=default_partition --job-name=mips-ref-lr --output="$REFINED_ARTIFACTS/slurm/aggregate_%j.out" --error="$REFINED_ARTIFACTS/slurm/aggregate_%j.err" run.sh scripts/mips_refined_sr_artifacts.py summarize --output-dir "$REFINED_ARTIFACTS")
# refined_train_root="$(pwd)/$REFINED_ARTIFACTS/train"
# refined_pysr=$(sbatch --parsable --dependency=afterok:"$refined_summary" --export=ALL,MIPS_TRANSITION_ROOT="$refined_train_root" --cpus-per-task=1 --mem=8G --time=04:30:00 --partition=default_partition --job-name=mips-ref-pysr --output="$REFINED_PYSR/slurm/driver_%j.out" --error="$REFINED_PYSR/slurm/driver_%j.err" run.sh evaluate_new_pysr.py --domain mips --fitness-metric gt-acc --splits "$REFINED_ARTIFACTS/pysr_components.txt" --n-runs 10 --seed 42 --max-samples 1000 --wall-clock-only --timeout 3600 --pysr-wall-limit 3900 --partition default_partition --max-concurrent-jobs 17 --time-limit 01:20:00 --mem-per-cpu 8G --job-timeout 14400 --no-cache --output-dir "$REFINED_PYSR")
# echo "Submitted refined build $refined_build, LR summary $refined_summary, PySR driver $refined_pysr"

# 8/27 — Corrected refined-state baseline: 1e6 evaluations per scalar/seed fit.
# The one-hour PySR timeout remains only as an emergency guard; max_evals is active.
# REFINED_PYSR_1M="outputs/mips_refined_six_pysr_1e6_seed42"
# mkdir -p "$REFINED_PYSR_1M/slurm"
# refined_pysr_1m=$(sbatch --parsable --export=ALL,MIPS_TRANSITION_ROOT="$(pwd)/outputs/mips_refined_six_artifacts/train" --cpus-per-task=1 --mem=8G --time=04:30:00 --partition=default_partition --job-name=mips-ref-1m --output="$REFINED_PYSR_1M/slurm/driver_%j.out" --error="$REFINED_PYSR_1M/slurm/driver_%j.err" run.sh evaluate_new_pysr.py --domain mips --fitness-metric gt-acc --splits outputs/mips_refined_six_artifacts/pysr_components.txt --n-runs 10 --seed 42 --max-samples 1000 --max-evals 1000000 --timeout 3600 --pysr-wall-limit 3900 --partition default_partition --max-concurrent-jobs 17 --time-limit 01:20:00 --mem-per-cpu 8G --job-timeout 14400 --no-cache --output-dir "$REFINED_PYSR_1M")
# refined_pysr_1m_analysis=$(sbatch --parsable --dependency=afterany:"$refined_pysr_1m" --cpus-per-task=1 --mem=4G --time=00:10:00 --partition=default_partition --job-name=mips-ref-1m-final --output="$REFINED_PYSR_1M/slurm/final_%j.out" --error="$REFINED_PYSR_1M/slurm/final_%j.err" run.sh scripts/analyze_mips_refined_pysr.py --pysr-dir "$REFINED_PYSR_1M")
# echo "Submitted corrected 1e6-eval PySR driver $refined_pysr_1m and analysis $refined_pysr_1m_analysis"


# new simplification
# sbatch --dependency=afterany:593871 -J simp-538-new run.sh evolve_pysr.py --operator-type all --mutation-mode simplify --population-type complexity --generations 20 --population 10 --offspring 10 --n-runs 3 --models medium2 --continue-from runs/538190 --reeval population --n-reevals 10

# srbench full evaluation for the 300-trial HPO selections
# chain_a=$(sbatch --parsable -J srb-hpo300-gtr2 run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260824_190637_506162 --ground-truth --black-box --timeout 0)
# chain_a=$(sbatch --parsable --dependency=afterany:"$chain_a" -J srb-hpo300-r2 run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260824_183759_524347 --ground-truth --black-box --timeout 0)
# chain_a=$(sbatch --parsable --dependency=afterany:"$chain_a" -J srb-hpo300-gt run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260824_180547_120309 --ground-truth --black-box --timeout 0)

# python scripts/eval_simplify_candidates.py --run runs/252289

# 8/24
# Counterfactual 300-trial HPO selections. Each driver reuses trials 0-299 and
# the baseline from the corresponding 500-trial run, submits only the 10-way ×
# 10-seed finalist comparison, then automatically runs the standard 10-seed

# final evaluation on barely_unsolvable + val.
# chain_a=$(sbatch --parsable -J hpo300-gt run.sh hpo_pysr.py --reselect-from outputs/hpo_pysr_20260727_172105_644009 --n-trials 300 --n-runs 3 --n-runs-final 10 --final-topk 10 --n-parallel 20 --split splits/barely_unsolvable.txt --val-split splits/val.txt --fitness-metric gt --random-target-noise)
# chain_a=$(sbatch --parsable --dependency=afterany:$chain_a -J hpo300-r2 run.sh hpo_pysr.py --reselect-from outputs/hpo_pysr_20260727_172105_644046 --n-trials 300 --n-runs 3 --n-runs-final 10 --final-topk 10 --n-parallel 20 --split splits/barely_unsolvable.txt --val-split splits/val.txt --fitness-metric r2 --random-target-noise)
# chain_a=$(sbatch --parsable --dependency=afterany:$chain_a -J hpo300-gt-r2 run.sh hpo_pysr.py --reselect-from outputs/hpo_pysr_20260727_172105_644293 --n-trials 300 --n-runs 3 --n-runs-final 10 --final-topk 10 --n-parallel 20 --split splits/barely_unsolvable.txt --val-split splits/val.txt --fitness-metric gt-r2 --random-target-noise)

# sbatch -J neuron-eval-313196 run.sh neuron_full_eval.py --evolve-results runs/313196 --output-dir runs/313196/neuron_full_eval --n-runs 5 --seed 10000 --max-evals 1000000 --max-samples 1024 --partition default_partition --time-limit 00:15:00 --mem-per-cpu 8G --timeout 500 --pysr-wall-limit 600 --job-timeout 1800 --train-split splits/neuron_first1.txt --held-out-world h_sag --held-out-world na_fatigue --held-out-world ca_rebound --held-out-world d_type --held-out-world textbook_M
# sbatch -J boolean-eval-313197 run.sh boolean_eval.py --evolve-results runs/313197 --output-dir runs/313197/boolean_eval --n-runs 10 --seed 10000 --max-evals 1000000 --partition default_partition --max-concurrent-jobs 100 --time-limit 01:00:00 --mem-per-cpu 8G --timeout 1800 --pysr-wall-limit 2400 --job-timeout 14400 --train-split splits/boolean_train.txt

# chain_a=$(sbatch --parsable -J base-1e7-srb run.sh srbench_full_eval.py --black-box --ground-truth --max-evals 10000000)
# chain_a=$(sbatch --dependency=afterany:$chain_a --parsable -J gt-1e7-srb run.sh srbench_full_eval.py --black-box --ground-truth --max-evals 10000000 --evolve-results runs/538190)
# chain_a=$(sbatch --dependency=afterany:$chain_a --parsable -J hpo-gt-1e7-srb run.sh srbench_full_eval.py --black-box --ground-truth --max-evals 10000000 --hpo-results outputs/hpo_pysr_20260727_172105_644009)

# 8/20
# chain_a=$(sbatch --parsable -J srb-hpo-gt run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260727_172105_644009 --black-box --timeout 0)
# chain_a=$(sbatch --parsable -J neuron-top2 run.sh evolve_pysr.py --domain neuron --operator-type all --generations 15 --simplify-cooldown 5 --population 10 --offspring 10 --n-runs 3 --fitness-metric gt --reeval population --n-reevals 10 --models cheap2 --max-evals 1000000 --max-samples 1024 --population-type topk --identify-topk 0 --exec-feedback-n 0 --neuron-full-eval --neuron-eval-runs 5 --neuron-eval-seed 10000 --neuron-eval-max-evals 1000000 --split splits/neuron_first2.txt --val-split "" --seed 0)
# chain_b=$(sbatch --parsable -J neuron-top1 run.sh evolve_pysr.py --domain neuron --operator-type all --generations 15 --simplify-cooldown 5 --population 10 --offspring 10 --n-runs 3 --fitness-metric gt --reeval population --n-reevals 10 --models cheap2 --max-evals 1000000 --max-samples 1024 --population-type topk --identify-topk 0 --exec-feedback-n 0 --neuron-full-eval --neuron-eval-runs 5 --neuron-eval-seed 10000 --neuron-eval-max-evals 1000000 --split splits/neuron_first1.txt --val-split "" --seed 0)
# chain_b=$(sbatch --parsable -J neuron-top1-uninformative run.sh evolve_pysr.py --domain neuron --uninformative-prompts --operator-type all --generations 15 --simplify-cooldown 5 --population 10 --offspring 10 --n-runs 3 --fitness-metric gt --reeval population --n-reevals 10 --models cheap2 --max-evals 1000000 --max-samples 1024 --population-type topk --identify-topk 0 --exec-feedback-n 0 --neuron-full-eval --neuron-eval-runs 5 --neuron-eval-seed 10000 --neuron-eval-max-evals 1000000 --split splits/neuron_first1.txt --val-split "" --seed 0)
# chain_c=$(sbatch --parsable -J logic-evolve run.sh evolve_pysr.py --domain boolean --operator-type all --generations 20 --simplify-cooldown 5 --population 10 --offspring 10 --n-runs 3 --fitness-metric gt-acc --reeval population --n-reevals 10 --models cheap2 --population-type topk --identify-topk 0 --exec-feedback-n 0 --split splits/boolean_train.txt --val-split "" --seed 0)

# chain_a=$(sbatch --dependency=afterany:$chain_a --parsable -J r2-new-bb run.sh evolve_pysr.py --population-type topk --simplify-cooldown 5 --generations 30 --fitness-metric r2 --split splits/bb_train.txt --n-runs 3 --reeval population --n-reevals 10 --models cheap2 --population 10 --offspring 10)
# chain_b=$(sbatch --dependency=afterany:$chain_b --parsable -J r2-new run.sh evolve_pysr.py --population-type topk --simplify-cooldown 5 --generations 30 --fitness-metric r2 --n-runs 3 --reeval population --n-reevals 10 --models cheap2 --population 10 --offspring 10)
# chain_c=$(sbatch --dependency=afterany:$chain_c --parsable -J r2-gt-new run.sh evolve_pysr.py --population-type topk --simplify-cooldown 5 --generations 30 --fitness-metric r2-gt --n-runs 3 --reeval population --n-reevals 10 --models cheap2 --population 10 --offspring 10)
# chain_a=$(sbatch --dependency=afterany:$chain_a --parsable -J gt-new run.sh evolve_pysr.py --population-type topk --simplify-cooldown 5 --generations 30 --fitness-metric gt --n-runs 3 --reeval population --n-reevals 10 --models cheap2 --population 10 --offspring 10)

# chain_a=$(sbatch --dependency=afterany:$chain_a --parsable -J base-1e7-srb run.sh srbench_full_eval.py --black-box --ground-truth --max-evals 10000000)
# chain_a=$(sbatch --dependency=afterany:$chain_a --parsable -J gt-1e7-srb run.sh srbench_full_eval.py --black-box --ground-truth --max-evals 10000000 --evolve-results runs/538190)
# chain_a=$(sbatch --dependency=afterany:$chain_a --parsable -J hpo-gt-1e7-srb run.sh srbench_full_eval.py --black-box --ground-truth --max-evals 10000000 --hpo-results outputs/hpo_pysr_20260727_172105_644009)

# 8/19 evening
# sbatch -J logic-evolve run.sh evolve_pysr.py --domain boolean --operator-type all --generations 15 --simplify-cooldown 5 --population 10 --offspring 10 --n-runs 3 --fitness-metric gt-acc --reeval population --n-reevals 10 --models best --population-type topk --identify-topk 0 --exec-feedback-n 0 --split splits/boolean_train.txt --val-split "" --seed 0
# sbatch -J neuron-loocv1 run.sh evolve_pysr.py --domain neuron --operator-type all --generations 15 --simplify-cooldown 5 --population 10 --offspring 10 --n-runs 3 --fitness-metric gt --reeval population --n-reevals 10 --models best --max-evals 1000000 --max-samples 1024 --population-type topk --identify-topk 0 --exec-feedback-n 0 --neuron-full-eval --neuron-eval-runs 5 --neuron-eval-seed 10000 --neuron-eval-max-evals 1000000 --split splits/neuron_loocv1.txt --val-split "" --seed 0
# sbatch -J neuron-top1 run.sh evolve_pysr.py --domain neuron --operator-type all --generations 15 --simplify-cooldown 5 --population 10 --offspring 10 --n-runs 3 --fitness-metric gt --reeval population --n-reevals 10 --models best --max-evals 1000000 --max-samples 1024 --population-type topk --identify-topk 0 --exec-feedback-n 0 --neuron-full-eval --neuron-eval-runs 5 --neuron-eval-seed 10000 --neuron-eval-max-evals 1000000 --split splits/neuron_first1.txt --val-split "" --seed 0
# sbatch -J neuron-top2 run.sh evolve_pysr.py --domain neuron --operator-type all --generations 15 --simplify-cooldown 5 --population 10 --offspring 10 --n-runs 3 --fitness-metric gt --reeval population --n-reevals 10 --models best --max-evals 1000000 --max-samples 1024 --population-type topk --identify-topk 0 --exec-feedback-n 0 --neuron-full-eval --neuron-eval-runs 5 --neuron-eval-seed 10000 --neuron-eval-max-evals 1000000 --split splits/neuron_first2.txt --val-split "" --seed 0
# sbatch --dependency=afterany:290163 -J pysr-base2 run.sh srbench_full_eval.py --ground-truth --black-box --no-cache
# sbatch --dependency=afterany:290211 -J r2-new run.sh evolve_pysr.py --population-type topk --simplify-cooldown 5 --generations 30 --fitness-metric r2 --split splits/bb_train.txt --n-runs 3 --reeval population --n-reevals 10 --models best --population 10 --offspring 10

# 8/19
# sbatch -J simp-538 run.sh evolve_pysr.py --operator-type all --mutation-mode simplify --population-type complexity --generations 10 --population 10 --offspring 10 --n-runs 3 --models best --continue-from runs/538190 --reeval population --n-reevals 10
# srb_prev=$(sbatch --dependency=afterany:252289 --parsable -J neuron-loocv1 run.sh evolve_pysr.py --domain neuron --operator-type all --generations 15 --simplify-cooldown 5 --population 10 --offspring 10 --n-runs 3 --fitness-metric gt --reeval population --n-reevals 10 --models best --max-evals 1000000 --max-samples 1024 --population-type topk --identify-topk 0 --exec-feedback-n 0 --neuron-full-eval --neuron-eval-runs 5 --neuron-eval-seed 10000 --neuron-eval-max-evals 1000000 --split splits/neuron_loocv1.txt --val-split "" --seed 0)
# bool_prev=$(sbatch --dependency=afterany:$srb_prev --parsable -J logic-evolve run.sh evolve_pysr.py --domain boolean --operator-type all --generations 15 --simplify-cooldown 5 --population 10 --offspring 10 --n-runs 3 --fitness-metric gt-acc --reeval population --n-reevals 10 --models best --population-type topk --identify-topk 0 --exec-feedback-n 0 --split splits/boolean_train.txt --val-split "" --seed 0)

# try doing R2 evolution

# SRBench full evaluation for the completed FullSR run (ground truth + black box).
# sbatch --parsable -J srb-full-150812 run.sh srbench_full_eval.py --evolve-results runs/150812 --ground-truth --black-box
# sbatch --parsable -J srb-full-150812 run.sh srbench_full_eval.py --evolve-results runs/150815 --ground-truth --black-box

# 8/18
# sbatch -J simp-538 run.sh evolve_pysr.py --operator-type all --mutation-mode simplify --population-type complexity --generations 10 --population 10 --offspring 10 --n-runs 3 --models best --continue-from runs/538190 --reeval population --n-reevals 10

# NeuronBench LOOCV: each evolution job trains on five worlds and automatically
# evaluates its final bundle on all six worlds (5 fresh seeds, 1e6 evals).
# srb_prev=$(sbatch --parsable -J neuron-loocv1 run.sh evolve_pysr.py --domain neuron --operator-type all --generations 10 --population 10 --offspring 10 --n-runs 3 --fitness-metric gt --reeval population --n-reevals 10 --models best --max-evals 1000000 --max-samples 1024 --population-type topk --identify-topk 0 --exec-feedback-n 0 --partition default_partition --max-concurrent-jobs 100 --neuron-full-eval --neuron-eval-runs 5 --neuron-eval-seed 10000 --neuron-eval-max-evals 1000000 --split splits/neuron_loocv1.txt --val-split "" --seed 0)

# Base-PySR control: same all-world 5-seed, 1e6-eval evaluation protocol.
# sbatch --dependency=afterany:"$srb_prev" -J neuron-baseline run.sh neuron_full_eval.py --n-runs 5 --seed 10000 --max-evals 1000000 --max-samples 1024 --partition default_partition --max-concurrent-jobs 100

# LogicBench (Boolean synthesis):
# bool_prev=$(sbatch --dependency=afterany:190177 --parsable -J logic-evolve run.sh evolve_pysr.py --domain boolean --operator-type all --generations 10 --population 10 --offspring 10 --n-runs 3 --fitness-metric gt-acc --reeval population --n-reevals 10 --models best --population-type topk --identify-topk 0 --exec-feedback-n 0 --partition default_partition --max-concurrent-jobs 100 --split splits/boolean_train.txt --val-split "" --seed 0)

# Base-PySR control on the 100 held-out IWLS 2020 problems (3 seeds, 1e6 evals).
# sbatch --dependency=afterany:"$bool_prev" -J logic-baseline run.sh boolean_eval.py --n-runs 3 --seed 10000 --max-evals 1000000 --partition default_partition --max-concurrent-jobs 100

# Two independent chains, so at most two of these run at once. Each job depends
# on the last job of its OWN chain -- chain_a and chain_b never reference each
# other, or they collapse into a single serial chain.
#
# chain_a leads with the three srb-full-* cache top-offs (0 / 104 / 4 runs left,
# so minutes each) to get an HPO grid started early; chain_b carries the two long
# evolve_fullsr runs. The HPO evals are cold 6540-run grids -- --timeout 0 keeps
# them on the same no-soft-timeout protocol as the PySR rows they are compared
# against, and so guarantees full cache misses.
# chain_a=$(sbatch --parsable -J srb-full-225437 run.sh srbench_full_eval.py --evolve-results runs/225437 --ground-truth --black-box)
# chain_b=$(sbatch --parsable -J full-r2 run.sh evolve_fullsr.py --generations 30 --offspring 10 --population 10 --n-runs 3 --models best --fitness-metric r2 --split splits/barely_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt)

# chain_a=$(sbatch --parsable --dependency=afterany:"$chain_a" -J srb-full-548741 run.sh srbench_full_eval.py --evolve-results runs/548741 --ground-truth --black-box)
# chain_a=$(sbatch --parsable --dependency=afterany:"$chain_a" -J srb-full-base run.sh srbench_full_eval.py --fullsr-baseline --ground-truth --black-box)
# chain_b=$(sbatch --parsable --dependency=afterany:"$chain_b" -J full-gt-r2 run.sh evolve_fullsr.py --generations 30 --offspring 10 --population 10 --n-runs 3 --models best --fitness-metric gt-r2 --split splits/barely_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt)

# chain_a=$(sbatch --parsable --dependency=afterany:"$chain_a" -J srb-hpo-gt run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260727_172105_644009 --ground-truth --black-box --timeout 0)
# chain_a=$(sbatch --parsable --dependency=afterany:"$chain_a" -J srb-hpo-r2 run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260727_172105_644046 --ground-truth --black-box --timeout 0)
# chain_b=$(sbatch --parsable --dependency=afterany:"$chain_b" -J srb-hpo-gtr2 run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260727_172105_644293 --ground-truth --black-box --timeout 0)

# 8/17
# evolve_full gt-r2
# sbatch -J full-gt-r2 run.sh evolve_fullsr.py --generations 30 --offspring 10 --population 10 --n-runs 3 --models best --fitness-metric gt-r2 --split splits/barely_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt

# srb_prev=$(sbatch --parsable -J srb-full-base run.sh srbench_full_eval.py --fullsr-baseline --ground-truth --black-box)
# srb_prev=$(sbatch --parsable --dependency=afterany:"$srb_prev" -J srb-full-225437 run.sh srbench_full_eval.py --evolve-results runs/225437 --ground-truth --black-box)
# srb_prev=$(sbatch --parsable --dependency=afterany:"$srb_prev" -J srb-full-548741 run.sh srbench_full_eval.py --evolve-results runs/548741 --ground-truth --black-box)


# 7/31 — BasicSR baseline on full SRBench (driver submits chunked arrays).
# Superseded by the 8/17 block above: these ran with no soft timeout.
# srb_prev=$(sbatch --parsable -J srb-full-base run.sh srbench_full_eval.py --fullsr-baseline --ground-truth --black-box)
# srb_prev=$(sbatch --parsable --dependency=afterany:"$srb_prev" -J srb-full-225437 run.sh srbench_full_eval.py --evolve-results runs/225437 --ground-truth --black-box)

# 7/29

# # Seed the shared cache with successful black-box artifacts from 7/28. Failed
# # trials stay uncached and are the only black-box trials rerun below.
# python scripts/import_srbench_black_box_cache.py \
#     runs/548743 runs/548744 runs/548745 runs/548746

# srb_prev=$(sbatch --parsable -J srb-gtr2 run.sh srbench_full_eval.py --evolve-results runs/120459 --ground-truth --black-box)
# srb_prev=$(sbatch --parsable --dependency=afterany:"$srb_prev" -J srb-r2 run.sh srbench_full_eval.py --evolve-results runs/120458 --ground-truth --black-box)
# srb_prev=$(sbatch --parsable --dependency=afterany:"$srb_prev" -J srb-gt run.sh srbench_full_eval.py --evolve-results runs/538190 --black-box)
# srb_prev=$(sbatch --parsable --dependency=afterany:"$srb_prev" -J srb-base run.sh srbench_full_eval.py --black-box)
# srb_prev=$(sbatch --parsable --dependency=afterany:"$srb_prev" -J srb-hpo-gt run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260727_172105_644009 --ground-truth --black-box)
# srb_prev=$(sbatch --parsable --dependency=afterany:"$srb_prev" -J srb-hpo-r2 run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260727_172105_644046 --ground-truth --black-box)
# srb_prev=$(sbatch --parsable --dependency=afterany:"$srb_prev" -J srb-hpo-gtr2 run.sh srbench_full_eval.py --hpo-results outputs/hpo_pysr_20260727_172105_644293 --ground-truth --black-box)
# srb_prev=$(sbatch --parsable --dependency=afterany:"$srb_prev" -J srb-full-225437 run.sh srbench_full_eval.py --evolve-results runs/225437 --ground-truth --black-box)
# srb_prev=$(sbatch --parsable --dependency=afterany:"$srb_prev" -J srb-full-base run.sh srbench_full_eval.py --fullsr-baseline --ground-truth --black-box)

# 1e7 gt evals
# srb_prev=$(sbatch --parsable --dependency=afterany:"$srb_prev" -J srb-gt-1e7 run.sh srbench_full_eval.py --evolve-results runs/538190 --ground-truth --max-evals 10000000)
# srb_prev=$(sbatch --parsable --dependency=afterany:"$srb_prev" -J srb-base-1e7 run.sh srbench_full_eval.py --ground-truth --max-evals 10000000)

# simplify
# sbatch -J simp-538 run.sh evolve_pysr.py --operator-type all --mutation-mode simplify --population-type complexity --generations 10 --population 10 --offspring 10 --n-runs 3 --models best --continue-from runs/538190 --reeval population --n-reevals 10

# 7/28/36

# sbatch -J full-r2 run.sh evolve_fullsr.py --generations 30 --offspring 10 --population 10 --n-runs 3 --models best --fitness-metric r2 --split splits/barely_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt
# sbatch -J full-gt-r2 run.sh evolve_fullsr.py --generations 30 --offspring 10 --population 10 --n-runs 3 --models best --fitness-metric gt-r2 --split splits/barely_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt

# srb_prev=$(sbatch --parsable -J srb-gtr2 run.sh srbench_full_eval.py --evolve-results runs/120459 --ground-truth --black-box)
# srb_prev=$(sbatch --parsable --dependency=afterany:"$srb_prev" -J srb-r2 run.sh srbench_full_eval.py --evolve-results runs/120458 --black-box --ground-truth)
# srb_prev=$(sbatch --parsable --dependency=afterany:"$srb_prev" -J srb-gt run.sh srbench_full_eval.py --evolve-results runs/538190 --black-box)
# srb_prev=$(sbatch --parsable --dependency=afterany:"$srb_prev" -J srb-base run.sh srbench_full_eval.py --black-box)
# srb_prev=$(sbatch --parsable --dependency=afterany:"$srb_prev" -J srb-hpo-gt run.sh srbench_full_eval.py --evolve-results runs/422103 --ground-truth --black-box)
# srb_prev=$(sbatch --parsable --dependency=afterany:"$srb_prev" -J srb-hpo-r2 run.sh srbench_full_eval.py --evolve-results runs/422104 --black-box --ground-truth)
# srb_prev=$(sbatch --parsable --dependency=afterany:"$srb_prev" -J srb-hpo-gtr2 run.sh srbench_full_eval.py --evolve-results runs/422105 --black-box --ground-truth)

# sbatch -J eval-121270 --partition=default_partition run.sh evaluate_new_pysr.py --splits splits/val.txt splits/barely_unsolvable_val2.txt --n-runs 10 --evolve-results runs/121270
# sbatch -J eval-155134 --partition=default_partition run.sh evaluate_new_pysr.py --splits splits/val.txt splits/barely_unsolvable_val2.txt --n-runs 10 --evolve-results runs/155134
# sbatch -J eval-120458 --partition=default_partition run.sh evaluate_new_pysr.py --splits splits/val.txt splits/barely_unsolvable_val2.txt --n-runs 10 --evolve-results runs/120458
# sbatch -J r2-train run.sh evolve_pysr.py --split splits/train.txt --val-split splits/val.txt --generations 30 --models best --offspring 10 --population 10 --n-runs 3 --fitness-metric r2

# set -euo pipefail

# 7/27/26 resubmitting jobs that failed from 7/23
# sbatch -J hpo-gt run.sh hpo_pysr.py --n-trials 500 --n-runs 3 --split splits/barely_unsolvable.txt --fitness-metric gt --n-parallel 20 --random-target-noise --models best
# sbatch -J hpo-r2 run.sh hpo_pysr.py --n-trials 500 --n-runs 3 --split splits/barely_unsolvable.txt --fitness-metric r2 --n-parallel 20 --random-target-noise --models best
# sbatch -J hpo-gt-r2 run.sh hpo_pysr.py --n-trials 500 --n-runs 3 --split splits/barely_unsolvable.txt --fitness-metric gt-r2 --n-parallel 20 --random-target-noise --models best

# 7/23/26 — queued experiment suite. Three independent dependency chains keep
# at most three driver jobs running at once. Independent jobs use `afterany` so
# a chain continues after an earlier failure. Follow-ups that consume a newly
# created run use `afterok`, because they require the producer's run_data.json.
# Run this file to submit; these commands have not been submitted yet.

# # Chain 1, job 1: evaluate base PySR on the 122 SRBench black-box (BB) tasks.
# chain1=$(sbatch --parsable -J bb-pysr-base run.sh srbench_full_eval.py --black-box)
# # Chain 2, job 1: run 500-trial PySR HPO on GT with three runs per trial.
# chain2=$(sbatch --parsable -J hpo-gt run.sh hpo_pysr.py --n-trials 500 --n-runs 3 --split splits/barely_unsolvable.txt --fitness-metric gt --n-parallel 20)
# # Chain 3, job 1: run 500-trial PySR HPO on R² with three runs per trial.
# chain3=$(sbatch --parsable -J hpo-r2 run.sh hpo_pysr.py --n-trials 500 --n-runs 3 --split splits/barely_unsolvable.txt --fitness-metric r2 --n-parallel 20)

# # Chain 1, job 2: evaluate GT-R² PySR++ (run 120459) on BB.
# chain1=$(sbatch --parsable --dependency=afterany:$chain1 -J bb-pysrpp-gtr2 run.sh srbench_full_eval.py --evolve-results runs/120459 --black-box)
# # Chain 2, job 2: evaluate R² PySR++ (run 120458) on BB.
# chain2=$(sbatch --parsable --dependency=afterany:$chain2 -J bb-pysrpp-r2 run.sh srbench_full_eval.py --evolve-results runs/120458 --black-box)
# # Chain 3, job 2: run 500-trial PySR HPO on GT-R² with three runs per trial.
# chain3=$(sbatch --parsable --dependency=afterany:$chain3 -J hpo-gt-r2 run.sh hpo_pysr.py --n-trials 500 --n-runs 3 --split splits/barely_unsolvable.txt --fitness-metric gt-r2 --n-parallel 20)

# # Chain 1, job 3: evolve FullSR for R² (cheap models, 15 generations).
# fullsr_r2=$(sbatch --parsable --dependency=afterany:$chain1 -J fullsr-r2 run.sh evolve_fullsr.py --operator-type all --generations 15 --population 10 --offspring 10 --n-runs 3 --models cheap --fitness-metric r2 --split splits/train.txt --val-split splits/val.txt)
# # Chain 2, job 3: evaluate GT-R² PySR++ (run 120459) on all GT tasks.
# chain2=$(sbatch --parsable --dependency=afterany:$chain2 -J gt-pysrpp-gtr2 run.sh srbench_full_eval.py --evolve-results runs/120459 --ground-truth)
# # Chain 3, job 3: evolve all PySR++ operators on LogicBench (cheap models, 15 generations).
# chain3=$(sbatch --parsable --dependency=afterany:$chain3 -J logic-pysrpp run.sh evolve_pysr.py --domain boolean --operator-type all --generations 15 --population 10 --offspring 10 --n-runs 3 --models cheap)

# # Chain 1, job 4: evaluate the newly evolved R² FullSR run on BB.
# chain1=$(sbatch --parsable --dependency=afterok:$fullsr_r2 -J bb-fullsr-r2 run.sh srbench_full_eval.py --evolve-results runs/$fullsr_r2 --black-box)
# # Chain 2, job 4: evolve FullSR for GT-R² (cheap models, 15 generations).
# fullsr_gtr2=$(sbatch --parsable --dependency=afterany:$chain2 -J fullsr-gt-r2 run.sh evolve_fullsr.py --operator-type all --generations 15 --population 10 --offspring 10 --n-runs 3 --models cheap --fitness-metric gt-r2 --split splits/train.txt --val-split splits/val.txt)

# # Chain 2, job 5: evaluate the newly evolved GT-R² FullSR run on BB.
# chain2=$(sbatch --parsable --dependency=afterok:$fullsr_gtr2 -J bb-fullsr-gtr2 run.sh srbench_full_eval.py --evolve-results runs/$fullsr_gtr2 --black-box)

# echo "Submitted three chains; tails: chain1=$chain1 chain2=$chain2 chain3=$chain3"

# 7/23/26
# sbatch -J fulleval --partition default_partition run.sh srbench_full_eval.py --evolve-results runs/538190
# sbatch run.sh evolve_fullsr.py --operator-type all --generations 50 --population 10 --offspring 10 --n-runs 3 --models best --split splits/barely_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt --random-target-noise
# sbatch -J simplify run.sh evolve_pysr.py --operator-type all --generations 10 --population 10 --offspring 10 --n-runs 3 --models best --mutation-mode simplify --population-type complexity --continue-from runs/538190

# 7/22/26 - minimalSR evolution
# sbatch run.sh evolve_fullsr.py --operator-type all --generations 50 --population 10 --offspring 10 --n-runs 3 --models best --split splits/barely_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt

# sbatch run.sh evolve_fullsr.py --operator-type all --generations 30 --population 10 --offspring 10 --n-runs 3 --models best --split splits/barely_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt
# 7/21/26 — n1 vs n3 vs reeval modes (best models, 10 offspring/gen, 30 gens).
# Oracle-replay follow-up under the NEW reeval CLI (--reeval + --reeval-budget):
#   n1  = 10 evals/gen, no reeval
#   n3  = 30 evals/gen, no reeval
#   un1 = n1 offspring + '--reeval uniform' B=20 (even split over top-10)
#         = 30/gen, budget-matched to n3 (the literal oracle-replay winner)
#   un3 = n3 offspring + '--reeval uniform' B=40 = 70/gen
# 3 jobs run at once: seed-0s start immediately; each seed-1 chains afterany its
# own seed-0; the un3 pair chains after the first six wind down.
# To launch: run `bash submit_jobs.sh` (this block is the only uncommented one).
# COMMON="--operator-type all --generations 30 --population 10 --offspring 10 --models best --random-target-noise"
# N1="--n-runs 1 --reeval none"
# N3="--n-runs 3 --reeval none"
# UN1="--n-runs 1 --reeval uniform --reeval-budget 20"
# UN3="--n-runs 3 --reeval uniform --reeval-budget 40"
# # seed 0 (3 concurrent)
# jn1s0=$(sbatch --parsable -J n1s0      run.sh evolve_pysr.py $COMMON $N1  --seed 0)
# jn3s0=$(sbatch --parsable -J n3s0      run.sh evolve_pysr.py $COMMON $N3  --seed 0)
# jun1s0=$(sbatch --parsable -J u-n1s0 run.sh evolve_pysr.py $COMMON $UN1 --seed 0)
# # seed 1 (each after its own seed 0)
# jn1s1=$(sbatch --parsable --dependency=afterany:$jn1s0 -J n1s1   run.sh evolve_pysr.py $COMMON $N1  --seed 1)
# jn3s1=$(sbatch --parsable --dependency=afterany:$jn3s0 -J n3s1   run.sh evolve_pysr.py $COMMON $N3  --seed 1)
# jun1s1=$(sbatch --parsable --dependency=afterany:$jun1s0 -J u-n1s1 run.sh evolve_pysr.py $COMMON $UN1 --seed 1)
# # n3 + uniform-B follow-up pair (after the first six wind down)
# jun3s0=$(sbatch --parsable --dependency=afterany:$jn3s1 -J u-n3s0 run.sh evolve_pysr.py $COMMON $UN3 --seed 0)
# jun3s1=$(sbatch --parsable --dependency=afterany:$jun1s1 -J u-n3s1 run.sh evolve_pysr.py $COMMON $UN3 --seed 1)

# echo "Submitted 8 jobs: n1=($jn1s0,$jn1s1) n3=($jn3s0,$jn3s1) un1=($jun1s0,$jun1s1) un3=($jun3s0,$jun3s1)"


# 7/16/26

# n1 vs v3, continue to 30 generations
# cheap ensemble, --random-target-noise). Per-generation eval budget B matched per pair:
#   cond1 none  n1o20 (20 evals/gen)  vs  cond3 smart n1o5  B=20   ← chain A (odd jobs)
#   cond2 none  n3o20 (60 evals/gen)  vs  cond4 smart n3o5  B=60   ← chain B (even jobs)

# At most 2 jobs run at once: jobs 1 & 2 start immediately; job N depends on job N-2
# (afterany), forming two parallel chains. Jobs are ordered seed-major (all 4 conditions
# at seed s, then s+1), which makes chain A = the B=20 pair and chain B = the B=60 pair.
# To launch: uncomment this whole block (it must run together — the $jidN vars chain
# the dependencies), then run `bash submit_jobs.sh`.
# COMMON="--operator-type all --generations 30 --population 10 --models cheap --random-target-noise"
# C1="--offspring 20 --n-runs 1 --reeval none"
# C2="--offspring 20 --n-runs 3 --reeval none"
# #
# # seed 0
# jid1=$(sbatch --parsable                       -J nn_n1o20_s0   run.sh evolve_pysr.py $COMMON $C1 --seed 0 --continue-from runs/89281)
# jid2=$(sbatch --parsable                       -J nn_n3o20_s0   run.sh evolve_pysr.py $COMMON $C2 --seed 0 --continue-from runs/89282)
# # seed 1
# jid5=$(sbatch --parsable --dependency=afterany:$jid1 -J nn_n1o20_s1   run.sh evolve_pysr.py $COMMON $C1 --seed 1 --continue-from runs/825769)
# jid6=$(sbatch --parsable --dependency=afterany:$jid2 -J nn_n3o20_s1   run.sh evolve_pysr.py $COMMON $C2 --seed 1 --continue-from runs/825770)
# # seed 2
# jid9=$(sbatch  --parsable --dependency=afterany:$jid5 -J nn_n1o20_s2   run.sh evolve_pysr.py $COMMON $C1 --seed 2 --continue-from runs/825773)
# jid10=$(sbatch --parsable --dependency=afterany:$jid6 -J nn_n3o20_s2   run.sh evolve_pysr.py $COMMON $C2 --seed 2 --continue-from runs/825774)
# # seed 3
# jid13=$(sbatch --parsable --dependency=afterany:$jid9 -J nn_n1o20_s3   run.sh evolve_pysr.py $COMMON $C1 --seed 3 --continue-from runs/825777)
# jid14=$(sbatch --parsable --dependency=afterany:$jid10 -J nn_n3o20_s3   run.sh evolve_pysr.py $COMMON $C2 --seed 3 --continue-from runs/825778)
# # seed 4
# jid17=$(sbatch --parsable --dependency=afterany:$jid13 -J nn_n1o20_s4   run.sh evolve_pysr.py $COMMON $C1 --seed 4 --continue-from runs/825781)
# jid18=$(sbatch --parsable --dependency=afterany:$jid14 -J nn_n3o20_s4   run.sh evolve_pysr.py $COMMON $C2 --seed 4 --continue-from runs/825782)
# echo "Submitted 10 jobs"

# 7/1/26
# COMMON="--generations 20 --population 10 --models best --random-target-noise"
# C1="--offspring 10 --n-runs 10 --reeval none"
# sbatch -J bn10o10s0 run.sh evolve_pysr.py $COMMON $C1 --seed 0
# sbatch -J bn10o10s1 run.sh evolve_pysr.py $COMMON $C1 --seed 1

# sbatch -J fullsr --partition ellis run.sh evolve_fullsr.py --operator-type all --generations 15 --population 10 --offspring 10 --n-runs 3 --models cheap --split splits/barely_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt
# sbatch --dependency=afterany:568245 -J fullsr-full-file --partition ellis run.sh evolve_fullsr.py --operator-type all --generations 15 --population 10 --offspring 10 --n-runs 3 --models cheap --split splits/barely_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt --full-file-diff
# sbatch --dependency=afterany:568246 -J max-time run.sh evolve_pysr.py --generations 15 --population 10 --n-runs 3 --max-time-in-seconds 120 --models best --random-target-noise --reeval smart
# sbatch --dependency=afterany:689916 -J gt-r2-train run.sh evolve_pysr.py --generations 15 --population 10 --n-runs 3 --models cheap --reeval smart --random-target-noise --fitness-metric gt-r2 --split splits/train.txt --val-split splits/val.txt

# C2="--offspring 20 --n-runs 3 --reeval none"
# C3="--offspring 5 --n-runs 1 --reeval smart --max-runs-per-generation 20"
# C4="--offspring 5 --n-runs 3 --reeval smart --max-runs-per-generation 60"
# #
# # seed 0
# jid1=$(sbatch --parsable                       -J nn_n1o20_s0   run.sh evolve_pysr.py $COMMON $C1 --seed 0)
# jid2=$(sbatch --parsable                       -J nn_n3o20_s0   run.sh evolve_pysr.py $COMMON $C2 --seed 0)
# jid3=$(sbatch --parsable --dependency=afterany:$jid1 -J sm_n1o5b20_s0 run.sh evolve_pysr.py $COMMON $C3 --seed 0)
# jid4=$(sbatch --parsable --dependency=afterany:$jid2 -J sm_n3o5b60_s0 run.sh evolve_pysr.py $COMMON $C4 --seed 0)
# 6/30/26
# sbatch -J fullsr --partition ellis run.sh evolve_fullsr.py --operator-type all --generations 30 --population 10 --offspring 10 --n-runs 3 --models best --split splits/barely_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt
# sbatch --dependency=afterany:397152 -J max-time run.sh evolve_pysr.py --generations 30 --population 10 --n-runs 3 --max-time-in-seconds 120 --models best --random-target-noise --reeval smart
# sbatch --dependency=afterany:492224 -J fullsr --partition ellis run.sh evolve_fullsr.py --operator-type all --generations 30 --population 10 --offspring 10 --n-runs 3 --models best --split splits/barely_unsolvable.txt --val-split splits/barely_unsolvable_val2.txt --full-file-diff
# sbatch --dependency=afterany:492225 -J r2-train run.sh evolve_pysr.py --generations 15 --population 10 --n-runs 3 --models best --reeval smart --random-target-noise --fitness-metric r2 --split splits/train.txt --val-split splits/val.txt

# 6/29/26 — planet eval of the gt-r2 bundle (runs/120459).
# sbatch -J r2-gt-planet planet_eval.sh --evolve-results ~/meta_sr/runs/120459

# 6/29/26 — smart-reeval comparison on the BEST model ensemble.
# COMMON="--operator-type all --generations 30 --population 10 --n-runs 1 --models best --random-target-noise"
# NONE="--offspring 20 --reeval none"
# KG="--offspring 5 --reeval smart-KG --max-runs-per-generation 20"
# TT="--offspring 5 --reeval smart-TTTS --max-runs-per-generation 20"
# sbatch --parsable  -J re_ttts_s0 run.sh evolve_pysr.py $COMMON $TT   --seed 0
# sbatch --parsable  -J re_ttts_s1 run.sh evolve_pysr.py $COMMON $TT   --seed 1
# # # seed 0 (chain A)
# # a1=$(sbatch --parsable                            -J re_none_s0 run.sh evolve_pysr.py $COMMON $NONE --seed 0)
# # a2=$(sbatch --parsable                            -J re_kg_s0   run.sh evolve_pysr.py $COMMON $KG   --seed 0)
# # # seed 1 (chain B)
# # b1=$(sbatch --parsable                            -J re_none_s1 run.sh evolve_pysr.py $COMMON $NONE --seed 1)
# # b2=$(sbatch --parsable                            -J re_kg_s1   run.sh evolve_pysr.py $COMMON $KG   --seed 1)


# all noise evolution
# sbatch --dependency=afterany:$c1 -J all-noise --partition ellis run.sh evolve_pysr.py --operator-type all --generations 30 --population 10 --offspring 10 --n-runs 3 --reeval none --models best --eval-all-noise-levels

# new fullSR evolution
# sbatch -J fullsr --partition ellis run.sh evolve_fullsr.py --operator-type all --generations 30 --population 10 --offspring 10 --n-runs 3 --models cheap --split splits/train.txt


# 6/26/26
# evolve R^2 or R^2 combined with GT
# sbatch -J r2 run.sh evolve_pysr.py --operator-type all --generations 30 --population 10 --offspring 5 --n-runs 3 --models best --reeval smart --max-runs-per-generation 60 --random-target-noise --fitness-metric r2
# sbatch -J gt-r2 run.sh evolve_pysr.py --operator-type all --generations 30 --population 10 --offspring 5 --n-runs 3 --models best --reeval smart --max-runs-per-generation 60 --random-target-noise --fitness-metric gt-r2
# sbatch --dependency=afterany:120458 -J train run.sh evolve_pysr.py --operator-type all --generations 30 --population 10 --offspring 5 --n-runs 3 --models best --reeval smart --max-runs-per-generation 60 --random-target-noise --split splits/train.txt --val-split splits/val.txt

# 6/26/26 — resubmit the two corrupted seed-0 "no reeval" runs. The originals
# (825765 nn_n1o20_s0 and 825766 nn_n3o20_s0, the first two jobs submitted) died
# at gen 2: code on disk was edited mid-run, so their long-running driver hit
# `PySRTaskResult.__init__() got an unexpected keyword argument 'r2_frontier_score'`
# and every offspring scored -1 thereafter (frozen population). Chained after each
# pair's seed-4 job (825783 = chain A / n1 last, 825784 = chain B / n3 last) so we
# keep at most 2 running. After they finish, point the plot GROUPS at the new ids.
# SUBMITTED 6/26: nn_n1o20_s0 -> job 89281 (after 825783); nn_n3o20_s0 -> job 89282 (after 825784).
# COMMON="--operator-type all --generations 15 --population 10 --models cheap --random-target-noise"
# reA=$(sbatch --parsable --dependency=afterany:825783 -J nn_n1o20_s0_re run.sh evolve_pysr.py $COMMON --offspring 20 --n-runs 1 --reeval none --seed 0)
# reB=$(sbatch --parsable --dependency=afterany:825784 -J nn_n3o20_s0_re run.sh evolve_pysr.py $COMMON --offspring 20 --n-runs 3 --reeval none --seed 0)
# echo "resubmitted: nn_n1o20_s0 -> $reA (after 825783),  nn_n3o20_s0 -> $reB (after 825784)"

# 6/24/26 — smart vs nonsmart budget-matched comparison (5 seeds each, 15 gens,
# cheap ensemble, --random-target-noise). Per-generation eval budget B matched per pair:
#   cond1 none  n1o20 (20 evals/gen)  vs  cond3 smart n1o5  B=20   ← chain A (odd jobs)
#   cond2 none  n3o20 (60 evals/gen)  vs  cond4 smart n3o5  B=60   ← chain B (even jobs)
# At most 2 jobs run at once: jobs 1 & 2 start immediately; job N depends on job N-2
# (afterany), forming two parallel chains. Jobs are ordered seed-major (all 4 conditions
# at seed s, then s+1), which makes chain A = the B=20 pair and chain B = the B=60 pair.
# To launch: uncomment this whole block (it must run together — the $jidN vars chain
# the dependencies), then run `bash submit_jobs.sh`.
# COMMON="--operator-type all --generations 15 --population 10 --models cheap --random-target-noise"
# C1="--offspring 20 --n-runs 1 --reeval none"
# C2="--offspring 20 --n-runs 3 --reeval none"
# C3="--offspring 5 --n-runs 1 --reeval smart --max-runs-per-generation 20"
# C4="--offspring 5 --n-runs 3 --reeval smart --max-runs-per-generation 60"
# #
# # seed 0
# jid1=$(sbatch --parsable                       -J nn_n1o20_s0   run.sh evolve_pysr.py $COMMON $C1 --seed 0)
# jid2=$(sbatch --parsable                       -J nn_n3o20_s0   run.sh evolve_pysr.py $COMMON $C2 --seed 0)
# jid3=$(sbatch --parsable --dependency=afterany:$jid1 -J sm_n1o5b20_s0 run.sh evolve_pysr.py $COMMON $C3 --seed 0)
# jid4=$(sbatch --parsable --dependency=afterany:$jid2 -J sm_n3o5b60_s0 run.sh evolve_pysr.py $COMMON $C4 --seed 0)
# # seed 1
# jid5=$(sbatch --parsable --dependency=afterany:$jid3 -J nn_n1o20_s1   run.sh evolve_pysr.py $COMMON $C1 --seed 1)
# jid6=$(sbatch --parsable --dependency=afterany:$jid4 -J nn_n3o20_s1   run.sh evolve_pysr.py $COMMON $C2 --seed 1)
# jid7=$(sbatch --parsable --dependency=afterany:$jid5 -J sm_n1o5b20_s1 run.sh evolve_pysr.py $COMMON $C3 --seed 1)
# jid8=$(sbatch --parsable --dependency=afterany:$jid6 -J sm_n3o5b60_s1 run.sh evolve_pysr.py $COMMON $C4 --seed 1)
# # seed 2
# jid9=$(sbatch  --parsable --dependency=afterany:$jid7 -J nn_n1o20_s2   run.sh evolve_pysr.py $COMMON $C1 --seed 2)
# jid10=$(sbatch --parsable --dependency=afterany:$jid8 -J nn_n3o20_s2   run.sh evolve_pysr.py $COMMON $C2 --seed 2)
# jid11=$(sbatch --parsable --dependency=afterany:$jid9 -J sm_n1o5b20_s2 run.sh evolve_pysr.py $COMMON $C3 --seed 2)
# jid12=$(sbatch --parsable --dependency=afterany:$jid10 -J sm_n3o5b60_s2 run.sh evolve_pysr.py $COMMON $C4 --seed 2)
# # seed 3
# jid13=$(sbatch --parsable --dependency=afterany:$jid11 -J nn_n1o20_s3   run.sh evolve_pysr.py $COMMON $C1 --seed 3)
# jid14=$(sbatch --parsable --dependency=afterany:$jid12 -J nn_n3o20_s3   run.sh evolve_pysr.py $COMMON $C2 --seed 3)
# jid15=$(sbatch --parsable --dependency=afterany:$jid13 -J sm_n1o5b20_s3 run.sh evolve_pysr.py $COMMON $C3 --seed 3)
# jid16=$(sbatch --parsable --dependency=afterany:$jid14 -J sm_n3o5b60_s3 run.sh evolve_pysr.py $COMMON $C4 --seed 3)
# # seed 4
# jid17=$(sbatch --parsable --dependency=afterany:$jid15 -J nn_n1o20_s4   run.sh evolve_pysr.py $COMMON $C1 --seed 4)
# jid18=$(sbatch --parsable --dependency=afterany:$jid16 -J nn_n3o20_s4   run.sh evolve_pysr.py $COMMON $C2 --seed 4)
# jid19=$(sbatch --parsable --dependency=afterany:$jid17 -J sm_n1o5b20_s4 run.sh evolve_pysr.py $COMMON $C3 --seed 4)
# jid20=$(sbatch --parsable --dependency=afterany:$jid18 -J sm_n3o5b60_s4 run.sh evolve_pysr.py $COMMON $C4 --seed 4)
# echo "Submitted 20 jobs"

# 6/24/26 — fullsr evolution sanity check (does evolving improve over baseline?)
# sbatch -J fullsr --partition ellis run.sh evolve_fullsr.py --operator-type all --generations 30 --population 10 --offspring 10 --n-runs 3 --models cheap --split splits/train.txt

# 6/23/26

# sbatch -J train-split-n3o10smart-best run.sh evolve_pysr.py --operator-type all --generations 30 --population 10 --offspring 10 --n-runs 3 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models best --reeval smart --max-runs-per-generation 200 --random-target-noise --split splits/train.txt

# sbatch -J test_full --partition default_partition run.sh evolve_fullsr.py --operator-type all --generations 10 --population 10 --offspring 10 --n-runs 3 --models best --split splits/train.txt
# sbatch -J fulleval --partition default_partition run.sh srbench_full_eval.py --evolve-results runs/538190
# sbatch -J planetseval2 --partition default_partition planet_eval.sh --evolve-results runs/538190
# sbatch -J planetsbaseline2 --partition default_partition planet_eval.sh --baseline

# ##### SMART, N3O10 OR N1O10, S0 OR S1
# jid1=$(sbatch --parsable -J n3o10s0smart run.sh evolve_pysr.py --operator-type all --generations 20 --population 10 --offspring 10 --n-runs 3 --models best --reeval smart --max-reruns 100 --random-target-noise --seed 0)
# jid2=$(sbatch --parsable -J n3o10s1smart run.sh evolve_pysr.py --operator-type all --generations 20 --population 10 --offspring 10 --n-runs 3 --models best --reeval smart --max-reruns 100 --random-target-noise --seed 1)
# jid3=$(sbatch --parsable -J n1o10s0smart run.sh evolve_pysr.py --operator-type all --generations 20 --population 10 --offspring 10 --n-runs 1 --models cheap --reeval smart --max-reruns 100 --random-target-noise --seed 0)
# jid4=$(sbatch --parsable -J n1o10s1smart run.sh evolve_pysr.py --operator-type all --generations 20 --population 10 --offspring 10 --n-runs 1 --models cheap --reeval smart --max-reruns 100 --random-target-noise --seed 1)

# ##### NONSMART, N3O10 OR N1O10, S0 OR S1
# sbatch -J n3o10s0 run.sh evolve_pysr.py --operator-type all --generations 20 --population 10 --offspring 10 --n-runs 3 --models best --reeval none --random-target-noise --seed 0
# sbatch -J n3o10s1 run.sh evolve_pysr.py --operator-type all --generations 20 --population 10 --offspring 10 --n-runs 3 --models best --reeval none --random-target-noise --seed 1
# sbatch --dependency=afterany:$jid3 -J n1o10s0 run.sh evolve_pysr.py --operator-type all --generations 20 --population 10 --offspring 10 --n-runs 1 --models cheap --reeval none --random-target-noise --seed 0
# sbatch --dependency=afterany:$jid4 -J n1o10s1 run.sh evolve_pysr.py --operator-type all --generations 20 --population 10 --offspring 10 --n-runs 1 --models cheap --reeval none --random-target-noise --seed 1

# 6/18
# sbatch -J n3o10smart-cheap run.sh evolve_pysr.py --operator-type all --generations 30 --population 10 --offspring 10 --n-runs 3 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models best --reeval smart --max-reruns 100 --random-target-noise
# sbatch -J n3o10smart-best run.sh evolve_pysr.py --operator-type all --generations 30 --population 10 --offspring 10 --n-runs 3 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models cheap --reeval smart --max-reruns 100 --random-target-noise

# 6/17 planet_eqs eval (planet_eval.py submits its own 1-node / 32-core Slurm job)
# sbatch -J planets_baseline planet_eval.sh planet_eval.py --baseline --time-in-hours 8
# sbatch -J planets40318 planet_eval.sh planet_eval.py --evolve-results ~/meta_sr/runs/40318

# sbatch -J fulleval_666285 run.sh srbench_full_eval.py --evolve-results runs/666285 --max-evals 1000000

# 6/4
# sbatch -J n2o10 run.sh evolve_pysr.py --operator-type all --generations 50 --population 10 --offspring 14 --n-runs 2 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium
# sbatch -J n2o10smart run.sh evolve_pysr.py --operator-type all --generations 50 --population 10 --offspring 14 --n-runs 2 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium --reeval smart --max-reruns 100
# sbatch --dependency=afterany:40319 -J n1o10smart_cont run.sh evolve_pysr.py --operator-type all --generations 50 --population 10 --offspring 10 --n-runs 1 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium --reeval smart --max-reruns 100 --continue-from runs/40319

# 6/3
# sbatch -J n1o10_cont run.sh evolve_pysr.py --operator-type all --generations 30 --population 10 --offspring 10 --n-runs 1 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium --continue-from runs/4901
# sbatch -J n2o14 run.sh evolve_pysr.py --operator-type all --generations 50 --population 10 --offspring 14 --n-runs 2 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium
# sbatch -J n1o30smart run.sh evolve_pysr.py --operator-type all --generations 20 --population 10 --offspring 30 --n-runs 1 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium --reeval smart --max-reruns 100
# sbatch -J n1o10smart run.sh evolve_pysr.py --operator-type all --generations 50 --population 10 --offspring 10 --n-runs 1 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium --reeval smart --max-reruns 100


# 6/1

# sbatch -J n1o10_cont run.sh evolve_pysr.py --operator-type all --generations 30 --population 10 --offspring 10 --n-runs 1 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium --continue-from runs/4901
# sbatch --dependency=afterany:4903 -J n1o10smart_cont run.sh evolve_pysr.py --operator-type all --generations 30 --population 10 --offspring 10 --n-runs 1 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium --continue-from runs/4903
# sbatch -J n2o14 run.sh evolve_pysr.py --operator-type all --generations 50 --population 10 --offspring 14 --n-runs 2 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium

# sbatch -J n1smartre run.sh evolve_pysr.py --operator-type all --generations 20 --population 10 --offspring 10 --n-runs 1 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium --reeval smart --max-reruns 100
# sbatch -J n2o14 run.sh evolve_pysr.py --operator-type all --generations 20 --population 10 --offspring 14 --n-runs 2 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium
# sbatch -J n1o10 run.sh evolve_pysr.py --operator-type all --generations 20 --population 10 --offspring 10 --n-runs 1 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium
# sbatch -J n1o30smart run.sh evolve_pysr.py --operator-type all --generations 20 --population 10 --offspring 30 --n-runs 1 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium --reeval smart --max-reruns 100
# sbatch -J n1o10smart run.sh evolve_pysr.py --operator-type all --generations 20 --population 10 --offspring 10 --n-runs 1 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium --reeval smart --max-reruns 100
# sbatch -J n4o7 run.sh evolve_pysr.py --operator-type all --generations 20 --population 10 --offspring 7 --n-runs 4 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium
# sbatch -J n5o18 run.sh evolve_pysr.py --operator-type all --generations 20 --population 10 --offspring 18 --n-runs 5 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium


# 5/28
# sbatch -J smart-reeval run.sh evolve_pysr.py --operator-type all --generations 20 --population 10 --offspring 10 --n-runs 3 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium --reeval smart --max-reruns 100


# 5/26
# sbatch -J n3o30 run.sh evolve_pysr.py --operator-type all --generations 20 --population 10 --offspring 30 --n-runs 3 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium
# sbatch -J n3o9 run.sh evolve_pysr.py --operator-type all --generations 20 --population 10 --offspring 9 --n-runs 3 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium
# sbatch -J n1o30 run.sh evolve_pysr.py --operator-type all --generations 20 --population 10 --offspring 30 --n-runs 3 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium
# sbatch -J n10o9 run.sh evolve_pysr.py --operator-type all --generations 20 --population 10 --offspring 9 --n-runs 10 --max-evals 1000000 --population-type topk --exec-feedback-n 3 --models medium
# sbatch -J topk_race run.sh evolve_pysr.py --operator-type all --generations 50 --population 10 --offspring 10 --n-runs 3 --n-extra-runs 5 --n-runs-max 25 --exec-feedback-n 3 --population-type topk --max-evals 1000000


# 5/14
# sbatch -J topk run.sh evolve_pysr.py --operator-type all --generations 50 --population 10 --offspring 10 --n-runs 10 --max-evals 1000000 --population-type topk --exec-feedback-n 3
# p evolve_pysr.py --operator-type all --generations 50 --population 10 --offspring 10 --n-runs 10 --max-evals 1000000 --population-type topk --exec-feedback-n 3
# sbatch -J topk_race run.sh evolve_pysr.py --operator-type all --generations 25 --population 10 --offspring 10 --n-runs 3 --n-extra-runs 5 --n-runs-max 25 --exec-feedback-n 3 --population-type topk

# 5/8
# sbatch -J full run.sh evolve_pysr.py --operator-type all --generations 50 --population 10 --offspring 10 --n-runs 10 --max-evals 1000000 --population-type task --exec-feedback-n 3
# sbatch -J race run.sh evolve_pysr.py --operator-type all --generations 50 --population 10 --offspring 10 --n-runs 3 --n-extra-runs 5 --n-runs-max 25 --max-evals 1000000 --exec-feedback-n 3 --continue-from runs/982249
# sbatch -J loss run.sh evolve_pysr.py --operator-type loss --generations 5 --population 10 --offspring 10 --n-runs 10 --max-evals 1000000 --population-type task --exec-feedback-n 3

# 5/6
# Simplify-only run: seed initial pop with the best bundle from 399313, then
# only ever apply the simplify meta-mutation (init pop + every generation's
# offspring). 10 gens, 10 offspring/gen, 10 seeds/eval.
# sbatch -J simplify run.sh evolve_pysr.py --operator-type all --generations 10 --population 10 --offspring 10 --n-runs 10 --max-evals 1000000 --baseline runs/399313 --mutation-mode simplify --population-type complexity --continue-from runs/666285
# sbatch -J race-train run.sh evolve_pysr.py --operator-type all --generations 50 --population 10 --offspring 10 --n-runs 3 --n-extra-runs 5 --n-runs-max 25 --lambda-target 5 --max-evals 1000000 --exec-feedback-n 3 --continue-from runs/666286 --split splits/train.txt --val-split splits/val.txt

# 5/6
# sbatch -J race2 run.sh evolve_pysr.py --operator-type all --generations 50 --population 10 --offspring 10 --n-runs 3 --n-extra-runs 5 --n-runs-max 25 --lambda-target 5 --max-evals 1000000 --exec-feedback-n 3
# sbatch -J race4 run.sh evolve_pysr.py --operator-type all --generations 40 --population 10 --offspring 10 --n-runs 6 --n-extra-runs 10 --n-runs-max 50 --max-evals 1000000 --exec-feedback-n 3 --lambda-target 2 --continue-from runs/666286


# 5/5


# 5/4
# sbatch -J loss run.sh evolve_pysr.py --operator_type loss --generations 5 --population 10 --offspring 10 --n-runs 10 --max_evals 1000000 --task_diverse_pop --exec_feedback_n 3
# sbatch -J full run.sh evolve_pysr.py --operator_type all --generations 50 --population 10 --offspring 10 --n-runs 10 --max_evals 1000000 --task_diverse_pop --exec_feedback_n 3
# sbatch -J racing --dependency=afterany:399304 run.sh evolve_pysr.py --operator_type all --generations 30 --population 10 --offspring 10 --n-runs 5 --max_evals 1000000 --racing --exec_feedback_n 3
# sbatch -J train run.sh evolve_pysr.py --operator-type all --generations 50 --population 10 --offspring 10 --n-runs 10 --max-evals 1000000 --task-diverse-pop --exec-feedback-n 3 --split splits/train.txt --val-split splits/val.txt
# sbatch -J train3 run.sh evolve_pysr.py --operator-type all --generations 50 --population 10 --offspring 10 --n-runs 3 --max-evals 1000000 --task-diverse-pop --exec-feedback-n 3 --split splits/train.txt --val-split splits/val.txt


# sbatch -J test run.sh evolve_pysr.py --operator_type loss --generations 2 --population 3 --offspring 3 --n-runs 1 --max_evals 10000 --task_diverse_pop --exec_feedback_n 3

# sbatch -J loss run.sh evolve_pysr.py --operator_type loss --generations 10 --population 10 --offspring 10 --n-runs 10 --max_evals 1000000 --task_diverse_pop --exec_feedback_n 3

# 4/30
# sbatch -J smart2 --mem 20G run.sh evolve_pysr.py --operator_type all --generations 50 --population 10 --offspring 10 --n-runs 10 --max_evals 1000000 --task_diverse_pop --exec_feedback_n 3 --continue_from runs/947961
# sbatch -J smart_no_task --mem 20G run.sh evolve_pysr.py --operator_type all --generations 25 --population 10 --offspring 10 --n-runs 10 --max_evals 1000000 --exec_feedback_n 3

# SPLITS="splits/barely_unsolvable_val2.txt"
# SEED=1000
# BUNDLE_RESULTS=runs/947961/run_data.json
# JID1A=$(sbatch --parsable -J eval_947961_val2  --mem 20G run.sh evaluate_new_pysr.py --evolve-results $BUNDLE_RESULTS --splits $SPLITS --seed $SEED --n-runs 10 --max-evals 1000000 --timeout 600 --pysr-wall-limit 900 --time-limit 02:00:00)
# JID1B=$(sbatch --parsable -J eval_baseline_val2 --mem 20G run.sh evaluate_new_pysr.py                                  --splits $SPLITS --seed $SEED --n-runs 10 --max-evals 1000000 --timeout 600 --pysr-wall-limit 900 --time-limit 02:00:00)

# 4/29 — Final eval of 947961 bundle vs PySR baseline.
# Splits: train + val + barely_unsolvable (60 datasets).
# 10 seeds, fresh seed base (1000) so we don't reuse cached evolve-run results.
# 4 budget conditions x 2 methods (947961 bundle, baseline) = 8 invocations.
# Conditions run sequentially via --dependency=afterany; the two methods within
# each condition run in parallel.

# BUNDLE_RESULTS=runs/947961/run_data.json
# SPLITS="splits/train.txt splits/val.txt splits/barely_unsolvable.txt"
# SEED=1000

# # (1) 1e6 max_evals — matches evolve-run training budget.
# JID1A=$(sbatch --parsable -J eval_947961_1e6  --mem 20G run.sh evaluate_new_pysr.py --evolve-results $BUNDLE_RESULTS --splits $SPLITS --seed $SEED --n-runs 10 --max-evals 1000000 --timeout 600 --pysr-wall-limit 900 --time-limit 02:00:00)
# JID1B=$(sbatch --parsable -J eval_baseline_1e6 --mem 20G run.sh evaluate_new_pysr.py                                  --splits $SPLITS --seed $SEED --n-runs 10 --max-evals 1000000 --timeout 600 --pysr-wall-limit 900 --time-limit 02:00:00)

# # (2) Wall-clock only (no max_evals; PySR stops on timeout_in_seconds=300s).
# JID2A=$(sbatch --parsable --dependency=afterany:$JID1A:$JID1B -J eval_947961_wc   --mem 20G run.sh evaluate_new_pysr.py --evolve-results $BUNDLE_RESULTS --splits $SPLITS --seed $SEED --n-runs 10 --wall-clock-only --timeout 300 --pysr-wall-limit 600 --time-limit 01:00:00)
# JID2B=$(sbatch --parsable --dependency=afterany:$JID1A:$JID1B -J eval_baseline_wc --mem 20G run.sh evaluate_new_pysr.py                                  --splits $SPLITS --seed $SEED --n-runs 10 --wall-clock-only --timeout 300 --pysr-wall-limit 600 --time-limit 01:00:00)

# # (3) 1e7 max_evals — 10x training budget.
# JID3A=$(sbatch --parsable --dependency=afterany:$JID2A:$JID2B -J eval_947961_1e7  --mem 20G run.sh evaluate_new_pysr.py --evolve-results $BUNDLE_RESULTS --splits $SPLITS --seed $SEED --n-runs 10 --max-evals 10000000 --timeout 3600 --pysr-wall-limit 4200 --time-limit 06:00:00)
# JID3B=$(sbatch --parsable --dependency=afterany:$JID2A:$JID2B -J eval_baseline_1e7 --mem 20G run.sh evaluate_new_pysr.py                                 --splits $SPLITS --seed $SEED --n-runs 10 --max-evals 10000000 --timeout 3600 --pysr-wall-limit 4200 --time-limit 06:00:00)

# # (4) 1e6 max_evals + Gaussian target noise (SRBench standard 0.001).
# JID4A=$(sbatch --parsable --dependency=afterany:$JID3A:$JID3B -J eval_947961_noise  --mem 20G run.sh evaluate_new_pysr.py --evolve-results $BUNDLE_RESULTS --splits $SPLITS --seed $SEED --n-runs 10 --max-evals 1000000 --noise 0.001 --timeout 600 --pysr-wall-limit 900 --time-limit 02:00:00)
# JID4B=$(sbatch --parsable --dependency=afterany:$JID3A:$JID3B -J eval_baseline_noise --mem 20G run.sh evaluate_new_pysr.py                                 --splits $SPLITS --seed $SEED --n-runs 10 --max-evals 1000000 --noise 0.001 --timeout 600 --pysr-wall-limit 900 --time-limit 02:00:00)

# echo "Submitted: (1) $JID1A,$JID1B  (2) $JID2A,$JID2B  (3) $JID3A,$JID3B  (4) $JID4A,$JID4B"


# 4/29 — Bundle HPO of the 947961 best bundle (combined base PySR hparams +
# LLM-extracted operator hparams, max 2/operator). 500 trials, 3 runs/trial,
# up to 20 trials in parallel.
# sbatch -J hpo_947961 --mem 20G run.sh hpo_pysr.py --baseline runs/947961 --n-trials 100 --n-parallel 20 --n-runs 10 --max-op-hparams 2 --split splits/barely_unsolvable.txt --max-evals 1000000 --time-limit 02:00:00


# 4/24
# sbatch -J smart2 --mem 20G run.sh evolve_pysr.py --operator_type all --generations 50 --population 10 --offspring 10 --n-runs 10 --max_evals 1000000 --split splits/barely_unsolvable.txt --task_diverse_pop --exec_feedback_n 3 --models best --continue_from runs/947961
# sbatch -J smart_no_task --mem 20G run.sh evolve_pysr.py --operator_type all --generations 25 --population 10 --offspring 10 --n-runs 10 --max_evals 1000000 --split splits/barely_unsolvable.txt --exec_feedback_n 3 --models best


# 4/23
# sbatch -J smart_test --mem 40G run.sh evolve_pysr.py --operator_type all --generations 10 --population 10 --offspring 20 --n-runs 10 --max_evals 1000000 --split splits/barely_unsolvable.txt --task_diverse_pop --exec_feedback_n 3 --models best --hp_tuning_trials 3 --hpo-n-runs 3


# 4/22
# sbatch -J task --mem 40G run.sh evolve_pysr.py --operator_type all --generations 10 --population 10 --offspring 20 --n-runs 10 --max_evals 1000000 --split splits/barely_unsolvable.txt --task_diverse_pop --exec_feedback_n 3 --hp_tuning_trials 3 --hpo-n-runs 3 --models best

# 4/21
# MiniSR vs. PySR baseline comparison on full SRBench (130 datasets × 3 seeds × 2 engines).
# Driver runs under run.sh on a login/compute node and submits its own sub-arrays via SLURM.
# sbatch -J minisr_vs_pysr run.sh compare_minisr_vs_pysr.py --split splits/srbench_all.txt --n-runs 3 --max-evals 1000000
# sbatch -J task --mem 40G run.sh evolve_pysr.py --operator_type all --generations 5 --population 10 --offspring 10 --n-runs 5 --max_evals 1000000 --split splits/barely_unsolvable.txt --task_diverse_pop --exec_feedback_n 3

# 4/20
# sbatch -J exec run.sh evolve_pysr.py --operator_type all --generations 5 --population 5 --offspring 20 --n-runs 10 --max_evals 1000000 --split splits/barely_unsolvable.txt --exec_feedback_n 3
# sbatch -J racing run.sh evolve_pysr.py --operator_type all --generations 30 --population 5 --offspring 5 --n-runs 2 --max_evals 1000000 --split splits/barely_unsolvable.txt --racing --exec_feedback_n 3
# sbatch -J task --mem 40G run.sh evolve_pysr.py --operator_type all --generations 5 --population 10 --offspring 10 --n-runs 5 --max_evals 1000000 --split splits/barely_unsolvable.txt --task_diverse_pop --exec_feedback_n 3
# sbatch -J exec run.sh evolve_pysr.py --operator_type all --generations 10 --population 5 --offspring 20 --n-runs 10 --max_evals 1000000 --split splits/barely_unsolvable.txt --exec_feedback_n 3
# sbatch -J racing run.sh evolve_pysr.py --operator_type all --generations 60 --population 5 --offspring 5 --n-runs 2 --max_evals 1000000 --split splits/barely_unsolvable.txt --racing --exec_feedback_n 3


# 4/18
# sbatch -J racing run.sh evolve_pysr.py --operator_type all --generations 60 --population 5 --offspring 5 --n-runs 2 --max_evals 1000000 --split splits/barely_unsolvable.txt --racing --hof
# sbatch -J cont_racing run.sh evolve_pysr.py --operator_type all --generations 60 --population 5 --offspring 5 --n-runs 2 --max_evals 1000000 --split splits/barely_unsolvable.txt --racing --continue_from runs/499255

# 4/16/26
# sbatch -J big run.sh evolve_pysr.py --operator_type all --generations 10 --population 5 --offspring 20 --n-runs 10 --max_evals 1000000 --split splits/barely_unsolvable.txt
# sbatch -J racing run.sh evolve_pysr.py --operator_type all --generations 60 --population 5 --offspring 5 --n-runs 2 --max_evals 1000000 --split splits/barely_unsolvable.txt --racing
# sbatch -J task --mem 40G run.sh evolve_pysr.py --operator_type all --generations 10 --population 10 --offspring 10 --n-runs 5 --max_evals 1000000 --split splits/barely_unsolvable.txt --task_diverse_pop --task_aware


# 4/14/26
# sbatch -J racing run.sh evolve_pysr.py --operator_type all --generations 30 --population 5 --offspring 5 --n-runs 1 --max_evals 1000000 --split splits/barely_unsolvable.txt --racing
# sbatch -J task run.sh evolve_pysr.py --operator_type all --generations 10 --population 10 --offspring 10 --n-runs 5 --max_evals 1000000 --split splits/barely_unsolvable.txt --task_diverse_pop --task_aware
# sbatch -J topk_10 run.sh evolve_pysr.py --operator_type all --generations 1 --population 40 --offspring 40 --n-runs 10 --max_evals 1000000 --split splits/barely_unsolvable.txt

# new hpo run
# sbatch -J hpo5 run.sh hpo_pysr.py --n-trials 100 --n-parallel 2 --n-runs 5
# sbatch -J hpo5_bu run.sh hpo_pysr.py --n-trials 100 --n-parallel 2 --split splits/barely_unsolvable.txt --n-runs 5

# top-k run with --n-runs 10
# sbatch -J topk_10 run.sh evolve_pysr.py --operator_type all --generations 1 --population 40 --offspring 40 --n-runs 10 --max_evals 1000000 --split splits/barely_unsolvable.txt
# sbatch -J racing run.sh evolve_pysr.py --operator_type all --generations 10 --population 10 --offspring 10 --n-runs 1 --max_evals 1000000 --split splits/barely_unsolvable.txt --racing
# sbatch -J task run.sh evolve_pysr.py --operator_type all --generations 10 --population 10 --offspring 10 --n-runs 1 --max_evals 1000000 --split splits/barely_unsolvable.txt --task_diverse_pop --task_aware

# 4/10/26 — task-aware mutation/crossover smoke test (3 generations)
# sbatch run.sh evolve_pysr.py --operator_type mutation --generations 3 --task_aware --task_aware_prob 0.5 --task_diverse_pop
# /home/sca63/meta_sr/outputs/openevolve_pysr_selection_20260407_210230
# 4/9/26 — Task-diverse population experiment (selection, with vs without)
# sbatch run.sh evolve_pysr.py --operator_type selection --baseline outputs/hpo_pysr_20260407_152534 --generations 50 --task_diverse_pop
# sbatch run.sh evolve_pysr.py --operator_type selection --baseline outputs/hpo_pysr_20260407_152534 --generations 50

# 4/9/26 — Final evaluations (10 seeds, train+val)

# # 199034: openevolve selection (0.43)
# sbatch run.sh evaluate_new_pysr.py \
#     --openevolve-results outputs/openevolve_pysr_selection_20260408_213220 \
#     --n-runs 10

# # 199036: evolve selection (0.43)
# sbatch run.sh evaluate_new_pysr.py \
#     --evolve-results outputs/evolve_selection_20260408_213226/run_data.json \
#     --n-runs 10

# # 172094: evolve selection (0.43) — out file overwritten, found in outputs/
# sbatch run.sh evaluate_new_pysr.py \
#     --evolve-results outputs/evolve_selection_20260408_144423/run_data.json \
#     --n-runs 10

# # 199033: evolve mutation+selection bundle (0.43)
# sbatch run.sh evaluate_new_pysr.py \
#     --evolve-results outputs/evolve_mutation+survival+selection_20260408_213219/run_data.json \
#     --n-runs 10

# # 199017: hpo 500 trials
# sbatch run.sh evaluate_new_pysr.py \
#     --best-weights outputs/hpo_pysr_20260408_212941/best_params.json \
#     --n-runs 10

# # 171895: evolve mutation+selection bundle (0.43)
# sbatch run.sh evaluate_new_pysr.py \
#     --evolve-results outputs/evolve_mutation+survival+selection_20260408_143835/run_data.json \
#     --n-runs 10

# # 172092: openevolve selection (0.45)
# sbatch run.sh evaluate_new_pysr.py \
#     --openevolve-results outputs/openevolve_pysr_selection_20260408_144423 \
#     --n-runs 10

# # 151084: openevolve mutation
# sbatch run.sh evaluate_new_pysr.py \
#     --openevolve-results outputs/openevolve_pysr_mutation_20260408_000544 \
#     --n-runs 10

# # 144408: openevolve selection (0.48!)
# sbatch run.sh evaluate_new_pysr.py \
#     --openevolve-results outputs/openevolve_pysr_selection_20260407_210230 \
#     --n-runs 10

# # 136931: openevolve selection (0.45)
# sbatch run.sh evaluate_new_pysr.py \
#     --openevolve-results outputs/openevolve_pysr_selection_20260407_155505 \
#     --n-runs 10

# # 136931 baseline (no operator — logs baseline to wandb)
# sbatch run.sh evaluate_new_pysr.py \
#     --n-runs 10

# # 4/9/26
# sbatch run.sh run_openevolve_pysr.py \
#     --operator-type bundle \
#     --iterations 200 \
#     --baseline outputs/hpo_pysr_20260407_152534

# sbatch run.sh hpo_pysr.py --n-trials 10
# sbatch run.sh evolve_pysr.py --operator_type all --baseline outputs/hpo_pysr_20260407_152534 --generations 3

# 4/8
# sbatch run.sh hpo_pysr.py --n-trials 500
# sbatch run.sh evolve_pysr.py --operator_type all --baseline outputs/hpo_pysr_20260407_152534

# sbatch run.sh run_openevolve_pysr.py \
#     --operator-type selection \
#     --iterations 200 \
#     --baseline outputs/hpo_pysr_20260407_152534

# sbatch run.sh run_openevolve_pysr.py \
#     --operator-type bundle \
#     --iterations 200 \
#     --baseline outputs/hpo_pysr_20260407_152534

# sbatch run.sh evolve_pysr.py --operator_type selection --baseline outputs/hpo_pysr_20260407_152534 --generations 50

# sbatch run.sh run_pysr_srbench.py --dataset feynman_III_15_27 --time_minutes 1
# sbatch run_pysr.sh
# sbatch run_meta_sr.sh
# sbatch run_sr.sh
# sbatch run_meta_sr.sh --no-trace-feedback
# sbatch run_meta_sr.sh

# for target_noise in 0.001 0.01 0.1; do
#   for max_samples in 100000000; do
    # sbatch --time=10:00:00 run_pysr.sh --results_dir results_pysr_${target_noise}_${max_samples} --max_evals ${max_samples} --target_noise ${target_noise}
#   done
# done

# sbatch --time=10:00:00 run_pysr.sh --results_dir results_pysr_1e6 --max_evals 1000000

# sbatch --time=01:00:00 run_pysr.sh --results_dir results_pysr_1e3 --max_evals 1000 --target_noise 0.001
# sbatch --time=01:00:00 run_pysr.sh --results_dir results_pysr_1e4 --max_evals 10000
# sbatch --time=01:00:00 run_pysr.sh --results_dir results_pysr_1e5 --max_evals 100000
# sbatch --time=01:00:00 run_pysr.sh --results_dir results_pysr_1e6 --max_evals 1000000
# sbatch --time=04:00:00 run_pysr.sh --results_dir results_pysr_1e7 --max_evals 10000000
# sbatch --time=08:00:00 run_pysr.sh --results_dir results_pysr_1e8 --max_evals 100000000
# python evolve_pysr.py --operator_type mutation --generations 2 --n-runs 3
# sbatch run.sh hpo_pysr.py --n-trials 500

# sbatch run.sh evolve_pysr.py --operator_type all --baseline outputs/hpo_pysr_20260407_152534

# sbatch run.sh evolve_pysr.py --operator_type mutation --fitness_metric gt --split splits/train_small.txt --n-runs 1 --max_evals 100000
# sbatch run.sh evolve_basic_sr.py --split splits/train.txt
# # sbatch run.sh evolve_basic_sr.py
# sbatch run.sh evolve_pysr.py --operator_type selection --fitness_metric gt --split splits/train_small.txt
# sbatch run.sh evolve_pysr.py --operator_type survival --fitness_metric gt --split splits/train.txt
# sbatch run.sh hpo_pysr.py --n-trials 500

# sbatch run.sh run_openevolve_pysr.py \
#     --operator-type selection \
#     --iterations 200 \
#     --baseline outputs/hpo_pysr_20260407_152534

# sbatch run.sh run_openevolve_pysr.py \
#     --operator-type bundle \
#     --iterations 200 \
#     --baseline outputs/hpo_pysr_20260407_152534

# sbatch run.sh evolve_pysr.py --operator_type selection --baseline outputs/hpo_pysr_20260407_152534 --generations 50

# sbatch run.sh run_openevolve_pysr.py \
#     --operator-type survival \
#     --iterations 200

# sbatch run.sh run_openevolve_pysr.py \
#     --operator-type mutation \
#     --iterations 200


# sbatch run.sh evolve_pysr.py --operator_type survival --fitness_metric gt --split splits/train.txt
