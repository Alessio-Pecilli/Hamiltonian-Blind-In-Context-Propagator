#!/usr/bin/env bash
# Serial HBICP pipeline for CINECA (SMOKE=1: tiny run to test the logic on a laptop).
# Idempotent: finished stages (results/<name>/results.json) are skipped, interrupted trainings
# resume from runs/<name>/last.pt (written atomically every ckpt_every steps). Safe to re-run any time.
#   A  n8_resid_wide  residual anchor, d=256 L=6 model, 20k steps   (is it capacity?)
#   B  n8_resid_long  residual anchor, local model, 60k steps        (is it training length?)
#   C  n10_resid      residual anchor, hpc model, n=10 qubits        (do the gains appear at larger n?)
#   D  n10_small      residual anchor, SMALL model, n=10, same data/steps as C   (size vs n)
#   E  n12_small      residual anchor, SMALL model, n=12 (needs G first)
#   G  n12 datasets only (CPU, slow)
#   R  n10_small_rel  re-evaluation of n10_small (no training) with the relative metrics
#   F  n10_small_norm as D, with the amplitude-normalised loss (loss.amp_norm=true)
#   V  n10_small_varh as D, trained on 64 future steps with the horizon sampled in [8, 64]
#   S  n10_small_roll as D, roll out of 4 blocks of 16 steps with scheduled sampling, evaluated the same way;
#      plus n10_small_blk32: the plain model of D evaluated as a roll out of 2 blocks of 32 (no retraining)
#   P  n10_sets_roll  as S, but trained on 64 fixed Hamiltonians (125 initial states each) and tested on 20 new
#      ones (and on the 64 seen ones with new states); baselines: in-context DMD and a library of the 64 per-set
#      DMD operators mixed with weights fitted on the context. Plus n10_small_roll (8000 Hamiltonians) on the same test.
#   X  n10_small_roll re-evaluated with every context ending at the same step (--start 128 and 64): separates the
#      effect of the context length from that of the point of the trajectory (windows otherwise all start at t = 0)
#   W  n10_small_roll_we4  as S, with the pair correlators weighted 4x in the loss (loss.w_edge=4: same scale as the
#      single-qubit terms). The stop-gradient probe of (h, J, adj) is on: it does not touch the body (no Hamiltonian
#      enters the model), it only tells whether the couplings can be read from the features and whether that improves with T.
#   Q  n10_grp_base / n10_grp_swap: as S (with the default loss, correlators x4) on 2000 TFIM Hamiltonians x 4 initial
#      states, batches of pairs of trajectories of the same Hamiltonian. base: no extra loss (control, same data and
#      batches); swap: each window is also predicted with the generator of its partner (loss.lambda_swap=1), so the
#      generator has to depend on the Hamiltonian only. Tested on single trajectories of new Hamiltonians (datasets/n10),
#      from t=0 and with every context ending at step 128 (does the error now go down with T?).
#   M  n10_mix_roll   as S, trained on six families of Hamiltonians mixed (tfim, xxz, heisenberg, lr_ising and the open
#      chains of the older project; 2000 each), tested on the mixed test set and on each family; the TFIM-only model
#      of S (n10_small_roll) is evaluated on the same files, and the mixed model on the TFIM test of S.
#   T  n10_small_roll and n10_small_roll_we4 evaluated on 500 TRAINING trajectories (T up to 64): train vs test error,
#      on the correlators above all (optimisation/capacity limit if the train error is as high as the test one).
#   Y  n10_fam_<family>: as M, but one model per family, trained on that family only (its 2000 Hamiltonians from the
#      mixed file) and tested on it; compared with the mixed model of M on the same test files.
#   Z  n10_grp_pool4: as Q, on the same 2000 Hamiltonians x 4 states, but in groups of 4 trajectories of one Hamiltonian
#      and every window predicted with the MEAN generator of its group (train.group=4), at test too (--group K): tested
#      on 20 new Hamiltonians x 25 states (datasets/n10sets/test.h5) with K = 1, 2, 4, 8 trajectories per group; the
#      pair model of Q without pooling (n10_grp_base) evaluated the same way (pooling at test time only).
#   O  n10_overfit_small / _wide: one fixed batch of 32 windows, 10000 steps (train.py --overfit), small and large model:
#      relative error of single-qubit and pair terms on that batch (rel_n, rel_e in train.log). Not reaching low rel_e on
#      one batch means the read-out of the correlators cannot represent them (capacity/structure), not an optimisation issue.
#   L  n10_ls_roll: as W (correlators x4, roll out of 4 blocks of 16) plus the least-squares estimate of a generic 2-local
#      Hamiltonian (all 3n fields and 9n(n-1)/2 couplings, ridge) computed from the context only, as an extra input of the
#      generator, and z_0 also from the pair features (model.ls_prior, model.z0_pair). Tested from t=0 and with every
#      context ending at step 128; the model of W is re-evaluated at step 128 for comparison.
#   N  n10_overfit_ls: as O (one fixed batch, small model) with the least-squares input of L.
#   J  n10_ls_pool4: as Z (groups of 4 trajectories of one Hamiltonian, mean generator) with the input of L, the estimate
#      also from the stacked equations of the group; tested on 20 new Hamiltonians x 25 states with K = 1, 2, 4, 8.
#   U / I  exact simulation from the context only (eval/exact_fit.py, no model): generic 2-local H by least squares,
#      state fitted (hl_ls_state), H and state refined together (hl_ls_joint), free Hermitian 1024x1024 generator on the
#      full state (free_h: uncompressed latent, no structure). 12 test trajectories; U from t=0, I every context ending at 128.
#   K  n10_state (+ n10_state_fid, fidelity loss only): preliminary model that learns the quantum STATE from the context (state_train.py, model/state_head.py):
#      body + MPS head (bond dimension 32), trained on 4000 training trajectories with their true states (regenerated
#      from the seeds, tools/make_states.py); tested on 12 test trajectories from t=0 and with contexts ending at 128:
#      state fidelity and forecasts by exact evolution of the estimated state (true H, least-squares H, joint refinement),
#      plus the identifiability check (true state perturbed to fidelity 0.5, then refined).
#   H  paper, round 2, contexts T <= 64 only (inside the training range): (a) the single-family models of Y and the
#      six-family model of M on each family's test with every context ending at step 64 (--start 64); (b) the reference
#      model of S from t = 0 and with --start 64, with the relative error of the connected correlators and of the
#      product of the means (rel_rmse_c / rel_rmse_d); the --start 64 export also carries example trajectories.
#   DL global DLinear (eval/dlinear.py, protocol of Perciavalle et al.): one channel-shared linear map from the last T+1
#      frames to the next 64 on the trend + seasonal split, ridge in closed form on every window of the training file;
#      fitted on the TFIM (8000 Hamiltonians), on the six families and on the 64 fixed Hamiltonians, tested on the
#      matching test files (mixed, per family, seen / new Hamiltonians) from t = 0 and with every context ending at 64.
#      Plus the in-context AR(p) with coefficients shared by every channel (eval/baselines.py: ar_shared, no training,
#      p = T/4, T/2, T, and T/2 on the centred data) on the TFIM and the mixed test.
#   EN the reference model of S on 500 test Hamiltonians of datasets/n10 (same seeds, same H) whose initial states are
#      products of Haar-random two-qubit states on random pairs (large connected correlators from t = 0): out of
#      distribution, no training.
#   DD / DS / DN  dissipative dynamics (data/lindblad.py): the Hamiltonians and initial states of datasets/n10 (same seeds)
#      plus amplitude damping and dephasing on every qubit, rates drawn per trajectory (density matrix on the GPU).
#      DD: data only. DS: n10_diss_S, the recipe of S (correlators weighted 1, as n10_small_roll) with the non-Hermitian
#      part S of the latent generator on (model.use_S=true); DN: n10_diss_noS, the same with use_S=false (control).
#      Tested from t = 0 and with every context ending at 64 (T <= 64) against DMD; DS also evaluates the closed-system
#      model of S on the same test. DS and DN can run in parallel once DD is done.
#   FD / FS / FN  as DD / DS / DN with strong dissipation: both rates log-uniform in [0.1, 1] (comparable to J, h in
#      [0.5, 1.5]), 8 Strang substeps (max error 5e-5 at rate 1 against the exact superoperator, n = 3), data in
#      datasets/n10diss_strong; runs n10_dstrong_S / n10_dstrong_noS (steps STEPS_FS), from t = 0 only. FS / FN also
#      evaluate n10_diss_S / n10_diss_noS (trained on the weak rates) on the same test, no training. results.json carries
#      the open-system extras of eval/metrics.py: open_metrics (Z vs X, Y, bands of rate, revivals).
#      Plus n10_dstrong_S / _noS in one shot (no --block: the 64 steps from the latent dynamics alone, beyond the training H).
#   SR<k> / SM<k>  more seeds (k = 1, 2, ...): the reference model of S (correlators weighted 1, as n10_small_roll) and
#      the six-family model of M retrained with train.seed = k, same data and steps: n10_small_roll_seed<k> on the TFIM test
#      (from t = 0 and with every context ending at 64), n10_mix_roll_seed<k> on the mixed test and on each family's test;
#      T <= 64, model only (the baselines are those of the seed-0 runs). One job per stage, in parallel.
#   DP the protocol of Perciavalle et al. proper: one DLinear map per fixed Hamiltonian of datasets/n10sets (eval/dlinear.py
#      --by_set, fitted on that Hamiltonian's 125 training trajectories only), tested on new initial states of the same
#      Hamiltonians (test_seen, baseline dlinear_set: it knows the Hamiltonian), T = 8..96 from t = 0 and T <= 64 with every
#      context ending at 64; plus the model of P (n10_sets_roll) at T = 96 on the same test (96 + 64 = 160: inside training).
# A fair-HL baseline (CPU) runs in the background next to A/B/C.
set -o pipefail
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8
MAIL=${MAIL:-alessiopecilli@gmail.com}
W=${SLURM_CPUS_PER_TASK:-4}
STATE=state; mkdir -p "$STATE" runs results logs
STAGES=${STAGES:-"A B C"}
TAG=$(echo $STAGES | tr -d " ")   # one done/failed marker per set of stages
rm -f "$STATE/failed_$TAG"
RES=(model.residual=true)
SMALL=(model.d=128 model.de=32 model.nh=4 model.L=3 model.m=32 model.K=32)
WIDE=(model.d=256 model.de=64 model.nh=8 model.L=6 model.m=64 model.K=64)
LSP=(model.ls_prior=true model.z0_pair=true)
if [ "${SMOKE:-0}" = 1 ]; then
  MAIL=""; STEPS_A=${STEPS_A:-20}; STEPS_B=${STEPS_B:-30}; STEPS_C=${STEPS_C:-10}; STEPS_D=${STEPS_D:-10}; STEPS_E=${STEPS_E:-10}; STEPS_F=${STEPS_F:-10}; STEPS_V=${STEPS_V:-10}; STEPS_S=${STEPS_S:-10}; STEPS_P=${STEPS_P:-10}; STEPS_M=${STEPS_M:-10}; STEPS_W=${STEPS_W:-10}; STEPS_Q=${STEPS_Q:-10}; STEPS_Y=${STEPS_Y:-10}; STEPS_Z=${STEPS_Z:-10}; STEPS_O=${STEPS_O:-10}; STEPS_L=${STEPS_L:-10}; STEPS_J=${STEPS_J:-10}; STEPS_K=${STEPS_K:-10}; STEPS_FS=${STEPS_FS:-10}; KX=(--max_traj 1 --iters 5 --workers 0); NST=8
  CK=(train.ckpt_every=10 train.eval_every=1000000 train.batch_size=2 train.T_max=32 train.H=8); EV=(--max_traj 2 --batch_size 2); HL_N=1; HL_T="16"
else
  STEPS_A=${STEPS_A:-20000}; STEPS_B=${STEPS_B:-60000}; STEPS_C=${STEPS_C:-40000}; STEPS_D=${STEPS_D:-40000}; STEPS_E=${STEPS_E:-40000}; STEPS_F=${STEPS_F:-40000}; STEPS_V=${STEPS_V:-40000}; STEPS_S=${STEPS_S:-40000}; STEPS_P=${STEPS_P:-40000}; STEPS_M=${STEPS_M:-40000}; STEPS_W=${STEPS_W:-40000}; STEPS_Q=${STEPS_Q:-40000}; STEPS_Y=${STEPS_Y:-40000}; STEPS_Z=${STEPS_Z:-40000}; STEPS_O=${STEPS_O:-10000}; STEPS_L=${STEPS_L:-40000}; STEPS_J=${STEPS_J:-40000}; STEPS_K=${STEPS_K:-20000}; STEPS_FS=${STEPS_FS:-40000}; KX=(); NST=4000
  CK=(); EV=(); HL_N=${HL_N:-20}; HL_T="16 32 64"
fi

notify() {
  echo "[notify] $*"
  if [ -n "$MAIL" ] && command -v mail >/dev/null 2>&1; then echo "$*" | mail -s "HBICP: $*" "$MAIL" 2>/dev/null || true; fi
}
FAILED=0
EVX=()  # extra eval arguments of the next stage (e.g. --block)
fail() { echo "[FAIL] $*"; notify "FAIL $*"; FAILED=1; }

cur_step() {  # step stored in <dir>/last.pt; a corrupt checkpoint is set aside and counts as 0
  local p=$1/last.pt
  [ -f "$p" ] || { echo 0; return; }
  python -c "import sys,torch;print(torch.load(sys.argv[1],map_location='cpu',weights_only=False)['step'])" "$p" 2>/dev/null \
    || { mv "$p" "$p.bad"; echo 0; }
}

make_data() {  # make_data <target> <dir> <workers>
  [ -f "$2/.ok" ] && return 0
  bash scripts/make_datasets.sh "$1" "$3" && touch "$2/.ok"
}

stage() {  # stage <name> <preset> <steps> <test.h5> "<T list>" "<baselines>" [overrides...]
  local name=$1 preset=$2 steps=$3 test=$4 Ts=$5 bl=$6; shift 6
  local d=runs/$name res=results/$name s
  if [ -f "$res/results.json" ]; then echo "[$name] already done, skip"; return 0; fi
  mkdir -p "$d"
  s=$(cur_step "$d")
  if [ "$s" -lt "$steps" ]; then
    local a=(train.py --preset "$preset" --set "train.steps=$steps" train.seed=0 "train.out_dir=$d" "${CK[@]}" "$@")
    [ -f "$d/last.pt" ] && a+=(--resume "$d/last.pt")
    echo "[$name] $(date) train from step $s to $steps"
    python "${a[@]}" 2>&1 | tee -a "$d/train.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { fail "$name train"; return 1; }
  fi
  s=$(cur_step "$d")
  [ "$s" -ge "$steps" ] || { fail "$name stopped at step $s < $steps"; return 1; }
  echo "[$name] $(date) eval"
  python -m eval.evaluate --ckpt "$d/last.pt" --data "$test" --T $Ts --horizon 64 --baselines $bl "${EV[@]}" "${EVX[@]}" --out "$res" 2>&1 | tee -a "$d/eval.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { fail "$name eval"; return 1; }
  notify "$name finished ($steps steps)"
}

reeval() {  # reeval <run> <out> <test.h5> "<T list>" "<baselines>": eval only, of a finished run
  local res=results/$2
  if [ -f "$res/results.json" ]; then echo "[$2] already done, skip"; return 0; fi
  [ -f "runs/$1/last.pt" ] || { fail "$2: runs/$1/last.pt missing"; return 1; }
  echo "[$2] $(date) eval of runs/$1"
  python -m eval.evaluate --ckpt "runs/$1/last.pt" --data "$3" --T $4 --horizon 64 --baselines $5 "${EV[@]}" "${EVX[@]}" --out "$res" 2>&1 | tee -a "runs/$1/eval_rel.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { fail "$2 eval"; return 1; }
  notify "$2 finished"
}

bline() {  # bline <out> <test.h5> "<T list>" "<baselines>": baselines only, no model
  local res=results/$1
  if [ -f "$res/results.json" ]; then echo "[$1] already done, skip"; return 0; fi
  echo "[$1] $(date) baselines $4"
  python -m eval.evaluate --data "$2" --T $3 --horizon 64 --baselines $4 "${EVX[@]}" "${EV[@]}" --out "$res" 2>&1 | tee -a "logs/$1.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { fail "$1"; return 1; }
  notify "$1 finished"
}

n10data() {
  if [ "${SMOKE:-0}" = 1 ]; then
    [ -f datasets/n10/.ok ] || { for sp in train:1 val:2 test:3; do python -m data.generate --family tfim --dt 0.1 --workers 2 --n 10 --ntraj 4 --L_traj 193 --seed ${sp#*:} --out datasets/n10/${sp%:*}.h5 || return 1; done; touch datasets/n10/.ok; }
  else make_data hpc datasets/n10 "$W"; fi
}

diag() {  # k* on train vs test windows (n=8 only)
  local name=$1 split out=results/$1_traintest
  for split in train test; do
    [ -f "$out/$split/results.json" ] || python -m eval.evaluate --ckpt "runs/$name/last.pt" --data "datasets/n8/$split.h5" \
      --T 8 16 32 64 --horizon 64 --baselines --max_traj 64 --batch_size 16 --out "$out/$split" >> "runs/$name/eval.log" 2>&1
  done
}

gen12() {  # n=12 data (slow on CPU); skipped when already generated
  if [ "${SMOKE:-0}" = 1 ]; then
    [ -f datasets/n12/.ok ] && return 0
    for sp in train:1 val:2 test:3; do python -m data.generate --family tfim --dt 0.1 --workers 2 --n 12 --ntraj 4 --L_traj 193 --seed ${sp#*:} --out datasets/n12/${sp%:*}.h5 || return 1; done
    touch datasets/n12/.ok
  else make_data n12 datasets/n12 "$W"; fi
}

echo "=== pipeline start $(date) stages=$STAGES smoke=${SMOKE:-0} ==="
python -m pytest -q tests 2>&1 | tail -3

# fair HL baseline (CPU) in the background; independent of the models
HLPID=""
case " $STAGES " in *" A "*|*" B "*)
make_data local datasets/n8 "$W" || { fail "n8 datasets"; exit 1; }
if [ ! -f results/hl_fair/results.json ]; then
  ( OMP_NUM_THREADS=2 python -m eval.evaluate --data datasets/n8/test.h5 --T $HL_T --horizon 64 \
      --baselines hl_fair_o0 hl_fair_fit --max_traj "$HL_N" --out results/hl_fair > logs/hl_fair.log 2>&1 \
    && notify "hl_fair finished" || fail "hl_fair" ) &
  HLPID=$!
fi

esac

for s in $STAGES; do
  case $s in
    A) stage n8_resid_wide local "$STEPS_A" datasets/n8/test.h5 "8 16 32 64 96 127" "persistence dmd dmd4 oracle hl_oracle" "${RES[@]}" "${WIDE[@]}" && diag n8_resid_wide ;;
    B) stage n8_resid_long local "$STEPS_B" datasets/n8/test.h5 "8 16 32 64 96 127" "persistence dmd dmd4 oracle hl_oracle" "${RES[@]}" && diag n8_resid_long ;;
    C)
      if [ "${SMOKE:-0}" = 1 ]; then
        [ -f datasets/n10/.ok ] || { for sp in train:1 val:2 test:3; do python -m data.generate --family tfim --dt 0.1 --workers 2 --n 10 --ntraj 4 --L_traj 193 --seed ${sp#*:} --out datasets/n10/${sp%:*}.h5 || fail "n10 smoke data"; done; touch datasets/n10/.ok; }
      else make_data hpc datasets/n10 "$W" || { fail "n10 datasets"; continue; }; fi
      stage n10_resid hpc "$STEPS_C" datasets/n10/test.h5 "8 16 32 64 128" "persistence dmd dmd4 oracle" "${RES[@]}" ;;
    D)
      if [ "${SMOKE:-0}" = 1 ]; then
        [ -f datasets/n10/.ok ] || { for sp in train:1 val:2 test:3; do python -m data.generate --family tfim --dt 0.1 --workers 2 --n 10 --ntraj 4 --L_traj 193 --seed ${sp#*:} --out datasets/n10/${sp%:*}.h5 || fail "n10 smoke data"; done; touch datasets/n10/.ok; }
      else make_data hpc datasets/n10 "$W" || { fail "n10 datasets"; continue; }; fi
      stage n10_small hpc "$STEPS_D" datasets/n10/test.h5 "8 16 32 64 128" "persistence dmd dmd4 oracle" "${RES[@]}" "${SMALL[@]}" ;;
    G) gen12 || fail "n12 datasets" ;;
    R)
      n10data || { fail "n10 datasets"; continue; }
      reeval n10_small n10_small_rel datasets/n10/test.h5 "8 16 32 64 128" "persistence dmd dmd4 oracle" ;;
    F)
      n10data || { fail "n10 datasets"; continue; }
      stage n10_small_norm hpc "$STEPS_F" datasets/n10/test.h5 "8 16 32 64 128" "persistence dmd dmd4 oracle" "${RES[@]}" "${SMALL[@]}" loss.amp_norm=true ;;
    V)
      n10data || { fail "n10 datasets"; continue; }
      stage n10_small_varh hpc "$STEPS_V" datasets/n10/test.h5 "8 16 32 64 128" "persistence dmd dmd4 oracle" "${RES[@]}" "${SMALL[@]}"         train.var_horizon=true train.H=64 train.H_min=8 train.T_max=96 ;;  # train trajectories are 161 long: T_max + 64 must fit
    S)
      n10data || { fail "n10 datasets"; continue; }
      EVX=(--block 32); reeval n10_small n10_small_blk32 datasets/n10/test.h5 "8 16 32 64 128" "persistence dmd dmd4 oracle"
      EVX=(--block 16); stage n10_small_roll hpc "$STEPS_S" datasets/n10/test.h5 "8 16 32 64 128" "persistence dmd dmd4 oracle" "${RES[@]}" "${SMALL[@]}"         train.H=16 train.rollout_blocks=4 train.T_max=96
      EVX=() ;;
    P)
      if [ "${SMOKE:-0}" = 1 ]; then
        [ -f datasets/n10sets/.ok ] || { for sp in train:161:1:4 val:161:2:2 test:192:3:2 test_seen:192:4:4; do IFS=: read f L s k <<< "$sp"
          python -m data.generate --dt 0.1 --n 10 --ntraj 8 --L_traj $L --seed $s --n_sets $k --set_seed $([ $f = test_seen ] && echo 1 || echo $s) --out datasets/n10sets/$f.h5; done; touch datasets/n10sets/.ok; } || { fail "sets smoke data"; continue; }
      else make_data sets datasets/n10sets "$W" || { fail "n10sets datasets"; continue; }; fi
      [ -f datasets/n10sets/dmd_lib.npy ] || python -m eval.baselines --train datasets/n10sets/train.h5 --out datasets/n10sets/dmd_lib.npy || { fail "dmd lib"; continue; }
      export HBICP_DMD_LIB=$PWD/datasets/n10sets/dmd_lib.npy
      D10S=(data.train=datasets/n10sets/train.h5 data.val=datasets/n10sets/val.h5 data.test=datasets/n10sets/test.h5)
      EVX=(--block 16)
      stage n10_sets_roll hpc "$STEPS_P" datasets/n10sets/test.h5 "8 16 32 64 128" "persistence dmd dmd_lib" "${RES[@]}" "${SMALL[@]}"         train.H=16 train.rollout_blocks=4 train.T_max=96 "${D10S[@]}"         && reeval n10_sets_roll n10_sets_roll_seen datasets/n10sets/test_seen.h5 "8 16 32 64 128" "persistence dmd dmd_lib"
      [ -f runs/n10_small_roll/last.pt ] && reeval n10_small_roll n10_small_roll_on_sets datasets/n10sets/test.h5 "8 16 32 64 128" ""
      EVX=() ;;
    X)
      n10data || { fail "n10 datasets"; continue; }
      for st in 128 64; do
        EVX=(--block 16 --start $st); reeval n10_small_roll n10_small_roll_start$st datasets/n10/test.h5 "8 16 32 64 128" "persistence dmd dmd4"
      done
      EVX=() ;;
    W)
      n10data || { fail "n10 datasets"; continue; }
      EVX=(--block 16)
      stage n10_small_roll_we4 hpc "$STEPS_W" datasets/n10/test.h5 "8 16 32 64 128" "persistence dmd dmd4" "${RES[@]}" "${SMALL[@]}" \
        train.H=16 train.rollout_blocks=4 train.T_max=96 loss.w_edge=4 model.probe=true loss.lambda_probe=1.0
      EVX=() ;;
    Q)
      n10data || { fail "n10 datasets"; continue; }
      if [ "${SMOKE:-0}" = 1 ]; then
        [ -f datasets/n10grp/.ok ] || { python -m data.generate --family tfim --dt 0.1 --workers 2 --n 10 --ntraj 8 --L_traj 161 --seed 71 \
          --n_sets 4 --set_seed 71 --out datasets/n10grp/train.h5 && touch datasets/n10grp/.ok; } || { fail "groups smoke data"; continue; }
      else make_data groups datasets/n10grp "$W" || { fail "n10grp datasets"; continue; }; fi
      DGRP=(data.train=datasets/n10grp/train.h5 train.pair_batches=true)
      for v in base:0 swap:1; do
        EVX=(--block 16)
        stage n10_grp_${v%:*} hpc "$STEPS_Q" datasets/n10/test.h5 "8 16 32 64 128" "persistence dmd dmd4" "${RES[@]}" "${SMALL[@]}" \
          train.H=16 train.rollout_blocks=4 train.T_max=96 "${DGRP[@]}" loss.lambda_swap=${v#*:}
        EVX=(--block 16 --start 128); [ -f runs/n10_grp_${v%:*}/last.pt ] && reeval n10_grp_${v%:*} n10_grp_${v%:*}_start128 datasets/n10/test.h5 "8 16 32 64 128" "persistence dmd dmd4"
      done
      EVX=() ;;
    M)
      FAMS="tfim xxz heisenberg lr_ising chain chain_dis"
      if [ "${SMOKE:-0}" = 1 ]; then
        [ -f datasets/n10mix/.ok ] || { for sp in train:161:1:mix val:161:2:mix test:192:3:mix $(for f in $FAMS; do echo test_$f:192:4:$f; done); do IFS=: read f L sd fam <<< "$sp"
          python -m data.generate --dt 0.1 --workers 2 --n 10 --ntraj 6 --L_traj $L --seed $sd --family $fam --out datasets/n10mix/$f.h5 || break; done; [ -f datasets/n10mix/test_chain_dis.h5 ] && touch datasets/n10mix/.ok; } || { fail "mix smoke data"; continue; }
      else make_data mix datasets/n10mix "$W" || { fail "n10mix datasets"; continue; }; fi
      n10data || { fail "n10 datasets"; continue; }
      DMIX=(data.train=datasets/n10mix/train.h5 data.val=datasets/n10mix/val.h5 data.test=datasets/n10mix/test.h5)
      EVX=(--block 16)
      stage n10_mix_roll hpc "$STEPS_M" datasets/n10mix/test.h5 "8 16 32 64 128" "persistence dmd dmd4" "${RES[@]}" "${SMALL[@]}" \
        train.H=16 train.rollout_blocks=4 train.T_max=96 "${DMIX[@]}"
      if [ -f runs/n10_mix_roll/last.pt ]; then
        reeval n10_mix_roll n10_mix_roll_on_n10 datasets/n10/test.h5 "8 16 32 64 128" ""
        for f in $FAMS; do reeval n10_mix_roll n10_mix_roll_on_$f datasets/n10mix/test_$f.h5 "8 16 32 64 128" "persistence dmd dmd4"; done
      fi
      if [ -f runs/n10_small_roll/last.pt ]; then   # the TFIM-only model on the same files: what the diversity buys
        reeval n10_small_roll n10_small_roll_on_mix datasets/n10mix/test.h5 "8 16 32 64 128" ""
        for f in $FAMS; do reeval n10_small_roll n10_small_roll_on_$f datasets/n10mix/test_$f.h5 "8 16 32 64 128" ""; done
      fi
      EVX=() ;;
    T)
      n10data || { fail "n10 datasets"; continue; }
      EVX=(--block 16 --max_traj 500)   # train trajectories are 161 long: T up to 64 with H=64
      for r in n10_small_roll n10_small_roll_we4; do
        reeval $r ${r}_on_train datasets/n10/train.h5 "8 16 32 64" "persistence dmd dmd4"
      done
      EVX=() ;;
    Y)
      if [ "${SMOKE:-0}" = 1 ]; then [ -f datasets/n10mix/.ok ] || { fail "Y needs the mix data (run M first)"; continue; }
      else make_data mix datasets/n10mix "$W" || { fail "n10mix datasets"; continue; }; fi
      for f in tfim xxz heisenberg lr_ising chain chain_dis; do
        for sp in train val; do
          o=datasets/n10fam/$f/$sp.h5
          [ -f $o ] || { mkdir -p ${o%/*} && python -m tools.split_family datasets/n10mix/$sp.h5 $f $o.tmp && mv $o.tmp $o; } || { fail "split $f $sp"; continue 2; }
        done
        EVX=(--block 16)
        stage n10_fam_$f hpc "$STEPS_Y" datasets/n10mix/test_$f.h5 "8 16 32 64 128" "persistence dmd dmd4" "${RES[@]}" "${SMALL[@]}" \
          train.H=16 train.rollout_blocks=4 train.T_max=96 data.train=datasets/n10fam/$f/train.h5 data.val=datasets/n10fam/$f/val.h5 data.test=datasets/n10mix/test_$f.h5
      done
      EVX=() ;;
    Z)
      n10data || { fail "n10 datasets"; continue; }
      [ -f datasets/n10grp/.ok ] || make_data groups datasets/n10grp "$W" || { fail "n10grp datasets"; continue; }
      [ -f datasets/n10sets/.ok ] || make_data sets datasets/n10sets "$W" || { fail "n10sets datasets"; continue; }
      EVX=(--block 16)
      stage n10_grp_pool4 hpc "$STEPS_Z" datasets/n10sets/test.h5 "8 16 32 64 128" "persistence dmd dmd4" "${RES[@]}" "${SMALL[@]}" \
        train.H=16 train.rollout_blocks=4 train.T_max=96 data.train=datasets/n10grp/train.h5 train.group=4
      for r in n10_grp_pool4 n10_grp_base; do
        [ -f runs/$r/last.pt ] || continue
        [ $r = n10_grp_base ] && { EVX=(--block 16); reeval $r ${r}_k1 datasets/n10sets/test.h5 "8 16 32 64 128" ""; }
        for k in 2 4 8; do EVX=(--block 16 --group $k); reeval $r ${r}_k$k datasets/n10sets/test.h5 "8 16 32 64 128" ""; done
      done
      EVX=() ;;
    O)
      n10data || { fail "n10 datasets"; continue; }
      for v in small wide; do   # one fixed batch of 32 windows: can the model fit the correlators at all?
        d=runs/n10_overfit_$v; grep -q "overfit check" $d/train.log 2>/dev/null && continue; mkdir -p $d
        [ $v = small ] && M=("${SMALL[@]}") || M=("${WIDE[@]}")
        python train.py --preset hpc --overfit --set train.steps=$STEPS_O train.seed=0 train.out_dir=$d "${CK[@]}" "${RES[@]}" "${M[@]}" \
          train.H=16 train.T_max=96 train.log_every=100 2>&1 | tee $d/train.log
        [ "${PIPESTATUS[0]}" -eq 0 ] || fail "overfit $v"
      done ;;
    L)
      n10data || { fail "n10 datasets"; continue; }
      EVX=(--block 16)
      stage n10_ls_roll hpc "$STEPS_L" datasets/n10/test.h5 "8 16 32 64 128" "persistence dmd dmd4" "${RES[@]}" "${SMALL[@]}"         train.H=16 train.rollout_blocks=4 train.T_max=96 "${LSP[@]}"
      EVX=(--block 16 --start 128)
      [ -f runs/n10_ls_roll/last.pt ] && reeval n10_ls_roll n10_ls_roll_start128 datasets/n10/test.h5 "8 16 32 64 128" "persistence dmd dmd4"
      [ -f runs/n10_small_roll_we4/last.pt ] && reeval n10_small_roll_we4 n10_small_roll_we4_start128 datasets/n10/test.h5 "8 16 32 64 128" ""
      EVX=() ;;
    N)
      n10data || { fail "n10 datasets"; continue; }
      d=runs/n10_overfit_ls
      if ! grep -q "overfit check" $d/train.log 2>/dev/null; then
        mkdir -p $d
        python train.py --preset hpc --overfit --set train.steps=$STEPS_O train.seed=0 train.out_dir=$d "${CK[@]}" "${RES[@]}" "${SMALL[@]}"           "${LSP[@]}" train.H=16 train.T_max=96 train.log_every=100 2>&1 | tee $d/train.log
        [ "${PIPESTATUS[0]}" -eq 0 ] || fail "overfit ls"
      fi ;;
    J)
      n10data || { fail "n10 datasets"; continue; }
      [ -f datasets/n10grp/.ok ] || make_data groups datasets/n10grp "$W" || { fail "n10grp datasets"; continue; }
      [ -f datasets/n10sets/.ok ] || make_data sets datasets/n10sets "$W" || { fail "n10sets datasets"; continue; }
      EVX=(--block 16)
      stage n10_ls_pool4 hpc "$STEPS_J" datasets/n10sets/test.h5 "8 16 32 64 128" "persistence dmd dmd4" "${RES[@]}" "${SMALL[@]}"         train.H=16 train.rollout_blocks=4 train.T_max=96 data.train=datasets/n10grp/train.h5 train.group=4 "${LSP[@]}"
      if [ -f runs/n10_ls_pool4/last.pt ]; then
        for k in 2 4 8; do EVX=(--block 16 --group $k); reeval n10_ls_pool4 n10_ls_pool4_k$k datasets/n10sets/test.h5 "8 16 32 64 128" ""; done
      fi
      EVX=() ;;
    U)
      n10data || { fail "n10 datasets"; continue; }
      EVX=(--max_traj 12)
      bline n10_exact datasets/n10/test.h5 "8 16 32 64 128" "hl_ls_state hl_ls_joint free_h"
      EVX=() ;;
    I)
      n10data || { fail "n10 datasets"; continue; }
      EVX=(--max_traj 12 --start 128)
      bline n10_exact_start128 datasets/n10/test.h5 "8 16 32 64 128" "hl_ls_state hl_ls_joint free_h"
      EVX=() ;;
    K)
      n10data || { fail "n10 datasets"; continue; }
      for sp in train:$NST test:50; do
        o=datasets/n10/states_${sp%:*}.h5
        [ -f $o ] || { python -m tools.make_states datasets/n10/${sp%:*}.h5 $o.tmp --ntraj ${sp#*:} --workers $W && mv $o.tmp $o; } || { fail "states ${sp%:*}"; continue 2; }
      done
      for v in "n10_state:" "n10_state_fid:--lam_obs 0 --no_pert"; do   # fidelity + observables / fidelity only
        r=${v%%:*}; [ -f results/${r}_start128/results.json ] && continue; mkdir -p "runs/$r"
        python state_train.py --train datasets/n10/train.h5 --train_states datasets/n10/states_train.h5           --test datasets/n10/test.h5 --test_states datasets/n10/states_test.h5 --out runs/$r --steps $STEPS_K           ${v#*:} "${KX[@]}" 2>&1 | tee -a runs/$r/train_eval.log
        [ "${PIPESTATUS[0]}" -eq 0 ] && notify "$r finished" || fail "$r"
      done ;;
    H)
      n10data || { fail "n10 datasets"; continue; }
      make_data mix datasets/n10mix "$W" || { fail "n10mix datasets"; continue; }
      EVX=(--block 16 --start 64)
      for f in tfim xxz heisenberg lr_ising chain chain_dis; do
        reeval n10_fam_$f n10_fam_${f}_start64 datasets/n10mix/test_$f.h5 "8 16 32 64" "persistence dmd dmd4"
        reeval n10_mix_roll n10_mix_roll_on_${f}_start64 datasets/n10mix/test_$f.h5 "8 16 32 64" ""
      done
      reeval n10_small_roll n10_small_roll_conn_start64 datasets/n10/test.h5 "8 16 32 64" "persistence dmd dmd4"
      EVX=(--block 16)
      reeval n10_small_roll n10_small_roll_conn datasets/n10/test.h5 "8 16 32 64" "persistence dmd dmd4"
      EVX=() ;;
    DL)
      n10data || { fail "n10 datasets"; continue; }
      make_data mix datasets/n10mix "$W" || { fail "n10mix datasets"; continue; }
      make_data sets datasets/n10sets "$W" || { fail "n10sets datasets"; continue; }
      for d in n10 n10mix n10sets; do
        [ -f datasets/$d/dlinear.npz ] || { python -m eval.dlinear --train datasets/$d/train.h5 --val datasets/$d/val.h5 --T 8 16 32 64           --out datasets/$d/dlinear_tmp.npz 2>&1 | tee -a logs/dlinear_$d.log && mv datasets/$d/dlinear_tmp.npz datasets/$d/dlinear.npz; }
      done
      for st in 0 64; do
        sfx=""; EVX=(); [ $st = 0 ] || { sfx=_start$st; EVX=(--start $st); }
        bline n10_arshare$sfx datasets/n10/test.h5 "8 16 32 64" "ar_q ar_h ar_f ar_hc"
        bline n10mix_arshare$sfx datasets/n10mix/test.h5 "8 16 32 64" "ar_q ar_h ar_f ar_hc"
        [ -f datasets/n10/dlinear.npz ] && { export HBICP_DLINEAR=$PWD/datasets/n10/dlinear.npz; bline n10_dlinear$sfx datasets/n10/test.h5 "8 16 32 64" "dlinear"; } || fail "dlinear n10"
        if [ -f datasets/n10mix/dlinear.npz ]; then
          export HBICP_DLINEAR=$PWD/datasets/n10mix/dlinear.npz
          bline n10mix_dlinear$sfx datasets/n10mix/test.h5 "8 16 32 64" "dlinear"
          for f in tfim xxz heisenberg lr_ising chain chain_dis; do bline n10mix_dlinear_$f$sfx datasets/n10mix/test_$f.h5 "8 16 32 64" "dlinear"; done
        else fail "dlinear n10mix"; fi
        if [ -f datasets/n10sets/dlinear.npz ]; then
          export HBICP_DLINEAR=$PWD/datasets/n10sets/dlinear.npz
          bline n10sets_dlinear$sfx datasets/n10sets/test.h5 "8 16 32 64" "dlinear"
          bline n10sets_dlinear_seen$sfx datasets/n10sets/test_seen.h5 "8 16 32 64" "dlinear"
        else fail "dlinear n10sets"; fi
      done
      EVX=() ;;
    EN)
      n10data || { fail "n10 datasets"; continue; }
      [ -f datasets/n10pairs/.ok ] || { python -m data.generate --n 10 --ntraj 500 --L_traj 192 --seed 13 --init pairs --workers "$W"         --out datasets/n10pairs/test.h5 && touch datasets/n10pairs/.ok; } || { fail "pairs data"; continue; }
      EVX=(--block 16)
      reeval n10_small_roll n10_small_roll_on_pairs datasets/n10pairs/test.h5 "8 16 32 64" "persistence dmd dmd4"
      EVX=() ;;
    DD|FD)
      dd=datasets/n10diss; da="$DISS_ARGS"
      if [ $s = FD ]; then dd=datasets/n10diss_strong; da="--g1 0.1 1 --gphi 0.1 1 --log_rates --sub 8 $DISS_ARGS"; fi
      for sp in train:8000:161:11 val:500:161:12 test:500:192:13; do IFS=: read f N Lt sd <<< "$sp"
        o=$dd/$f.h5
        [ -f $o ] || { python -m data.lindblad --n 10 --ntraj $N --L_traj $Lt --seed $sd $da --out $o.tmp && mv $o.tmp $o; } || { fail "diss data $f"; continue 2; }
      done ;;
    FS|FN)
      dd=datasets/n10diss_strong
      [ -f $dd/test.h5 ] || { fail "$s needs the data of FD"; continue; }
      [ $s = FS ] && v=S || v=noS
      [ $v = S ] && bl="persistence dmd dmd4" || bl=""
      EVX=(--block 16)
      stage n10_dstrong_$v hpc "$STEPS_FS" $dd/test.h5 "8 16 32 64" "$bl" "${RES[@]}" "${SMALL[@]}" train.H=16 train.rollout_blocks=4 train.T_max=96 loss.w_edge=1 model.use_S=$([ $v = S ] && echo true || echo false) data.train=$dd/train.h5 data.val=$dd/val.h5 data.test=$dd/test.h5
      reeval n10_diss_$v n10_diss_${v}_on_strong $dd/test.h5 "8 16 32 64" ""
      EVX=(); [ -f runs/n10_dstrong_$v/last.pt ] && reeval n10_dstrong_$v n10_dstrong_${v}_oneshot $dd/test.h5 "8 16 32 64" "" ;;
    DS|DN)
      [ -f datasets/n10diss/test.h5 ] || { fail "$s needs the data of DD"; continue; }
      [ $s = DS ] && v=S || v=noS
      DDS=(data.train=datasets/n10diss/train.h5 data.val=datasets/n10diss/val.h5 data.test=datasets/n10diss/test.h5)
      EVX=(--block 16)
      stage n10_diss_$v hpc "$STEPS_S" datasets/n10diss/test.h5 "8 16 32 64" "persistence dmd dmd4" "${RES[@]}" "${SMALL[@]}"         train.H=16 train.rollout_blocks=4 train.T_max=96 loss.w_edge=1 model.use_S=$([ $v = S ] && echo true || echo false) "${DDS[@]}"
      EVX=(--block 16 --start 64)
      [ -f runs/n10_diss_$v/last.pt ] && reeval n10_diss_$v n10_diss_${v}_start64 datasets/n10diss/test.h5 "8 16 32 64" "persistence dmd dmd4"
      if [ $s = DS ]; then
        EVX=(--block 16); reeval n10_small_roll n10_small_roll_on_diss datasets/n10diss/test.h5 "8 16 32 64" ""
        EVX=(--block 16 --start 64); reeval n10_small_roll n10_small_roll_on_diss_start64 datasets/n10diss/test.h5 "8 16 32 64" ""
      fi
      EVX=() ;;
    SR[0-9]|SM[0-9])
      sd=${s:2}; n10data || { fail "n10 datasets"; continue; }
      EVX=(--block 16)
      if [ ${s:1:1} = R ]; then
        r=n10_small_roll_seed$sd
        stage $r hpc "$STEPS_S" datasets/n10/test.h5 "8 16 32 64" "" "${RES[@]}" "${SMALL[@]}" \
          train.H=16 train.rollout_blocks=4 train.T_max=96 loss.w_edge=1 train.seed=$sd
        EVX=(--block 16 --start 64); [ -f runs/$r/last.pt ] && reeval $r ${r}_start64 datasets/n10/test.h5 "8 16 32 64" ""
      else
        make_data mix datasets/n10mix "$W" || { fail "n10mix datasets"; continue; }
        r=n10_mix_roll_seed$sd
        stage $r hpc "$STEPS_M" datasets/n10mix/test.h5 "8 16 32 64" "" "${RES[@]}" "${SMALL[@]}" \
          train.H=16 train.rollout_blocks=4 train.T_max=96 loss.w_edge=4 train.seed=$sd \
          data.train=datasets/n10mix/train.h5 data.val=datasets/n10mix/val.h5 data.test=datasets/n10mix/test.h5
        [ -f runs/$r/last.pt ] && for f in tfim xxz heisenberg lr_ising chain chain_dis; do reeval $r ${r}_on_$f datasets/n10mix/test_$f.h5 "8 16 32 64" ""; done
      fi
      EVX=() ;;
    DP)
      make_data sets datasets/n10sets "$W" || { fail "n10sets datasets"; continue; }
      [ -f datasets/n10sets/dlinear_set.npz ] || { python -m eval.dlinear --by_set --train datasets/n10sets/train.h5 --T 8 16 32 64 96 \
        --out datasets/n10sets/dlinear_set_tmp.npz 2>&1 | tee -a logs/dlinear_set.log && mv datasets/n10sets/dlinear_set_tmp.npz datasets/n10sets/dlinear_set.npz; } \
        || { fail "dlinear by set"; continue; }
      export HBICP_DLINEAR_SET=$PWD/datasets/n10sets/dlinear_set.npz HBICP_DMD_LIB=$PWD/datasets/n10sets/dmd_lib.npy
      EVX=(); bline n10sets_dlinear_set_seen datasets/n10sets/test_seen.h5 "8 16 32 64 96" "dlinear_set"
      EVX=(--start 64); bline n10sets_dlinear_set_seen_start64 datasets/n10sets/test_seen.h5 "8 16 32 64" "dlinear_set"
      EVX=(--block 16); reeval n10_sets_roll n10_sets_roll_seen_T96 datasets/n10sets/test_seen.h5 "96" "persistence dmd dmd_lib"
      EVX=() ;;
    E)
      gen12 || { fail "n12 datasets"; continue; }
      stage n12_small hpc "$STEPS_E" datasets/n12/test.h5 "8 16 32 64 128" "persistence dmd dmd4" "${RES[@]}" "${SMALL[@]}"         data.train=datasets/n12/train.h5 data.val=datasets/n12/val.h5 data.test=datasets/n12/test.h5 ;;
  esac
done

[ -n "$HLPID" ] && wait "$HLPID"
if [ "$FAILED" = 0 ]; then touch "$STATE/done_$TAG"; notify "ALL DONE ($STAGES)"; else touch "$STATE/failed_$TAG"; fi
echo "=== pipeline end $(date) failed=$FAILED ==="
exit $FAILED
