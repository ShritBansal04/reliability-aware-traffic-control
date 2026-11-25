# Reliability-Aware Adaptive Traffic Signal Control

DQN traffic-signal control for a four-way intersection in SUMO. The controller automatically falls back to
Max-Pressure (or fixed-time control) when traffic observations become unreliable, and returns to DQN once
the data has been stable for a while.

**Research question.** Can reliability-aware switching between DQN and Max-Pressure reduce performance
degradation under unfamiliar traffic or unreliable inputs, while keeping good performance under normal
conditions? This is a hypothesis. The experiments below test it; nothing in this repository assumes the answer.

---

## 1. Setup (Windows, macOS or Linux)

```bash
python --version                     # 3.9 - 3.12
pip install -r requirements.txt      # includes SUMO itself (eclipse-sumo), PyTorch (CPU), Streamlit
sumo --version                       # check that SUMO is found
```

If you installed SUMO from the website instead, set the `SUMO_HOME` environment variable to the SUMO
folder. The code finds SUMO either way (`simulation/sumo_utils.py`).

## 2. Run order

| Step | Command | What you get |
|---|---|---|
| 1. Tests | `python -m pytest -q` | Logic tests for the safety layer, controllers, monitor, faults and traffic generator |
| 2. Network | `python sumo/build_network.py` | `sumo/network.net.xml` |
| 3. Look at it | `python -m simulation.traffic_generator --scenario normal` then `sumo-gui -c sumo/simulation.sumocfg` | Vehicles moving through the intersection |
| 4. Baselines | `python -m evaluation.run_experiments --controllers fixed_time queue_aware max_pressure --quick` | First real results (no DQN needed) |
| 5. DQN check | `python -m rl.train --debug` | 3 short episodes, to confirm training runs |
| 6. Train | `python -m rl.train` | `models/dqn/best.pt`, `training_log.csv`, `validation_log.csv` |
| 7. Curves | `python -m evaluation.plots --training models/dqn` | `models/dqn/training_curves.png` |
| 8. Experiments | `python -m evaluation.run_experiments --name final` | `results/final/` with all 5 controllers, 10 scenarios, 3 seeds |
| 9. Analysis | `python -m evaluation.plots results/final` | Statistics, comparison graphs, degradation, switching timelines |
| 10. Dashboard | `streamlit run dashboard/app.py` | The 7-page dashboard |

Before training for real, check two things in the training log: the reward trend and the validation waiting time.
If the DQN does not beat fixed-time on the validation scenarios, tune it (Section 6) and train again.
100 episodes is a starting point, not a guarantee that training has converged.

## 3. Project structure

```
sumo/            intersection.{nod,edg,con}.xml (source), build_network.py, simulation.sumocfg
simulation/      environment.py (TraCI env), state_collector.py, safety_layer.py,
                 traffic_generator.py (scenarios), config.py, sumo_utils.py
controllers/     fixed_time, queue_aware, max_pressure, dqn_controller, hybrid_controller, base
rl/              model.py (Q-network), replay_buffer.py, dqn_agent.py, features.py (state/reward), train.py
reliability/     monitor.py (monitor + sanitizer), fault_injection.py
evaluation/      metrics.py (run one episode + metrics), run_experiments.py, plots.py (stats + graphs)
dashboard/       app.py (Streamlit, 7 pages)
configs/         default.json - every parameter in one place
tests/           pytest tests (run without SUMO)
models/ results/ outputs
```

Compared with the proposed structure, some modules were merged to avoid near-empty files:
`switching.py` is part of `hybrid_controller.py`, `rl/evaluate.py` is covered by `run_experiments.py`,
and the dashboard pages live in one `app.py`.

## 4. How it works

**Intersection.** Four approaches with 3 lanes each: lane 0 is right turn plus straight, lane 1 is straight,
lane 2 is a dedicated left-turn lane. The speed limit is 50 km/h and each approach is 300 m long. netconvert
generates a conflict-free static program with 4 green phases (N-S through, N-S protected left, E-W through,
E-W protected left). The environment reads the phases from SUMO at runtime, so no phase index is
hard-coded anywhere.

**Scenarios** (`configs/default.json`):

| Scenario | Demand |
|---|---|
| normal | 400 veh/h on each approach |
| heavy | 750 veh/h on each approach |
| uneven | E-W 800, N-S 250 veh/h |
| surge | normal, then 900 veh/h in the middle third, then normal |
| unfamiliar | N 850, S 600, E 200, W 150 veh/h with 35% left turns; never used in training |
| fault_* | normal demand plus a sensor fault in the middle third of the run |

The default turning split is 15% left, 70% straight, 15% right. Arrivals are random but fixed by the seed.

**Safety layer** (`simulation/safety_layer.py`). Every controller only *requests* a phase. The safety layer:
- rejects invalid phases
- enforces 10 s minimum green and 60 s maximum green
- enforces a 120 s **maximum red**: no phase may go unserved for longer than that
- inserts 3 s yellow and 1 s all-red on every switch
- checks that every applied signal state is a subset of one of the conflict-free phases

Left turns are **protected-only** (see design decisions below).

**State, action and reward** (`rl/features.py`).
- State: for each incoming lane, vehicle count, queue and mean speed, all normalised; plus a one-hot of the
  current phase and the elapsed green time. That is 41 values.
- Action: one of the 4 green phases.
- Reward: −queue − waiting time + throughput − switching penalty, with the weights in the config.

The old 12×12 position/velocity matrices were replaced by this lane-based state. It is smaller and does not
depend on lane geometry, and it uses exactly the detector values that the classical controllers and the
reliability monitor see.

**DQN** (`rl/dqn_agent.py`).
- Network: MLP with layers 41 → 128 → 128 → 4
- Target network, hard-updated every 500 updates
- Replay buffer of 50k transitions, batch size 64
- Epsilon decays linearly from 1.0 to 0.05
- Double-DQN targets, Huber loss, Adam optimiser, gradient clipping
- Training scenarios: normal, heavy, uneven, surge. Validation uses separate seeds; evaluation seeds are
  never seen during training.

**Max-Pressure.**
- Pressure of an incoming lane = its occupancy − the mean occupancy of the outgoing lanes it feeds, where
  occupancy = vehicles / lane capacity.
- Pressure of a phase = sum over the incoming lanes it serves.
- Pressure is computed per lane, so the shared right+straight lane is not counted twice.
- The controller picks the phase with the highest pressure.

**Reliability monitor** (`reliability/monitor.py`). Each check produces a reason code:

| Reason | Meaning |
|---|---|
| `MISSING` | NaN or inf values |
| `INVALID_NEGATIVE` | Negative values |
| `IMPLAUSIBLE` | Non-integer counts, counts above lane capacity, more halting than present vehicles, or impossible speeds |
| `DELAYED` | Data older than 10 s |
| `STALE` | The same non-empty reading for 4 decisions in a row |
| `OUT_OF_RANGE` | Traffic well beyond the range seen during training |

The status is RELIABLE or UNRELIABLE, recorded together with the reasons.

**Hybrid switching** (`controllers/hybrid_controller.py`).
- Data unreliable: switch from DQN to Max-Pressure. Max-Pressure runs on a *sanitised* observation, where
  invalid lane values are replaced by the last valid value if it is under 30 s old.
- Fewer than 50% of lane values usable, or data too old: Max-Pressure itself is not trustworthy, so the
  controller switches to **fixed-time control**, which needs no sensor data. This is the defined answer to
  "what if the fallback's inputs are also unavailable?".
- Data reliable again: wait for 6 consecutive reliable decisions (about 30 s of hysteresis), then return to DQN.
  Every switch is logged with its time and reason.

**Fault injection** (`reliability/fault_injection.py`). The fault modes are missing, stale, delayed (60 s),
noise and corrupt. Faults change only what the controllers *see*. All metrics come from true SUMO data,
and ground truth is logged, so detection rate, false alarms, missed detections, detection delay and recovery
delay can all be measured.

**Fair comparison.** For a given scenario and seed, every controller gets the same route file, simulation
length, fault window and SUMO seed.

## 5. Metrics

| Group | Metrics | Source |
|---|---|---|
| Traffic | average/total waiting time, average travel time, time loss | SUMO tripinfo, including vehicles still unfinished at the end |
| Queues and flow | average queue, max lane queue, throughput | per-second TraCI measurements |
| Signal | phase switches | environment |
| Hybrid only | controller switches, fallback duration, detection rate, false alarms, missed detections, detection delay, recovery delay | hybrid timeline vs fault ground truth |

`evaluation/plots.py` reports mean ± std over seeds, % degradation under each fault relative to clean demand,
and paired hybrid-vs-DQN and hybrid-vs-Max-Pressure comparisons. A Wilcoxon test is only run with 5 or more
seeds; for statistical claims, use more seeds than the default 3.

## 6. Things to tune and document

| What | Where |
|---|---|
| Reward weights | `reward` |
| DQN hyperparameters, episodes | `dqn`, `training` |
| Monitor thresholds (`max_delay`, `stale_decisions`, `ood_factor`, `recovery_decisions`, `min_coverage`) | `reliability` |
| Whether unfamiliar demand should trigger fallback (`ood_triggers_fallback`) | `reliability` |
| Signal timings | `simulation` |

Run experiments with a copied config to compare variants: `--config configs/my_variant.json`. Only the keys you
want to change need to be in that file.

## 7. Design decisions found during testing

These came from failures seen in the first real runs. Each fix applies to every controller equally.

1. **Protected-only left turns** (`simulation.protected_left_only`).
   - What happened: with netconvert's permissive lefts (go if the oncoming lane is clear), left-turners waited
     *inside* the junction. When an adaptive controller switched straight to the other axis, they were
     stranded, and the junction deadlocked in heavy traffic (average waits of 200–1,400 s).
   - Why fixed-time was immune: its cycle always gives the same axis a protected left next, which clears the box.
   - Fix: lefts move only on their protected phase. This is standard practice for intersections with a
     dedicated left-turn lane.
2. **Maximum red of 120 s** (`simulation.max_red`).
   - What happened: adaptive controllers could starve the left phases until the left lane overflowed.
   - Fix: no phase may wait longer than 120 s.
3. **Per-lane pressure.** Movement-based pressure double-counted the shared right+straight lane, which made
   Max-Pressure favour the through phases.
4. **Resumable runs.** `rl.train` and `evaluation.run_experiments` accept `--max-seconds` and `--resume`, so long
   jobs can run in short chunks. Optionally, set the `TRAIN_STATE_DIR` environment variable to keep the
   training state on a fast local disk. On a normal PC you don't need any of this; just run the commands.

## 8. Results (results/final)

Setup: 150 runs (5 controllers × 10 scenarios × 3 evaluation seeds: 2000, 2001, 2002), 1 h simulated each.
DQN: 100 training episodes; best validation model at episode 69. No teleports or gridlock in any run.
Generated with `python -m evaluation.run_experiments --name final` and `python -m evaluation.plots results/final`.

**Average waiting time (s/vehicle), mean over 3 seeds**

| Scenario | Fixed-time | Queue-aware | Max-Pressure | DQN | Hybrid |
|---|---|---|---|---|---|
| normal | 24.3 | 13.2 | 13.2 | 13.0 | 13.0 |
| heavy | 27.5 | 17.4 | 18.0 | 17.9 | 17.9 |
| uneven | 27.1 | 12.9 | 13.2 | 13.0 | 13.0 |
| surge | 26.7 | 19.5 | 19.9 | 17.4 | 17.4 |
| unfamiliar | 106.5 | 15.3 | 16.6 | 15.5 | 15.5 |
| fault_missing | 24.3 | 16.0 | 14.7 | 19.1 | 14.9 |
| fault_stale | 24.3 | 34.9 | 58.2 | 62.4 | 17.0 |
| fault_delayed | 24.3 | 21.1 | 19.2 | 23.3 | 16.9 |
| fault_noise | 24.3 | 15.7 | 15.7 | 15.4 | 15.7 |
| fault_corrupt | 24.3 | 17.5 | 29.6 | 25.9 | 13.1 |

**Change in waiting time under each fault, relative to clean `normal` demand (same seed)**

| Fault | Queue-aware | Max-Pressure | DQN | Hybrid |
|---|---|---|---|---|
| missing | +22% | +11% | +48% | +15% |
| stale | +165% | +342% | +381% | +31% |
| delayed | +60% | +46% | +79% | +30% |
| noise | +19% | +19% | +19% | +21% |
| corrupt | +33% | +125% | +100% | +1% |

Fixed-time ignores sensors, so its change is 0% for every fault.

**Reliability monitor (hybrid):**
- Detection: 99–100% of faulty decisions detected, with **0 false alarms** in all 150 runs.
- Detection delay: 3 s (22 s for stale data, which needs 4 identical readings to confirm).
- Recovery: back to DQN about 37–40 s after the fault ends.
- Delayed and stale data are too old for Max-Pressure, so the hybrid used its fixed-time last resort for most of
  those windows.

**What the results support (3 seeds, so trends rather than statistically strong claims):**
- Under normal operation the hybrid behaves exactly like DQN, with no switching overhead. DQN matches
  Max-Pressure and Queue-aware, is best under the demand surge, and halves fixed-time waiting.
- Under unreliable observations, the hybrid cut DQN's degradation substantially for missing, stale, delayed and
  corrupt data. Under stale and corrupt data it also beat every single controller.
- **Noise:** no benefit. Plausible noisy values pass validation and also mislead Max-Pressure.
- **Unfamiliar demand:** the OUT_OF_RANGE check never fired, and DQN did not degrade (15.5 s vs 15.3 s for the
  best baseline). So this part of the hypothesis was not stressed by our unfamiliar scenario. A harsher shift
  would be needed to test it.

## 9. Known limitations

- A single isolated intersection with cars only; no pedestrians or buses.
- Detectors are modelled as perfect lane counters, plus whatever faults are injected.
- Faults are synthetic and run in a fixed window.
- `STALE` is detected only when the whole observation freezes. A single frozen lane, or a sensor stuck at
  zero, can go unnoticed. The detection metrics will show this.
- `OUT_OF_RANGE` uses simple maxima from training, not a learned uncertainty estimate.
- With 3 seeds the results show trends, not statistically strong conclusions. Use 5 or more seeds for Wilcoxon
  tests.
- The best DQN checkpoint was selected on the validation runs. Evaluation uses separate seeds.
- The dashboard needs `streamlit`, `plotly` and `tabulate` (`pip install streamlit plotly tabulate`). It has not
  been run yet.

## 10. Suggested team split

| Member | Module | Files |
|---|---|---|
| 1 | SUMO environment, scenarios, safety layer | `sumo/`, `simulation/` |
| 2 | DQN | `rl/`, `controllers/dqn_controller.py` |
| 3 | Classical controllers + reliability + hybrid | `controllers/`, `reliability/` |
| 4 | Experiments, metrics, plots, dashboard | `evaluation/`, `dashboard/` |
