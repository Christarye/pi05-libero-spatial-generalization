# π0.5 VLA Spatial Generalization through Expert-Guided LoRA Fine-Tuning

A research project investigating spatial generalization in π0.5 Vision-Language-Action (VLA) policies through expert demonstrations and parameter-efficient fine-tuning.

Built upon [OpenPI](https://github.com/Physical-Intelligence/openpi), LIBERO, MuJoCo, JAX, Flax NNX, and LeRobot.

## 1. Overview

Vision-Language-Action models can perform well in familiar robotic manipulation environments but may struggle when object positions and spatial relationships change.

This project investigates spatial generalization failures of π0.5 on two LIBERO manipulation tasks (Task 7 and Task 9).

We develop an expert-guided data collection and LoRA fine-tuning pipeline to improve manipulation performance under spatial distribution shifts.

### Key Contributions

- Built a WebSocket-based closed-loop evaluation system connecting the π0.5 policy server with LIBERO simulation.
- Designed position-swap experiments, object trajectory tracking, contact-state detection, and spatial bias metrics to diagnose manipulation failures.
- Developed an Oracle expert controller combining pretrained policy behavior with structured feedback control.
- Collected and quality-filtered 67 expert trajectories containing 13,301 frames.
- Constructed matched Standard and Counterfactual expert datasets.
- Applied LoRA-based parameter-efficient fine-tuning to the Action Expert while freezing the remaining model parameters.
- Evaluated three policy variants across standard, position-swap, and unseen-position scenarios.

## 2. Method

### 2.1 Policy Variants

| Model | Description |
|---|---|
| M0: Baseline | Original pretrained π0.5 policy |
| M1: Standard | Fine-tuned using standard expert demonstrations |
| M2: Counterfactual | Fine-tuned using counterfactual expert demonstrations |

The visual-language backbone is frozen while LoRA adapters are injected into the Action Expert for parameter-efficient adaptation.

### 2.2 Expert Demonstration Pipeline

1. Initialize the pretrained π0.5 policy and LIBERO environment.
2. Execute manipulation tasks and monitor robot and object states.
3. Use structured feedback control to guide manipulation phases.
4. Collect expert demonstrations.
5. Audit trajectory quality and filter unsuccessful demonstrations.
6. Construct matched Standard and Counterfactual datasets.
7. Convert the demonstrations into LeRobot format.

**Dataset statistics:**

- Accepted trajectories: 67
- Total frames: 13,301

Raw datasets and model checkpoints are not included in this repository.

## 3. Experimental Results

### 3.1 Position Swap Generalization

The target object and another reference object exchange spatial positions, requiring the policy to adapt to a changed spatial arrangement.

**Held-out evaluation: 60 episodes per model.**

| Model | Task 7 | Task 9 | Overall |
|---|---:|---:|---:|
| M0: Baseline | 0/30 | 0/30 | 0/60 |
| M1: Standard | 13/30 | 0/30 | 13/60 |
| M2: Counterfactual | 26/30 | 2/30 | 28/60 |

Counterfactual expert-data fine-tuning improves overall position-swap success from 0% to 46.67%, a gain of 46.67 percentage points over the baseline.

### 3.2 Unseen-Position Generalization

Three object positions outside the training position distribution were evaluated.

| Model | Successful Episodes | Success Rate |
|---|---:|---:|
| M0: Baseline | 7/30 | 23.33% |
| M1: Standard | 13/30 | 43.33% |
| M2: Counterfactual | 23/30 | 76.67% |

The counterfactual approach achieves a 53.33 percentage-point improvement over the baseline.

### 3.3 Standard-Layout Performance

| Model | Successful Episodes | Success Rate |
|---|---:|---:|
| M0: Baseline | 60/60 | 100.00% |
| M1: Standard | 59/60 | 98.33% |
| M2: Counterfactual | 55/60 | 91.67% |

The results demonstrate improved spatial robustness, with some degradation in standard-layout performance.

### 3.4 Evaluation Scale

- Standard and position-swap evaluation: 360 episodes across three models.
- Unseen-position evaluation: 90 episodes across three models.
- Tasks: LIBERO Task 7 and Task 9.
- Position-swap evaluation: 30 episodes per task per model.
- Unseen-position evaluation: 3 unseen positions, 5 episodes per task-position combination per model.

## 4. Repository Structure

```text
openpi/
├── examples/
│   └── libero/
│       ├── main.py
│       ├── main_swap.py
│       ├── main_swap_resume.py
│       ├── main_swap_trace.py
│       ├── main_counterfactual.py
│       ├── main_layout.py
│       ├── collect_oracle_data_v2.py
│       ├── audit_oracle_v2.py
│       ├── build_matched_datasets_v2.py
│       ├── convert_matched_m20.py
│       ├── evaluate_m20_heldout.py
│       ├── evaluate_unseen_m20.py
│       └── analyze_*.py
├── src/
│   └── openpi/
│       └── training/
│           └── config.py
├── run_m20_training.sh
├── run_m20_2000_training.sh
├── run_m20_heldout.sh
├── run_m20_unseen.sh
├── run_oracle_collection.sh
└── README.md
```

## 5. Training and Evaluation

The project provides scripts for training and evaluation.

### Training

```bash
bash run_m20_training.sh
```

### Held-out Position-Swap Evaluation

```bash
bash run_m20_heldout.sh
```

### Unseen-Position Evaluation

```bash
bash run_m20_unseen.sh
```

A separate 2,000-step training configuration is also provided for training-budget experiments:

```bash
bash run_m20_2000_training.sh
```

The scripts require the corresponding pretrained checkpoints, expert datasets, LIBERO environment, and configured runtime dependencies.

See individual scripts and training configurations for experiment-specific settings.

## 6. Limitations

- Evaluation focuses on two LIBERO manipulation tasks.
- Task 9 remains challenging under position-swap conditions.
- Improved spatial generalization comes with a moderate reduction in standard-layout performance.
- Camera OOD evaluation is not included in the reported experiments.
- Raw expert datasets and trained model checkpoints are not distributed in this repository.

## 7. Acknowledgements

This project is built upon [Physical Intelligence OpenPI](https://github.com/Physical-Intelligence/openpi) and the LIBERO benchmark.

Please refer to the original repositories for their respective licenses and attribution requirements.
