# 3D freehand ultrasound without a tracker

Normally, to build a 3D volume from a handheld ultrasound probe you need an optical or magnetic tracker bolted to the probe, so you know where each 2D frame sits in space. This repo tries to do it from the images alone. A network looks at a few neighbouring frames and estimates how the probe moved between them (3 rotations and 3 shifts). Chaining those small moves gives the position of every frame, and with that a 3D reconstruction of the sweep.

I use the public TUS-REC 2024 dataset (forearm scans with an NDI optical tracker as ground truth). All numbers below are on 10 subjects that no model or setting ever saw during development.

The short version: a plain 4-frame CNN gets the global frame error down to **7.4 mm** over sweeps that are 11 to 20 cm long, against 19.3 mm for the best non-learned baseline. After that I spent most of the time attacking the error that's left. Sections 4 to 8 go through everything I tried on top of it, from sensor fusion to a SLAM-style pose graph. None of it beat the plain CNN by a clear margin. But they all point at the same thing, and that's the main finding: **about half of the remaining error is one constant bias per sweep**. Fix only that and the error drops from 7.4 to 3.9 mm. Nothing I could get out of the images predicts it.

So in a second round I asked what extra information would fix it. Knowing where the probe stopped (the 3D end point of the sweep, to within 2 mm) takes the error from 7.4 to **4.7 mm**. The sweep length on its own barely helps, because the CNN gets the distance right and the heading wrong. I also tried to get that information for free from the other sweeps of the same arm. That didn't work, and section 11 shows why.

![Reconstructed probe paths for three test scans](results/figures/03_trajectories_test.png)

*Seen from above: the path of the frame centre for three test scans, sorted by the main model's error from best (left) to worst (right). Blue is the tracker and orange is the CNN. Green is the classic image-registration method. The thin lines are frame outlines seen edge-on.*

---

## Results

> ### Headline numbers
> **Test set: 10 held-out subjects, 240 sweeps, 115,452 frames. Opened once, after the main model was fixed on the validation subjects.**
>
> | | Mean motion per protocol (no images) | Classic image registration | **CNN, main model** |
> |---|---|---|---|
> | GPE, mean pixel error vs the first frame | 19.34 mm | 19.59 mm | **7.36 mm** |
> | GLE, landmark error vs the first frame | 18.22 mm | 18.53 mm | **6.58 mm** |
> | LPE, pixel error vs the previous frame | 0.199 mm | 0.169 mm | **0.113 mm** |
> | LLE, landmark error vs the previous frame | 0.193 mm | 0.159 mm | **0.097 mm** |
> | GPE median / 90th percentile | 18.3 / 28.1 mm | 17.7 / 30.9 mm | **6.6 / 11.0 mm** |
> | Drift of the last frame | 25.9 mm | 33.5 mm | **12.9 mm** |
>
> That's about **2.6× lower global error** than the best baseline. The main model scored 7.29 mm on the validation subjects and 7.36 mm on test, so picking it on validation didn't overfit.
>
> **The main finding:** if you replace only the CNN's *average step per sweep* with the true one (keeping every frame-to-frame wiggle it predicted), GPE goes from **7.36 to 3.90 mm**. About half of the error is a per-sweep bias, and I couldn't predict it from anything in the images.
>
> **What fixes it:** one measured end point per sweep. With 2 mm of noise on each axis, GPE goes from **7.36 to 4.66 mm (−37%)**. The measured sweep length alone only gets it to 7.00. The bias is in the direction the probe heads, not in how far it goes.

### 1. Every method on the test set

| Method | GPE | GLE | LPE | LLE | GPE median | GPE p90 | End drift |
|---|---|---|---|---|---|---|---|
| Zero motion (frames stacked in place) | 83.97 | 79.76 | 0.377 | 0.375 | 84.21 | 96.30 | 160.96 |
| Mean motion per protocol | 19.34 | 18.22 | 0.199 | 0.193 | 18.29 | 28.12 | 25.90 |
| Classic: phase correlation + speckle decorrelation | 19.59 | 18.53 | 0.169 | 0.159 | 17.69 | 30.88 | 33.47 |
| *Reference: scan's own true mean step, constant* | *13.46* | *12.70* | *0.192* | *0.185* | *14.10* | *20.95* | *4.80* |
| CNN, 12 epochs | 7.86 | 7.08 | 0.114 | 0.098 | 7.03 | 11.95 | 13.66 |
| **CNN, 30 epochs (main)** | **7.36** | **6.58** | **0.113** | **0.097** | **6.57** | **10.96** | **12.94** |
| CNN with 8-frame windows, 30 epochs | 7.09 | 6.29 | 0.123 | 0.106 | 6.42 | 10.74 | 12.46 |
| Ensemble of the two 30-epoch CNNs | 6.91 | 6.15 | 0.115 | 0.099 | 6.26 | 10.74 | 12.11 |
| 5 cross-fitted CNNs, averaged | 7.16 | 6.44 | 0.112 | 0.096 | 6.35 | 11.14 | 12.50 |
| Pair CNN + transformer over 31 steps | 8.79 | 7.99 | 0.140 | 0.122 | 7.82 | 13.40 | 15.43 |
| CNN + RTS smoother | 7.36 | 6.58 | 0.115 | 0.098 | 6.57 | 10.96 | 12.94 |
| CNN + classic, Kalman filter | 9.02 | 8.31 | 0.120 | 0.104 | 8.36 | 13.69 | 15.38 |
| CNN + classic, RTS smoother | 9.02 | 8.30 | 0.121 | 0.106 | 8.38 | 13.72 | 15.38 |
| Multi-gap net, its own gap-1 chain | 8.75 | 7.84 | 0.137 | 0.119 | 8.06 | 13.77 | 15.10 |
| Multi-gap net + pose graph | 8.07 | 7.20 | 0.130 | 0.112 | 7.26 | 13.11 | 14.05 |
| CNN steps + multi-gap long edges, pose graph | 7.28 | 6.47 | 0.112 | 0.096 | 6.72 | 11.08 | 12.81 |
| CNN + learned bias correction | 7.62 | 6.88 | 0.113 | 0.097 | 6.91 | 11.44 | 13.35 |
| 5 cross-fitted CNNs + bias correction | 7.33 | 6.63 | 0.112 | 0.096 | 6.45 | 11.77 | 12.69 |
| *Reference: CNN with the true mean step* | *3.90* | *3.46* | *0.111* | *0.095* | *3.47* | *6.42* | *3.39* |

All errors in mm. Rows in italics use the tracker data of the test scan, so they're not methods. They show how much of the error a given piece of information would remove.

![Method comparison](results/figures/02_method_comparison_test.png)

A few things worth saying about this table:

- **The CNN is the jump.** Going from hand-made image registration to a learned model takes GPE from 19.6 to 7.4 mm. The classic method is actually better than mean motion frame-to-frame (LPE 0.169 vs 0.199) but its small errors pile up into a worse global result.
- **It also beats knowing the true average speed.** The italic reference row gives each scan its own true mean step, held constant, and still lands at 13.5 mm. So the CNN is getting the shape of each sweep, not only how fast it went.
- **Small differences between CNN variants aren't real.** The 8-frame CNN and the CNN-plus-pose-graph come out a little better than the main model on test, but both were worse on the validation subjects (7.34 and 7.50 vs 7.29). I read those as noise, not wins. The ensemble is the only variant that was better on both (7.06 val, 6.91 test).

### 2. Where the error comes from

This is the experiment that explains most of the rest of the README. I take the CNN's prediction for each test scan and replace one part of it with the truth, then see how much GPE drops.

| What gets replaced by the truth | GPE |
|---|---|
| Nothing (as predicted) | 7.36 |
| rz (in-plane rotation) | 7.68 |
| ry | 7.69 |
| rx | 7.49 |
| tx (sideways in the image) | 6.93 |
| ty (depth) | 7.76 |
| tz (out of the image plane) | 6.56 |
| All three rotations | 8.42 |
| All three translations | 6.38 |
| **Only the sweep's average step, all 6 numbers at once** | **3.90** |

![Error budget](results/figures/09_error_budget_test.png)

Two things jump out.

- **Fixing one parameter barely helps, and some fixes make it worse.** Replacing the rotations with the truth *raises* GPE to 8.42. The errors in different parameters partly cancel out (for example a small wrong tilt and a small wrong shift that roughly undo each other at the image centre), and fixing one breaks that.
- **Fixing the average step of all six together halves the error.** The prediction for each sweep is off by a roughly constant vector, every frame, for the whole sweep. Over 500 frames that turns into most of the drift.

Every experiment after this one is really an attempt to estimate that per-sweep bias. Sections 4 to 8 are how that went. Sections 9 to 11 then ask what extra information would remove it.

### 3. Drift along the sweep, and per protocol

![Drift along the sweep](results/figures/04_drift_test.png)

The CNN's error grows smoothly and almost linearly along the sweep, which is what a constant bias looks like. The classic method grows faster near the end, mostly because of a slow bias in its out-of-plane estimate.

Each subject was scanned with 24 protocols. A protocol code like `RH_Per_L_DtP` means:

- `RH` / `LH`: right or left arm
- `Per` / `Par`: image plane perpendicular or parallel to the sweep
- `L` / `C` / `S`: straight, C-shaped or S-shaped path
- `DtP` / `PtD`: distal to proximal or the other way

Mean test GPE of the main model:

| Image plane | Straight | C-shape | S-shape |
|---|---|---|---|
| Parallel to the sweep | 6.91 | 8.58 | 10.52 |
| Perpendicular to the sweep | **5.21** | 6.94 | 6.01 |

![Per protocol](results/figures/05_per_protocol_test.png)

Perpendicular sweeps are easier than parallel ones for the CNN, and curved paths are harder than straight ones. Parallel S-shapes are the worst case at 10.5 mm. In those, the probe turns a lot while the image plane points along the path, so a small rotation error swings the whole image around.

### 4. Label efficiency: how many tracked subjects do you need?

A tracker is the expensive part of building training data. So I trained the same CNN on only 5, 10 or 20 tracked subjects and tried two ways of using the untracked ones:

- **Pseudo-labels:** run the classic method on the untracked subjects and train on its output as if it were the truth.
- **Self-supervised pretraining:** pretrain on all 40 subjects with a free label, "how many frames apart are these frames" (6 classes, gaps 1 to 8). The pretext reached 66% accuracy, against 17% for chance. Then fine-tune on the tracked subjects.

Everything here uses the same 12-epoch budget, so the full-data reference is the 12-epoch CNN. Test GPE in mm:

| Tracked subjects | Supervised only | + classic pseudo-labels | + self-supervised pretraining |
|---|---|---|---|
| 5 | 13.73 | 19.99 | 15.36 |
| 10 | 9.94 | 18.59 | 10.69 |
| 20 | **8.45** | 14.00 | 9.26 |
| 40 (all) | 7.86 | – | – |

![Label efficiency](results/figures/07_label_efficiency_test.png)

- **20 tracked subjects get you within about 8% of 40.** Most of the gain is in the first 10 to 20 subjects. That's a useful number if you're planning a data collection.
- **Pseudo-labels from the classic method hurt badly.** The network learns the classic method's own bias, which is exactly the kind of error that turns into drift. The training loss on those runs was low because the pseudo-labels are smooth and easy to fit, so the training curve gave no warning.
- **Self-supervised pretraining didn't help.** It was slightly worse at every size. Telling frame gaps apart teaches the network about speckle decorrelation, but the supervised network learns that within a few epochs anyway.

### 5. Sensor fusion: CNN + classic with a Kalman filter

The obvious idea for a second, independent estimate is to fuse the CNN with the classic method. I used a random-walk Kalman filter on the 6 motion parameters, with process noise from the training tracker data and each sensor's measurement noise from its residuals on the validation subjects. I also ran an RTS smoother for offline reconstruction.

| | Val GPE | Test GPE |
|---|---|---|
| CNN alone | 7.29 | 7.36 |
| CNN, RTS smoothed | 7.29 | 7.36 |
| CNN + classic, Kalman filter | 8.60 | 9.02 |
| CNN + classic, RTS smoother | 8.60 | 9.02 |

Fusion made it worse. Looking at the residuals on the validation set explains why:

- **The two methods are wrong on the same frames.** Their per-frame errors are correlated by 0.64 (tz) to 0.89 (rx). A Kalman filter assumes independent sensor errors, so it over-trusts the second sensor. With that much correlation, the best weight for the classic method is basically zero.
- **The classic method has a slow bias.** Its tz error is still correlated 0.32 fifty frames later. A white-noise measurement model can't describe that, and slow bias is exactly what drives the global error.
- **Smoothing the CNN alone does nothing**, because real hand motion changes faster from frame to frame than the CNN's noise does.

The learned noise variances are in [results/tables/fusion_noise.csv](results/tables/fusion_noise.csv).

### 6. A SLAM-style pose graph with learned long edges

If the problem is small step errors adding up, the SLAM answer is to add measurements that skip over many frames at once. So I built two things.

**A multi-gap network.** One model estimates the motion between frame i and frame i+g for g in {1, 2, 4, 8, 16, 32}. For an edge it samples 5 positions evenly from i to i+g and takes each one with its next frame (10 frames). A shared pair CNN (3.6M parameters for the whole model) encodes 9 frame pairs: 5 "local" pairs that show how fast the probe moves at that point, and 4 "chord" pairs between neighbouring positions. A small transformer mixes those tokens with a gap embedding and the scan protocol. The head outputs 6 motion parameters plus a Laplace scale for each, so every edge comes with its own uncertainty. Training loss is the point error of the edge plus a Laplace negative log-likelihood.

**A pose-graph solver** ([src/usrec/posegraph.py](src/usrec/posegraph.py)). Frames are nodes and any relative transform with a per-parameter sigma is an edge. It solves for the chain of frame-to-frame moves that agrees best with all edges (weighted least squares on the small-angle residual of each edge). Global poses come from a parallel prefix product, so the whole objective is a few dozen tensor ops and L-BFGS solves a 500-frame scan in about a second on a CPU. It doesn't care where edges come from. You can mix CNN steps with long edges, or add edges from another sensor.

| | Val GPE | Test GPE |
|---|---|---|
| Multi-gap net, its own gap-1 chain | 9.05 | 8.75 |
| Multi-gap net, all gaps through the pose graph | 8.52 | 8.07 |
| CNN alone | 7.29 | 7.36 |
| CNN steps + multi-gap edges (gaps 4 to 32), pose graph | 7.50 | 7.28 |

**The pose graph works:** it takes the multi-gap model's own result down by 6% (val) to 8% (test), with one knob (how much to distrust long edges) tuned on validation.

**But it doesn't beat the CNN**, and the reason is in this plot. It compares the error of a direct long edge against simply chaining the CNN's steps over the same span:

![Long edges vs chained steps](results/figures/10_gap_errors_test.png)

| Span (frames) | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| CNN steps chained (mm) | 0.124 | 0.197 | 0.315 | 0.534 | 0.936 | 1.646 |
| Multi-gap net, direct edge (mm) | 0.149 | 0.224 | 0.337 | 0.567 | 1.026 | 1.966 |

The chained CNN is better at every span. Its error grows a bit slower than linearly with span (from 1 to 32 frames it goes up about 13×), so the steps don't drift much over 32 frames. The bias that matters builds up over hundreds of frames. For a pose graph to fix it, the long edges would have to be more accurate than the chain over the same distance, and from these images they aren't. On validation, giving long edges more weight made the result steadily worse. On test the combination came out 0.08 mm better, which I count as no effect.

I still think the solver is the most reusable piece of the repo. If someone adds a sensor with different errors (an IMU, or a known start and end point), it plugs straight in.

### 7. A transformer over longer context

Since the CNN only sees 3 steps at a time, the obvious next model looks at more. I built a pair CNN that turns each pair of neighbouring frames into a token, followed by a 4-layer transformer over 31 steps (4.7M parameters). Its loss scores the drift over all 31 steps at once.

It landed at **8.91 mm on val and 8.79 on test**, worse than the 4-frame CNN. Longer context doesn't fix the per-sweep bias. That agrees with Li et al. (2022), who found that frames more than about a second away add little.

### 8. Trying to predict the bias directly

If half the error is one bias vector per sweep, maybe you can predict it. I tried two ways.

**Learned bias correction, cross-fitted.** I trained 5 CNNs, each with 8 of the 40 training subjects left out, so every training sweep gets an honest out-of-fold prediction like a test sweep would. Then a ridge regression learns `true mean step − predicted mean step` from per-sweep features:

- the predicted mean and spread of the steps
- sweep length and protocol
- image brightness and contrast
- frame-to-frame image correlation at lags 1, 2 and 4

The penalty was picked by leave-subjects-out CV on the training scans only.

- On the training scans it cut the error in each sweep's average step by only 1%. The CV picked the strongest penalty in the grid, meaning it ended up predicting not much more than a constant.
- On validation it made things worse (7.25 → 7.62), and the same on test (7.16 → 7.33).

**Calibrating on the same patient.** Maybe the bias belongs to the patient (tissue, arm size) and one tracked sweep of a new patient could calibrate the rest. On validation I estimated the bias from other sweeps of the same subject and applied it:

| Bias estimated from | Val GPE |
|---|---|
| No correction | 7.29 |
| 1 other sweep of the same subject | 9.91 |
| 1 other sweep, same image plane | 9.09 |
| All 11 other sweeps with the same image plane | 7.71 |

Even 11 other sweeps of the same arm with the same probe orientation make it worse. **The bias is per sweep.** It isn't tied to the person or the protocol, so it probably comes from how that particular sweep was done (probe pressure or tilt, for example). Those things don't leave a clear trace in the images, at least not one these models could find.

### 9. One cheap measurement per sweep

If the images can't tell us the bias, maybe one number measured at scan time can. Section 2 says a single correction per sweep is worth half the error, so I tested which measurement gives most of that. Each one is applied to the main CNN's prediction after the fact ([scripts/anchor_length.py](scripts/anchor_length.py)):

| Measurement | How it's used | What you'd need in practice |
|---|---|---|
| Sweep length (1 number) | scale every predicted shift by one factor so the start-to-end distance matches | a tape measure between two skin marks |
| End-point position (3 numbers) | spread the end-point error evenly over the sweep, leave the rotations alone | the probe position at the start and end only, from a camera and a marker for example |
| End pose (6 numbers) | spread the full pose error over the sweep on SE(3) | a full pose at the end, close to a tracker |

I simulated measurement noise with a fixed seed. The settings and the headline variant (end point with 2 mm noise) were written down before test was opened. Test GPE in mm:

| Measurement noise | Sweep length | End-point position |
|---|---|---|
| none (exact) | 7.00 | **4.24** |
| 2 mm | 7.11 | **4.66** |
| 5 mm | 7.56 | 6.10 |
| 10 mm | – | 9.27 |

For reference: no measurement 7.36, exact end pose 3.52, and the true mean step from section 2 3.90.

![Anchoring](results/figures/12_anchoring_test.png)

- **The CNN gets the distance right and the heading wrong.** The scale factor the length needs is 1.000 on average, with a spread of only 2.8% between sweeps. So a tape measure has almost nothing to fix (7.36 → 7.00 at best), and with 5 mm of noise it makes things worse.
- **The end point fixes most of it.** Three numbers per sweep, with 2 mm of noise, give 4.66 mm. On landmarks (GLE) the exact end point gets to 3.14, which beats the true mean step from section 2 (3.46).
- **The measurement has to be good.** With 5 mm of noise on each axis it still helps (6.10). At 10 mm it's worse than doing nothing (9.27). The break-even point is somewhere around 7 to 8 mm per axis.
- Validation shows the same picture (7.29 → 4.33 with the 2 mm end point, 6.81 with the 2 mm length).

That changes what I'd recommend in "What I'd do next". A cheap position reading at the start and end of each sweep is worth more than any model change I tried.

### 10. Safety: can the system tell when it's wrong?

In a clinical setting a reconstruction that's quietly 30 mm off is worse than no reconstruction. So I checked whether any signal ranks the bad sweeps without using the tracker.

| Signal (no tracker needed) | Spearman with GPE, val | Spearman with GPE, test |
|---|---|---|
| Disagreement between the two 30-epoch CNNs at the last frame | 0.02 | 0.20 |
| Predicted end-point sigma from the multi-gap net's learned edge uncertainties | **0.33** | **0.34** |

![Learned uncertainty vs real drift](results/figures/11_uncertainty_test.png)

- **Ensemble disagreement is close to useless.** The models share the same bias, so when they're both wrong they still agree.
- **The learned uncertainty ranks scans somewhat** (0.34 on test, the same on val). But it's **overconfident by about 2×**: it predicts 7.4 mm of end drift on average where the real drift is 14.0 mm. That's because it adds up the edge variances as if their errors were independent, and they aren't.

So neither is good enough to act as a safety gate on its own. The honest conclusion is that a system like this needs an independent check, not just its own error bars.

![Disagreement and sweep length](results/figures/08_safety_test.png)

Sweep length doesn't predict error either (Spearman −0.11 on test).

**Error bounds with a guarantee.** Even if nothing ranks the scans well, you can still promise something. Split-conformal prediction turns any score into an upper bound that holds for at least 1 − α of new scans, as long as the new scans are like the calibration scans ([scripts/conformal_drift.py](scripts/conformal_drift.py)). For calibration I used the out-of-fold predictions of the 5 cross-fitted CNNs from section 8 on all 960 training sweeps. Those models never saw those people, so a test sweep predicted by the same models is exactly the same kind of case.

I compared four bounds:

- **Constant:** the same bound for every sweep.
- **Length:** a fixed multiple of the predicted travel distance.
- **Quantile regression:** gradient boosting on the protocol plus simple statistics of the predicted steps, then conformalised.
- **Band:** a bound for every frame at once, of the form "drift ≤ q × (5 mm + distance travelled so far)".

Test, α = 0.1 (target coverage 90%):

| Bound on | Bound type | Coverage, fold models | Coverage, main model | Mean bound | Spearman, bound vs real error |
|---|---|---|---|---|---|
| GPE | constant | 0.962 | 0.979 | 17.2 mm | – |
| GPE | length | 0.954 | 0.979 | 15.4 mm | 0.07 / 0.11 |
| GPE | quantile regression | 0.934 | 0.958 | 13.6 mm | 0.22 / 0.29 |
| Last-frame drift | length | 0.956 | 0.971 | 27.9 mm | 0.10 / 0.14 |
| Drift at every frame | band (q = 0.37) | 0.912 | 0.933 | – | – |

- **The guarantee holds.** Every bound reaches its target coverage on test, at every α I tried (0.05 up to 0.2). On validation they over-cover a bit more, since those 3 subjects are slightly easier than the training set.
- **But the bounds are close to constant.** The best one, quantile regression, still only reaches a Spearman of 0.29 with the real error. In plain terms you get "GPE is under about 14 to 15 mm for 9 sweeps out of 10" for nearly every sweep. That's true, but it can't single out the bad one.
- **Coverage is for sweeps on average, not for each person.** The worst single test subject gets 85 to 96% at α = 0.1. Sweeps of the same arm are correlated, so a hard subject pulls several sweeps over the bound at once.

This agrees with section 8. Nothing in a sweep predicts its bias, so nothing predicts its error either. To get bounds that adapt, you'd need an outside signal, like the measurements in section 9.

### 11. Using the other sweeps of the same arm

Every subject has 12 sweeps per arm over the same stretch of forearm. With perfect poses, they all show the same anatomy. So in principle each sweep's bias can be found by bending it until its images agree with the 3D volume built from the others, with no tracker at all. I built this in torch ([src/usrec/selfcal.py](src/usrec/selfcal.py)). Each sweep gets a placement and a drift that grows linearly along the sweep on SE(3). Its frames are matched against the volume splatted from the other sweeps by masked NCC, using trilinear sampling on the GPU, with coarse-to-fine blur from 4 to 1 mm. It takes about a minute per arm on the laptop 4060.

This was the most speculative idea in the project and it didn't work. Everything below is on validation, so nothing went to test. Along the way it turned up a fact about the data and a clear reason for the failure.

**A data fact: the sweeps come in out-and-back pairs.** Each distal-to-proximal sweep and its proximal-to-distal partner are one continuous recording. The first frame of the return sweep sits within 0.11 mm and 0.05° (median) of the last frame of the outgoing one, over 480 training pairs (90th percentile 0.27 mm, worst 3.3 mm). The probe never leaves the skin. Different pairs don't share a start point, though, so where one pair sits relative to another is unknown without a tracker.

| Variant (validation subject 050) | Tracker information used | GPE |
|---|---|---|
| No correction | none | 6.53 |
| Out-and-back pair only: each pass matched to the other | none | 6.56 |
| All 12 sweeps, placement found by search | none | placement off by 9 to 76 mm, so I stopped there |
| All 12 sweeps, true start pose of each pair | 6 poses per arm, none at a sweep end | 7.12 |

- **Out-and-back pairs can't see a heading error.** The two passes line up much better after the fit (NCC 0.49 → 0.76, for example), but GPE doesn't move. If the CNN turns the direction of motion by a small fixed angle, it does that on the way out and on the way back. The return pass then retraces the biased path exactly and the images agree. A pair only reveals errors that don't flip with the direction of motion. Section 9 showed the bias is mostly heading.
- **Placing sweeps without a tracker fails.** The average placement from the training subjects is off by 5 to 15° and 25 to 54 mm (root mean square per protocol). A coarse search (125 rotations × 1331 shifts on blurred volumes) followed by refinement lands 9 to 76 mm away. Wrong placements often score a *higher* NCC than the right one, because the forearm looks much the same as you slide along it.
- **Even the true pair starts make it worse.** Refinement that starts at the true placement walks 7 to 12 mm away from it.

**Why it fails.** I took tracker poses for both sides and asked where the best image match is. Each sweep pair started at its true position and was matched against the reference pair's volume:

| | Distance from the image-match optimum to the tracker truth (mean over pixels) |
|---|---|
| 3 validation subjects × 2 arms × 5 pairs | 2.0 to 8.7 mm |
| same, with 3 mm blur instead of 1.5 mm | about the same |

That's as large as the bias I was trying to remove (fixing the bias completely is worth about 3.5 mm of GPE). The images of different sweeps really are a few millimetres out of line with each other, probably because the tissue shifts under probe pressure and the arm moves slightly between sweeps. So on this data, matching images across sweeps can't estimate the bias, whatever the optimiser does.

One thing I got wrong on the way, for honesty: an early run with the true start of *every* sweep gave 6.53 → 5.58. But the return sweep's true start is the outgoing sweep's true end, so that run was quietly given the end-point anchor of section 9. I threw it out.

### 12. How this compares with the challenge

For a rough sense of scale only: on the TUS-REC 2024 leaderboard the official baseline scored GPE 12.49 / LPE 0.135, and the winning team 7.19 / 0.097. That leaderboard uses a hidden test set the organisers never released, while my test set is subjects 040 to 049 from the released training data. Same setup and probe, but different people, so the numbers are not directly comparable.

---

## The problem

Each frame is a 2D slice (480 × 640 pixels, 0.229 × 0.221 mm per pixel, so about 147 × 106 mm) at 20 frames per second. Between two frames the probe moves about 0.37 mm and turns about 0.1°. A sweep is 20 to 30 seconds and 11 to 20 cm long end to end.

Motion *inside* the image plane (sliding sideways or rotating in the plane, say) shows up as the image content shifting, and normal image registration can measure it. Motion *out of* the image plane is the hard part. The next frame shows a slightly different slice of tissue, and the only cue is how much the speckle pattern has changed. Speckle decorrelates over roughly a millimetre, and how fast it does that depends on the tissue and the depth. Telling "moved 0.4 mm" from "moved 0.5 mm" this way is hard, and getting it wrong by a fixed amount for a whole sweep is exactly the bias described above.

![Raw frames](results/figures/01_raw_frames.png)

![A tracked sweep and its reconstruction](results/figures/01_trajectory_and_reconstruction.png)

## Data

**TUS-REC 2024** (MICCAI 2024 challenge, UCL), licence CC BY-NC-SA 4.0. Forearm scans of healthy volunteers with an ultrasound probe tracked by an NDI Polaris optical tracker, plus 20 hand-picked landmarks per sweep.

| Split | Subjects | Sweeps | Frames | Used for |
|---|---|---|---|---|
| Train | 000–039 | 960 | 491,145 | training (and the 5 cross-fitting folds) |
| Test | 040–049 | 240 | 115,452 | reported once, at the end |
| Validation | 050–052 (the official validation set) | 72 | 34,746 | every model choice |

The official test set is held back by the organisers, so I made my own from the last 10 training subjects. Splitting by subject matters: sweeps of the same arm look alike, and a split by sweep would leak.

`download_data.py` pulls everything from Zenodo (records 11178509, 11180795, 11355500 and 12979481), with resumable downloads and MD5 checks. The training zips are 84 GB. Unpacked, the h5 files would be about 174 GB, so I never unpack them. [scripts/prepare_frames.py](scripts/prepare_frames.py) reads each h5 file straight out of the zip and caches 2× downsampled frames as `.npy` files. The CNNs use a further 4× cache (120 × 160, about 9 GB), which is small enough to stay in RAM.

## Geometry and metrics

This part is easy to get subtly wrong, so it has its own notebook ([notebooks/01_geometry_walkthrough.ipynb](notebooks/01_geometry_walkthrough.ipynb)) and tests.

- The tracker gives `T_track[i]`, the pose of the tracked tool in the camera frame. Calibration gives `T_scale` (pixels to mm) and `T_rigid` (image mm to tool).
- The transform taking frame i's image coordinates into frame j's is `inv(T_rigid) @ inv(T_track[j]) @ T_track[i] @ T_rigid`.
- Models predict the frame-to-frame move as 6 numbers (rz, ry, rx, tx, ty, tz), with R = Rz·Ry·Rx. Chaining those gives every frame's pose relative to the first.
- **GPE / GLE:** mean distance between where the tracker and the prediction put each pixel (or each of the 20 landmarks) in the first frame's coordinates, averaged over all frames.
- **LPE / LLE:** the same, but each frame relative to the previous one.

The definitions follow the official challenge code (QiLi111/tus-rec-challenge_baseline). For speed, GPE and LPE here use every 4th pixel in each direction, with block-centre sampling so the subsampled grid has no bias. Landmarks are exact.

## Methods in more detail

**Mean motion per protocol.** The average frame-to-frame move over all training sweeps with the same protocol code, repeated for every frame. No images at all. If you ignore the protocol it falls apart (GPE 81.8 on validation, same as zero motion), because distal-to-proximal and proximal-to-distal sweeps cancel.

**Classic method** ([src/usrec/classic.py](src/usrec/classic.py)). Phase correlation with a Hann window and sub-pixel peak fitting measures the in-plane shift. For out-of-plane motion, a 5 × 5 grid of 24-pixel patches (on the 2× frames) is compared between frames k apart. A lookup curve, learned from the training data per image plane and per depth row, turns patch correlation into elevational distance. A plane fit over the grid then gives tz and the two out-of-plane tilts. The sign of the elevational motion (which way along the arm) can't be seen from correlation, so it comes from the protocol. k = 4 was picked on validation (val GPE 17.48 vs 17.95 for k = 2).

**CNN** ([src/usrec/deep.py](src/usrec/deep.py)). Input is 4 neighbouring frames plus their 3 differences (7 channels, 120 × 160). It goes through a stem conv and 8 residual blocks (width 32 → 256), then global average pooling. The protocol flags are concatenated before a 2-layer head that outputs the 3 steps × 6 parameters, z-scored. 4.1M parameters in total.

The loss is the mm distance of the 4 image corners and the centre under the predicted vs true transform. It's computed for each step on its own and for the 3 steps combined (weight 0.5).

| Training setting | Value |
|---|---|
| Optimiser | AdamW, weight decay 1e-4 |
| Learning rate | one-cycle, peak 1e-3 |
| Batch | 48 windows |
| Epoch | 60k random windows |
| Epochs | 30 |
| Precision | fp16 mixed precision |
| Model selection | best epoch by GPE on 24 validation sweeps |

At test time every frame step is covered by up to 3 overlapping windows, which get averaged. Training takes about 30 minutes on a laptop RTX 4060.

The validation curve is very jumpy in the first half of training (up to 220 mm at epoch 2), then settles once the learning rate comes down:

![Training curves](results/figures/06_training_curves.png)

That jumpiness is the bias problem again: a tiny change in the mean step gets multiplied by 500 frames.

**Transformer** ([src/usrec/seq.py](src/usrec/seq.py)), **multi-gap net** ([src/usrec/multigap.py](src/usrec/multigap.py)) and **pose graph** ([src/usrec/posegraph.py](src/usrec/posegraph.py)): see sections 6 and 7.

**Fusion** ([src/usrec/fusion.py](src/usrec/fusion.py)): random-walk Kalman filter with a velocity state for each of the 6 parameters, sequential updates for each sensor, NaN treated as a missing measurement, and an RTS smoother.

**Bias correction** ([scripts/bias_correct.py](scripts/bias_correct.py)): see section 8.

**Anchoring, conformal bounds and cross-sweep self-calibration**: see sections 9 to 11.

## Engineering notes

A few things that cost me time and might save you some:

- **`np.memmap` pickles its whole contents.** On Windows, PyTorch DataLoader workers are spawned, not forked, so the dataset gets pickled to each one. A dataset holding memmaps sent tens of GB to every worker and crashed with "pickle data was truncated". The datasets now drop the memmaps in `__getstate__` and reopen them in `__setstate__`.
- **Random windows from a cache bigger than RAM are slow.** At 2× downsampling the training frames are 37 GB, against 31 GB of RAM, and the first epoch took 43 minutes because nearly every window read hit the disk. The 4× cache (9 GB) brought it down to under a minute.
- **Validation GPE is a noisy selection metric.** Because it integrates the bias over the whole sweep, it jumps around from epoch to epoch. Longer training with a decaying learning rate was the simplest fix (8.10 → 7.29 on val).

## How to run

```bash
pip install -r requirements.txt          # needs a CUDA build of torch for reasonable speed
export USREC_DATA_DIR=/path/with/~260GB/free

python download_data.py                  # ~89 GB from Zenodo, resumable, MD5-checked
python scripts/run_all.py                # everything below, in order
pytest                                   # 29 tests, ~15 s
```

`run_all.py` runs these steps (times on an RTX 4060 laptop with 22 CPU threads):

| Step | Script | Time |
|---|---|---|
| Frame caches (2× from the zips, then 4×) | `prepare_frames.py`, `downscale_cache.py` | ~35 min |
| Baselines and classic method | `run_baselines.py` | ~25 min |
| CNNs (12 and 30 epochs, K = 4 and 8) | `train_deep.py` | ~1.5 h |
| Ensemble and fusion | `ensemble.py`, `fuse_estimates.py` | ~5 min |
| Label efficiency (9 models + SSL pretraining) | `label_efficiency.py` | ~2.5 h |
| Transformer | `train_deep.py --arch seq` | ~1.5 h |
| Multi-gap net and pose graph | `train_multigap.py`, `run_posegraph.py` | ~2 h |
| 5 cross-fitted CNNs and bias correction | `train_deep.py --fold`, `bias_correct.py` | ~3 h |
| Anchoring and conformal bounds | `anchor_length.py`, `conformal_drift.py` | ~25 min |
| Out-and-back self-calibration (val only) | `pair_selfcal.py` | ~10 min |
| Scoring and figures | `evaluate_all.py`, `make_figures.py`, `phase2_figures.py` | ~1 h |

About 12.5 hours in total. The other section 11 experiments (`cross_sweep_check.py`, `cross_sweep_selfcal.py`, `arm_selfcal.py`) are run by hand. Each one's docstring has the command. Every model is saved under `results/cache/models/` and predictions under `results/cache/preds/`, so steps can be rerun on their own. Seeds are fixed at 42 and cuDNN runs in deterministic mode. I haven't done a full fresh-clone rerun of this repo (it would take about half a day), so treat bit-exact reproduction as untested.

## Repo layout

```
download_data.py              Zenodo downloader: resumable, MD5 check, optional extract
requirements.txt
pyproject.toml

src/usrec/
  geometry.py                 calibration, transform chains, 6-DoF <-> matrix, displacement fields
  metrics.py                  GPE / GLE / LPE / LLE, drift curve
  data.py                     loads TUS-REC h5 files (both train and val layouts)
  cache.py                    downsampled frame cache (memmapped .npy)
  evaluate.py                 splits, zero / mean-motion baselines, per-scan scoring
  experiment.py               saving and loading predictions, scoring a method
  classic.py                  phase correlation + speckle decorrelation estimator
  deep.py                     CNN, training loop, prediction, SSL pretext
  seq.py                      pair CNN + transformer
  multigap.py                 multi-gap edge network with Laplace uncertainty
  posegraph.py                model-agnostic pose-graph solver
  fusion.py                   Kalman filter and RTS smoother
  selfcal.py                  cross-sweep self-calibration on the GPU, plus the placement search
  plotstyle.py                shared plot style

scripts/
  prepare_frames.py           2x frame cache straight from the zips
  downscale_cache.py          4x cache from the 2x one
  explore_scan.py             first look at one scan (figures 01_*)
  run_baselines.py            zero / mean motion / oracle / classic
  train_deep.py               CNN and transformer training (also cross-fitting folds)
  ensemble.py                 parameter-averaging ensemble
  fuse_estimates.py           Kalman / RTS fusion
  label_efficiency.py         5 / 10 / 20 tracked subjects, sup / pseudo / SSL
  train_multigap.py           multi-gap edge network and its edges
  run_posegraph.py            pose-graph solves
  bias_correct.py             cross-fitted bias correction
  anchor_length.py            anchoring with a measured length, end point or end pose
  conformal_drift.py          split-conformal error bounds
  cross_sweep_check.py        CPU feasibility check: does one sweep's volume see another sweep's stretch
  cross_sweep_selfcal.py      groupwise self-calibration of all 12 sweeps of an arm
  pair_selfcal.py             out-and-back pair self-calibration
  arm_selfcal.py              trackerless pair placement search + groupwise refinement
  evaluate_all.py             scores every method on val and test
  make_figures.py             all figures and summary tables
  phase2_figures.py           anchoring figure and tables
  run_all.py                  the whole pipeline

notebooks/01_geometry_walkthrough.ipynb   the transform chain and metrics, step by step
tests/                        pytest: geometry, cache, metrics, models, fusion, pose graph, anchoring
results/figures/              every figure, for val and test
results/tables/               every table as CSV, including per-scan errors for every method
```

## Tests

`pytest` runs 29 tests in about 15 seconds. Some of the things they check:

- 6-DoF parameters round-trip through the matrix form, and chaining local transforms gives the global ones (and back)
- the pixel grid uses the challenge's ordering, and the subsampled grid scores within 1e-3 of the full grid
- a perfect prediction scores zero, and zero motion on a pure translation drifts by exactly the scan length
- the drift curve grows under a per-frame bias
- downsampling is an exact block mean
- the torch and NumPy transform code agree
- every model gives the right output shapes, and gradients reach the transformer's position embedding
- the Kalman filter and smoother beat the raw measurement, and two sensors beat either one alone
- missing measurements are skipped
- the parallel prefix product in the pose graph matches a plain loop, and exact edges are a fixed point
- long edges remove most of a built-in step bias
- every type of anchor hits its measurement exactly
- the SE(3) exponential gives a proper rotation and matches its first-order form

## What I'd do next

### 1. Give the system one cheap signal that doesn't come from the images (recommended)

Everything in this repo says the same thing: the leftover error is a per-sweep bias, and the images don't contain enough to estimate it. Not even the other sweeps of the same arm do (section 11). So the next step should add information, not a bigger model.

Section 9 already shows which information is worth having. A position reading at the start and end of each sweep, good to about 2 mm, takes GPE from 7.4 to 4.7 mm. It doesn't need a full tracker running during the sweep. A camera with a printed marker on the probe, used for two snapshots, might be enough, as long as it's better than about 7 mm per axis. I'd test that first, because it's cheap and the gain is already measured.

The other practical option is a small IMU (a cheap accelerometer and gyro board) clipped to the probe. A gyro measures rotation directly and doesn't care about tissue, so it should pin down the coupled rotation part of the bias. The pose-graph solver already takes edges from any source, so the IMU becomes extra edges with its own noise model. My estimate from the error budget: removing all of the per-sweep bias gives 3.9 mm, so if the IMU removed even half of it, GPE would land somewhere around 5.5 mm, down from 7.4. That's a rough guess, since the bias doesn't shrink linearly in every case. The data would need to be recorded fresh, since TUS-REC has no IMU.

Two things I'd no longer bother with, or would treat as minor:
- **Known sweep length.** Tested in section 9: the CNN already gets the length right to within about 3%, so a ruler only takes GPE from 7.36 to 7.00.
- **Probe pressure.** Pressure changes how speckle decorrelates. Even a rough pressure reading per sweep might explain part of the bias.

### 2. Make the uncertainty honest

Conformal bounds (section 10) already give coverage that holds, but they're nearly the same for every sweep. The learned edge uncertainty ranks scans a bit and is overconfident by 2×. Plugging it into the conformal bound as the score would keep the guarantee and add whatever ranking it has. Better ranking needs either a model of how edge errors correlate along the sweep, or an outside signal like the end-point reading above.

### 3. Smaller things

- Try a much larger backbone or full-resolution frames. I kept the CNN small (4.1M parameters, 120 × 160 input) so that every experiment would fit overnight on a laptop.
- Score with the official evaluation code on the challenge's hidden test set, which would make the numbers directly comparable with the leaderboard.
- Run the full fresh-clone reproduction check.

---

## Data and citation

The data is **not** included in this repo. `download_data.py` fetches it from Zenodo.

> Li, Q. et al.
> TUS-REC2024: A Challenge to Reconstruct 3D Freehand Ultrasound Without External Tracker. arXiv:2506.21765 (2025).
> Data: https://doi.org/10.5281/zenodo.11178509, https://doi.org/10.5281/zenodo.11180795, https://doi.org/10.5281/zenodo.11355500, https://doi.org/10.5281/zenodo.12979481

The dataset is licensed CC BY-NC-SA 4.0 (non-commercial). The official baseline code (https://github.com/QiLi111/tus-rec-challenge_baseline) was only used as a reference for the transform and metric definitions. Everything here is my own implementation.

Related work mentioned above: Li, Q. et al. *Trackerless freehand ultrasound with sequence modelling and auxiliary transformation over past and future frames*, arXiv:2211.04867 (2022).

## Author

Devjyoti Das
