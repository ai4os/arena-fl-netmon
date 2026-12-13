# Method

What the code does, step by step.

## 1. Data

Two public time-series datasets. Both give the same task: from the last 24 time steps of two
features, predict the next value of both. The data files are downloaded from their sources (links
in the [README](../README.md#datasets)) into `data/`; choose one with the run config `dataset`.

**`network-monitoring`**: a tab-separated table of network-monitoring aggregates, one row per
10-minute interval from 2021-04-15 12:00 to 2021-05-26 (5,307 rows), timestamp column `ts` and
about 100 traffic counters. Two of them are used:

| Feature | Meaning |
|---|---|
| `http_count_uid_in` | number of incoming HTTP connections in the interval |
| `ssl_count_uid_in` | number of incoming SSL/TLS connections in the interval |

**`household-power`**: electric power measurements of one household near Paris, one row per
minute from 2006-12-16 to 2010-11-26 (2,075,259 rows, about 1.25 % with missing values, marked
`?`), columns `Date`, `Time` and seven measurements. Two of them are used:

| Feature | Meaning |
|---|---|
| `Global_active_power` | household global minute-averaged active power (kW) |
| `Global_reactive_power` | household global minute-averaged reactive power (kW) |

## 2. Preprocessing (`fl_netmon/dataset.py`)

**network-monitoring**

1. Read the TSV, use `ts` as a datetime index, keep the two features.
2. Fill missing values by time interpolation.
3. Split **chronologically**: first 80 % of the rows = train, last 20 % = test (no shuffling,
   so the test period is strictly after the training period).
4. Replace negative values by 1.
5. Scale each feature to [0, 1] with a MinMax scaler **fitted on the train part only**; on the
   train part, values ≤ 0 become 0.001. The test part uses the train scaler.
6. Decompose each feature with STL (period 24), separately for train and test, and recombine:
   `http = trend + seasonal + residual`, `ssl = trend + seasonal` (the residual of `ssl` is
   dropped).
7. Cut sliding windows: input = 24 consecutive steps (4 hours), target = the next step.
   Result: **4,221 train windows** and **1,038 test windows**, each input of shape 24 × 2.

**household-power**

1. Read the file (inside the downloaded zip), build a datetime index from `Date` and `Time`,
   keep the two features (`?` = missing).
2. Average to **hourly** values (34,589 hours), so that 24 steps are one day; fill missing
   hours by time interpolation.
3. Split **chronologically**: first 80 % = train (27,671 hours), last 20 % = test (6,918 hours).
4. Scale each feature to [0, 1] with a MinMax scaler fitted on the train part only; on the
   train part, values ≤ 0 become 0.001. The test part uses the train scaler (so a few test
   values fall slightly outside [0, 1]).
5. Cut sliding windows: input = 24 consecutive hours (one day), target = the next hour.
   Result: **27,647 train windows** and **6,894 test windows**, each input of shape 24 × 2.

There is no STL step for household power.

### Splitting the data over clients

The train windows are divided into `num-clients` parts with
`KFold(n_splits=num-clients, shuffle=True, random_state=seed)`; client *i* gets fold *i*
(an IID split: every client sees windows from the whole period). Each client keeps the first
90 % of its part for local training and the last 10 % for local validation.
With 3 clients: 1,266 training and 141 validation windows per client for network monitoring,
8,294 and 922 for household power.

The test windows stay on the server and are used for central evaluation only.

## 3. Model (`fl_netmon/model.py`)

```
input (24 steps × 2 features)
GRU(16)  → Dropout(0.10)
GRU(80)  → Dropout(0.05)
GRU(40)  → Dropout(0.25)
GRU(96)  → Dropout(0.20) → last time step
Linear(2) → sigmoid      (outputs in [0, 1], like the scaled data)
```

79,058 trainable parameters. Initialisation: Glorot-uniform input weights, orthogonal
recurrent weights, zero biases (also for the linear layer: Glorot-uniform weights, zero bias).

## 4. Federated training (`fl_netmon/server_app.py`, `client_app.py`)

Federated averaging (FedAvg, McMahan et al. 2017) with Flower's Message API:

1. The server creates the initial model (seeded) and sends its weights to all clients.
2. Each client loads the weights, trains `local-epochs` epochs on its local training windows
   (Adam, learning rate `learning-rate`, batch size `batch-size`, MSE loss; a fresh optimizer
   every round) and sends back its new weights and its number of training windows.
3. The server averages the client weights, weighted by the number of training windows.
4. The server evaluates the new global model on the test windows (MSE and MAE). Clients also
   report MSE/MAE of the global model on their local validation windows.
5. Repeat for `num-server-rounds` rounds.

All clients take part in every round (full participation); the server waits until
`num-clients` clients are connected.

**Reproducibility.** `seed` fixes the initial model, the data split and the per-client random
streams (dropout, batch order: seeded per seed, client and round). On CPU, two runs with the
same seed agree to about 7 significant digits (tiny floating-point differences remain). On GPU,
later rounds differ a little more because of non-deterministic GPU kernels; the initial model
(round 0) is identical everywhere.

## 5. Metrics

- `test_loss` (MSE) and `test_mae`: global model on the server's test windows, after every
  round (round 0 = the untrained initial model).
- `train_loss`: mean training MSE of the last local epoch, averaged over clients (weighted by
  their number of examples).
- `val_loss`, `val_mae`: global model on each client's validation windows, averaged over clients.
- `round_time_s`: wall-clock time of the round (round 1 includes start-up of the simulation).

All values are on the scaled data ([0, 1]).

**Reference numbers** (3 clients, 1 local epoch, defaults otherwise, seed 0, CPU):

| Test MSE | network-monitoring | household-power |
|---|---|---|
| untrained model (round 0) | 0.127 | 0.142 |
| after 5 rounds | 0.0067 | 0.0058 |
| after 30 rounds | 0.0021 | 0.0057 |
| time per round on CPU (after the first) | about 1 s | about 4.5 s |

Household power improves little after about 10 rounds. On one Perun GPU (GH200), the same
30-round runs gave 0.0024 (network monitoring) and 0.0057 (household power); round 0 is
identical, later rounds differ slightly because GPU arithmetic is not exactly reproducible.
These are single runs; expect some spread between seeds.
