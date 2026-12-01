"""Small CPU causal dilated TCN on partial 90- or 360-day histories.

python -B src/models/train_tcn.py --output-dir /tmp/lat-run
python -B src/models/train_tcn.py --smoke --output-dir /tmp/lat-smoke
A trailing three-day slot contains its most recent observed bin centre. Empty slots
(including the outer purge) have a separate availability channel and zero values.
"""
if __package__:
    from .train_climatology import S, T, Y, brier, np, pd, run
else:
    from train_climatology import S, T, Y, brier, np, pd, run

FEATURES = ["log_flux_norm", "flux_error_norm", "ts", "gap_days"]
LEGACY_FEATURES = [*FEATURES[:3], "is_imputed_int"]


class History:
    def __init__(self, data):
        t = data[T].to_numpy(dtype=float)
        # Disjoint sorted coordinates permit one vectorized temporal lookup across sources.
        codes = pd.factorize(data[S], sort=False)[0]
        self.clock = t - t.min() + codes * (np.ptp(t) + 400)
        channels = [data.log_flux_norm, data.flux_error_norm, np.log1p(data.ts.clip(lower=0))]
        self.channels = ["log_flux_norm", "flux_error_norm", "log1p_ts"]
        if "is_imputed_int" in data:
            channels.append(data.is_imputed_int)
            self.channels.append("is_imputed_int")
            elapsed = data.groupby(S)[T].diff()
        else:
            elapsed = data.gap_days
        self.raw = np.column_stack([*channels, np.log1p(elapsed)])
        self.channels.extend(["log1p_elapsed_days", "observed_slot"])

    def normalize(self, fit_ids):
        stats = pd.DataFrame(self.raw[fit_ids])
        med = stats.median().fillna(0).to_numpy()
        filled = np.where(np.isfinite(self.raw), self.raw, med)
        center = filled[fit_ids].mean(axis=0)
        scale = filled[fit_ids].std(axis=0)
        scale[scale == 0] = 1
        # Keep the supplied low-TS flag binary, distinct from the slot availability.
        if "is_imputed_int" in self.channels:
            center[3], scale[3] = 0, 1
        values = ((filled-center)/scale).astype("float32")
        # A final all-zero row represents empty slots. Real rows have the mask set.
        observed = np.zeros((len(values) + 1, len(self.channels)), dtype="float32")
        observed[:-1, :-1] = values
        observed[:-1, -1] = 1
        return observed, {"median": med.tolist(), "mean": center.tolist(), "scale": scale.tolist()}

    def locations(self, ids, days):
        right = self.clock[ids, None] - np.arange(days-3, -1, -3)
        locations = np.searchsorted(self.clock, right, side="right") - 1
        present = (locations >= 0) & (self.clock[locations] > right-3)
        locations[~present] = -1
        return locations

    def batch(self, ids, days, values):
        return values[self.locations(ids, days)].transpose(0, 2, 1).copy()


def network(torch, days, n_channels):
    nn = torch.nn

    class CausalNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = nn.Conv1d(n_channels, 12, 1)
            self.layers = nn.ModuleList(nn.Conv1d(12, 12, 2, dilation=2**k)
                                        for k in range(int(np.ceil(np.log2(days/3)))))
            self.output = nn.Linear(12, 1)

        def forward(self, x):
            h = self.input(x)
            for layer in self.layers:
                padded = nn.functional.pad(h, (layer.dilation[0], 0))
                h = h + torch.relu(layer(padded))
            return self.output(h[:, :, -1]).squeeze(1)

    return CausalNet()


def fit_model(data, folds, fit, delays, args, dest, features):
    try:
        import torch
    except (OSError, ImportError) as exc:
        raise ValueError(f"Install PyTorch (pip install torch) for the CPU TCN: {exc}") from exc
    torch.set_num_threads(1 if args.smoke else 2)
    torch.use_deterministic_algorithms(True)
    history = History(data)
    labels = torch.tensor(data[Y].to_numpy(), dtype=torch.float32)

    def train(frame, days):
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        ids = frame.index.to_numpy()
        if args.smoke and len(ids) > 1024:
            ids = rng.choice(ids, size=1024, replace=False)
        values, stats = history.normalize(ids)
        net = network(torch, days, len(history.channels))
        optimizer = torch.optim.AdamW(net.parameters(), lr=.001)
        # Reuse the same chronological lookups across epochs. Bound the cache
        # for large inputs and skip it entirely for single-epoch smoke runs.
        slots = days // 3
        cached = None
        if not args.smoke and len(ids) * slots * 4 <= 128 * 1024**2 and len(data) <= 2**31:
            cached = np.empty((len(ids), slots), dtype=np.int32)
            for start in range(0, len(ids), 1024):
                cached[start:start+1024] = history.locations(ids[start:start+1024], days)
        for _ in range(1 if args.smoke else 12):
            permutation = rng.permutation(len(ids))
            for start in range(0, len(ids), 128):
                positions = permutation[start:start+128]
                batch = ids[positions]
                if cached is None:
                    x = history.batch(batch, days, values)
                else:
                    x = values[cached[positions]].transpose(0, 2, 1).copy()
                logits = net(torch.from_numpy(x))
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels[batch])
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                optimizer.step()
        net.eval()

        @torch.no_grad()
        def predict(origins):
            ids = origins.index.to_numpy()
            chunks = []
            for start in range(0, len(ids), 256):
                x = torch.from_numpy(history.batch(ids[start:start+256], days, values))
                chunks.append(torch.sigmoid(net(x)).numpy())
            return np.concatenate(chunks).astype(float)
        return net, predict, stats

    trials = {90: [], 360: []}
    for days in trials:
        for f, v in folds:
            _, predict, _ = train(f, days)
            trials[days].append(brier(v[Y], predict(v)))
    days = min(trials, key=lambda k: np.mean(trials[k]))
    net, predict, stats = train(fit, days)
    torch.save({"model": net.state_dict(), "history_days": days, "normalization": stats, "channels": history.channels},
               dest/"tcn.pt")
    return predict, {"history_days": days, "fold_brier": trials, "normalization": stats,
                     "channels": history.channels}


if __name__ == "__main__":
    run("tcn", FEATURES, fit_model, __doc__, legacy_features=LEGACY_FEATURES)

