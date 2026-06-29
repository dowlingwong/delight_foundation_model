import sys
from pathlib import Path

# Add the parent directory to sys.path to locate TraceSimulator
sys.path.insert(0, str(Path(__file__).parent))

import yaml
import numpy as np
from TraceSimulator import LongTraceSimulator
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import h5py

# -------------------
# Load simulator config (one dict, reuseable)
# -------------------
def read_yaml_to_dict(file_path):
    with open(file_path, "r") as file:
        config_dict = yaml.safe_load(file)
    return config_dict

CONFIG_PATH = "/home/dwong/DELight_mtr/trigger_study/archive/wk24/training_config_small.yaml"
CONFIG = read_yaml_to_dict(CONFIG_PATH)

# -------------------
# Config
# -------------------
TOTAL_SETS   = 25000                     # total events per energy
BATCH_SIZE   = 100                      # events per H5 file
TRACE_SAMPLES = 65536
DTYPE         = np.float16

ENERGIES    = [10, 20, 50, 100, 200, 500]


# Keep worker count low, I/O bounded
BATCH_WORKERS = 10

OUTDIRS = {
    "ER": Path("/ceph/srv/dwong/training_samples_h5/ER"),
    "NR": Path("/ceph/srv/dwong/training_samples_h5/NR"),
}

PHONON_ONLY = False
NO_NOISE    = False
QUANTIZE    = True
ROUTE_ALL_SIGNAL_TO_CH0 = False


def _meta_dtype():
    str_dt = h5py.string_dtype(encoding="utf-8")
    return np.dtype([
        ("x", np.float64),
        ("y", np.float64),
        ("z", np.float64),
        ("energy", np.float64),
        ("type_recoil", str_dt),
        ("no_noise", np.bool_),
        ("quantize", np.bool_),
    ])

# -------------------
# Metadata helpers
# -------------------
def create_batch_h5(path: Path, count: int, n_channels: int, trace_samples: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_dt = _meta_dtype()
    f = h5py.File(path, "w")
    meta_dset = f.create_dataset("events", shape=(count,), dtype=meta_dt, chunks=True)
    traces_dset = f.create_dataset(
        "traces",
        shape=(count, n_channels, trace_samples),
        dtype=DTYPE,
    )
    return f, meta_dset, traces_dset

# -------------------
# Generate one batch (thread-safe: instantiate LTS inside)
# -------------------
def generate_and_save_batch(energy: float, batch_idx: int, batch_size: int, recoil_type: str, outdir: Path):
    """
    Generates `batch_size` events for `energy` into:
      - <TYPE>_traces_energy_<E>_batch_<k>.h5 (traces + metadata)  <-- kept, not merged
    """
    # Each worker builds its own simulator (avoids shared-state/thread issues)
    lts = LongTraceSimulator(CONFIG)

    batch_out = outdir / f"{recoil_type}_traces_energy_{energy}_batch_{batch_idx:04d}.h5"

    traces, pos = lts.generate(
        E=energy, x=None, y=None, z=None,
        type_recoil=recoil_type,
        phonon_only=PHONON_ONLY,
        no_noise=NO_NOISE,
        quantize=QUANTIZE,
        return_signal_mask=False,
        route_all_signal_to_ch0=ROUTE_ALL_SIGNAL_TO_CH0,
    )
    event_traces = np.asarray(traces[0], dtype=DTYPE)
    n_channels, n_samples = event_traces.shape
    if n_samples != TRACE_SAMPLES:
        raise ValueError(f"Trace length {n_samples} != {TRACE_SAMPLES}")

    h5f, meta_dset, trace_dset = create_batch_h5(batch_out, batch_size, n_channels, TRACE_SAMPLES)

    def _scalar(v): return float(np.ravel(v)[0])

    # write primed first event
    x0, y0, z0 = pos
    meta_dset[0] = (_scalar(x0), _scalar(y0), _scalar(z0),
                    float(energy), recoil_type, bool(NO_NOISE), bool(QUANTIZE))
    trace_dset[0] = event_traces
    del event_traces, traces

    # remaining events
    for i in range(1, batch_size):
        ts, pos_i = lts.generate(
            E=energy, x=None, y=None, z=None,
            type_recoil=recoil_type,
            phonon_only=PHONON_ONLY,
            no_noise=NO_NOISE,
            quantize=QUANTIZE,
            return_signal_mask=False,
            route_all_signal_to_ch0=ROUTE_ALL_SIGNAL_TO_CH0,
        )
        ev_tr = np.asarray(ts[0], dtype=DTYPE)
        x, y, z = pos_i
        meta_dset[i] = (_scalar(x), _scalar(y), _scalar(z),
                        float(energy), recoil_type, bool(NO_NOISE), bool(QUANTIZE))
        trace_dset[i] = ev_tr
        del ev_tr, ts

    h5f.flush()
    h5f.close()
    return n_channels

# -------------------
# Run one energy: batches in parallel, then merge
# -------------------
def run_one_energy(energy: float, recoil_type: str, outdir: Path):
    n_full, rem = divmod(TOTAL_SETS, BATCH_SIZE)
    batch_sizes = [BATCH_SIZE] * n_full + ([rem] if rem else [])
    if not batch_sizes:
        return

    n_channels = None
    with ThreadPoolExecutor(max_workers=BATCH_WORKERS) as ex:
        futures = {}
        for k, bsz in enumerate(batch_sizes):
            futures[ex.submit(generate_and_save_batch, energy, k, bsz, recoil_type, outdir)] = (k, bsz)
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"{recoil_type} E={energy} (batches)"):
            k, bsz = futures[fut]
            try:
                n_channels = fut.result()
            except Exception as exn:
                print(f"[type={recoil_type} energy={energy} batch={k}] FAILED: {exn}")
                raise

# -------------------
# Main: energies sequential
# -------------------
def main():
    for recoil_type, outdir in OUTDIRS.items():
        outdir.mkdir(parents=True, exist_ok=True)
        for e in ENERGIES:          
            run_one_energy(e, recoil_type, outdir)

if __name__ == "__main__":
    main()
