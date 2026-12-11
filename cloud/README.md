# Running the tournament on Google Cloud

Everything below runs in **Cloud Shell**: the `>_` button at the top right
of the Google Cloud console. It already has `gcloud`, and nothing needs to be
installed on your laptop.

Each VM runs one slice ("shard") of the tournament and copies its results to
a Cloud Storage bucket every 10 minutes. When a VM finishes, it stops itself.

## What runs

| Setting          | Values                                                   |
| :--------------- | :------------------------------------------------------- |
| Oceans           | 5 random seeds + every map under `maps/` (17 today)      |
| Runs per ocean   | 1 (`RUNS_PER_OCEAN`; more repeats change start spots,    |
|                  | predation and rng on the same ocean)                     |
| Memory M (bytes) | 1, 2, 3, 4, 5, 8, 16, 32, 64, 256, 1024                  |
| Initial J        | 10 (whiteboard also has 40, 100)                         |
| Lifetime S (yrs) | 2 (whiteboard also has 1, 1.5, 15)                       |
| Time T (yrs)     | 2, 5, 10, 15: checkpoints of one 15-year run             |
| Groups           | all 10 in the same ocean, from the same spots            |
| Cutoff           | a group stops at 10,000 jellyfish (counts as alive)      |

That is 22 oceans × 11 memory sizes = **242 runs**, each with all 10
groups. Groups never interact, so each group of a run is simulated as its
own job (2,420 jobs, same results as simulating them together): a slow group
can't hold up the others. To change the grid, edit the constants at the top of
`tournament.py` and push. `uv run tournament.py plan` prints the count.

## How long it takes

Expect about **2,700-3,000 CPU-hours** in total. A timed sample averaged
about 55 CPU-minutes per run, but runs vary a lot: groups 6, 8 and 5 are the
slowest. 95% of the time is spent inside the groups' own `act()` code, so the
only way to finish sooner is more CPUs at once, or a smaller grid.

The **total cost is about the same however you split it**, roughly
$20-30 on spot, so more machines give the same bill in less time.

Use **`t2d-standard-60`** machines (AMD, 60 vCPUs). Each t2d vCPU is a full
physical core, while most other types give you half a core per vCPU, so for
this job t2d is about 1.5× faster per vCPU at a similar price.

| VMs (`N` × t2d-standard-60) | vCPUs | Approx. wall time |
| :-------------------------- | :---- | :---------------- |
| 1                           | 60    | ~1.5-2 days       |
| 4                           | 240   | ~10-12 hours      |
| 10                          | 600   | ~4-5 hours        |
| 20                          | 1200  | ~2-3 hours (the slowest single run sets the floor) |

These are estimates from a laptop sample. The ETA in the log after the first
hour gives the real number. The quota is what limits you: ask for
`T2D_CPUS` (in the region) and `CPUs (all regions)` of at least `N × 60`.

Out of quota? The grid is the other lever. Edit the constants at the top of
`tournament.py` and push before starting:

| Change                                      | Saves |
| :------------------------------------------ | :---- |
| drop lifetime 15 (the long-lived runs)      | ~40%  |
| drop memory 1024                            | ~30%  |
| drop memory 3 and 5                         | ~8%   |

(From a 96-run sample: small-memory runs mostly die out quickly and cost
little, while long lifetimes and large memories cost the most.)

## Steps

Open Cloud Shell, then:

**1. Pick the project and get the code** (the code must already be pushed
to GitHub; the VMs clone `main`):

```bash
gcloud config set project YOUR_PROJECT_ID
gcloud services enable compute.googleapis.com storage.googleapis.com
git clone https://github.com/ryn-77/jellyfish.git
cd jellyfish
```

**2. Check your CPU quota** in the region:

```bash
gcloud compute regions describe us-central1 --flatten=quotas \
  --format="table(quotas.metric,quotas.limit,quotas.usage)" | grep -E "CPUS"
```

Look at `T2D_CPUS` and `CPUS` (and `CPUS_ALL_REGIONS` with
`gcloud compute project-info describe | grep -A1 CPUS_ALL_REGIONS`). Your VMs
in total must fit under all of them. To raise them, go to **IAM & Admin →
Quotas & System Limits**, filter for `T2D CPUs` / `CPUs (all regions)`, and
request at least N × 60 (e.g. 600). Approval can take from minutes to a day.

**3. Make a bucket for the results** (the name must be unique worldwide):

```bash
BUCKET=gs://jellyfish-tournament-$(gcloud config get project)
gcloud storage buckets create $BUCKET --location=us-central1
```

**4. Start the VMs.** Set `N` and `MACHINE` to fit your quota
(`N × vCPUs per machine ≤ quota`):

```bash
N=10
MACHINE=t2d-standard-60
for k in $(seq 0 $((N-1))); do
  gcloud compute instances create jelly-$k \
    --zone=us-central1-a \
    --machine-type=$MACHINE \
    --provisioning-model=SPOT --instance-termination-action=STOP \
    --image-family=debian-12 --image-project=debian-cloud \
    --boot-disk-size=20GB \
    --scopes=storage-rw \
    --metadata-from-file=startup-script=cloud/startup.sh \
    --metadata=shard=$k/$N,bucket=$BUCKET/run1
done
```

**Or in the console** (one VM at a time): Compute Engine → Create instance,
then name `jelly-0`; region `us-central1`, zone `us-central1-a`; General
purpose → series **T2D** → `t2d-standard-60`; OS and storage → **Debian 12**,
20 GB; Security → Access scopes → *Set access for each API* → **Storage: Read
Write**; Advanced → VM provisioning model **Spot**, on termination **Stop**;
Advanced → Automation → startup script: paste `cloud/startup.sh`; Advanced →
Metadata: `shard` = `0/1` (or `k/N` when making N VMs) and `bucket` =
`gs://YOUR-BUCKET/run1`.

If a zone says it has no capacity, try `us-central1-b`, `-c` or `-f`, or
another region. Each VM installs everything and starts on its own within a
few minutes.

**5. Watch progress.** Logs reach the bucket every 10 minutes:

```bash
gcloud storage cat $BUCKET/run1/shard-0-of-$N.log | tail -3
```

Each progress line shows runs done, elapsed time and an ETA. For a live view:
`gcloud compute ssh jelly-0 --zone=us-central1-a -- tail -f /opt/jellyfish/tournament.log`

**6. Restart preempted VMs.** Google can stop spot VMs at any time. Nothing
is lost: start them again and they resume. Check once or twice a day:

```bash
gcloud compute instances list --filter="name~^jelly-"
gcloud compute instances start jelly-0 jelly-2 --zone=us-central1-a   # the TERMINATED ones
```

A VM that **finished** also shows `TERMINATED`, and its log ends with
`=== finished`. Restarting it does no harm: it sees nothing left and stops
again.

**7. Get the results** when every log ends with `=== finished`:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc
mkdir -p results/tournament
gcloud storage cp "$BUCKET/run1/*.jsonl" results/tournament/
uv run tournament.py summary
cloudshell download results/tournament/summary.md
cloudshell download results/tournament/results.csv
```

`summary.md` has the leaderboards (overall, and by T, M, J and S).
`results.csv` has one row per group per run per T, for your own analysis.

**8. Delete the VMs** (stopped VMs still bill for their disks):

```bash
gcloud compute instances delete $(gcloud compute instances list \
  --filter="name~^jelly-" --format="value(name)") --zone=us-central1-a --quiet
```

## Notes

- `BUCKET` and `N` only last for one Cloud Shell session. If you come back
  later, set them again.
- **Run it again from scratch:** use a new bucket folder (`run2` instead
  of `run1`) and new VMs.
- **Test cheaply first:** create one small VM (`N=1`,
  `MACHINE=t2d-standard-8`), check that the log shows progress lines after a
  few minutes, then delete it and start the real VMs. Use a different bucket
  folder (`test` instead of `run1`) so its results aren't mixed in.
- **Run locally:** the same script works on any machine, e.g.
  `uv run tournament.py run --workers 8 --limit 20`. It skips runs already in
  `results/tournament/results.jsonl`, so it can be stopped and resumed.
