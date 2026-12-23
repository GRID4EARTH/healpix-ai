# Train your own embedder on HEALPix data

An embedder turns a patch of data into a short vector, so that places which look alike have close
vectors. `healpix_ai.embedding` trains one on your own HEALPix maps, without labels, and writes
the result as a HEALPix map: one vector per cell.

You need maps on HEALPix cells (NESTED order), with any channels and at any level. Several native
resolutions can be mixed. Sentinel-2 is the worked example at the end.

## 1. Choose three levels

| Level | What it sets | Sentinel-2 example |
|---|---|---|
| `level` of each group | the resolution of the data | 20 (6.2 m) for the 10 m bands, 19 for the 20 m bands |
| `token_level` | the detail of the result: one embedding per cell | 16 (100 m) |
| `image_level` | the context: the tokens of one cell are processed together | 12 (1.6 km, 256 tokens) |

A cell of `token_level` holds `2**(level - token_level)` pixels per side, here 16 at level 20 and 8
at level 19. A token is not alone: attention lets it use the whole image, so its embedding describes
100 m of ground *in its 1.6 km context*.

Which token size?

| Token at level 20 | Ground | Embeddings at level | Good for | Tokens per 1.6 km image |
|---|---|---|---|---|
| 8 × 8 | 50 m | 17 | fine segmentation | 1024 |
| 16 × 16 | 100 m | 16 | general use, start here | 256 |
| 32 × 32 | 200 m | 15 | search, scene classification | 64 |

The cost of attention grows with the square of the number of tokens. To go finer at the same
cost, move both levels: `token_level: 17` with `image_level: 13`.

## 2. Write the configuration

```yaml
data_root: data/my_tokens
groups:                       # one entry per native resolution
  - {name: fine, level: 20, channels: [blue, green, red, nir]}
  - {name: coarse, level: 19, channels: [swir1, swir2]}
token_level: 16
image_level: 12
holdout_level: 7              # whole level-7 cells are kept for validation ...
holdout_every: 10             # ... one in ten
out_dir: runs/my_embedder
```

Every other setting has a default, listed in `healpix_ai/embedding/config.py`.

## 3. Cut the maps into tokens

```python
import numpy as np
from healpix_ai.embedding import EmbedConfig, write_shard

cfg = EmbedConfig.load("my_config.yaml")
write_shard(
    "data/my_tokens/scene_001",
    maps={"fine": (values_l20, cell_ids_l20),       # [channels, cells], [cells]
          "coarse": (values_l19, cell_ids_l19)},
    image_ids=image_ids,                             # NESTED ids at image_level
    date="2024-07-14",
    cfg=cfg,
)
```

* `cell_ids` must be in increasing order. The map may cover a region only.
* Mark missing data with NaN. The holes do not spread into their neighbours, and the network is
  told which share of each token was observed.
* One shard has one date. Write as many shards as you have scenes.
* Values are stored in float16. For units with very large or very small numbers, pass
  `scale={"fine": 1e-3}`.
* Choose `image_ids` with care: the network learns what it sees. Leave out clouds, and do not let
  open water or desert take over. `flat_keep: 0.1` draws only a tenth of the images without contrast
  in each epoch, others every time. The contrast of every training image is written in
  `contrast.npy` in `out_dir`: look at its histogram to set `flat_threshold`.

The patches are cut with `HealPixPatches` from healpix-analyse. They are north-up everywhere on the
sphere, whatever the orientation of the cells. `mode="nested"` takes the cells as they are,
without interpolation, but the orientation then follows the HEALPix base cells.

North-up squares do not tile the diamond-shaped cells exactly. With patches as wide as their cell
(`overlap: 1`), 4 to 12 % of the ground, depending on the latitude, is read by no token. The
default, `overlap: 1.5`, makes the patches half as wide again: they share their edges and all the
ground is read, for 2.25 times the storage. There is still one embedding per cell. The patch must
keep an even margin: a group with 2 pixels per cell needs `overlap: 2`.

## 4. Train

```bash
python -m healpix_ai.embedding.train my_config.yaml --max-steps 150   # speed test
python -m healpix_ai.embedding.train my_config.yaml                   # resumes if interrupted
```

`out_dir` receives `embedder.pt` (the model to use) and `train.jsonl` (one line per epoch).

What to watch in `train.jsonl`:

* `rank_image` and `rank_token` say how many directions the embeddings use. A fall towards 1 is a
  collapse: everything gets the same vector.
* the losses are not a measure of quality, since the targets change during the training. Use the
  evaluation below.

### How it learns

The method is that of DINOv2: self-distillation between views, plus masked tokens. Two copies of
the network see the same place. The student gets altered views (other gains, noise, a hidden group
of channels, missing tokens, a smaller crop) and must predict what the teacher says of a fuller
view. The teacher is a moving average of the student.

HEALPix makes the views simple. In NESTED order, the four children of a cell are four contiguous
blocks: a global view is three of them, a local view is one, a mask hides groups of four sibling
tokens. There is no zoom, no flip and no rotation: ground scale, north and shadows keep their
meaning.

### Keeping the measured values

The student must recognise a place under altered values, so it tends to ignore what the alteration
changes. For a photograph this is wanted. For a calibrated measurement, such as a reflectance or a
temperature, the value itself is information. Two settings protect it:

* `aug_gain`, `aug_channel_gain` and `aug_offset` set how much the values are changed. Keep them
  close to the real uncertainty of the instrument;
* `recon_weight` adds a second task, off by default: from the vector of each token, a linear layer
  must give the mean and the standard deviation of every channel, before alteration, for the hidden
  tokens as well as the visible ones.

### Cell id and date

Both are given to the network as two extra tokens.

* **Cell id.** The NESTED id of the image is read digit by digit: the base cell, then one digit
  0–3 per level. The code is exact, and neighbours that share a parent share most of it.
* **Date.** Years since 1970, and the day of the year as a phase, so that 31 December is next to
  1 January.

There is a trap. Two views of one place share the same id and the same date, so the network could
match them without looking at the image. Three rules prevent it:

1. the teacher does not receive them (`teacher_meta: false`), so its targets come from the image;
2. the student loses each of them half of the time (`meta_drop`);
3. when the id is given, it is cut at a random level: sometimes the exact cell, sometimes only
   the region.

As a result the embedder also works without them (`use_meta=False`). The `shortcut` line of the
evaluation measures what they give alone.

With the teacher reading only the image, the id and the date act as *context* for reading the
image. To make the embedding itself carry the place and the season, set `teacher_meta: true`, and
check `shortcut` afterwards.

## 5. Check

```bash
python -m healpix_ai.embedding.evaluate runs/my_embedder/embedder.pt --label worldcover
```

The scores use only the held-out regions.

| Score | Question |
|---|---|
| `retrieval` | does an image find the same cell at another date? `top1_contrast` leaves out the flat images, such as open sea |
| `probe` | can a linear classifier read the label of a token? (needs `labels=` in `write_shard`) |
| `probe_mlp` | the same with a small network instead of the linear classifier |
| `probe_1000` | the same as `probe` with 1000 labelled tokens only |
| `rank_image` | how many directions do the embeddings use? |

Each score is given for the embedder (`image`, `image+meta`), for the id and the date alone
(`shortcut`), for an untrained network (`untrained`), for the mean and standard deviation of each
channel (`spectral`), and for these with their averages over the surrounding tokens
(`spectral+context`). **An embedder that does not beat `spectral+context` with `probe_mlp` has not
learned anything useful yet**: beating `spectral` with a linear classifier is easy, and proves
little.

## 6. Use

```bash
python -m healpix_ai.embedding.export runs/my_embedder/embedder.pt data/my_tokens embeddings --int8
```

This writes one Zarr store per shard, with a group per level: `16/embedding` (one vector per
token cell) and `12/embedding` (one per image), each with its `cell_ids`.

```python
from healpix_ai.embedding import HealpixEmbedder, embed_shards

net = HealpixEmbedder.load("runs/my_embedder/embedder.pt", device="cuda")
for e in embed_shards(net, "data/my_tokens"):
    e["token_ids"], e["tokens"]      # [K], [K, dim]
```

* **Search**: normalise the vectors; the closest cells are those with the largest dot product.
* **Segmentation**: a linear layer on the token vectors, trained on a few labelled cells.
* **Change**: compare the vectors of one cell at two dates.
* **Coarser maps**: average the four children of each cell.

## Example: Sentinel-2

The bands are first converted from UTM to HEALPix with `healpix_resample.PSFResampler`, 10 m bands
at level 20 and 20 m bands at level 19. `healpix_ai/embedding/sentinel2.py` starts from such
stores. It keeps clear images (scene classification), limits open water, and writes the shards with
two label maps for the evaluation.

```bash
python -m healpix_ai.embedding.sentinel2 configs/embed_s2.yaml --stores stores.txt --images 192
```

`scripts/hpc_embed_tokens.sbatch` and `scripts/hpc_embed_train.sbatch` run the same steps with
Slurm.

## Going to a whole archive

The training reads shards and does not know where they come from, so a larger source needs only
another writer. An archive such as Sentinel-2 is far too large to convert first and train later.
The intended design, **not implemented yet**:

* converters read scenes, convert only the drawn images to HEALPix and write shards;
* the training reads a rolling set of shards, and the oldest are deleted;
* the draw is balanced over regions, seasons, years, land cover and cloud, because consecutive
  scenes repeat the same content.
