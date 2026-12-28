# Train your own embedder on HEALPix data

An embedder turns a patch of data into a short vector, so that places which look alike have close
vectors. `healpix_ai.embedding` trains one on your own HEALPix maps, without labels, and writes
the result as a HEALPix map: one vector per cell.

You need maps on HEALPix cells (NESTED order), with any channels and at any level. Several native
resolutions can be mixed. Sentinel-2 is the worked example, with [its results](#the-result-on-sentinel-2).

:::{admonition} At a glance
:class: tip

- **In**: an image of 1.6 km cut into 256 tokens, 10 Sentinel-2 bands; the id of the cell and the date
- **Out**: one vector of 384 numbers per token (100 m), and one per image
- **Compared with**: the mean and spread of each band around the token, and an untrained network
- **You learn**: tokens on HEALPix, training without labels, how to judge an embedder
:::

![Five images with their land cover, their embeddings in colour, and the nearest images found in other regions](figures/embedding.png)

*Five Sentinel-2 images of regions never seen in the training, one drawn at random for each of five land covers. Second
column: the land cover of ESA WorldCover (light grey: no class covers most of the token). Third: the token embeddings, their three
main directions shown as red, green and blue; similar colours mean similar vectors. Right: the four images with the closest vectors, one per
region. Forest, fields and coasts find their like. The town finds an industrial area and a village, but also two rocky hillsides.*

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
  collapse: everything gets the same vector. In the Sentinel-2 run they end at 207 and 94. The first is measured on a batch of 256
  images, so it cannot exceed 255; the second cannot exceed 384, the length of the vectors.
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

### Several dates of the same place

With several dates per place in the shards, `cross_weight: 1.0` adds a task: from the embeddings of one date, a small
predictor that is told another date must give what the teacher says of that date. The two embeddings are not
asked to be equal, which would erase the seasons. The predictor serves only during the training and is not saved. The batches are
then made of pairs of dates, so `batch_size` must be even. An image without a second date is used without this task.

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
learned anything useful yet**. Compare with `spectral` too: with few labels, its short vectors can be
the best choice.

The linear classifiers are trained to convergence. Stopping after a fixed number of steps would favour
the long vectors, because short ones need larger weights, which take longer to reach. Their penalty is
chosen on a fifth of the training regions, kept aside, then all of them are used.

When every place has its own dates, add `--seasons`: the dates are grouped by season, `retrieval` looks for a place in another
season, and two scores are added. `probe_dates` reads the label from all the seasons of a place together, and `probe_season0` to
`probe_season3` from one of them, winter first. `--data-root` evaluates the embedder on other shards, `--split all` on all their regions, and
`--out` names the file.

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

The run below uses `configs/embed_s2.yaml` as it is:

| | |
|---|---|
| Data | Sentinel-2 L2A from Spain to Scotland, 11 and 13 August 2026 |
| Training | 69 448 images of 1.6 km, 17.8 million tokens |
| Held out | 7 985 images in 48 regions of 50 km |
| On disk | 118 GB of shards |
| Network | vision transformer, 12 layers, 22.7 million parameters |
| Time | 100 epochs, 6 h 49 on one A100 GPU (about 330 images per second) |

### The result on Sentinel-2

All the scores are those of the 48 held-out regions. The land cover is that of ESA WorldCover 2021, 8 classes. A classifier reads it
from the vector of each token; it is trained on half of the regions and tested on the other half, then the reverse.

| | Linear classifier | Small network | Linear, 1000 labels | Same place at the other date |
|---|---|---|---|---|
| Always the most frequent class | 34 % | 34 % | 34 % | |
| Untrained network | 72.8 % | 78.0 % | 68.6 % | 5 % |
| Mean and spread of the bands (`spectral`) | 75.5 % | 78.5 % | **73.9 %** | 40 % |
| The same with the surroundings (`spectral+context`) | **76.2 %** | **79.7 %** | 73.3 % | 62 % |
| **Embedder** | 75.0 % | 79.2 % | 69.4 % | **87 %** |

The two halves differ by 1 to 6 points with all the labels, and the results with 1000 labels by up to 8. The choice of the penalty also counts:
adding the id and the date hardly changes the vectors of the embedder, yet moves its linear score from 75.0 to 73.7 %. So a gap of one or two
points is not a difference. *Same place at the other date* is `top1_contrast`: 471 images, each to be found among about 4000; flat images such as open sea are left out.

Tokens recognised by the small network, class by class:

| | Trees | Shrubs | Grass | Crops | Built-up | Bare | Water | Wetland |
|---|---|---|---|---|---|---|---|---|
| `spectral+context` | 81 % | 30 % | **79 %** | 76 % | 84 % | **20 %** | **99 %** | 20 % |
| **Embedder** | 81 % | 30 % | 78 % | **77 %** | 84 % | 18 % | 98 % | **27 %** |

**The embedder recognises places.** Two days later it finds the same cell 87 times out of 100, against 62 for the band
statistics, without the id or the date. This is what the training asks for: one vector per place, whatever the
light. Two days are little, though: this does not show that it recognises a place in another season.

**It does not map the land cover better than a simple method.** With all the labels, the band statistics and their surroundings do as well,
with a linear classifier or a small network. With 1000 labels they do better, by about 4 points.
The same holds for the search by similarity: among the ten nearest images in other regions, 65 % have the same main class for the
embedder, 70 % for the band statistics, 30 % by chance.

**This test separates the methods badly.** An untrained network already reaches 78 %. In one image of August, at 100 m, the colour gives most of the
land cover, and the labels have errors of their own and are five years older than the images. A task that needs the shape of the fields or
the course of the seasons would say more.

**Changing the settings did not help.** A second run drew ten times fewer flat images, altered the values
less and added the prediction of the bands (`flat_keep: 0.1`, `aug_gain: 0.03`, `aug_channel_gain: 0.01`, `aug_offset: 0.02`, `recon_weight: 1`),
for the same number of steps:

| | Linear classifier | Small network | Linear, 1000 labels | Same place at the other date |
|---|---|---|---|---|
| First run | 75.0 % | 79.2 % | 69.4 % | 87 % |
| Second run | 75.7 % | 78.8 % | 70.2 % | 87 % |

The likely limit was the data: two days of one summer. The next section gives several seasons to each place.

**So, for your own data**: start with `spectral` and `spectral+context`, which cost nothing; with few labels, try `spectral` first. Train an embedder if you want to
recognise or compare places, and give it more variety than this example.

The numbers are in [`docs/figures/embedding.json`](figures/embedding.json).

### Four seasons, and pairs of dates

Two more trainings use 92 742 images, the held-out regions included: up to four dates between December 2025 and November 2026 for the same places. The
second one adds `cross_weight: 1.0`. The settings and the number of steps are otherwise those of the first run, called *August only* here.

They are tested on two sets of places that no training has seen: the same land cover, 9020 images in 49 regions; and the crops of
the French parcel register of 2025, 7 classes, 9312 images in 101 regions, in spring and autumn 2025.

| Crops | One image | Two dates | 1000 labels | Same place in the other season |
|---|---|---|---|---|
| Always the most frequent class | 45 % | 47 % | 45 % | |
| Untrained network | 76.3 % | 88.1 % | 61.6 % | 1 % |
| `spectral` | 76.2 % | **89.6 %** | **68.2 %** | 2 % |
| `spectral+context` | **78.2 %** | 88.9 % | 66.4 % | 3 % |
| Embedder, August only | 77.6 % | 88.5 % | | 34 % |
| Embedder, four seasons | 77.9 % | 89.0 % | | 36 % |
| Embedder, four seasons and pairs | 77.8 % | 89.0 % | 64.9 % | **44 %** |

| Land cover | One image | Four dates | 1000 labels | Same place in another season |
|---|---|---|---|---|
| Always the most frequent class | 32 % | 32 % | 32 % | |
| Untrained network | 76.0 % | 75.7 % | 64.4 % | 5 % |
| `spectral` | 75.7 % | **79.0 %** | **70.8 %** | 11 % |
| `spectral+context` | 76.5 % | 75.9 % | 69.1 % | 15 % |
| Embedder, August only | 76.5 % | 75.6 % | | 51 % |
| Embedder, four seasons | **77.1 %** | 76.1 % | | 51 % |
| Embedder, four seasons and pairs | 76.9 % | 75.8 % | 66.2 % | **64 %** |

*One image* and the columns of dates use the small network, *1000 labels* the linear classifier. The two scores of 1000 labels
that are missing were not computed.

**The embedder recognises a place in another season**, which the band statistics cannot do, and the pairs of dates help: 44 % against 36, and
64 % against 51. Each training was run once.

**It still does not read the classes better.** With several dates or with few labels, the mean and the spread of the bands are the best
choice. On one image the methods are within two points of each other. Three trainings on different data give the same scores, so more data of the same kind may not be enough.

The numbers are in [`docs/figures/embedding_seasons.json`](figures/embedding_seasons.json).

The shards come straight from the UTM products, and only the drawn images are converted, with `healpix_resample.PSFResampler`:

```bash
python -m healpix_ai.embedding.sentinel2_utm configs/embed_s2.yaml --scenes scenes.jsonl
python -m healpix_ai.embedding.crops_fr configs/embed_s2.yaml --data-root data/s2_crops   # adds the crop labels
python -m healpix_ai.embedding.evaluate runs/embed_s2/embedder.pt --label crop --split all --seasons \
  --data-root data/s2_crops --out evaluation_crops.json
```

Each line of `scenes.jsonl` gives a level-7 cell, a date and the addresses of the EOPF Zarr products:
`{"cell": 11946, "date": "2026-08-11", "products": ["https://..."]}`. `scripts/hpc_embed_scenes.sbatch` does the conversion with
Slurm.

## Going to a whole archive

The training reads shards and does not know where they come from, so a larger source needs only
another writer. An archive such as Sentinel-2 is far too large to convert first and train later.
The intended design, **not implemented yet**:

* converters read scenes, convert only the drawn images to HEALPix and write shards (`sentinel2_utm` does this for a list of scenes);
* the training reads a rolling set of shards, and the oldest are deleted;
* the draw is balanced over regions, seasons, years, land cover and cloud, because consecutive
  scenes repeat the same content.
