# AmiGo

> [!WARNING]
> **Branching meshes are not supported yet.** Shapes with limbs, ears, or other appendages
> (i.e. anything that isn't a single blob-like surface) will not produce a correct pattern.
> This feature is still in development — stay tuned!

Python implementation of the paper
[AmiGo: Computational Design of Amigurumi Crochet Patterns](https://mirelabc.github.io/publications/AmiGo_lores.pdf)
by Michal Edelstein, Hila Peleg, Shachar Itzhaky, and Mirela Ben-Chen (SCF '22).

AmiGo is an algorithm for converting a 3d triangle mesh into human-readable amigurumi crochet pattern.

## Installation

Requires Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate      # on Windows
source .venv/bin/activate   # on macOS/Linux
pip install -r requirements.txt
```

The mesh file picker (used when no mesh path is given) relies on `tkinter`, which ships with
most Python installations. On some Linux distributions it needs to be installed separately
(e.g. `apt install python3-tk`).

## Usage

Run the full pipeline from the project root:

```bash
python main.py
```

This will:
1. Open a file picker to select a mesh (unless a mesh path is given via config/CLI).
2. Open an interactive 3D viewer to pick a seed vertex (unless a seed is configured).
3. Compute the row/column parameterization, the crochet graph, and the stitch instructions,
   displaying each intermediate result in its own window. Each plot stops the execution, close the plot window to resume the execution.
4. Display the final, folded crochet instructions as a text figure.

### Configuration

Pipeline parameters are defined in and can be set in three ways, in increasing priority:

1. `config.yaml` at the project root (loaded by default).
2. An alternate YAML file passed via `--config path/to/file.yaml`.
3. Individual CLI flags:

```bash
python main.py --mesh_path meshes/zzmushroom_josh_r.obj --seed 82 --stitch_size 0.04 --use_creases true
```

Run `python main.py --help` for the full list of options, or `--print_config` to see the
fully resolved configuration without running the pipeline.

### Input requirements

The pipeline validates its input and stops with an error if any of these do not hold:

- **Mesh**: a closed (watertight), manifold, single-component triangle mesh with finite coordinates, no
  degenerate faces and no vertices outside a face. A mesh with inverted or inconsistent face orientation is
  re-oriented automatically, with a warning. The mesh is loaded as-is, without merging duplicate vertices.
- **Seed**: the index of a vertex in the mesh file, or a negative value to pick it interactively.
- **Stitch size**: a positive number, small enough to fit at least 3 rows on the mesh (the mesh is scaled to a
  surface area of 1 before sampling).
- **No branching**: the geodesic distance from the seed must have no saddle points and a single maximum. Meshes that
  branch with respect to the chosen seed raise a `NotImplementedError` until branching is supported.

## Citation
If you find this code useful, please cite our paper:


```bibtex
@inproceedings{Edelstein_2022,
   series={SCF ’22},
   title={AmiGo: Computational Design of Amigurumi Crochet Patterns},
   url={http://dx.doi.org/10.1145/3559400.3562005},
   DOI={10.1145/3559400.3562005},
   booktitle={Proceedings of the 7th Annual ACM Symposium on Computational Fabrication},
   publisher={ACM},
   author={Edelstein, Michal and Peleg, Hila and Itzhaky, Shachar and Ben-Chen, Mirela},
   year={2022},
   month=Oct, pages={1–11},
   collection={SCF ’22} }
```

```bibtex
@inproceedings{bridges2024:369,
  author      = {Chen, Mirela Ben and Edelstein, Michal},
  title       = {Amigurumi Crochet Patterns from Geodesic Distances},
  pages       = {369--372},
  booktitle   = {Proceedings of Bridges 2024: Mathematics, Art, Music, Architecture, Culture},
  year        = {2024},
  editor      = {Verrill, Helena and Kattchee, Karl and Gould, S. Louise and Torrence, Eve},
  isbn        = {978-1-938664-49-6},
  issn        = {1099-6702},
  publisher   = {Tessellations Publishing},
  address     = {Phoenix, Arizona},
  url         = {http://archive.bridgesmathart.org/2024/bridges2024-369.html}
}
```

## License

Licensed under [CC BY-NC-SA 4.0](LICENSE).
