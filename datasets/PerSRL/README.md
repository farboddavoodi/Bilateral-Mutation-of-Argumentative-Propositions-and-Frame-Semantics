# PerSRL — PASDAN reconstruction (v1.0)

This Persian semantic role labeling dataset supports the paper *Bilateral Mutation of Argumentative Propositions and Frame Semantics: A Language-Aware SRL Downstream Task*. It is a reconstruction of the Persian experimental corpus, not a byte-for-byte authenticated copy of the deleted historical `davodi.json`.

## Download

Download [PerSRL_status30.zip](PerSRL_status30.zip) and extract `PerSRL_status30.jsonl` (UTF-8 JSON Lines). See [audit.json](audit.json) for validation and the partial codebook.

| Statistic | Count |
|---|---:|
| Annotation records | 32,729 |
| Distinct sentence texts | 19,466 |
| Distinct PropBank codes | 43 |
| Distinct FrameNet labels (including O) | 993 |

## Reconstruction and validation

The reconstruction selects Persian PASDAN records with `lang == 2` and `status == 30`, retains the original order, and resolves frame and element identifiers against the inventories. The corpus size matches 12 archived training notebook displays. Ten displayed row positions per notebook match sentence and FrameNet-label previews (120 comparisons). All rows pass token-count alignment checks; 20 identical-content duplicates are retained to preserve the recovered ordering. No original experimental split membership is asserted.

Each record includes a reconstruction row identifier, a text-based sentence identifier, the sentence and space-separated tokens, frame and lexical-unit names, the original numeric PropBank codes, FrameNet labels (element name for tag type 5 and O otherwise), and original FrameNet tag types with resolved element names. The full numeric-to-BIO PropBank mapping is not recovered; ten consistent mappings appear in the audit and 33 remain unmapped. This archive does not contain EnSRL, which requires separate English inputs. Account records, credentials, administrative IDs, logs, messages and settings are excluded. The exported text retains its original linguistic content.

## Licensing and citation

The depositor confirms authorization from the IUST Data Mining Laboratory for public release of this reconstructed dataset under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). The license covers the material the rights holder is authorized to license; separately identified upstream resources remain subject to their own terms. Attribute the IUST Data Mining Laboratory and cite the associated paper and this versioned dataset. The English upstream resources are [Berkeley FrameNet](https://framenet.icsi.berkeley.edu/) and [PropBank](https://github.com/propbank); neither is relicensed by this release. See [LICENSE.md](LICENSE.md) and [CITATION.cff](CITATION.cff).

SHA-256 (ZIP): `f0c31d61c6d9e19fbca857a610cd6a93f5c1b3c34ea6aa29cb3376edc8323479`  
SHA-256 (JSONL): `12bb7947dc4bb69fdc6ee2be13133b5156aacab1a40bfbda39ec177dabbe7caf`

## Running notebooks

See [REPRODUCIBILITY.md](../../REPRODUCIBILITY.md) and [PerSRL_data_check.ipynb](../../PerSRL_data_check.ipynb) for a CPU-only check and repository-local dataset loading instructions.
