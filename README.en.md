# Olmicro Tool Learning

A CPU experiment on **how quickly the same pretrained language model learns to call a tool and use its return value**. Three official Olmicro 275M checkpoints are adapted on identical data. At each checkpoint we compare joint action-and-answer supervision with answer-only supervision. Both arms see the correct tool and its output while learning to answer.

[Chinese research note](docs/research-note.md) · [Article with an offline trace viewer](article.html) · [Pre-run decision criteria](docs/protocol.md) · [Related work](docs/related-work.md)

<!-- measured:start -->

**Scope of the perfect score.** The late mixed-supervision checkpoint passed all 16 tests on 32 new bin IDs under two training orders. It received the correct tool and selected from two colors. Removing only the bin number reduced the 512 prompts to 32 distinct strings. The training set covered all 32, and a training-label lookup reproduced every model choice. On eight further bin IDs, both runs again scored 128/128 with two color candidates. The first unconstrained token was the correct color in 26/128 and 22/128 cases. When half of the tool/order/requested-field combinations were held out of training, all four late-checkpoint runs scored 32/32 on seen conflict cases and 0/32 on unseen conflict cases. In the separate three-stage comparison, removing the action loss reduced early-checkpoint mean oracle-pair success over the first 64 updates by 5.34 percentage points. [Saturation audit and transfer results (Chinese)](docs/saturation.md)

<!-- measured:end -->

## Try the diagnostic

Python 3.12 and its standard library suffice for scoring.

```bash
python3 bench.py --rule first --format familiar
python3 bench.py --rule field --format familiar
python3 -m unittest discover -s tests
python3 analyze.py --out results
```

The first rule routes correctly and copies the first color in the tool output. It answers 48 of 64 individual worlds correctly, passes 16 of 32 paired questions, and passes **zero** of the 32 four-way field-binding tests. The field-aware rule passes all 32. Each binding test holds the two color tokens in the same order while swapping the two field names, and repeats that comparison in the opposite color order.

For your own deterministic policy, supply a function `score(prompt, choices)` returning numeric scores in candidate order to `bench.evaluate`. The evaluator executes the selected synthetic tool, supports direct answers, and runs oracle and return-masked controls on matched inputs. The model sees only the prompt and candidate continuations.

## Reproduce the training

Linux x86_64, Python 3.12, Bash and curl are required. Each stage runs in a single low-priority two-thread CPU process. The loaders use pinned weight revisions, offline model execution and the original model's PyTorch implementation. All original training and held-out episodes are synthetic.

```bash
./setup.sh
python3 fetch.py
./reproduce.sh replay
diff results/summary.csv replay/summary.csv
./cpu.sh roles.py run --out replay/roles
diff results/roles/summary.csv replay/roles/summary.csv
./cpu.sh verify_native.py --out replay
```

The raw compressed JSONL records, candidate logits, training orders, per-step losses and audit reports ship in `results/`. There are 32 held-out box IDs, shared across formats and all three data-order seeds. They are disjoint from the pilot experiment. These are three checkpoints on one training trajectory and one fixed last-layer Q/V adaptation recipe. They do not estimate the variation across independent pretrained models.

See the [Chinese README](README.md) for the metric dictionary, standalone plotting and environment details. This project uses the [Apache License 2.0](LICENSE).

The follow-up changes a single question word from current to previous while fixing the returned string. It compares a current-only training target with an equal-budget mix of the two targets. Thirty-two additional held-out boxes test opposite **and** equal field values, so simply inverting the current color for a history question can be falsified. [Role-switch results](results/roles/summary.csv) · [Agreement control](docs/agreement-control.md)

Run `python3 template_audit.py`, `python3 score_saturation.py --out results/saturation` and `python3 composition.py analyze --out results/composition` to audit the released predictions with the standard library. To replay the lexical and decoding controls on CPU, run `./cpu.sh saturation.py --out replay/saturation`, then point the scorer at that directory. [Composition and reproduction details](docs/saturation.md)
