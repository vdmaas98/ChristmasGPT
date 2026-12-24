# Does training on carols help more than training on other hymns?

The [pilot report](../results/bart-adaptation.json) contains the split, settings, per-step losses, generations and nearest matches. The [five-fold extension](../results/bart-folds.json) repeats the same recipe on all groups after observing fold zero. These are exploratory development results, with one seed and no independent test.

## What was trained

We updated 9,451,776 parameters in BART's last decoder block, including self-attention, cross-attention and the feed-forward network. Freezing the rest limits the optimizer state and preserves the embedding space. This is partial fine-tuning. The saved .pt files contain complete block weights. Restore them with model.model.decoder.layers[-1].load_state_dict(torch.load(path, weights_only=True)) on the pinned base model.

During teacher forcing, BART shifts the target right so that each output predicts the next token from the prompt and the correct preceding tokens. Minimise mean negative log probability over non-padding targets. A label of -100 excludes padded positions. The target omits X:1, which we add for parsing. The original L, M, Q and K fields are retained in the training loss. For evaluation we also average token losses after the key line, first within each melody and then across families. This still includes musical punctuation and whitespace.

One setting per family, last in manifest order. The control excludes all known Christmas families, Advent, Epiphany and the validation fold. Match greedily on metre then closest token count without replacement. Fold zero has 20 scores per arm, 2,666 versus 2,553 tokens, with identical metre counts. Keys and note distributions may differ. Both arms use neutral prompts derived from key and metre. This tests domain exposure without training a Christmas instruction. Generated examples use Christmas prompts, so the tasks differ.

## Listening check on fold zero

Four prompts, two draws each with shared seed and decoding settings. The checkpoint's trigram ban was disabled to allow repeated motifs. Compare within this run only. Music21 accepted 0/8 raw and 8/8 after header repair in each arm. Complete bars allowing complementary pickups passed for 5 frozen, 4 Christmas and 4 hymn samples. MIDI export succeeded for 5, 3 and 4 respectively among those passing. Christmas sample 0 had malformed repeats.

Sample 2 was selected because all three models produced exportable tunes for the same prompt and draw. The WAV previews use the same synthesised sound at 100 quarter notes per minute, playing the written notes once. MIDI may expand repeats. No accompaniment was added. The interval comparison uses SequenceMatcher against the retained corpus. It ignores rhythm, cannot rule out partial copying and cannot inspect pretraining data.

## Held-out predictions

Mean negative log likelihood in nats per token, equal weight per held-out family across all five folds, final epoch only. Lower is better.

| Model | Whole target | Melody body |
|---|---:|---:|
| Frozen | 2.501 | 1.767 |
| Christmas | 1.464 | 1.309 |
| Other hymns | 1.479 | 1.331 |

Christmas adaptation beat the control on body loss in folds 0, 1 and 3. The direction reversed in folds 2 and 4. Most of the gain is shared. Lower loss on correct prefixes did not translate into more rhythmically regular samples in the small generation check. Evaluate blinded listening and several sampling seeds before attributing a style advantage.
