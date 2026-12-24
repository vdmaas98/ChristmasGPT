# Open Hymnal pilot

The [Open Hymnal ABC Plus source](https://openhymnal.org/OpenHymnal2026.11.abc) is pinned by file hash. Read the Latin-1 text at each OHCATEGORY marker because metadata precedes X and reference numbers can repeat. The block hash identifies a record within this snapshot. Only scores whose copyright field begins with “public domain.” pass the source-label filter. This does not independently establish rights in each jurisdiction.

The extractor takes S1V1 as a melody proxy, strips lyrics and decorations, restores the first tempo and retains the original note unit and written repeats. Music21 checks monophony and bar lengths, allowing complementary opening and closing pickups. Durations for analysis are ratios to the first pitched note. Rests and tie semantics are absent from the similarity features. Free metre, packed chords and unsupported notation need separate review. This parser targets this edition specifically.

## Outputs in data/processed

- manifest.jsonl contains every score, including exclusion reasons. Require an ABC field and integer fold before constructing **either** side of a split. A null fold must never enter training.
- matches.jsonl records links based on a shared tune name ignoring parenthetical variants or a pitch interval SequenceMatcher ratio of at least 0.68 in either direction. The threshold is exploratory. Rhythm equality is diagnostic so rhythmic variants can still join. Connected components can merge unrelated tunes or miss distant variants.
- overlaps.jsonl flags five cross-fold pairs sharing at least ten successive semitone intervals. The two involving The First Noel match two versions of Italian Hymn on a repeated rising and falling scale figure. Their rhythm and full tunes differ. Keep these separate for full-song tasks. Recheck all overlaps before phrase tasks.

Families are assigned round-robin in source order separately for groups with and without Christmas scores. For grouped cross-validation, hold out one fold across **all** categories and adapt on other folds only. Perform augmentation afterwards. There is no independent final test set. Rebuild and review groups across sources before adding any new material.

Three Christmas tunes have non-Christmas counterparts in the usable set, including Regent Square. From Heaven Above To Earth I Come and To Shepherds As They Watched By Night share Vom Himmel Hoch. Weight by family or take one setting per family. The 26 Christmas groups describe the retained subset only. Five Christmas scores are excluded, including three without a fixed metre, Away In A Manger with combined voices and Huron Carol for rights review.

## Other sources reviewed

- [Mutopia's The Holly and the Ivy](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=644) and [Polish carol](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=856) list public-domain LilyPond and MIDI. Prioritise these for manual melody checks against printed scores. MIDI conversion can lose spelling and repeats.
- [OpenScore Lieder](https://github.com/OpenScore/Lieder) offers CC0 vocal scores with accompaniment and MusicXML conversion instructions. Useful for testing broader melodic transfer after vocal part extraction. Art songs introduce a genre difference.
- [Christmas Songs](https://github.com/pathawks/Christmas-Songs) supplies ChordPro. Chords and lyrics alone cannot supervise note-by-note melody prediction.

No additional collection has been mixed into this snapshot. First compare frozen BART with a short adaptation on one setting per Christmas family. Use the same prompts, sampling seeds and evaluation procedure. Measure held-out loss, header failures, bar accuracy and nearest training tune. Compare against matched non-Christmas hymn adaptation before attributing improvement to Christmas style.

## External Christmas reference pool

Run after building the main corpus. This separate pool expands the overlap audit without changing the benchmark training data.

```sh
sh scripts/seasonal.sh
uv run --locked python -m christmasgpt.seasonal
```

- [Paul Hardy's Xmas Tunebook](https://pghardy.net/tunebooks/) (2019 edition updated in 2024) provides 60 ABC scores, including a setting of Winter Wonderland. The editor labels the collection [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The underlying compositions need separate rights review before inclusion in a training release. Strip chord symbols and lyrics locally. No source scores are distributed here.
- [SheetSound Christmas](https://sheetsound.com/music/christmas) supplies three original contemporary scores. Extract the named flute, trumpet and flute parts of Snow Day Parade, Fireside Cafe Jazz and Christmas Eve Lights respectively. The parts are monophonic samples of the arrangement, not complete lead sheets. Retain the timing and rests through onsets and durations. The [licence](https://sheetsound.com/licence) addresses sound redistribution and some AI uses. We chose to use these as local analysis references only.
- [Source checksums](seasonal.sha256) pin the inputs. The [audit](../results/seasonal.json) reports 13 likely overlaps across 63 entries. Fifty remaining candidates still require manual review. In particular, title variants and alternate settings can evade an interval threshold. No null-fold record is included in training. Each candidate is checked against the main corpus and earlier entries. Source order can affect which item is flagged.

The scaling audit measures contiguous sequences of identical semitone differences paired with consecutive duration ratios. This ignores absolute pitch, constant time scaling and intervening rests. Scores are labelled separately for the 20 training tunes, the 60-score collection and the contemporary parts. Long matches can reflect a common pattern. Short matches do not establish originality.
