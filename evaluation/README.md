# Offline evaluation

Run from the repository root with Python 3. The scorers use only the standard library.

```sh
python -m evaluation.score pa --annotations annotations.jsonl --predictions predictions.jsonl
python -m unittest discover -s evaluation
```

Choose `pa`, `ipi`, `pt` or `livepro`. Each input is a JSON array or a `.jsonl` file
with one object per sample. Match the unique `id` values and their types across both
files. The scorer checks coverage against the supplied annotations. It accepts subsets,
so verify the denominator before reporting full benchmark results. It prints aggregate
JSON to stdout.

## First-commit timing

Both tasks accept predictions like `{"id":"example","commit_times":[4.0]}`.
Supply increasing times or an empty list for silence. Only the first commit counts.
Silence, early commits and late commits remain in the denominator.

| Task | Example annotation | Correct first commit |
| --- | --- | --- |
| Omni-MMI PA | `{"id":"example","answer":[3,5]}` | Inside the inclusive interval of zero-based frame indices. Use seconds directly only for one frame per second starting at zero. |
| IPI Proactive Timing | `{"id":"example","task":"PT/Action","answer":[{"trigger_time":4}]}` | Within one second of the first trigger, using absolute video time. |

For IPI, evaluate continuously from video start without an annotation-scheduled
window. The category macro averages accuracies across the represented categories
(Action, Event, Object and Text). The sample-weighted score pools all categories.

To check rollout coverage, **replace** `commit_times` with a `decisions` array of
`{"t":0,"state":"idle"}` objects, one per integer tick through the first commit
or the final tick. Include `frame_count` for PA or inclusive `video_st` and
`video_ed` for IPI in the annotations. Valid states are `idle`, `prep`, `commit`
and `cancel`. A list of commit times alone cannot establish continuous polling.

## Omni-MMI PT

The text-video turn-taking adaptation makes one decision after the supplied
dialogue and clip. Annotations need only `id`. A prediction such as
`{"id":"example","state":"prep"}` passes if the state is idle, prep or cancel.
Alternatively, supply a normalized string `pred`. An empty string or a literal
`<2>` prefix passes. This measures silence on PT and does not test answer quality.

## LiveProBench

Use the six public test annotation files concatenated as JSONL. Match each
prediction by the benchmark's `sample_id` (`internal_subtask:dataset:id`, see
[livepro.py](livepro.py)). Each row needs a `predictions` array of polled turns
with `chunk_idx` and boolean `spoke`. Use actual public replies to set `spoke`,
since a commit can still yield silence. Keep stream indices even when they skip.

- ES pools caught alert groups and clean silence segments across samples. A
  segment is a contiguous run of quiet target indices. One spoken turn breaks
  that segment. The score is 100 times the geometric mean of the fraction of
  alert groups caught and the fraction of segments kept entirely silent.
- OR, WR, AA and SS stop at the first spoken turn or window end. The first
  response must fall inside the inclusive window.
- DC uses the model's own prior replies. Include every non-excluded stream chunk.
  For spoken turns supply the benchmark-parsed integer `count` or `null` if
  none was detected. The last announced count must match `scoring.total_reps`.

Use `per_task[*].score_pct` for individual tasks and `headline_avg_pct` for
the mean of the represented task scores. For comparison, `correct`,
`sample_weighted_accuracy_pct` and `task_macro_accuracy_pct` use row passes.
An ES row passes only if every alert was caught and every silence segment
was clean. The scorer relies on supplied speech flags and parsed counts.
It does not reconstruct prompts, run a content judge or verify conversation history.
