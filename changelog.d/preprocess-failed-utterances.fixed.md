- Training preprocessing (`python -m piper_train.preprocess`): an utterance on
  which a worker raised was left out of `dataset.jsonl` with only a log line,
  and the run exited 0, so a transient failure (one en utterance in 36,070)
  silently removed training data. A worker now retries such an utterance once
  (a `--timeout-seconds` timeout is not retried); an utterance that still fails
  is logged at ERROR with the first 20 ids and listed with its reason in
  `failed_utterances.txt` in the output directory. **The exit status changes**:
  a run in which any utterance failed now exits 1 instead of 0 (the other rows
  are still written); pass the new `--allow-failed-utterances` to exit 0. A run
  in which no utterance succeeded exits 1 either way. A failure also no longer
  leaves the timeout alarm armed, which could make an idle worker exit and stop
  the run.
