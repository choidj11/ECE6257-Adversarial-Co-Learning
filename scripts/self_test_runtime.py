"""Bounded candidate-only feedback for revising a tester's own assertions."""
import json


def format_self_test_feedback(trace, tokenizer, max_tokens=128):
    """Show candidate values, never assertion verdicts or reference answers."""
    if trace.get("error"):
        return "", 0
    records = []
    returns = trace.get("last_returns", {})
    exceptions = {entry.get("probe"): entry for entry in trace.get("snapshots", [])
                  if entry.get("kind") == "exception"}
    changes = {entry.get("probe"): entry for entry in trace.get("changes", [])
               if entry.get("changes", 0)}
    count = len(trace.get("probe_outcomes", []))
    for i in range(count):
        if i in exceptions:
            entry = exceptions[i]
            record = {"test_index": i, "exception": {key: entry[key] for key in
                      ("function", "line", "error", "inputs", "container", "length", "index")
                      if key in entry}}
        elif str(i) in returns:
            entry = returns[str(i)]
            record = {"test_index": i, "observed": {key: entry[key] for key in
                      ("function", "line", "inputs", "return") if key in entry}}
        else:
            continue
        if i in changes:
            entry = changes[i]
            record["value_change"] = {key: entry[key] for key in
                ("condition", "variable", "first", "last") if key in entry}
        records.append(record)
    if not records:
        return "", 0
    # Prefer a concrete exception, then a value transition, then an ordinary return.
    records.sort(key=lambda r: ("exception" not in r, "value_change" not in r, r["test_index"]))
    records = records[:2]
    prefix = "\nObserved behavior of the candidate on your draft test inputs (may be wrong):\n"
    while True:
        content = prefix + json.dumps(records, separators=(",", ":"), ensure_ascii=True)
        tokens = len(tokenizer.encode(content, add_special_tokens=False))
        if tokens <= max_tokens:
            return content, tokens
        if len(records) > 1:
            records.pop()
        elif "value_change" in records[0]:
            records[0].pop("value_change")
        elif "inputs" in records[0].get("observed", {}):
            records[0]["observed"].pop("inputs")
        elif "inputs" in records[0].get("exception", {}):
            records[0]["exception"].pop("inputs")
        else:
            return "", 0
