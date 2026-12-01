"""Build one deterministic coder context per problem for shared tester rollouts."""


def prepare_tester_contexts(rows, coder_texts, n, mode, extract_codes, tokenizer,
                            probes_per_problem=2, max_feedback_tokens=384,
                            collect_batch=None, format_feedback=None):
    if mode not in ("code", "runtime"):
        raise ValueError(f"unsupported tester context: {mode}")
    if len(coder_texts) != len(rows) * n:
        raise ValueError("coder rollout count does not match problems * rollout_n")

    # All n tester completions for a problem see the same first coder sample.
    codes, _ = extract_codes([coder_texts[i * n] for i in range(len(rows))])
    if len(codes) != len(rows):
        raise ValueError("code extraction returned the wrong number of candidates")

    traces, feedback, feedback_lengths = [], [""] * len(rows), [0] * len(rows)
    if mode == "runtime":
        if collect_batch is None or format_feedback is None:
            from execution_feedback import collect_batch as collect, format_feedback as fmt
            collect_batch = collect_batch or collect
            format_feedback = format_feedback or fmt
        probes = [list(row["GT_test"])[:probes_per_problem] for row in rows]
        traces = collect_batch(codes, probes)
        if len(traces) != len(rows):
            raise ValueError("runtime collection returned the wrong number of traces")
        formatted = [format_feedback(trace, "E2", tokenizer, max_feedback_tokens)
                     for trace in traces]
        feedback, feedback_lengths = map(list, zip(*formatted)) if formatted else ([], [])

    contexts = []
    for code, detail in zip(codes, feedback):
        context = "\n\nCandidate code (one sampled solution for this question):\n```python\n" + code + "\n```"
        if detail:
            context += detail
        context += "\nUse this context to propose new tests; do not copy the probe inputs."
        contexts.append(context)
    stats = {
        "tester_context": mode,
        "feedback_tokens_mean": sum(feedback_lengths) / max(1, len(feedback_lengths)),
        "feedback_collection_errors": sum(bool(trace.get("error")) for trace in traces),
        "feedback_exception_rate": sum(any(s.get("kind") == "exception"
                                           for s in trace.get("snapshots", []))
                                       for trace in traces) / max(1, len(traces)),
        "feedback_change_rate": sum(bool(trace.get("changes")) for trace in traces) /
                                max(1, len(traces)),
        "context_tokens_mean": sum(len(tokenizer.encode(c, add_special_tokens=False))
                                   for c in contexts) / max(1, len(contexts)),
    }
    return contexts, stats
