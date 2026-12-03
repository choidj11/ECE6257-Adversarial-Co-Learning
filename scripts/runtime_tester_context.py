"""Build one deterministic coder context per problem for shared tester rollouts."""
import ast


def parseable_code(code, function_name=None):
    if not code or code == "NotPython":
        return False
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    return not function_name or any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                                    and node.name == function_name for node in ast.walk(tree))


def select_probes(tests, count):
    """Use an ordinary probe plus a deterministic boundary probe, without using its oracle."""
    tests = list(tests)
    if len(tests) <= count:
        return tests
    def boundary_score(test):
        try:
            tree = ast.parse(str(test))
            calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
            # Inspect only call inputs, never the expected answer of an assertion.
            nodes = [part for call in calls for argument in (*call.args, *(k.value for k in call.keywords))
                     for part in ast.walk(argument)]
            values = [(-node.operand.value if isinstance(node, ast.UnaryOp) and
                       isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) and
                       isinstance(node.operand.value, (int, float)) else node.value)
                      for node in nodes if isinstance(node, (ast.Constant, ast.UnaryOp)) and
                      (isinstance(node, ast.Constant) or isinstance(node.operand, ast.Constant))]
        except (SyntaxError, ValueError):
            return 0
        return sum(4 if value in (None, 0, -1, "") else
                   2 if isinstance(value, int) and (value < 0 or abs(value) >= 10) else 0
                   for value in values)
    selected = [0]
    if count > 1:
        selected.append(max(range(1, len(tests)), key=lambda i: (boundary_score(tests[i]), -i)))
    selected += [i for i in range(1, len(tests)) if i not in selected][:count-len(selected)]
    return [tests[i] for i in selected]


def prepare_tester_contexts(rows, coder_texts, n, mode, extract_codes, tokenizer,
                            probes_per_problem=2, max_feedback_tokens=384,
                            collect_batch=None, format_feedback=None):
    if mode not in ("code", "runtime", "runtime_compact"):
        raise ValueError(f"unsupported tester context: {mode}")
    if len(coder_texts) != len(rows) * n:
        raise ValueError("coder rollout count does not match problems * rollout_n")

    # Use the first syntactically valid code in each existing coder rollout group.
    # All n tester completions still share one candidate, without extra generation
    # or selecting against the hidden ground-truth tests.
    all_codes, _ = extract_codes(coder_texts)
    if len(all_codes) != len(coder_texts):
        raise ValueError("code extraction returned the wrong number of candidates")
    selected_indices = []
    codes = []
    for i in range(len(rows)):
        group = all_codes[i * n:(i + 1) * n]
        function_name = rows[i].get("extra_info", {}).get("function_name")
        selected = next((j for j, code in enumerate(group) if parseable_code(code, function_name)), 0)
        selected_indices.append(selected)
        codes.append(group[selected])

    traces, feedback, feedback_lengths = [], [""] * len(rows), [0] * len(rows)
    if mode in ("runtime", "runtime_compact"):
        if collect_batch is None or format_feedback is None:
            from execution_feedback import collect_batch as collect, format_feedback as fmt
            collect_batch = collect_batch or collect
            format_feedback = format_feedback or fmt
        probes = [select_probes(row["GT_test"], probes_per_problem) if mode == "runtime_compact"
                  else list(row["GT_test"])[:probes_per_problem] for row in rows]
        traces = collect_batch(codes, probes)
        if len(traces) != len(rows):
            raise ValueError("runtime collection returned the wrong number of traces")
        variant = "E4" if mode == "runtime_compact" else "E2"
        formatted = [format_feedback(trace, variant, tokenizer, max_feedback_tokens)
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
        "feedback_candidate_nonfirst": sum(j > 0 for j in selected_indices),
        "feedback_no_parseable_code": sum(not parseable_code(code, row.get("extra_info", {}).get("function_name"))
                                          for code, row in zip(codes, rows)),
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
    return contexts, stats, selected_indices
