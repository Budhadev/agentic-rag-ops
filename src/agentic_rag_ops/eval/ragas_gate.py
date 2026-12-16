from datasets import Dataset
from ragas import evaluate
from ragas.metrics import context_precision, faithfulness


def run_quality_gate(
    eval_samples: list[dict],
    min_faithfulness: float = 0.85,
    min_context_precision: float = 0.80,
) -> dict:
    """
    eval_samples format:
    [{"question": "...", "answer": "...", "contexts": ["..."], "ground_truth": "..."}]
    """
    dataset = Dataset.from_list(eval_samples)
    scores = evaluate(dataset, metrics=[faithfulness, context_precision])
    df = scores.to_pandas()

    avg_faithfulness = float(df["faithfulness"].mean())
    avg_precision = float(df["context_precision"].mean())

    passed = (avg_faithfulness >= min_faithfulness) and (avg_precision >= min_context_precision)
    return {
        "passed": passed,
        "faithfulness": round(avg_faithfulness, 4),
        "context_precision": round(avg_precision, 4),
    }
