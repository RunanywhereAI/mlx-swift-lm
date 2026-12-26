#!/usr/bin/env python3
"""Write LiquidAI's own answers for d1-2B, which LFM3RealModelTests compares with ours.

Requires torch, torchvision, pillow and transformers==5.19.0.
Usage: python tools/lfm3-d1-reference.py <output.json>
The model and its Python code are pinned. It runs on the CPU in float32.
"""

import json
import sys

import torch
from transformers import AutoModel

REPOSITORY = "LiquidAI/d1-2B"
REVISION = "8d1a2371d74692795ed438fef5c425f2978c80f0"
STATE = "I was charged twice and my parcel never arrived.\n\nPlease refund one charge of 1 234,50 EUR."
QUESTIONS = {
    "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
    "legal": {
        "type": "noul",
        "instructions": "Does the customer threaten legal action?",
        "criteria": {"true": "A lawyer or a court is mentioned", "false": "Nothing of the kind"},
    },
    "team": {
        "type": "choice",
        "instructions": "Which team should handle this?",
        "criteria": {"billing": "Charges, refunds, invoices", "shipping": "Delivery and parcels", "app_faults": None},
    },
    "code": {
        "type": "choice",
        "instructions": "Which amount was charged?",
        "criteria": {f"amount_{i}": f"{i * 100 + 34},50 EUR" for i in range(30)},
    },
    "urgency": {"type": "score", "instructions": "How urgent is this ticket?", "criteria": ["low", "medium", "high"]},
}


def main(output: str) -> None:
    model = AutoModel.from_pretrained(REPOSITORY, revision=REVISION, trust_remote_code=True, dtype=torch.float32)
    engine = model.engine
    package = type(model).__module__.rsplit(".", 1)[0]
    as_question = sys.modules[f"{package}.prompt"].as_question
    questions = [as_question(q) for q in QUESTIONS.values()]
    request = [(STATE, questions, [])]
    with torch.inference_mode():
        sequences = engine._sequences(request, set_size=1)
        probabilities, _ = engine.run(request, set_size=1)[0]
    cases = [
        {"id": name, **question, "tokens": sequence[2], "probabilities": values}
        for (name, question), sequence, values in zip(QUESTIONS.items(), sequences, probabilities, strict=True)
    ]
    # Objects lose their order in Swift, so options are written as pairs.
    for case in cases:
        if case["type"] == "choice":
            case["options"] = [{"key": key, "description": text} for key, text in case.pop("criteria").items()]
        elif case["type"] == "score":
            case["levels"] = case.pop("criteria")
        else:
            case.update({f"when_{key}": text for key, text in case.pop("criteria", {}).items()})
    with open(output, "w") as file:
        json.dump({"state": STATE, "cases": cases}, file, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
